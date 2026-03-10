# # 原来的代码留档
# from segment_anything import build_sam, SamPredictor
# from segment_anything import sam_model_registry
#
# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch import Tensor
# from torch.nn.parameter import Parameter
# from segment_anything.modeling import Sam
# from safetensors import safe_open
# from safetensors.torch import save_file
#
# from icecream import ic
#
#
# class _LoRA_qkv(nn.Module):
#     """In Sam it is implemented as
#     self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#     B, N, C = x.shape
#     qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
#     q, k, v = qkv.unbind(0)
#     """
#
#     def __init__(
#             self,
#             # 分别用于 q、k、v 的低秩矩阵
#             qkv: nn.Module,
#             linear_a_q: nn.Module,
#             linear_b_q: nn.Module,
#             linear_a_v: nn.Module,
#             linear_b_v: nn.Module,
#     ):
#         super().__init__()
#         self.qkv = qkv  # 原始的 qkv 线性层
#         self.linear_a_q = linear_a_q
#         self.linear_b_q = linear_b_q
#         self.linear_a_v = linear_a_v
#         self.linear_b_v = linear_b_v
#         self.dim = qkv.in_features  # 输入特征的维度
#         self.w_identity = torch.eye(qkv.in_features)  # 单位矩阵，用于残差连接
#
#     def forward(self, x):
#         qkv = self.qkv(x)  # 原始 qkv 计算，形状为 (B, N, N, 3 * C)
#         new_q = self.linear_b_q(self.linear_a_q(x))  # 计算 Q 的低秩适应
#         new_v = self.linear_b_v(self.linear_a_v(x))  # 计算 V 的低秩适应
#         qkv[:, :, :, : self.dim] += new_q  # 将低秩适应结果加到 Q 上
#         qkv[:, :, :, -self.dim:] += new_v  # 将低秩适应结果加到 V 上
#         return qkv
#
#
# class LoRA_Sam(nn.Module):
#     """Applies low-rank adaptation to a Sam model's image encoder.
#
#     Args:
#         sam_model: a vision transformer model, see base_vit.py
#         r: rank of LoRA
#         num_classes: how many classes the model output, default to the vit model
#         lora_layer: which layer we apply LoRA.
#
#     Examples::
#         >>> model = ViT('B_16_imagenet1k')
#         >>> lora_model = LoRA_ViT(model, r=4)
#         >>> preds = lora_model(img)
#         >>> print(preds.shape)
#         torch.Size([1, 1000])
#     """
#
#     def __init__(self, sam_model: Sam, r: int, lora_layer=None):
#         super(LoRA_Sam, self).__init__()
#
#         assert r > 0  # 确保低秩维度 r 大于 0
#         # base_vit_dim = sam_model.image_encoder.patch_embed.proj.out_channels
#         # dim = base_vit_dim
#         if lora_layer:
#             self.lora_layer = lora_layer  # 指定应用 LoRA 的层
#         else:
#             self.lora_layer = list(range(len(sam_model.image_encoder.blocks)))  # 默认对所有图像编码器层应用 LoRA
#         # create for storage, then we can init them or load weights
#         self.w_As = []  # 存储所有低秩矩阵 A
#         self.w_Bs = []  # 存储所有低秩矩阵 B
#
#         # lets freeze first
#         # 冻结 image_encoder
#         for param in sam_model.image_encoder.parameters():
#             param.requires_grad = False
#
#         # Here, we do the surgery
#         for t_layer_i, blk in enumerate(sam_model.image_encoder.blocks):
#             # If we only want few lora layer instead of all
#             if t_layer_i not in self.lora_layer:
#                 continue
#             w_qkv_linear = blk.attn.qkv  # 获取当前块的 qkv 线性层
#             self.dim = w_qkv_linear.in_features  # 输入特征的维度
#             w_a_linear_q = nn.Linear(self.dim, r, bias=False)  # Q 的低秩矩阵 A
#             w_b_linear_q = nn.Linear(r, self.dim, bias=False)
#             w_a_linear_v = nn.Linear(self.dim, r, bias=False)
#             w_b_linear_v = nn.Linear(r, self.dim, bias=False)
#             self.w_As.append(w_a_linear_q)  # 将 Q 的低秩矩阵 A 添加到列表
#             self.w_Bs.append(w_b_linear_q)
#             self.w_As.append(w_a_linear_v)
#             self.w_Bs.append(w_b_linear_v)
#             blk.attn.qkv = _LoRA_qkv(
#                 w_qkv_linear,
#                 w_a_linear_q,
#                 w_b_linear_q,
#                 w_a_linear_v,
#                 w_b_linear_v,
#             )
#         self.reset_parameters()
#         self.sam = sam_model
#
#     """保存 LoRA 参数和其他相关参数"""
#     def save_lora_parameters(self, filename: str) -> None:
#         r"""Only safetensors is supported now.
#
#         pip install safetensor if you do not have one installed yet.
#
#         save both lora and fc parameters.
#         """
#
#         assert filename.endswith(".pt") or filename.endswith('.pth')
#
#         num_layer = len(self.w_As)  # actually, it is half
#         a_tensors = {f"w_a_{i:03d}": self.w_As[i].weight for i in range(num_layer)}  # 保存所有低秩矩阵 A
#         b_tensors = {f"w_b_{i:03d}": self.w_Bs[i].weight for i in range(num_layer)}  # 保存所有低秩矩阵 B
#         prompt_encoder_tensors = {}  # 保存提示编码器的参数
#         mask_decoder_tensors = {}  # 保存掩码解码器的参数
#
#         # save prompt encoder, only `state_dict`, the `named_parameter` is not permitted
#         if isinstance(self.sam, torch.nn.DataParallel) or isinstance(self.sam, torch.nn.parallel.DistributedDataParallel):
#             state_dict = self.sam.module.state_dict()
#         else:
#             state_dict = self.sam.state_dict()
#         for key, value in state_dict.items():
#             if 'prompt_encoder' in key:
#                 prompt_encoder_tensors[key] = value  # 保存提示编码器的参数
#             if 'mask_decoder' in key:
#                 mask_decoder_tensors[key] = value  # 保存掩码解码器的参数
#
#         merged_dict = {**a_tensors, **b_tensors, **prompt_encoder_tensors, **mask_decoder_tensors}
#         torch.save(merged_dict, filename)
#
#     """加载 LoRA 参数和其他相关参数"""
#     def load_lora_parameters(self, filename: str) -> None:
#         r"""Only safetensors is supported now.
#         pip install safetensor if you do not have one installed yet.\
#         load both lora and fc parameters.
#         """
#
#         assert filename.endswith(".pt") or filename.endswith('.pth')
#
#         state_dict = torch.load(filename)
#
#         for i, w_A_linear in enumerate(self.w_As):
#             saved_key = f"w_a_{i:03d}"
#             saved_tensor = state_dict[saved_key]
#             w_A_linear.weight = Parameter(saved_tensor)
#
#         for i, w_B_linear in enumerate(self.w_Bs):
#             saved_key = f"w_b_{i:03d}"
#             saved_tensor = state_dict[saved_key]
#             w_B_linear.weight = Parameter(saved_tensor)
#
#         sam_dict = self.sam.state_dict()
#         sam_keys = sam_dict.keys()
#
#         # load prompt encoder
#         prompt_encoder_keys = [k for k in sam_keys if 'prompt_encoder' in k]
#         prompt_encoder_values = [state_dict[k] for k in prompt_encoder_keys]
#         prompt_encoder_new_state_dict = {k: v for k, v in zip(prompt_encoder_keys, prompt_encoder_values)}
#         sam_dict.update(prompt_encoder_new_state_dict)
#
#         # load mask decoder
#         mask_decoder_keys = [k for k in sam_keys if 'mask_decoder' in k]
#         mask_decoder_values = [state_dict[k] for k in mask_decoder_keys]
#         mask_decoder_new_state_dict = {k: v for k, v in zip(mask_decoder_keys, mask_decoder_values)}
#         sam_dict.update(mask_decoder_new_state_dict)
#         self.sam.load_state_dict(sam_dict)
#
#
#     """初始化 LoRA 参数"""
#     def reset_parameters(self) -> None:
#         for w_A in self.w_As:
#             nn.init.kaiming_uniform_(w_A.weight, a=math.sqrt(5))
#         for w_B in self.w_Bs:
#             nn.init.zeros_(w_B.weight)
#
#     def forward(self, batched_input, multimask_output, image_size):
#         return self.sam(batched_input, multimask_output, image_size)
#
#
#     # def forward(self, x: Tensor) -> Tensor:
#     #     return self.lora_vit(x)
#
# if __name__ == "__main__":
#     sam = sam_model_registry["vit_b"](checkpoint="medsam_vit_b.pth")
#     lora_sam = LoRA_Sam(sam, 16)
#     lora_sam.sam.image_encoder(torch.rand(size=(1, 3, 1024, 1024)))
#
#
# 添加了残差链接的代码
# from segment_anything import sam_model_registry
# import math
# import torch
# import torch.nn as nn
# from torch.nn.parameter import Parameter
# from segment_anything.modeling import Sam
#
#
# class _LoRA_qkv(nn.Module):
#
#     """LoRA适配qkv投影矩阵，包含残差连接"""
#     def __init__(
#             self,
#             qkv: nn.Module,
#             linear_a_q: nn.Module,
#             linear_b_q: nn.Module,
#             linear_a_v: nn.Module,
#             linear_b_v: nn.Module,
#             linear_a_k: nn.Module,
#             linear_b_k: nn.Module,
#     ):
#         super().__init__()
#         self.qkv = qkv
#         self.dim = qkv.in_features
#
#         # LoRA适配组件
#         self.linear_a_q = linear_a_q
#         self.linear_b_q = linear_b_q
#         self.linear_a_v = linear_a_v
#         self.linear_b_v = linear_b_v
#         self.linear_a_k = linear_a_k
#         self.linear_b_k = linear_b_k
#
#         # 动态门控组件
#         # self.gate = gate_layer
#         # self.gate_act = nn.Sigmoid()
#
#         # 残差缩放因子
#         self.alpha = nn.Parameter(torch.tensor(0.5))  # 可学习的缩放参数
#
#     def forward(self, x):
#         # 原始投影
#         original_qkv = self.qkv(x)
#
#         # LoRA适配分支
#         lora_q = self.linear_b_q(self.linear_a_q(x))
#         lora_v = self.linear_b_v(self.linear_a_v(x))
#         lora_k = self.linear_b_k(self.linear_a_k(x))
#
#         # 带缩放的残差连接
#         new_qkv = original_qkv.clone()
#         new_qkv[..., :self.dim] += self.alpha * lora_q  # Q分量
#         new_qkv[..., self.dim:2 * self.dim] += self.alpha * lora_k  # K分量
#         new_qkv[..., 2 * self.dim:] += self.alpha * lora_v  # V分量
#
#         return new_qkv
#
#
# class LoRA_Sam(nn.Module):
#     """LoRA适配的SAM模型，专注于图像编码器"""
#
#     def __init__(self, sam_model: Sam, r: int = 16, lora_layer=None):
#         super(LoRA_Sam, self).__init__()
#         assert r > 0, "LoRA秩必须大于0"
#
#         # 配置LoRA层
#         self.lora_layer = lora_layer if lora_layer else list(
#             range(len(sam_model.image_encoder.blocks))
#         )
#
#         # 参数存储
#         self.w_As = nn.ModuleList()
#         self.w_Bs = nn.ModuleList()
#         self.alpha_params = nn.ParameterList()
#
#         # 冻结原始图像编码器
#         for param in sam_model.image_encoder.parameters():
#             param.requires_grad = False
#
#         # 逐层改造
#         for t_layer_i, blk in enumerate(sam_model.image_encoder.blocks):
#             if t_layer_i not in self.lora_layer:
#                 continue
#
#             w_qkv = blk.attn.qkv
#             dim = w_qkv.in_features
#
#             # 初始化LoRA组件
#             w_a_q = nn.Linear(dim, r, bias=False)
#             w_b_q = nn.Linear(r, dim, bias=False)
#             w_a_v = nn.Linear(dim, r, bias=False)
#             w_b_v = nn.Linear(r, dim, bias=False)
#             w_a_k = nn.Linear(dim, r, bias=False)
#             w_b_k = nn.Linear(r, dim, bias=False)
#
#             # 替换原始qkv模块
#             new_qkv = _LoRA_qkv(
#                 w_qkv,
#                 w_a_q, w_b_q,
#                 w_a_v, w_b_v,
#                 w_a_k, w_b_k
#             )
#             blk.attn.qkv = new_qkv
#
#             # 注册参数
#             self.w_As.extend([w_a_q, w_a_v, w_a_k])
#             self.w_Bs.extend([w_b_q, w_b_v, w_b_k])
#             self.alpha_params.append(new_qkv.alpha)
#
#         self.reset_parameters()
#         self.sam = sam_model
#
#     def reset_parameters(self):
#         # 更稳定的参数初始化
#         for w_A in self.w_As:
#             nn.init.orthogonal_(w_A.weight)  # 正交初始化更适合低秩矩阵
#         for w_B in self.w_Bs:
#             nn.init.zeros_(w_B.weight)
#         for alpha in self.alpha_params:
#             nn.init.constant_(alpha, 0.5)
#
#     def save_lora_parameters(self, filename: str) -> None:
#         """保存所有可训练参数"""
#         state_dict = {
#             # LoRA参数
#             **{f"w_a_{i}": p.weight for i, p in enumerate(self.w_As)},
#             **{f"w_b_{i}": p.weight for i, p in enumerate(self.w_Bs)},
#             **{f"alpha_{i}": p for i, p in enumerate(self.alpha_params)},
#
#             # Prompt相关参数
#             **{k: v for k, v in self.sam.state_dict().items()
#                if 'prompt_encoder' in k or 'mask_decoder' in k}
#         }
#         torch.save(state_dict, filename)
#
#     def load_lora_parameters(self, filename: str) -> None:
#         """加载训练好的参数"""
#         state_dict = torch.load(filename)
#
#         # 加载LoRA参数
#         for i, w_A in enumerate(self.w_As):
#             w_A.weight.data.copy_(state_dict[f"w_a_{i}"])
#         for i, w_B in enumerate(self.w_Bs):
#             w_B.weight.data.copy_(state_dict[f"w_b_{i}"])
#         for i, alpha in enumerate(self.alpha_params):
#             alpha.data.copy_(state_dict[f"alpha_{i}"])
#
#         # 加载prompt相关参数
#         sam_dict = self.sam.state_dict()
#         sam_dict.update({
#             k: v for k, v in state_dict.items()
#             if 'prompt_encoder' in k or 'mask_decoder' in k
#         })
#         self.sam.load_state_dict(sam_dict)
#
#     def forward(self, batched_input, multimask_output, image_size):
#         return self.sam(batched_input, multimask_output, image_size)
#
#
# # 测试用例
# if __name__ == "__main__":
#     # 初始化示例
#     sam = sam_model_registry["vit_b"](checkpoint="sam_vit_b_01ec64.pth")
#     lora_sam = LoRA_Sam(sam, r=16)



# 添加了残差链接
from .segment_anything.build_sam import sam_model_registry
import math
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
from .segment_anything.modeling import Sam



class _LoRA_qkv(nn.Module):

    """LoRA适配qkv投影矩阵，包含残差连接"""
    def __init__(
            self,
            qkv: nn.Module,
            linear_a_q: nn.Module,
            linear_b_q: nn.Module,
            linear_a_v: nn.Module,
            linear_b_v: nn.Module,
            linear_a_k: nn.Module,
            linear_b_k: nn.Module,
    ):
        super().__init__()
        self.qkv = qkv
        self.dim = qkv.in_features

        # LoRA适配组件
        self.linear_a_q = linear_a_q
        self.linear_b_q = linear_b_q
        self.linear_a_v = linear_a_v
        self.linear_b_v = linear_b_v
        self.linear_a_k = linear_a_k
        self.linear_b_k = linear_b_k

        # 动态门控组件
        # self.gate = gate_layer
        # self.gate_act = nn.Sigmoid()

        # 残差缩放因子
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 可学习的缩放参数

    # 原来的前向传播
    def forward(self, x):
        original_qkv = self.qkv(x)  # 原始输出（保留计算图）

        # LoRA分支
        lora_q = self.linear_b_q(self.linear_a_q(x))
        lora_v = self.linear_b_v(self.linear_a_v(x))
        lora_k = self.linear_b_k(self.linear_a_k(x))

        # 直接在原始输出上操作
        original_qkv[..., :self.dim] += self.alpha * lora_q
        original_qkv[..., self.dim:2 * self.dim] += self.alpha * lora_k
        original_qkv[..., 2 * self.dim:] += self.alpha * lora_v

        return original_qkv

    # 修改_LoRA_qkv类的forward方法，减少不必要的计算
    # def forward(self, x):
    #     original_qkv = self.qkv(x)
    #
    #     # 合并线性运算
    #     x_ = x.detach()  # 断开梯度计算
    #     lora_q = self.linear_b_q(self.linear_a_q(x_))
    #     lora_k = self.linear_b_k(self.linear_a_k(x_))
    #     lora_v = self.linear_b_v(self.linear_a_v(x_))
    #
    #     # 单次张量操作
    #     original_qkv += torch.cat([
    #         self.alpha * lora_q,
    #         self.alpha * lora_k,
    #         self.alpha * lora_v
    #     ], dim=-1)
    #
    #     return original_qkv


class LoRA_Sam(nn.Module):
    """LoRA适配的SAM模型，专注于图像编码器"""
    def __init__(self, sam_model: Sam, r: int, lora_layer=None):
        super(LoRA_Sam, self).__init__()
        assert r > 0, "LoRA秩必须大于0"

        # 配置LoRA层
        self.lora_layer = lora_layer if lora_layer else list(
            range(len(sam_model.image_encoder.blocks))
        )

        # 参数存储
        self.w_As = nn.ModuleList()
        self.w_Bs = nn.ModuleList()
        self.alpha_params = nn.ParameterList()

        # 冻结原始图像编码器
        for param in sam_model.image_encoder.parameters():
            param.requires_grad = False

        # # 冻结原始提示编码器
        # for param in sam_model.prompt_encoder.parameters():
        #     param.requires_grad = False

        # # 冻结原始掩码解码器
        # for param in sam_model.mask_decoder.parameters():
        #     param.requires_grad = False

        # 修改点：增加模块注册容器
        self.lora_modules = nn.ModuleList()  # 新增

        # 逐层改造
        for t_layer_i, blk in enumerate(sam_model.image_encoder.blocks):
            if t_layer_i not in self.lora_layer:
                continue

            w_qkv = blk.attn.qkv
            dim = w_qkv.in_features

            # 初始化LoRA组件（原有代码不变）
            w_a_q = nn.Linear(dim, r, bias=False)
            w_b_q = nn.Linear(r, dim, bias=False)
            w_a_v = nn.Linear(dim, r, bias=False)
            w_b_v = nn.Linear(r, dim, bias=False)
            w_a_k = nn.Linear(dim, r, bias=False)
            w_b_k = nn.Linear(r, dim, bias=False)

            # 替换原始qkv模块
            new_qkv = _LoRA_qkv(
                w_qkv,
                w_a_q, w_b_q,
                w_a_v, w_b_v,
                w_a_k, w_b_k
            )
            blk.attn.qkv = new_qkv

            # 修改点：注册完整模块
            self.lora_modules.append(new_qkv)  # 新增关键行

            # 原有参数存储保留（若需要兼容旧代码）
            self.w_As.extend([w_a_q, w_a_v, w_a_k])
            self.w_Bs.extend([w_b_q, w_b_v, w_b_k])
            self.alpha_params.append(new_qkv.alpha)

        self.reset_parameters()
        self.sam = sam_model

    def reset_parameters(self):
        # 更稳定的参数初始化
        for w_A in self.w_As:
            # nn.init.kaiming_uniform_(w_A.weight, a=math.sqrt(5))  # He初始化
            nn.init.orthogonal_(w_A.weight)  # 正交初始化更适合低秩矩阵
        for w_B in self.w_Bs:
            # nn.init.zeros_(w_B.weight)
            nn.init.normal_(w_B.weight, mean=0, std=0.01)  # 小标准差初始化
        for alpha in self.alpha_params:
            nn.init.constant_(alpha, 0.5)

    def save_lora_parameters(self, filename: str) -> None:
        """保存所有可训练参数"""
        state_dict = {
            # LoRA参数
            **{f"w_a_{i}": p.weight for i, p in enumerate(self.w_As)},
            **{f"w_b_{i}": p.weight for i, p in enumerate(self.w_Bs)},
            **{f"alpha_{i}": p for i, p in enumerate(self.alpha_params)},

            # Prompt相关参数
            **{k: v for k, v in self.sam.state_dict().items()
               if 'prompt_encoder' in k or 'mask_decoder' in k}
        }
        torch.save(state_dict, filename)

    # 全部 transform 层添加 lora
    def load_lora_parameters(self, filename: str) -> None:
        state_dict = torch.load(filename, map_location='cpu')  # 关键修改点

        # 加载LoRA参数
        for i, w_A in enumerate(self.w_As):
            w_A.weight.data.copy_(state_dict[f"w_a_{i}"])
        for i, w_B in enumerate(self.w_Bs):
            w_B.weight.data.copy_(state_dict[f"w_b_{i}"])
        for i, alpha in enumerate(self.alpha_params):
            alpha.data.copy_(state_dict[f"alpha_{i}"])

        # 加载prompt相关参数
        sam_dict = self.sam.state_dict()
        sam_dict.update({
            k: v for k, v in state_dict.items()
            if 'prompt_encoder' in k or 'mask_decoder' in k
        })
        self.sam.load_state_dict(sam_dict)

    def forward(self, batched_input, multimask_output, image_size):
        return self.sam(batched_input, multimask_output, image_size)

