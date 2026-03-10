import torch
from torch import nn
from torch.nn import functional as F
from typing import List, Tuple, Type, Union, Sequence
from .common import LayerNorm2d

"""
输入:
1 个self.iou_token嵌入层
1 个self.mask_tokens嵌入层
1 个 Transformer 模块，包含多头自注意力和前馈网络
1 个self.output_upscaling上采样模块
    1 个 ConvTranspose2d 层，将 transformer_dim 转换为 transformer_dim // 4。
    1 个 LayerNorm2d 层。
    1 个激活函数（如 GELU）。
    1 个 ConvTranspose2d 层，将 transformer_dim // 4 转换为 transformer_dim // 8。
    1 个激活函数（如 GELU）。
4 个 self.output_hypernetworks_mlps（MLP），每个 MLP 包含
    3 个线性层（Linear），输入维度为 transformer_dim，隐藏维度为 transformer_dim，输出维度为 transformer_dim // 8。
    激活函数（如 ReLU 或 GELU）。
    Dropout 层（可选）。
1 个self.iou_prediction_head（MLP），包含
    3 个线性层
    激活函数
    Dropout
"""

"""
输入:
  - image_embeddings: (B, C, H, W)
  - image_pe: (B, C, H, W)
  - bbox_prompt_embeddings: (B, N, C)
       ↓
Token 生成: Embedding 模块
  - iou_token: 1 个嵌入层，形状为 (1, C)。
  - mask_tokens: 1 个嵌入层，形状为 (num_mask_tokens, C)（默认 num_mask_tokens=4）。
  - 拼接 tokens: 将 iou_token 和 mask_tokens 与 bbox_prompt_embeddings 拼接，形状为 (B, num_mask_tokens + N, C)。
       ↓
TwoWayTransformer (2 层 Transformer Block) (B, num_mask_tokens + N, C)
       ↓
掩码预测
  - self.output_upscaling: 对 src 进行上采样，生成更高分辨率的特征，形状为 (B, C', H', W')。
  - self.output_hypernetworks_mlps: 使用每个 mask token 对应的 MLP 生成超网络参数，形状为 (B, num_mask_tokens, C')。
  - 掩码生成: 将超网络参数与上采样后的特征相乘，生成掩码，形状为 (B, num_mask_tokens, H', W')。
       ↓
IoU 预测
  - self.iou_prediction_head: 使用 iou_token 的输出预测掩码的质量（IoU 分数），形状为 (B, num_mask_tokens)
       ↓
输出:
  - 掩码 (B, num_mask_tokens, H', W')
  - IoU 分数 (B, num_mask_tokens)   
"""

# ########## 修改开始：定义一个新的、无需上采样的融合块 配合第一次unet结构##########
# class FusionBlock(nn.Module):
#     def __init__(
#         self, in_channels_skip: int, in_channels_prev: int, out_channels: int,
#         activation: Type[nn.Module] = nn.GELU
#     ):
#         super().__init__()
#         self.conv1 = nn.Conv2d(in_channels_skip + in_channels_prev, out_channels, kernel_size=3, padding=1, bias=False)
#         self.norm1 = LayerNorm2d(out_channels)
#         self.act1 = activation()
#         self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
#         self.norm2 = LayerNorm2d(out_channels)
#         self.act2 = activation()
#
#     def forward(self, prev_features: torch.Tensor, skip_features: torch.Tensor) -> torch.Tensor:
#         combined_features = torch.cat([prev_features, skip_features], dim=1)
#         x = self.conv1(combined_features)
#         x = self.norm1(x)
#         x = self.act1(x)
#         x = self.conv2(x)
#         x = self.norm2(x)
#         x = self.act2(x)
#         return x
# ########## 修改结束 ##########

########## 新增开始：定义 Non-Local Block ##########
# class NonLocalBlockND(nn.Module):
#     def __init__(self, in_channels, inter_channels=None, dimension=2, sub_sample=True, bn_layer=True):
#         super(NonLocalBlockND, self).__init__()
#         assert dimension in [1, 2, 3]
#         self.dimension = dimension
#         self.sub_sample = sub_sample
#         self.in_channels = in_channels
#         self.inter_channels = inter_channels
#         if self.inter_channels is None:
#             self.inter_channels = in_channels // 2
#             if self.inter_channels == 0:
#                 self.inter_channels = 1
#         if dimension == 3:
#             conv_nd = nn.Conv3d
#             max_pool_layer = nn.MaxPool3d(kernel_size=(1, 2, 2))
#             bn = nn.BatchNorm3d
#         elif dimension == 2:
#             conv_nd = nn.Conv2d
#             max_pool_layer = nn.MaxPool2d(kernel_size=(2, 2))
#             bn = LayerNorm2d
#         else:
#             conv_nd = nn.Conv1d
#             max_pool_layer = nn.MaxPool1d(kernel_size=(2))
#             bn = nn.BatchNorm1d
#         self.g = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
#         if bn_layer:
#             self.W = nn.Sequential(
#                 conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1, stride=1, padding=0),
#                 bn(self.in_channels)
#             )
#             nn.init.constant_(self.W[1].weight, 0)
#             nn.init.constant_(self.W[1].bias, 0)
#         else:
#             self.W = conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1, stride=1, padding=0)
#             nn.init.constant_(self.W.weight, 0)
#             nn.init.constant_(self.W.bias, 0)
#         self.theta = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
#         self.phi = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
#         if sub_sample:
#             self.g = nn.Sequential(self.g, max_pool_layer)
#             self.phi = nn.Sequential(self.phi, max_pool_layer)
#     def forward(self, x):
#         batch_size = x.size(0)
#         theta_x = self.theta(x).view(batch_size, self.inter_channels, -1)
#         theta_x = theta_x.permute(0, 2, 1)
#         phi_x = self.phi(x).view(batch_size, self.inter_channels, -1)
#         f = torch.matmul(theta_x, phi_x)
#         f_div_C = F.softmax(f, dim=-1)
#         g_x = self.g(x).view(batch_size, self.inter_channels, -1)
#         g_x = g_x.permute(0, 2, 1)
#         y = torch.matmul(f_div_C, g_x)
#         y = y.permute(0, 2, 1).contiguous()
#         y = y.view(batch_size, self.inter_channels, *x.size()[2:])
#         W_y = self.W(y)
#         z = W_y + x
#         return z
########## 新增结束 ##########

########## ASPP 模块 (Atrous Spatial Pyramid Pooling) ##########
# class ASPP(nn.Module):
#     def __init__(self, in_channels, out_channels):
#         super(ASPP, self).__init__()
#         # 空洞卷积的膨胀率
#         dilations = [1, 6, 12, 18]
#
#         # 1x1 卷积
#         self.aspp1 = nn.Sequential(
#             nn.Conv2d(in_channels, out_channels, 1, bias=False),
#             LayerNorm2d(out_channels), nn.ReLU())
#         # 3x3 空洞卷积
#         self.aspp2 = nn.Sequential(
#             nn.Conv2d(in_channels, out_channels, 3, padding=dilations[1], dilation=dilations[1], bias=False),
#             LayerNorm2d(out_channels), nn.ReLU())
#         self.aspp3 = nn.Sequential(
#             nn.Conv2d(in_channels, out_channels, 3, padding=dilations[2], dilation=dilations[2], bias=False),
#             LayerNorm2d(out_channels), nn.ReLU())
#         self.aspp4 = nn.Sequential(
#             nn.Conv2d(in_channels, out_channels, 3, padding=dilations[3], dilation=dilations[3], bias=False),
#             LayerNorm2d(out_channels), nn.ReLU())
#
#         # 全局平均池化
#         self.global_avg_pool = nn.Sequential(
#             nn.AdaptiveAvgPool2d((1, 1)),
#             nn.Conv2d(in_channels, out_channels, 1, stride=1, bias=False),
#             LayerNorm2d(out_channels), nn.ReLU())
#
#         # 最后的1x1卷积，用于融合所有分支
#         self.conv1 = nn.Conv2d(out_channels * 5, out_channels, 1, bias=False)
#         self.bn1 = LayerNorm2d(out_channels)
#         self.relu = nn.ReLU()
#         self.dropout = nn.Dropout(0.5)
#
#     def forward(self, x):
#         x1 = self.aspp1(x)
#         x2 = self.aspp2(x)
#         x3 = self.aspp3(x)
#         x4 = self.aspp4(x)
#         x5 = self.global_avg_pool(x)
#         x5 = F.interpolate(x5, size=x4.size()[2:], mode='bilinear', align_corners=True)
#
#         # 拼接所有分支
#         x = torch.cat((x1, x2, x3, x4, x5), dim=1)
#
#         x = self.conv1(x)
#         x = self.bn1(x)
#         x = self.relu(x)
#
#         return self.dropout(x)
########## 新增结束 ##########

########## 新增开始：定义 Squeeze-and-Excitation (SE) Block ##########
class SEBlock(nn.Module):
    def __init__(self, channel, r=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // r, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // r, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)
########## 新增结束 ##########

########## 新增开始：深度可分离卷积模块 ##########
# class SeparableConv2d(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size, padding, bias=False):
#         super(SeparableConv2d, self).__init__()
#         self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
#                                    padding=padding, groups=in_channels, bias=bias)
#         self.pointwise = nn.Conv2d(in_channels, out_channels,
#                                    kernel_size=1, bias=bias)
#
#     def forward(self, x):
#         out = self.depthwise(x)
#         out = self.pointwise(out)
#         return out
########## 新增结束 ##########

########## 新增开始：动态空洞率生成模块和动态卷积 ##########
# class DynamicDilationHead(nn.Module):
#     def __init__(self, in_channels, rate_list=[1, 2, 4]):
#         super().__init__()
#         self.rate_list = rate_list
#         # 生成每个空洞率的权重图
#         self.attention_head = nn.Conv2d(in_channels, len(rate_list), kernel_size=1)
#
#     def forward(self, x):
#         # (B, C, H, W) -> (B, num_rates, H, W)
#         attention_weights = self.attention_head(x)
#         # Softmax over rates
#         return F.softmax(attention_weights, dim=1)
#
#
# class DynamicDilatedConv(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size, padding, rate_list=[1, 2, 4]):
#         super().__init__()
#         self.rate_list = rate_list
#         self.dilation_head = DynamicDilationHead(in_channels, rate_list)
#
#         # 为每种空洞率创建一个并行的卷积层
#         self.convs = nn.ModuleList([
#             nn.Conv2d(in_channels, out_channels, kernel_size, padding=rate, dilation=rate) for rate in rate_list
#         ])
#
#     def forward(self, x):
#         # (B, num_rates, H, W)
#         attention_weights = self.dilation_head(x)
#
#         outputs = []
#         for i, conv in enumerate(self.convs):
#             # (B, C, H, W) * (B, 1, H, W) -> (B, C, H, W)
#             outputs.append(conv(x) * attention_weights[:, i:i + 1, :, :])
#
#         # 将所有并行分支的结果相加
#         return sum(outputs)
########## 新增结束 ##########

########## 新增开始：定义CBAM注意力模块 ##########
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
                               nn.ReLU(),
                               nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.ca(x) * x
        x = self.sa(x) * x
        return x
########## 新增结束 ##########

########## 新增开始：定义 Attention Gate 模块 配合第二次的unet结构##########
class AttentionGate(nn.Module):
    """
    Attention Gate (AG) 用于学习性地聚焦于跳跃连接中的重要区域。
    它会抑制无关的背景特征，同时增强与分割目标相关的前景特征。
    """

    def __init__(self, F_g: int, F_l: int, F_int: int):
        """
        Args:
            F_g (int): 来自上一层解码器（gating signal）的特征通道数。
            F_l (int): 来自编码器跳跃连接（skip-connection）的特征通道数。
            F_int (int): 注意力门内部的中间特征通道数。
        """
        super(AttentionGate, self).__init__()

        # 对gating signal进行线性变换
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            LayerNorm2d(F_int)  # 使用LayerNorm替代BatchNorm，与SAM风格保持一致
        )

        # 对skip-connection的特征进行线性变换
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            LayerNorm2d(F_int)
        )

        # 生成单通道的注意力权重图
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # 获取 x 的空间尺寸
        x_size = x.size()[2:]

        # 将 g 变换到中间维度
        g1 = self.W_g(g)
        # 将 x 变换到中间维度
        x1 = self.W_x(x)

        # 强制将 g1 上采样/下采样到与 x1 完全相同的尺寸
        # 这是解决尺寸不匹配问题的关键一步
        g1_aligned = F.interpolate(g1, size=x_size, mode='bilinear', align_corners=False)

        # 现在 g1_aligned 和 x1 的尺寸保证是相同的
        psi = self.relu(g1_aligned + x1)
        psi = self.psi(psi)

        return x * psi


class FusionBlock(nn.Module):
    def __init__(
            self, in_channels_skip: int, in_channels_prev: int, out_channels: int,
            activation: Type[nn.Module] = nn.GELU
    ):
        super().__init__()
        # 注意：这里我们不再需要上采样层，因为融合是在相同分辨率下进行的
        # self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        self.att_gate = AttentionGate(F_g=in_channels_prev, F_l=in_channels_skip, F_int=in_channels_skip // 2)

        self.conv1 = nn.Conv2d(in_channels_skip + in_channels_prev, out_channels, kernel_size=3, padding=1, bias=False)
        # self.conv1 = DynamicDilatedConv(in_channels_skip + in_channels_prev, out_channels, kernel_size=3, padding=None)
        self.norm1 = LayerNorm2d(out_channels)
        self.act1 = activation()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        # self.conv2 = DynamicDilatedConv(out_channels, out_channels, kernel_size=3, padding=None)
        self.norm2 = LayerNorm2d(out_channels)
        self.act2 = activation()

        # 添加Dropout层，概率p=0.2
        # self.dropout = nn.Dropout(0.2)

        ########## 新增开始：在DecoderBlock的末尾加入CBAM注意力 ##########
        self.attention = CBAM(out_channels)
        ########## 新增结束 ##########

        ########## 新增开始：实例化SEBlock ##########
        self.se_block = SEBlock(out_channels)
        ########## 新增结束 ##########

    def forward(self, prev_features: torch.Tensor, skip_features: torch.Tensor) -> torch.Tensor:
        # # 使用 prev_features 作为 gating signal，对 skip_features 进行加权
        # # AttentionGate 内部会处理好尺寸对齐问题
        gated_skip_features = self.att_gate(g=prev_features, x=skip_features)

        # 直接拼接 prev_features 和加权后的 skip_features
        combined_features = torch.cat([prev_features, gated_skip_features], dim=1)

        x = self.conv1(combined_features)
        x = self.norm1(x)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.act2(x)

        # 在激活函数后应用 dropout
        # x = self.dropout(x)

        ########## 新增开始：应用注意力 ##########
        out = self.attention(x)
        ########## 新增结束 ##########

        ########## 新增开始：应用SEBlock进行二次校准 ##########
        out = self.se_block(out)
        ########## 新增结束 ##########

        return out
########## 新增结束 ##########

########## 新增开始：定义U-Net解码器块 ##########
class MaskDecoder(nn.Module):
    def __init__(
            self,
            *,
            transformer_dim: int,
            transformer: nn.Module,
            num_multimask_outputs: int = 3,
            activation: Type[nn.Module] = nn.GELU,
            iou_head_depth: int = 3,
            iou_head_hidden_dim: int = 256,
            unet_mode: bool = False,
            encoder_embed_dim: int = 768,
    ) -> None:
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer
        self.num_multimask_outputs = num_multimask_outputs
        self.unet_mode = unet_mode

        if self.unet_mode:
            ########## 修改开始：调整融合块的构建逻辑 ##########
            fusion_channels = (512, 256, 128)
            encoder_channels = [encoder_embed_dim] * 3 + [transformer_dim]
            encoder_channels = encoder_channels[::-1]

            # 实例化 ASPP 模块
            # self.aspp = ASPP(in_channels=transformer_dim, out_channels=transformer_dim)

            self.fusion_blocks = nn.ModuleList()
            # 第一个融合块的输入是 transformer 输出 和 倒数第二个编码器特征
            self.fusion_blocks.append(
                FusionBlock(encoder_channels[1], transformer_dim, fusion_channels[0], activation)
            )
            # 后续融合块的循环次数应该是 fusion_channels 的长度减一
            for i in range(len(fusion_channels) - 1):
                self.fusion_blocks.append(
                    FusionBlock(encoder_channels[i + 2], fusion_channels[i], fusion_channels[i + 1], activation)
                )
            # 经过这个修改，self.fusion_blocks 的长度是 len(fusion_channels)，也就是3
            ########## 修改结束 ##########

            ########## 修改开始：在这里实例化 NonLocalBlockND ##########
            # 我们将在第一个FusionBlock的输出上应用Non-Local
            # 第一个FusionBlock的输出通道数是 fusion_channels[0]
            # self.non_local_block = NonLocalBlockND(in_channels=fusion_channels[0])
            ########## 修改结束 ##########

            self.num_mask_tokens = num_multimask_outputs + 1
            self.output_upscaling = nn.Sequential(
                nn.ConvTranspose2d(fusion_channels[-1], fusion_channels[-1] // 2, kernel_size=2, stride=2),
                LayerNorm2d(fusion_channels[-1] // 2),
                activation(),
                nn.ConvTranspose2d(fusion_channels[-1] // 2, fusion_channels[-1] // 4, kernel_size=2, stride=2),
                LayerNorm2d(fusion_channels[-1] // 4),
                activation(),
            )
            self.output_head = nn.Conv2d(fusion_channels[-1] // 4, self.num_mask_tokens, kernel_size=1)

        # else:
        #     self.num_mask_tokens = num_multimask_outputs + 1
        #     self.output_upscaling = nn.Sequential(
        #         nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
        #         LayerNorm2d(transformer_dim // 4),
        #         activation(),
        #         nn.ConvTranspose2d(transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2),
        #         activation(),
        #     )
        #     self.output_hypernetworks_mlps = nn.ModuleList(
        #         [MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3) for _ in range(self.num_mask_tokens)]
        #     )

        self.iou_token = nn.Embedding(1, transformer_dim)
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)
        self.iou_prediction_head = MLP(
            transformer_dim, iou_head_hidden_dim, self.num_mask_tokens, iou_head_depth
        )

        # 修改后的空间注意力模块：多尺度空间注意力
        self.spatial_attention = nn.Sequential(
            # 多尺度卷积
            nn.Conv2d(transformer_dim // 8, transformer_dim // 8, kernel_size=3, padding=1,
                      groups=transformer_dim // 8),  # Depthwise Conv
            nn.Conv2d(transformer_dim // 8, transformer_dim // 8, kernel_size=1),  # Pointwise Conv
            nn.ReLU(),
            nn.Conv2d(transformer_dim // 8, 1, kernel_size=1),  # 生成注意力图
            nn.Sigmoid()
        )

    def forward(
            self,
            image_embeddings: torch.Tensor,
            image_pe: torch.Tensor,
            sparse_prompt_embeddings: torch.Tensor,
            dense_prompt_embeddings: torch.Tensor,
            multimask_output: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        if self.unet_mode:
            assert isinstance(image_embeddings, list), "U-Net mode requires a list of features from the encoder."
            masks, iou_pred = self.predict_masks_unet(
                encoder_features=image_embeddings,
                image_pe=image_pe,
                sparse_prompt_embeddings=sparse_prompt_embeddings,
            )
        # else:
        #     masks, iou_pred = self.predict_masks_original(
        #         image_embeddings=image_embeddings,
        #         image_pe=image_pe,
        #         sparse_prompt_embeddings=sparse_prompt_embeddings,
        #         dense_prompt_embeddings=dense_prompt_embeddings,
        #     )

        if multimask_output:
            mask_slice = slice(1, None)
        else:
            mask_slice = slice(0, 1)
        masks = masks[:, mask_slice, :, :]
        iou_pred = iou_pred[:, mask_slice]

        return masks, iou_pred

    def predict_masks_unet(
            self,
            encoder_features: List[torch.Tensor],
            image_pe: torch.Tensor,
            sparse_prompt_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        ########## 新增开始：增加断言，确保列表长度正确 ##########
        # 我们期望4个特征层，对应3个融合块
        expected_features = len(self.fusion_blocks) + 1
        assert len(encoder_features) == expected_features, \
            f"Expected {expected_features} features from encoder, but got {len(encoder_features)}"
        ########## 新增结束 ##########

        encoder_features = encoder_features[::-1]
        deepest_features = encoder_features[0]

        output_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        hs, src = self.transformer(deepest_features, image_pe, tokens)
        iou_token_out = hs[:, 0, :]

        x = src.transpose(1, 2).view(src.shape[0], self.transformer_dim, 64, 64)
        # x_src = src.transpose(1, 2).view(src.shape[0], self.transformer_dim, 64, 64)

        ########## 修改开始：在这里应用 ASPP 模块 ##########
        # 将 Transformer 的输出 src 先通过 ASPP 进行多尺度特征增强
        # x = self.aspp(x_src)
        ########## 修改结束 ##########

        for i, fusion_block in enumerate(self.fusion_blocks):
            skip_features = encoder_features[i + 1]
            x = fusion_block(x, skip_features)

            ########## 修改开始：在第一个融合块后应用 NonLocalBlockND ##########
            # if i == 0:
            #     x = self.non_local_block(x)
            ########## 修改结束 ##########

        # 未修改的代码
        x = self.output_upscaling(x)

        ########## 新增/修改开始 ##########
        # 1. 对上采样后的高分辨率特征应用空间注意力
        attention_map = self.spatial_attention(x)
        # 2. 将注意力权重应用到特征图上
        x = x * attention_map
        ########## 新增/修改结束 ##########


        masks = self.output_head(x)

        iou_pred = self.iou_prediction_head(iou_token_out)

        return masks, iou_pred

    def predict_masks_original(
            self,
            image_embeddings: torch.Tensor,
            image_pe: torch.Tensor,
            sparse_prompt_embeddings: torch.Tensor,
            dense_prompt_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        output_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        src = image_embeddings + dense_prompt_embeddings
        b, c, h, w = src.shape

        hs, src = self.transformer(src, image_pe, tokens)
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1: (1 + self.num_mask_tokens), :]

        src = src.transpose(1, 2).view(b, c, h, w)
        upscaled_embedding = self.output_upscaling(src)

        hyper_in_list = [
            self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
            for i in range(self.num_mask_tokens)
        ]
        hyper_in = torch.stack(hyper_in_list, dim=1)
        b, c, h, w = upscaled_embedding.shape
        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)

        iou_pred = self.iou_prediction_head(iou_token_out)
        return masks, iou_pred
    ########## 修改结束 ##########


# 移除 use_residual 参数，改为自动判断是否启用残差连接：当且仅当输入输出维度相同时启用残差
class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,          # 输入特征的维度
        hidden_dim: int,         # 隐藏层的维度
        output_dim: int,         # 输出特征的维度
        num_layers: int,         # 网络的总层数（包括输入层和输出层）
        sigmoid_output: bool = False,  # 是否在输出层使用 sigmoid 激活函数
        dropout_prob: float = 0.1,     # Dropout 的概率，降低过拟合风险
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.sigmoid_output = sigmoid_output

        # --------------- 修改点：自动判断是否启用残差连接 ---------------
        self.use_residual = (input_dim == output_dim)  # 当且仅当输入输出维度相同时启用残差
        if self.use_residual:
            print(f"自动启用残差连接 (input_dim={input_dim}, output_dim={output_dim})")
        # ------------------------------------------------------------

        # 定义每一层的维度：隐藏层的维度为 hidden_dim，最后一层是输出层
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )

        # 定义 Dropout 层，降低过拟合风险
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x):
        identity = x  # 保存输入用于残差连接
        for i, layer in enumerate(self.layers):
            out = layer(x)
            # 如果不是最后一层，则应用激活函数和 Dropout
            if i < self.num_layers - 1:
                out = F.relu(out)  # 统一使用 ReLU 激活函数
                out = self.dropout(out)  # 应用 Dropout
                # --------------- 修改点：仅在启用残差且是首层时添加残差连接 ---------------
                if self.use_residual and i == 0:  # 自动判断条件
                    out = out + identity
            x = out  # 更新 x 为当前层的输出，作为下一层的输入

        # 如果配置了 sigmoid_output，则在输出层应用 sigmoid 激活函数
        if self.sigmoid_output:
            x = torch.sigmoid(x)
        return x