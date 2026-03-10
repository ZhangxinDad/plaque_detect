# # -*- coding: utf-8 -*-
# # Copyright (c) Meta Platforms, Inc. and affiliates.
# # All rights reserved.
#
# # This source code is licensed under the license found in the
# # LICENSE file in the root directory of this source tree.
#
# import torch
# from torch import nn
# from torch.nn import functional as F
#
# from typing import List, Tuple, Type
#
# from .common import LayerNorm2d
#
#
# class MaskDecoder(nn.Module):
#     def __init__(
#         self,
#         *,
#         transformer_dim: int,
#         transformer: nn.Module,
#         num_multimask_outputs: int = 3,
#         activation: Type[nn.Module] = nn.GELU,
#         iou_head_depth: int = 3,
#         iou_head_hidden_dim: int = 256,
#     ) -> None:
#         """
#         Predicts masks given an image and prompt embeddings, using a
#         transformer architecture.
#
#         Arguments:
#           transformer_dim (int): the channel dimension of the transformer
#           transformer (nn.Module): the transformer used to predict masks
#           num_multimask_outputs (int): the number of masks to predict
#             when disambiguating masks
#           activation (nn.Module): the type of activation to use when
#             upscaling masks
#           iou_head_depth (int): the depth of the MLP used to predict
#             mask quality
#           iou_head_hidden_dim (int): the hidden dimension of the MLP
#             used to predict mask quality
#         """
#         super().__init__()
#         self.transformer_dim = transformer_dim
#         self.transformer = transformer
#
#         self.num_multimask_outputs = num_multimask_outputs
#
#         self.iou_token = nn.Embedding(1, transformer_dim)
#         self.num_mask_tokens = num_multimask_outputs + 1
#         self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)
#
#         self.output_upscaling = nn.Sequential(
#             nn.ConvTranspose2d(
#                 transformer_dim, transformer_dim // 4, kernel_size=2, stride=2
#             ),
#             LayerNorm2d(transformer_dim // 4),
#             activation(),
#             nn.ConvTranspose2d(
#                 transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2
#             ),
#             activation(),
#         )
#         self.output_hypernetworks_mlps = nn.ModuleList(
#             [
#                 MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3)
#                 for i in range(self.num_mask_tokens)
#             ]
#         )
#
#         self.iou_prediction_head = MLP(
#             transformer_dim, iou_head_hidden_dim, self.num_mask_tokens, iou_head_depth
#         )
#
#     def forward(
#         self,
#         image_embeddings: torch.Tensor,
#         image_pe: torch.Tensor,
#         sparse_prompt_embeddings: torch.Tensor,
#         dense_prompt_embeddings: torch.Tensor,
#         multimask_output: bool,
#     ) -> Tuple[torch.Tensor, torch.Tensor]:
#         """
#         Predict masks given image and prompt embeddings.
#
#         Arguments:
#           image_embeddings (torch.Tensor): the embeddings from the image encoder
#           image_pe (torch.Tensor): positional encoding with the shape of image_embeddings
#           sparse_prompt_embeddings (torch.Tensor): the embeddings of the points and boxes
#           dense_prompt_embeddings (torch.Tensor): the embeddings of the mask inputs
#           multimask_output (bool): Whether to return multiple masks or a single
#             mask.
#
#         Returns:
#           torch.Tensor: batched predicted masks
#           torch.Tensor: batched predictions of mask quality
#         """
#         masks, iou_pred = self.predict_masks(
#             image_embeddings=image_embeddings,
#             image_pe=image_pe,
#             sparse_prompt_embeddings=sparse_prompt_embeddings,
#             dense_prompt_embeddings=dense_prompt_embeddings,
#         )
#
#         # Select the correct mask or masks for output
#         if multimask_output:
#             mask_slice = slice(1, None)
#         else:
#             mask_slice = slice(0, 1)
#         masks = masks[:, mask_slice, :, :]
#         iou_pred = iou_pred[:, mask_slice]
#
#         # Prepare output
#         return masks, iou_pred
#
#     def predict_masks(
#         self,
#         image_embeddings: torch.Tensor,
#         image_pe: torch.Tensor,
#         sparse_prompt_embeddings: torch.Tensor,
#         dense_prompt_embeddings: torch.Tensor,
#     ) -> Tuple[torch.Tensor, torch.Tensor]:
#         """Predicts masks. See 'forward' for more details."""
#         # Concatenate output tokens
#         output_tokens = torch.cat(
#             [self.iou_token.weight, self.mask_tokens.weight], dim=0
#         )
#         output_tokens = output_tokens.unsqueeze(0).expand(
#             sparse_prompt_embeddings.size(0), -1, -1
#         )
#         tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)
#
#         # Expand per-image data in batch direction to be per-mask
#         if image_embeddings.shape[0] != tokens.shape[0]:
#             src = torch.repeat_interleave(image_embeddings, tokens.shape[0], dim=0)
#         else:
#             src = image_embeddings
#         src = src + dense_prompt_embeddings
#         pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
#         b, c, h, w = src.shape
#
#         # Run the transformer
#         hs, src = self.transformer(src, pos_src, tokens)
#         iou_token_out = hs[:, 0, :]
#         mask_tokens_out = hs[:, 1 : (1 + self.num_mask_tokens), :]
#
#         # Upscale mask embeddings and predict masks using the mask tokens
#         src = src.transpose(1, 2).view(b, c, h, w)
#         upscaled_embedding = self.output_upscaling(src)
#         hyper_in_list: List[torch.Tensor] = []
#         for i in range(self.num_mask_tokens):
#             hyper_in_list.append(
#                 self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
#             )
#         hyper_in = torch.stack(hyper_in_list, dim=1)
#         b, c, h, w = upscaled_embedding.shape
#         masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)
#
#         # Generate mask quality predictions
#         iou_pred = self.iou_prediction_head(iou_token_out)
#
#         return masks, iou_pred
#
#
# Lightly adapted from
# https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/modeling/transformer/transformer_predictor.py # noqa
# class MLP(nn.Module):
#     def __init__(
#         self,
#         input_dim: int,
#         hidden_dim: int,
#         output_dim: int,
#         num_layers: int,
#         sigmoid_output: bool = False,
#     ) -> None:
#         super().__init__()
#         self.num_layers = num_layers
#         h = [hidden_dim] * (num_layers - 1)
#         self.layers = nn.ModuleList(
#             nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
#         )
#         self.sigmoid_output = sigmoid_output
#
#     def forward(self, x):
#         for i, layer in enumerate(self.layers):
#             x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
#         if self.sigmoid_output:
#             x = F.sigmoid(x)
#         return x

# class MLP(nn.Module):
#     def __init__(
#         self,
#         input_dim: int,          # 输入特征的维度
#         hidden_dim: int,         # 隐藏层的维度
#         output_dim: int,         # 输出特征的维度
#         num_layers: int,         # 网络的总层数（包括输入层和输出层）
#         sigmoid_output: bool = False,  # 是否在输出层使用 sigmoid 激活函数
#         dropout_prob: float = 0.5,     # Dropout 的概率，用于防止过拟合
#         activation: str = "relu",      # 激活函数类型，支持 "relu", "leaky_relu", "gelu"
#         use_residual: bool = True,     # 是否使用残差连接
#     ) -> None:
#         super().__init__()
#         self.num_layers = num_layers
#         # 定义每一层的维度：隐藏层的维度为 hidden_dim，最后一层是输出层
#         h = [hidden_dim] * (num_layers - 1)
#         # 创建线性层：每一层的输入和输出维度根据 h 列表动态生成
#         self.layers = nn.ModuleList(
#             nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
#         )
#         # 创建批量归一化层：每一层的输出都进行归一化
#         self.batch_norms = nn.ModuleList(
#             nn.BatchNorm1d(k) for k in h + [output_dim]
#         )
#         # 定义 Dropout 层，用于随机丢弃神经元，防止过拟合
#         self.dropout = nn.Dropout(dropout_prob)
#         # 是否在输出层使用 sigmoid 激活函数
#         self.sigmoid_output = sigmoid_output
#         # 激活函数类型
#         self.activation = activation
#         # 是否使用残差连接
#         self.use_residual = use_residual
#
#     def forward(self, x):
#         # 逐层计算
#         for i, (layer, bn) in enumerate(zip(self.layers, self.batch_norms)):
#             # 线性变换
#             out = layer(x)
#             # 如果不是最后一层，则应用激活函数、批量归一化和 Dropout
#             if i < self.num_layers - 1:
#                 # 根据配置选择激活函数
#                 if self.activation == "relu":
#                     out = F.relu(bn(out))  # ReLU 激活函数
#                 elif self.activation == "leaky_relu":
#                     out = F.leaky_relu(bn(out), negative_slope=0.01)  # LeakyReLU 激活函数
#                 elif self.activation == "gelu":
#                     out = F.gelu(bn(out))  # GELU 激活函数
#                 # 应用 Dropout
#                 out = self.dropout(out)
#                 # 如果启用残差连接，则将输入加到输出上
#                 if self.use_residual:
#                     out = out + x  # 残差连接
#             # 更新 x 为当前层的输出，作为下一层的输入
#             x = out
#         # 如果配置了 sigmoid_output，则在输出层应用 sigmoid 激活函数
#         if self.sigmoid_output:
#             x = torch.sigmoid(x)
#         return x




# -*- coding: utf-8 -*-
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# import torch
# from torch import nn
# from torch.nn import functional as F
#
# from typing import List, Tuple, Type
#
# from .common import LayerNorm2d


# class MaskDecoder(nn.Module):
#     def __init__(
#         self,
#         *,
#         transformer_dim: int,
#         transformer: nn.Module,
#         num_multimask_outputs: int = 3,
#         activation: Type[nn.Module] = nn.GELU,
#         iou_head_depth: int = 3,
#         iou_head_hidden_dim: int = 256,
#     ) -> None:
#         """
#         Predicts masks given an image and prompt embeddings, using a
#         transformer architecture.
#
#         Arguments:
#           transformer_dim (int): the channel dimension of the transformer
#           transformer (nn.Module): the transformer used to predict masks
#           num_multimask_outputs (int): the number of masks to predict
#             when disambiguating masks
#           activation (nn.Module): the type of activation to use when
#             upscaling masks
#           iou_head_depth (int): the depth of the MLP used to predict
#             mask quality
#           iou_head_hidden_dim (int): the hidden dimension of the MLP
#             used to predict mask quality
#         """
#         super().__init__()
#         self.transformer_dim = transformer_dim
#         self.transformer = transformer
#
#         self.num_multimask_outputs = num_multimask_outputs
#
#         self.iou_token = nn.Embedding(1, transformer_dim)
#         self.num_mask_tokens = num_multimask_outputs + 1
#         self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)
#
#         self.output_upscaling = nn.Sequential(
#             nn.ConvTranspose2d(
#                 transformer_dim, transformer_dim // 4, kernel_size=2, stride=2
#             ),
#             LayerNorm2d(transformer_dim // 4),
#             activation(),
#             nn.ConvTranspose2d(
#                 transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2
#             ),
#             activation(),
#         )
#         self.output_hypernetworks_mlps = nn.ModuleList(
#             [
#                 MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3)
#                 for i in range(self.num_mask_tokens)
#             ]
#         )
#
#         self.iou_prediction_head = MLP(
#             transformer_dim, iou_head_hidden_dim, self.num_mask_tokens, iou_head_depth
#         )
#
#     def forward(
#         self,
#         image_embeddings: torch.Tensor,
#         image_pe: torch.Tensor,
#         sparse_prompt_embeddings: torch.Tensor,
#         dense_prompt_embeddings: torch.Tensor,
#         multimask_output: bool,
#     ) -> Tuple[torch.Tensor, torch.Tensor]:
#         """
#         Predict masks given image and prompt embeddings.
#
#         Arguments:
#           image_embeddings (torch.Tensor): the embeddings from the image encoder
#           image_pe (torch.Tensor): positional encoding with the shape of image_embeddings
#           sparse_prompt_embeddings (torch.Tensor): the embeddings of the points and boxes
#           dense_prompt_embeddings (torch.Tensor): the embeddings of the mask inputs
#           multimask_output (bool): Whether to return multiple masks or a single
#             mask.
#
#         Returns:
#           torch.Tensor: batched predicted masks
#           torch.Tensor: batched predictions of mask quality
#         """
#         masks, iou_pred = self.predict_masks(
#             image_embeddings=image_embeddings,
#             image_pe=image_pe,
#             sparse_prompt_embeddings=sparse_prompt_embeddings,
#             dense_prompt_embeddings=dense_prompt_embeddings,
#         )
#
#         # Select the correct mask or masks for output
#         if multimask_output:
#             mask_slice = slice(1, None)
#         else:
#             mask_slice = slice(0, 1)
#         masks = masks[:, mask_slice, :, :]
#         iou_pred = iou_pred[:, mask_slice]
#
#         # Prepare output
#         return masks, iou_pred
#
#     def predict_masks(
#         self,
#         image_embeddings: torch.Tensor,
#         image_pe: torch.Tensor,
#         sparse_prompt_embeddings: torch.Tensor,
#         dense_prompt_embeddings: torch.Tensor,
#     ) -> Tuple[torch.Tensor, torch.Tensor]:
#         """Predicts masks. See 'forward' for more details."""
#         # Concatenate output tokens
#         output_tokens = torch.cat(
#             [self.iou_token.weight, self.mask_tokens.weight], dim=0
#         )
#         output_tokens = output_tokens.unsqueeze(0).expand(
#             sparse_prompt_embeddings.size(0), -1, -1
#         )
#         tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)
#
#         # Expand per-image data in batch direction to be per-mask
#         if image_embeddings.shape[0] != tokens.shape[0]:
#             src = torch.repeat_interleave(image_embeddings, tokens.shape[0], dim=0)
#         else:
#             src = image_embeddings
#         src = src + dense_prompt_embeddings
#         pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
#         b, c, h, w = src.shape
#
#         # Run the transformer
#         hs, src = self.transformer(src, pos_src, tokens)
#         iou_token_out = hs[:, 0, :]
#         mask_tokens_out = hs[:, 1 : (1 + self.num_mask_tokens), :]
#
#         # Upscale mask embeddings and predict masks using the mask tokens
#         src = src.transpose(1, 2).view(b, c, h, w)
#         upscaled_embedding = self.output_upscaling(src)
#         hyper_in_list: List[torch.Tensor] = []
#         for i in range(self.num_mask_tokens):
#             hyper_in_list.append(
#                 self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
#             )
#         hyper_in = torch.stack(hyper_in_list, dim=1)
#         b, c, h, w = upscaled_embedding.shape
#         masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)
#
#         # Generate mask quality predictions
#         iou_pred = self.iou_prediction_head(iou_token_out)
#
#         return masks, iou_pred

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


# # ----------------- 新增混合注意力模块 -----------------
# class HybridAttention(nn.Module):
#     def __init__(self, in_channels):
#         super().__init__()
#         # 空间注意力
#         self.spatial_att = nn.Sequential(
#             nn.Conv2d(in_channels, in_channels // 8, 3, padding=1),
#             nn.ReLU(),
#             nn.Conv2d(in_channels // 8, 1, 1),
#             nn.Sigmoid()
#         )
#         # 通道注意力
#         self.channel_att = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(in_channels, in_channels // 8, 1),
#             nn.ReLU(),
#             nn.Conv2d(in_channels // 8, in_channels, 1),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         spatial_weight = self.spatial_att(x)
#         channel_weight = self.channel_att(x)
#         return x * spatial_weight * channel_weight
#
#
# ----------------- CBAM 模块定义 -----------------
# class CBAM(nn.Module):
#     def __init__(self, in_channels, reduction_ratio=16, spatial_kernel=7):
#         super().__init__()
#         # 通道注意力模块
#         self.channel_attention = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(in_channels, in_channels // reduction_ratio, 1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(in_channels // reduction_ratio, in_channels, 1),
#             nn.Sigmoid()
#         )
#
#         # 空间注意力模块
#         self.spatial_attention = nn.Sequential(
#             nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         # 通道注意力
#         ca_weight = self.channel_attention(x)
#         x = x * ca_weight
#
#         # 空间注意力
#         avg_out = torch.mean(x, dim=1, keepdim=True)
#         max_out, _ = torch.max(x, dim=1, keepdim=True)
#         sa_input = torch.cat([avg_out, max_out], dim=1)
#         sa_weight = self.spatial_attention(sa_input)
#
#         x = x * sa_weight
#         return x

# class PyramidSpatialAttention(nn.Module):
#     def __init__(self, in_channels):
#         super().__init__()
#
#         # 多尺度的 depthwise separable conv
#         self.conv_3x3 = nn.Sequential(
#             nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels),  # Depthwise
#             nn.Conv2d(in_channels, in_channels, kernel_size=1),  # Pointwise
#             nn.ReLU()
#         )
#
#         self.conv_5x5 = nn.Sequential(
#             nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=2, groups=in_channels),
#             nn.Conv2d(in_channels, in_channels, kernel_size=1),
#             nn.ReLU()
#         )
#
#         self.conv_7x7 = nn.Sequential(
#             nn.Conv2d(in_channels, in_channels, kernel_size=7, padding=3, groups=in_channels),
#             nn.Conv2d(in_channels, in_channels, kernel_size=1),
#             nn.ReLU()
#         )
#
#         # 融合不同尺度
#         self.fusion = nn.Sequential(
#             nn.Conv2d(in_channels * 3, in_channels, kernel_size=1),
#             nn.ReLU(),
#             nn.Conv2d(in_channels, 1, kernel_size=1),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         feat_3x3 = self.conv_3x3(x)
#         feat_5x5 = self.conv_5x5(x)
#         feat_7x7 = self.conv_7x7(x)
#
#         # 多尺度特征拼接
#         feats = torch.cat([feat_3x3, feat_5x5, feat_7x7], dim=1)
#
#         # 生成注意力图
#         attention = self.fusion(feats)
#
#         # 应用注意力
#         return x * attention

# 只处理边界框提示的编码器
class MaskDecoder(nn.Module):
    def __init__(
        self,
        *,
        transformer_dim: int,
        transformer: nn.Module,
        # num_multimask_outputs: int = 3,
        activation: Type[nn.Module] = nn.GELU,
        # 原来是 3，改成 4 看看什么效果
        iou_head_depth: int = 3,  # 还是原来 3 的效果最佳
        iou_head_hidden_dim: int = 256,
    ) -> None:

        super().__init__()
        self.transformer_dim = transformer_dim

        # self.transformer: 2 层 Transformer 模块，用于处理图像嵌入和提示嵌入，生成掩码预测的特征
        self.transformer = transformer

        # self.num_multimask_outputs = num_multimask_outputs

        # 1 个嵌入层，用于生成 IoU 预测的 token
        self.iou_token = nn.Embedding(1, transformer_dim)
        # self.num_mask_tokens = num_multimask_outputs + 1
        # 仅保留1个mask token（去除了原始掩码解码器中的多个mask token设计，仅保留一个mask token）
        self.num_mask_tokens = 1  # 原始值为num_multimask_outputs+1=4
        # ----------------- 修改点1：使用更高效的Embedding初始化 -----------------额外添加的代码
        nn.init.normal_(self.iou_token.weight, std=0.02)  # 更合理的初始化

        # self.num_mask_tokens = num_multimask_outputs + 1
        # 1 个嵌入层，用于生成掩码预测的 token。token 的数量为 num_multimask_outputs + 1（默认 num_multimask_outputs=3，因此有 4 个 mask token）
        # self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)
        # （去除了原始掩码解码器中的多个mask token设计，仅保留一个mask token）
        self.mask_tokens = nn.Embedding(1, transformer_dim)
        # ----------------- 修改点1：使用更高效的Embedding初始化 -----------------额外添加的代码
        nn.init.normal_(self.mask_tokens.weight, std=0.02)  # 更合理的初始化


        # self.output_upscaling: 1 个上采样模块，包含两个转置卷积层和激活函数，用于将特征图上采样到更高分辨率
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim // 4),
            activation(),
            nn.ConvTranspose2d(transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2),
            activation(),
        )

        # # 4次上采样：输出通道为transformer_dim//32
        # self.output_upscaling = nn.Sequential(
        #     nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
        #     LayerNorm2d(transformer_dim // 4),  # 每次上采样后归一化
        #     activation(),
        #     nn.ConvTranspose2d(transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2),
        #     LayerNorm2d(transformer_dim // 8),  # 新增
        #     activation(),
        #     nn.ConvTranspose2d(transformer_dim // 8, transformer_dim // 16, kernel_size=2, stride=2),
        #     LayerNorm2d(transformer_dim // 16),  # 新增
        #     activation(),
        #     nn.ConvTranspose2d(transformer_dim // 16, transformer_dim // 32, kernel_size=2, stride=2),
        #     activation()  # 最后一层无归一化（避免过度约束）
        # )

        # self.output_hypernetworks_mlps: 一个包含 num_mask_tokens 个 MLP 的模块列表（默认 4 个 MLP），每个 MLP 用于生成掩码预测的超网络参数
        # self.output_hypernetworks_mlps = nn.ModuleList(
        #     [
        #         MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3)
        #         for i in range(self.num_mask_tokens)
        #     ]
        # )
        # 修改点2：简化超网络结构
        self.output_hypernetworks_mlp = MLP(  # 单MLP代替ModuleList
            transformer_dim, transformer_dim, transformer_dim // 8, 3
        )


        # # self.iou_prediction_head: 1 个 MLP，用于预测掩码的质量（IoU 分数）
        # self.iou_prediction_head = MLP(
        #     transformer_dim, iou_head_hidden_dim, self.num_mask_tokens, iou_head_depth
        # )
        # 修改点3：IoU预测头适配单mask输出
        self.iou_prediction_head = MLP(
            transformer_dim, iou_head_hidden_dim, 1, iou_head_depth  # 输出维度1
        )

        # ----------------- 新增空间注意力机制（不影响原始参数）No 5 中的注意力机制-----------------
        # 修改后的空间注意力模块：多尺度空间注意力
        self.spatial_attention = nn.Sequential(
            # 多尺度卷积
            nn.Conv2d(transformer_dim // 8, transformer_dim // 8, kernel_size=3, padding=1, groups=transformer_dim // 8),  # Depthwise Conv
            nn.Conv2d(transformer_dim // 8, transformer_dim // 8, kernel_size=1),  # Pointwise Conv
            nn.ReLU(),
            nn.Conv2d(transformer_dim // 8, 1, kernel_size=1),  # 生成注意力图
            nn.Sigmoid()
        )

        # # ----------------- 修改点 2 新增混合注意力模块 -----------------
        # self.hybrid_attention = HybridAttention(transformer_dim // 8)

        # ----------------- 使用标准 CBAM 替换空间注意力 -----------------
        # self.cbam_attention = CBAM(transformer_dim // 8)

        # ----------------- 使用标准 PyramidSpatialAttention 替换空间注意力 -----------------
        # self.spatial_attention = PyramidSpatialAttention(transformer_dim // 8)

        # # ----------------- 新增边界增强模块 -----------------
        # self.boundary_refiner = nn.Sequential(
        #     nn.Conv2d(1, 16, 3, padding=1),
        #     nn.GroupNorm(4, 16),
        #     activation(),
        #     nn.Conv2d(16, 1, 1),
        #     nn.Sigmoid()
        # )
        # self.boundary_refiner = nn.Sequential(
        #     nn.Conv2d(1, 32, kernel_size=3, padding=1),
        #     nn.GroupNorm(8, 32),
        #     activation(),
        #     nn.Conv2d(32, 32, kernel_size=3, padding=1),
        #     nn.GroupNorm(8, 32),
        #     activation(),
        #     nn.Conv2d(32, 1, kernel_size=1),
        #     nn.Sigmoid()
        # )

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        bbox_prompt_embeddings: torch.Tensor,
        multimask_output: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        masks, iou_pred = self.predict_masks(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            bbox_prompt_embeddings=bbox_prompt_embeddings,
        )

        # Select the correct mask or masks for output
        # if multimask_output:
        #     mask_slice = slice(1, None)
        # else:
        #     mask_slice = slice(0, 1)
        # masks = masks[:, mask_slice, :, :]
        # iou_pred = iou_pred[:, mask_slice]

        # Prepare output
        return masks, iou_pred

    def predict_masks(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        bbox_prompt_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts masks. See 'forward' for more details."""
        # Concatenate output tokens
        output_tokens = torch.cat(
            [self.iou_token.weight, self.mask_tokens.weight], dim=0
        )
        output_tokens = output_tokens.unsqueeze(0).expand(
            bbox_prompt_embeddings.size(0), -1, -1
        )
        tokens = torch.cat((output_tokens, bbox_prompt_embeddings), dim=1)

        # Expand per-image data in batch direction to be per-mask
        if image_embeddings.shape[0] != tokens.shape[0]:
            src = torch.repeat_interleave(image_embeddings, tokens.shape[0], dim=0)
        else:
            src = image_embeddings
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        b, c, h, w = src.shape

        # Run the transformer
        hs, src = self.transformer(src, pos_src, tokens)
        iou_token_out = hs[:, 0, :]
        # mask_tokens_out = hs[:, 1 : (1 + self.num_mask_tokens), :]
        mask_token_out = hs[:, 1, :]  # 修改点5：仅取单个mask token

        # Upscale mask embeddings and predict masks using the mask tokens
        src = src.transpose(1, 2).view(b, c, h, w)
        upscaled_embedding = self.output_upscaling(src)


        # 在生成 masks 后添加注意力机制，添加的代码（No 5 中的多尺度空间注意力）
        attention_map = self.spatial_attention(upscaled_embedding)
        upscaled_embedding = upscaled_embedding * attention_map


        # # ----------------- 新增混合注意力模块 -----------------
        # upscaled_embedding = self.hybrid_attention(upscaled_embedding)


        # # ----------------- CBAM 注意力模块 -----------------
        # upscaled_embedding = self.cbam_attention(upscaled_embedding)


        # 原来的 MLP 处理
        # hyper_in_list: List[torch.Tensor] = []
        # for i in range(self.num_mask_tokens):
        #     hyper_in_list.append(
        #         self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
        #     )
        # hyper_in = torch.stack(hyper_in_list, dim=1)
        # b, c, h, w = upscaled_embedding.shape
        # masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)
        # 修改点6：单MLP处理
        hyper_in = self.output_hypernetworks_mlp(mask_token_out)
        b, c, h, w = upscaled_embedding.shape
        masks = (hyper_in.unsqueeze(1) @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)


        # # ----------------- 新增边界细化 -----------------
        # refined_masks = []
        # for mask in torch.unbind(masks, dim=1):
        #     boundary_weight = self.boundary_refiner(mask.unsqueeze(1))
        #     refined_masks.append(mask + mask * boundary_weight.squeeze(1))
        # masks = torch.stack(refined_masks, dim=1)
        # refined_masks = []
        # for i in range(masks.shape[1]):
        #     single_mask = masks[:, i:i + 1, :, :]
        #     boundary_weight = self.boundary_refiner(single_mask)
        #     refined_mask = single_mask * (1 + boundary_weight)
        #     refined_masks.append(refined_mask)
        # masks = torch.cat(refined_masks, dim=1)



        # Generate mask quality predictions
        iou_pred = self.iou_prediction_head(iou_token_out)

        return masks, iou_pred

# 添加跳跃连接+只处理边界框提示的编码器


# Lightly adapted from
# https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/modeling/transformer/transformer_predictor.py # noqa
# class MLP(nn.Module):
#     def __init__(
#         self,
#         input_dim: int,
#         hidden_dim: int,
#         output_dim: int,
#         num_layers: int,
#         sigmoid_output: bool = False,
#     ) -> None:
#         super().__init__()
#         self.num_layers = num_layers
#         h = [hidden_dim] * (num_layers - 1)
#         self.layers = nn.ModuleList(
#             nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
#         )
#         self.sigmoid_output = sigmoid_output
#
#     def forward(self, x):
#         for i, layer in enumerate(self.layers):
#             x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
#         if self.sigmoid_output:
#             x = F.sigmoid(x)
#         return x

# 这个预测头是修改预测头
# class MLP(nn.Module):
#     def __init__(
#         self,
#         input_dim: int,          # 输入特征的维度
#         hidden_dim: int,         # 隐藏层的维度
#         output_dim: int,         # 输出特征的维度
#         num_layers: int,         # 网络的总层数（包括输入层和输出层）
#         sigmoid_output: bool = False,  # 是否在输出层使用 sigmoid 激活函数
#         dropout_prob: float = 0.5,     # Dropout 的概率，用于防止过拟合
#         activation: str = "relu",      # 激活函数类型，支持 "relu", "leaky_relu", "gelu"
#         use_residual: bool = True,     # 是否使用残差连接
#     ) -> None:
#         super().__init__()
#         self.num_layers = num_layers
#         # 定义每一层的维度：隐藏层的维度为 hidden_dim，最后一层是输出层
#         h = [hidden_dim] * (num_layers - 1)
#         # 创建线性层：每一层的输入和输出维度根据 h 列表动态生成
#         self.layers = nn.ModuleList(
#             nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
#         )
#         # 定义 Dropout 层，用于随机丢弃神经元，防止过拟合
#         self.dropout = nn.Dropout(dropout_prob)
#         # 是否在输出层使用 sigmoid 激活函数
#         self.sigmoid_output = sigmoid_output
#         # 激活函数类型
#         self.activation = activation
#         # 是否使用残差连接
#         self.use_residual = use_residual
#
#     def forward(self, x):
#         # 逐层计算
#         for i, layer in enumerate(self.layers):
#             # 线性变换
#             out = layer(x)
#             # 如果不是最后一层，则应用激活函数和 Dropout
#             if i < self.num_layers - 1:
#                 # 根据配置选择激活函数
#                 if self.activation == "relu":
#                     out = F.relu(out)  # ReLU 激活函数
#                 elif self.activation == "leaky_relu":
#                     out = F.leaky_relu(out, negative_slope=0.01)  # LeakyReLU 激活函数
#                 elif self.activation == "gelu":
#                     out = F.gelu(out)  # GELU 激活函数
#                 # 应用 Dropout
#                 out = self.dropout(out)
#                 # 如果启用残差连接，则将输入加到输出上
#                 if self.use_residual:
#                     out = out + x  # 残差连接
#             # 更新 x 为当前层的输出，作为下一层的输入
#             x = out
#         # 如果配置了 sigmoid_output，则在输出层应用 sigmoid 激活函数
#         if self.sigmoid_output:
#             x = torch.sigmoid(x)
#         return x

# 这个预测头是提升预测头
# class MLP(nn.Module):
#     def __init__(
#         self,
#         input_dim: int,          # 输入特征的维度
#         hidden_dim: int,         # 隐藏层的维度
#         output_dim: int,         # 输出特征的维度
#         num_layers: int,         # 网络的总层数（包括输入层和输出层）
#         sigmoid_output: bool = False,  # 是否在输出层使用 sigmoid 激活函数
#         dropout_prob: float = 0.1,     # Dropout 的概率，降低过拟合风险
#         use_residual: bool = False,    # 是否使用残差连接（仅在维度匹配时启用）
#     ) -> None:
#         super().__init__()
#         self.num_layers = num_layers
#         self.sigmoid_output = sigmoid_output
#         self.use_residual = use_residual
#
#         # 定义每一层的维度：隐藏层的维度为 hidden_dim，最后一层是输出层
#         h = [hidden_dim] * (num_layers - 1)
#         self.layers = nn.ModuleList(
#             nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
#         )
#
#         # 定义 Dropout 层，降低过拟合风险
#         self.dropout = nn.Dropout(dropout_prob)
#
#         # 如果使用残差连接，确保输入和输出维度一致
#         if self.use_residual:
#             assert input_dim == output_dim, "Input and output dimensions must match for residual connections."
#
#     def forward(self, x):
#         identity = x  # 保存输入用于残差连接
#         for i, layer in enumerate(self.layers):
#             out = layer(x)
#             # 如果不是最后一层，则应用激活函数和 Dropout
#             if i < self.num_layers - 1:
#                 out = F.relu(out)  # 统一使用 ReLU 激活函数
#                 out = self.dropout(out)  # 应用 Dropout
#                 # 如果启用残差连接且维度匹配，则将输入加到输出上
#                 if self.use_residual and i == 0:  # 仅在首层启用残差连接
#                     out = out + identity
#             x = out  # 更新 x 为当前层的输出，作为下一层的输入
#
#         # 如果配置了 sigmoid_output，则在输出层应用 sigmoid 激活函数
#         if self.sigmoid_output:
#             x = torch.sigmoid(x)
#         return x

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


