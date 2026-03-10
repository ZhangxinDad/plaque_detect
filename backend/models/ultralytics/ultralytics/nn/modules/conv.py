# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Convolution modules."""

import math

import numpy as np
import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
from timm.models.layers import DropPath
from functools import partial
import math
import pywt
from timm.models.layers import trunc_normal_tf_
from timm.models.helpers import named_apply
from thop import clever_format, profile
# from torchsummary import summary
from timm.models.layers import trunc_normal_
from einops import rearrange, repeat  # 用于方便地重排张量的库
from timm.models._efficientnet_blocks import SqueezeExcite as SE
from typing import Sequence, Tuple, Union, List


__all__ = (
    "Conv",
    "Conv2",
    "LightConv",
    "DWConv",
    "DWConvTranspose2d",
    "ConvTranspose",
    "Focus",
    "GhostConv",
    "ChannelAttention",
    "SpatialAttention",
    "CBAM",
    "Concat",
    "RepConv",
    "SEAttention",
    "CMUNeXtBlock",
    "C2f_CMUNeXtB",
    "MSAA",
    "NonLocalBlockND",
    "StarsBlock",
    "C2f_StarsBlock",
    "C2f_OAtention",
    "C2f_EMA",
    "ContextGuidedBlock_Down",
    "C2f_CGuidedBlock",
    "C2f_FSDA",
    "C2f_CRA",
    "ChannelReductionAttention",
    "C2f_iRMB",
    "iRMB",
    "C2f_TripletAttention",
    "TripletAttention",
    "MDFM",
    "SAFMNPP",
    "C2f_AFE",
    "MLKA_Ablation",
    "C2f_ConvMod",
    "C2f_VRC",
    "C2f_LWN",

)


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))


class Conv2(Conv):
    """Simplified RepConv module with Conv fusing."""

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__(c1, c2, k, s, p, g=g, d=d, act=act)
        self.cv2 = nn.Conv2d(c1, c2, 1, s, autopad(1, p, d), groups=g, dilation=d, bias=False)  # add 1x1 conv

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x) + self.cv2(x)))

    def forward_fuse(self, x):
        """Apply fused convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def fuse_convs(self):
        """Fuse parallel convolutions."""
        w = torch.zeros_like(self.conv.weight.data)
        i = [x // 2 for x in w.shape[2:]]
        w[:, :, i[0] : i[0] + 1, i[1] : i[1] + 1] = self.cv2.weight.data.clone()
        self.conv.weight.data += w
        self.__delattr__("cv2")
        self.forward = self.forward_fuse


class LightConv(nn.Module):
    """
    Light convolution with args(ch_in, ch_out, kernel).

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, c2, k=1, act=nn.ReLU()):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv1 = Conv(c1, c2, 1, act=False)
        self.conv2 = DWConv(c2, c2, k, act=act)

    def forward(self, x):
        """Apply 2 convolutions to input tensor."""
        return self.conv2(self.conv1(x))


class DWConv(Conv):
    """Depth-wise convolution."""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):  # ch_in, ch_out, kernel, stride, dilation, activation
        """Initialize Depth-wise convolution with given parameters."""
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class DWConvTranspose2d(nn.ConvTranspose2d):
    """Depth-wise transpose convolution."""

    def __init__(self, c1, c2, k=1, s=1, p1=0, p2=0):  # ch_in, ch_out, kernel, stride, padding, padding_out
        """Initialize DWConvTranspose2d class with given parameters."""
        super().__init__(c1, c2, k, s, p1, p2, groups=math.gcd(c1, c2))


class ConvTranspose(nn.Module):
    """Convolution transpose 2d layer."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=2, s=2, p=0, bn=True, act=True):
        """Initialize ConvTranspose2d layer with batch normalization and activation function."""
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(c1, c2, k, s, p, bias=not bn)
        self.bn = nn.BatchNorm2d(c2) if bn else nn.Identity()
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Applies transposed convolutions, batch normalization and activation to input."""
        return self.act(self.bn(self.conv_transpose(x)))

    def forward_fuse(self, x):
        """Applies activation and convolution transpose operation to input."""
        return self.act(self.conv_transpose(x))


class Focus(nn.Module):
    """Focus wh information into c-space."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        """Initializes Focus object with user defined channel, convolution, padding, group and activation values."""
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k, s, p, g, act=act)
        # self.contract = Contract(gain=2)

    def forward(self, x):
        """
        Applies convolution to concatenated tensor and returns the output.

        Input shape is (b,c,w,h) and output shape is (b,4c,w/2,h/2).
        """
        return self.conv(torch.cat((x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]), 1))
        # return self.conv(self.contract(x))


class GhostConv(nn.Module):
    """Ghost Convolution https://github.com/huawei-noah/ghostnet."""

    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        """Initializes Ghost Convolution module with primary and cheap operations for efficient feature learning."""
        super().__init__()
        c_ = c2 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, k, s, None, g, act=act)
        self.cv2 = Conv(c_, c_, 5, 1, None, c_, act=act)

    def forward(self, x):
        """Forward propagation through a Ghost Bottleneck layer with skip connection."""
        y = self.cv1(x)
        return torch.cat((y, self.cv2(y)), 1)


class RepConv(nn.Module):
    """
    RepConv is a basic rep-style block, including training and deploy status.

    This module is used in RT-DETR.
    Based on https://github.com/DingXiaoH/RepVGG/blob/main/repvgg.py
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, d=1, act=True, bn=False, deploy=False):
        """Initializes Light Convolution layer with inputs, outputs & optional activation function."""
        super().__init__()
        assert k == 3 and p == 1
        self.g = g
        self.c1 = c1
        self.c2 = c2
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        self.bn = nn.BatchNorm2d(num_features=c1) if bn and c2 == c1 and s == 1 else None
        self.conv1 = Conv(c1, c2, k, s, p=p, g=g, act=False)
        self.conv2 = Conv(c1, c2, 1, s, p=(p - k // 2), g=g, act=False)

    def forward_fuse(self, x):
        """Forward process."""
        return self.act(self.conv(x))

    def forward(self, x):
        """Forward process."""
        id_out = 0 if self.bn is None else self.bn(x)
        return self.act(self.conv1(x) + self.conv2(x) + id_out)

    def get_equivalent_kernel_bias(self):
        """Returns equivalent kernel and bias by adding 3x3 kernel, 1x1 kernel and identity kernel with their biases."""
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        kernelid, biasid = self._fuse_bn_tensor(self.bn)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3 + bias1x1 + biasid

    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel1x1):
        """Pads a 1x1 tensor to a 3x3 tensor."""
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch):
        """Generates appropriate kernels and biases for convolution by fusing branches of the neural network."""
        if branch is None:
            return 0, 0
        if isinstance(branch, Conv):
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        elif isinstance(branch, nn.BatchNorm2d):
            if not hasattr(self, "id_tensor"):
                input_dim = self.c1 // self.g
                kernel_value = np.zeros((self.c1, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.c1):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def fuse_convs(self):
        """Combines two convolution layers into a single layer and removes unused attributes from the class."""
        if hasattr(self, "conv"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv = nn.Conv2d(
            in_channels=self.conv1.conv.in_channels,
            out_channels=self.conv1.conv.out_channels,
            kernel_size=self.conv1.conv.kernel_size,
            stride=self.conv1.conv.stride,
            padding=self.conv1.conv.padding,
            dilation=self.conv1.conv.dilation,
            groups=self.conv1.conv.groups,
            bias=True,
        ).requires_grad_(False)
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__("conv1")
        self.__delattr__("conv2")
        if hasattr(self, "nm"):
            self.__delattr__("nm")
        if hasattr(self, "bn"):
            self.__delattr__("bn")
        if hasattr(self, "id_tensor"):
            self.__delattr__("id_tensor")


class ChannelAttention(nn.Module):
    """Channel-attention module https://github.com/open-mmlab/mmdetection/tree/v3.0.0rc1/configs/rtmdet."""

    def __init__(self, channels: int) -> None:
        """Initializes the class and sets the basic configurations and instance variables required."""
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies forward pass using activation on convolutions of the input, optionally using batch normalization."""
        return x * self.act(self.fc(self.pool(x)))


class SpatialAttention(nn.Module):
    """Spatial-attention module."""

    def __init__(self, kernel_size=7):
        """Initialize Spatial-attention module with kernel size argument."""
        super().__init__()
        assert kernel_size in {3, 7}, "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.cv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        """Apply channel and spatial attention on input for feature recalibration."""
        return x * self.act(self.cv1(torch.cat([torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]], 1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module."""

    def __init__(self, c1, kernel_size=7):
        """Initialize CBAM with given input channel (c1) and kernel size."""
        super().__init__()
        self.channel_attention = ChannelAttention(c1)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        """Applies the forward pass through C1 module."""
        return self.spatial_attention(self.channel_attention(x))


class Concat(nn.Module):
    """Concatenate a list of tensors along dimension."""

    def __init__(self, dimension=1):
        """Concatenates a list of tensors along a specified dimension."""
        super().__init__()
        self.d = dimension

    def forward(self, x):
        """Forward pass for the YOLOv8 mask Proto module."""
        return torch.cat(x, self.d)

class SEAttention(nn.Module):

    def __init__(self, channel=512,reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )


    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        print(f"x shape: {x.shape}, fx shape: {self.fn(x).shape}")
        return self.fn(x) + x

class CMUNeXtBlock(nn.Module):
    def __init__(self, ch_in, ch_out, k=3, s=2, depth=1):
        super(CMUNeXtBlock, self).__init__()
        self.block = nn.Sequential(
            *[nn.Sequential(
                Residual(nn.Sequential(
                    # deep wise
                    nn.Conv2d(ch_in, ch_in, kernel_size=(k, k), groups=ch_in, padding=((k) // 2, (k) // 2)),
                    nn.GELU(),
                    nn.BatchNorm2d(ch_in)
                )),
                nn.Conv2d(ch_in, ch_in * 4, kernel_size=(1, 1)),
                nn.GELU(),
                nn.BatchNorm2d(ch_in * 4),
                nn.Conv2d(ch_in * 4, ch_in, kernel_size=(1, 1)),
                nn.GELU(),
                nn.BatchNorm2d(ch_in)
            ) for i in range(depth)]
        )
        self.up = Conv(ch_in, ch_out, k, s)

    def forward(self, x):
        x = self.block(x)
        x = self.up(x)
        return x


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))

class Bottleneck_CMUNeXtB(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = CMUNeXtBlock(c_, c2, 3, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f_CMUNeXtB(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck_CMUNeXtB(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class ChannelAttentionModule(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super(ChannelAttentionModule, self).__init__()
        # 平均池化和最大池化操作，用于生成不同的特征表示
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 两层卷积网络用于生成通道注意力权重
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        # 使用 Sigmoid 激活函数将权重限制在 [0, 1]
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 计算平均池化和最大池化特征
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))

        # 将两个池化特征相加
        out = avg_out + max_out
        return self.sigmoid(out)  # 返回通道注意力权重


class SpatialAttentionModule(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttentionModule, self).__init__()

        # 使用 7x7 卷积实现空间注意力
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 计算每个通道的平均和最大特征
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # 将两个特征在通道维度上合并
        x = torch.cat([avg_out, max_out], dim=1)

        # 使用 7x7 卷积生成空间注意力图
        x = self.conv1(x)
        return self.sigmoid(x)  # 返回空间注意力权重


class MSAA(nn.Module):
    def __init__(self, in_channels, out_channels, factor=4.0):
        super(MSAA, self).__init__()

        # 下采样卷积将输入通道减少到 dim
        dim = int(out_channels // factor)
        self.down = nn.Conv2d(in_channels, dim, kernel_size=1, stride=1)

        # 3x3, 5x5 和 7x7 不同大小卷积核提取多尺度特征
        self.conv_3x3 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)
        self.conv_5x5 = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=2)
        self.conv_7x7 = nn.Conv2d(dim, dim, kernel_size=7, stride=1, padding=3)

        # 引入空间和通道注意力模块
        self.spatial_attention = SpatialAttentionModule()
        self.channel_attention = ChannelAttentionModule(dim)

        # 上采样卷积将通道数恢复到原始的 out_channels
        self.up = nn.Conv2d(dim, out_channels, kernel_size=1, stride=1)

        # 再次降维的卷积，便于多尺度特征融合
        self.down_2 = nn.Conv2d(in_channels, dim, kernel_size=1, stride=1)

    def forward(self, x):
        # 将输入降维，提取多尺度特征
        x = self.down(x)

        # 应用通道注意力机制
        x = x * self.channel_attention(x)

        # 使用多尺度卷积提取特征
        x_3x3 = self.conv_3x3(x)
        x_5x5 = self.conv_5x5(x)
        x_7x7 = self.conv_7x7(x)

        # 将多尺度特征相加并应用空间注意力机制
        x_s = x_3x3 + x_5x5 + x_7x7
        x_s = x_s * self.spatial_attention(x_s)

        # 将处理后的特征与原始特征相加，并恢复到原始的通道数
        x_out = self.up(x_s + x)

        return x_out  # 返回输出特征

class NonLocalBlockND(nn.Module):
    def __init__(self, in_channels, inter_channels=None,  sub_sample=True, bn_layer=True):
        super(NonLocalBlockND, self).__init__()

        self.sub_sample = sub_sample  # 是否进行下采样

        self.in_channels = in_channels  # 输入通道数
        self.inter_channels = inter_channels  # 中间通道数

        # 如果未指定中间通道数，默认为输入通道数的一半
        if self.inter_channels is None:
            self.inter_channels = in_channels // 2
            if self.inter_channels == 0:
                self.inter_channels = 1


        # 定义 g、theta、phi 的卷积层
        self.g = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels,
                         kernel_size=1, stride=1, padding=0)

        # 定义 W 层，可选择是否使用批归一化
        if bn_layer:
            self.W = nn.Sequential(
                nn.Conv2d(in_channels=self.inter_channels, out_channels=self.in_channels,
                        kernel_size=1, stride=1, padding=0),
                nn.BatchNorm2d(self.in_channels)
            )
            # nn.init.constant(self.W[1].weight, 0)  # 初始化权重
            # nn.init.constant(self.W[1].bias, 0)    # 初始化偏置
        else:
            self.W = nn.Conv2d(in_channels=self.inter_channels, out_channels=self.in_channels,
                             kernel_size=1, stride=1, padding=0)
            # nn.init.constant(self.W.weight, 0)  # 初始化权重
            # nn.init.constant(self.W.bias, 0)    # 初始化偏置

        # 定义 theta 和 phi 的卷积层
        self.theta = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels,
                             kernel_size=1, stride=1, padding=0)
        self.phi = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels,
                           kernel_size=1, stride=1, padding=0)

        # 如果进行下采样，则对 g 和 phi 添加池化层
        if sub_sample:
            self.g = nn.Sequential(self.g, nn.MaxPool2d(kernel_size=(2, 2)))
            self.phi = nn.Sequential(self.phi, nn.MaxPool2d(kernel_size=(2, 2)))

    def forward(self, x):
        '''
        前向传播方法
        :param x: 输入张量，形状为 (b, c, t, h, w) （对于3D数据）
        :return: 输出张量，形状与输入相同
        '''
        batch_size = x.size(0)  # 获取批量大小

        # 计算 g(x)
        g_x = self.g(x).view(batch_size, self.inter_channels, -1)  # 变形为 (b, inter_channels, N)
        g_x = g_x.permute(0, 2, 1)  # 调整维度顺序

        # 计算 theta(x) 和 phi(x)
        theta_x = self.theta(x).view(batch_size, self.inter_channels, -1)
        theta_x = theta_x.permute(0, 2, 1)  # 调整维度顺序
        phi_x = self.phi(x).view(batch_size, self.inter_channels, -1)

        # 计算注意力权重
        f = torch.matmul(theta_x, phi_x)  # 矩阵乘法
        f_div_C = F.softmax(f, dim=-1)  # 归一化

        # 加权聚合
        y = torch.matmul(f_div_C, g_x)  # 使用权重对 g_x 加权
        y = y.permute(0, 2, 1).contiguous()  # 调整维度顺序
        y = y.view(batch_size, self.inter_channels, *x.size()[2:])  # 变形为 (b, inter_channels, t, h, w)

        # 融合输入和输出
        W_y = self.W(y)  # 通过 W 层
        z = W_y + x  # 残差连接

        return z  # 返回最终输出

class ConvBN(torch.nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=1, stride=1, padding=0, dilation=1, groups=1, with_bn=True):
        super().__init__()
        self.add_module('conv', torch.nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, groups))
        if with_bn:
            self.add_module('bn', torch.nn.BatchNorm2d(out_planes))
            torch.nn.init.constant_(self.bn.weight, 1)
            torch.nn.init.constant_(self.bn.bias, 0)

class StarsBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=3, drop_path=0.):
        super().__init__()
        self.dwconv = ConvBN(dim, dim, 7, 1, (7 - 1) // 2, groups=dim, with_bn=True)
        self.f1 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.f2 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.g = ConvBN(mlp_ratio * dim, dim, 1, with_bn=True)
        self.dwconv2 = ConvBN(dim, dim, 7, 1, (7 - 1) // 2, groups=dim, with_bn=False)
        self.act = nn.ReLU6()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x1, x2 = self.f1(x), self.f2(x)
        x = self.act(x1) * x2
        x = self.dwconv2(self.g(x))
        x = input + self.drop_path(x)
        return x

class Bottleneck_StarsBlock(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = StarsBlock(c1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f_StarsBlock(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck_StarsBlock(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class OutlookAttention(nn.Module):
    """
    Implementation of outlook attention
    --dim: hidden dim
    --num_heads: number of heads
    --kernel_size: kernel size in each window for outlook attention
    return: token features after outlook attention
    """

    def __init__(self, dim, num_heads=1, kernel_size=3, padding=1, stride=1,
                 qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()

        # 计算每个注意力头的维度
        head_dim = dim // num_heads
        self.num_heads = num_heads  # 注意力头的数量
        self.kernel_size = kernel_size  # 卷积核大小
        self.padding = padding  # 卷积填充
        self.stride = stride  # 卷积步幅

        # QK 的缩放因子，默认是头维度的倒数平方根
        self.scale = qk_scale or head_dim ** -0.5

        # 定义线性层，用于计算值 V
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        # 定义线性层，用于计算注意力权重
        self.attn = nn.Linear(dim, kernel_size ** 4 * num_heads)

        # 定义丢弃层，用于注意力计算的丢弃
        self.attn_drop = nn.Dropout(attn_drop)
        # 定义输出投影层
        self.proj = nn.Linear(dim, dim)
        # 定义输出的丢弃层
        self.proj_drop = nn.Dropout(proj_drop)

        # 定义展开操作，将输入特征图转化为局部窗口
        self.unfold = nn.Unfold(kernel_size=kernel_size, padding=padding, stride=stride)
        # 定义平均池化操作，用于生成上下文信息
        self.pool = nn.AvgPool2d(kernel_size=stride, stride=stride, ceil_mode=True)

    def forward(self, x):
        # 调整输入维度，从 (B, C, H, W) 转为 (B, H, W, C)
        x = x.permute(0, 2, 3, 1)

        B, H, W, C = x.shape  # 解包输入特征图的维度

        # 计算值 V，并调整维度为 (B, C, H, W)
        v = self.v(x).permute(0, 3, 1, 2)

        # 计算经过步幅处理后的特征图高度和宽度
        h, w = math.ceil(H / self.stride), math.ceil(W / self.stride)

        # 将值 V 展开为局部窗口，调整形状为 (B, H, N, kxk, C/H)
        v = self.unfold(v).reshape(B, self.num_heads, C // self.num_heads,
                                   self.kernel_size * self.kernel_size,
                                   h * w).permute(0, 1, 4, 3, 2)  # B,H,N,kxk,C/H

        # 对输入特征图进行平均池化，生成上下文信息
        attn = self.pool(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

        # 计算注意力权重并调整形状为 (B, H, N, kxk, kxk)
        attn = self.attn(attn).reshape(
            B, h * w, self.num_heads, self.kernel_size * self.kernel_size,
               self.kernel_size * self.kernel_size).permute(0, 2, 1, 3, 4)

        # 缩放注意力权重并进行 softmax 归一化
        attn = attn * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)  # 应用丢弃

        # 使用注意力权重对值 V 进行加权求和
        x = (attn @ v).permute(0, 1, 4, 3, 2).reshape(
            B, C * self.kernel_size * self.kernel_size, h * w)

        # 将特征图重构为原始尺寸
        x = F.fold(x, output_size=(H, W), kernel_size=self.kernel_size,
                   padding=self.padding, stride=self.stride)

        # 通过线性层进行输出投影
        x = self.proj(x.permute(0, 2, 3, 1))
        x = self.proj_drop(x)  # 应用丢弃

        # 将输出维度调整回 (B, C, H, W)
        x = x.permute(0, 3, 1, 2)
        return x  # 返回处理后的特征图


class Bottleneck_OAtention(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.cv3 = OutlookAttention( c2, 4)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv3(self.cv2(self.cv1(x))) if self.add else self.cv3(self.cv2(self.cv1(x)))


class C2f_OAtention(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck_OAtention(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


# class EMA(nn.Module):
#     def __init__(self, channels, c2=None, factor=32):
#         super(EMA, self).__init__()
#         self.groups = factor
#         assert channels // self.groups > 0
#         self.softmax = nn.Softmax(-1)
#         self.agp = nn.AdaptiveAvgPool2d((1, 1))
#         self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
#         self.pool_w = nn.AdaptiveAvgPool2d((1, None))
#         self.gn = nn.GroupNorm(channels // self.groups, channels // self.groups)
#         self.conv1x1 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=1, stride=1, padding=0)
#         self.conv3x3 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=3, stride=1, padding=1)
#
#     def forward(self, x):
#         b, c, h, w = x.size()
#         group_x = x.reshape(b * self.groups, -1, h, w)  # b*g,c//g,h,w
#         x_h = self.pool_h(group_x)
#         x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
#         hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
#         x_h, x_w = torch.split(hw, [h, w], dim=2)
#         x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
#         x2 = self.conv3x3(group_x)
#         x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
#         x12 = x2.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, hw
#         x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
#         x22 = x1.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, hw
#         weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
#         return (group_x * weights.sigmoid()).reshape(b, c, h, w)

class EMA(nn.Module):
    def __init__(self, channels, c2=None, factor=32):
        super(EMA, self).__init__()
        self.groups = min(factor, channels)  # 确保 self.groups 不超过 channels
        assert channels // self.groups > 0, f"channels ({channels}) must be greater than groups ({self.groups})"
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(channels // self.groups, channels // self.groups)
        self.conv1x1 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.reshape(b * self.groups, -1, h, w)  # b*g,c//g,h,w
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, hw
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)  # b*g, c//g, hw
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)

class Bottleneck_EMA(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.cv3 = EMA(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv3(self.cv1(x))) if self.add else self.cv2(self.cv3(self.cv1(x)))


class C2f_EMA(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck_EMA(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class BNPReLU(nn.Module):
    def __init__(self, nOut):
        """
        args:
           nOut: channels of output feature maps
        """
        super().__init__()
        self.bn = nn.BatchNorm2d(nOut, eps=1e-03)
        self.act = nn.PReLU(nOut)

    def forward(self, input):
        """
        args:
           input: input feature map
           return: normalized and thresholded feature map
        """
        output = self.bn(input)
        output = self.act(output)
        return output


class Conv1(nn.Module):
    def __init__(self, nIn, nOut, kSize, stride=1):
        """
        args:
            nIn: number of input channels
            nOut: number of output channels
            kSize: kernel size
            stride: optional stride rate for down-sampling
        """
        super().__init__()
        padding = int((kSize - 1) / 2)
        self.conv = nn.Conv2d(nIn, nOut, (kSize, kSize), stride=stride, padding=(padding, padding), bias=False)

    def forward(self, input):
        """
        args:
           input: input feature map
           return: transformed feature map
        """
        output = self.conv(input)
        return output


class ChannelWiseConv(nn.Module):
    def __init__(self, nIn, nOut, kSize, stride=1):
        """
        Args:
            nIn: number of input channels
            nOut: number of output channels, default (nIn == nOut)
            kSize: kernel size
            stride: optional stride rate for down-sampling
        """
        super().__init__()
        padding = int((kSize - 1) / 2)
        self.conv = nn.Conv2d(nIn, nOut, (kSize, kSize), stride=stride, padding=(padding, padding), groups=nIn,
                              bias=False)

    def forward(self, input):
        """
        args:
           input: input feature map
           return: transformed feature map
        """
        output = self.conv(input)
        return output


class DilatedConv(nn.Module):
    def __init__(self, nIn, nOut, kSize, stride=1, d=1):
        """
        args:
           nIn: number of input channels
           nOut: number of output channels
           kSize: kernel size
           stride: optional stride rate for down-sampling
           d: dilation rate
        """
        super().__init__()
        padding = int((kSize - 1) / 2) * d
        self.conv = nn.Conv2d(nIn, nOut, (kSize, kSize), stride=stride, padding=(padding, padding), bias=False,
                              dilation=d)

    def forward(self, input):
        """
        args:
           input: input feature map
           return: transformed feature map
        """
        output = self.conv(input)
        return output


class ChannelWiseDilatedConv(nn.Module):
    def __init__(self, nIn, nOut, kSize, stride=1, d=1):
        """
        args:
           nIn: number of input channels
           nOut: number of output channels, default (nIn == nOut)
           kSize: kernel size
           stride: optional stride rate for down-sampling
           d: dilation rate
        """
        super().__init__()
        padding = int((kSize - 1) / 2) * d
        self.conv = nn.Conv2d(nIn, nOut, (kSize, kSize), stride=stride, padding=(padding, padding), groups=nIn,
                              bias=False, dilation=d)

    def forward(self, input):
        """
        args:
           input: input feature map
           return: transformed feature map
        """
        output = self.conv(input)
        return output


class FGlo(nn.Module):
    """
    the FGlo class is employed to refine the joint feature of both local feature and surrounding context.
    """

    def __init__(self, channel, reduction=16):
        super(FGlo, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ContextGuidedBlock_Down(nn.Module):
    """
    the size of feature map divided 2, (H,W,C)---->(H/2, W/2, 2C)
    """

    def __init__(self, nIn, nOut, dilation_rate=2, reduction=16):
        """
        args:
           nIn: the channel of input feature map
           nOut: the channel of output feature map, and nOut=2*nIn
        """
        super().__init__()
        self.conv1x1 = Conv(nIn, nOut, 3, 2)  # size/2, channel: nIn--->nOut

        self.F_loc = ChannelWiseConv(nOut, nOut, 3, 1)
        self.F_sur = ChannelWiseDilatedConv(nOut, nOut, 3, 1, dilation_rate)

        self.bn = nn.BatchNorm2d(2 * nOut, eps=1e-3)
        self.act = nn.PReLU(2 * nOut)
        self.reduce = Conv1(2 * nOut, nOut, 1, 1)  # reduce dimension: 2*nOut--->nOut

        self.F_glo = FGlo(nOut, reduction)

    def forward(self, input):
        output = self.conv1x1(input)
        loc = self.F_loc(output)
        sur = self.F_sur(output)

        joi_feat = torch.cat([loc, sur], 1)  # the joint feature
        joi_feat = self.bn(joi_feat)
        joi_feat = self.act(joi_feat)
        joi_feat = self.reduce(joi_feat)  # channel= nOut

        output = self.F_glo(joi_feat)  # F_glo is employed to refine the joint feature

        return output


class ContextGuidedBlock(nn.Module):
    def __init__(self, nIn, nOut, dilation_rate=2, reduction=16, add=True):
        """
        args:
           nIn: number of input channels
           nOut: number of output channels,
           add: if true, residual learning
        """
        super().__init__()
        n = int(nOut / 2)
        self.conv1x1 = Conv(nIn, n, 1, 1)  # 1x1 Conv is employed to reduce the computation
        self.F_loc = ChannelWiseConv(n, n, 3, 1)  # local feature
        self.F_sur = ChannelWiseDilatedConv(n, n, 3, 1, dilation_rate)  # surrounding context
        self.bn_prelu = BNPReLU(nOut)
        self.add = add
        self.F_glo = FGlo(nOut, reduction)

    def forward(self, input):
        output = self.conv1x1(input)
        loc = self.F_loc(output)
        sur = self.F_sur(output)

        joi_feat = torch.cat([loc, sur], 1)

        joi_feat = self.bn_prelu(joi_feat)

        output = self.F_glo(joi_feat)  # F_glo is employed to refine the joint feature
        # if residual version
        if self.add:
            output = input + output
        return output


class Bottleneck_CGuidedBlock(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = ContextGuidedBlock(c1, c_)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f_CGuidedBlock(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck_CGuidedBlock(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()

        # 自适应平均池化，将每个通道缩小到单个值（1x1 的空间大小）
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # SE块的全连接层，包含一个用于控制复杂度的降维率
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),  # 减少通道维度
            nn.ReLU(inplace=True),  # ReLU激活函数引入非线性
            nn.Linear(channel // reduction, channel, bias=False),  # 恢复原始通道维度
            nn.Sigmoid()  # Sigmoid激活，将每个通道的权重限制在0到1之间
        )

    def forward(self, x):
        b, c, _, _ = x.size()  # 获取输入张量的批量大小和通道数量
        y = self.avg_pool(x).view(b, c)  # 对每个通道进行全局平均池化并展平
        y = self.fc(y).view(b, c, 1, 1)  # 通过全连接层生成每个通道的权重
        return x * y.expand_as(x)  # 对输入特征图进行通道加权


# 频谱动态聚合层
class Frequency_Spectrum_Dynamic_Aggregation(nn.Module):
    def __init__(self, nc):
        super(Frequency_Spectrum_Dynamic_Aggregation, self).__init__()

        # 用于处理幅度部分的卷积和激活操作
        self.processmag = nn.Sequential(
            nn.Conv2d(nc, nc, 1, 1, 0),  # 1x1卷积保持特征图大小不变
            nn.LeakyReLU(0.1, inplace=True),  # LeakyReLU激活函数
            SELayer(channel=nc),  # 加入SE层进行通道加权
            nn.Conv2d(nc, nc, 1, 1, 0))  # 另一个1x1卷积

        # 用于处理相位部分的卷积和激活操作
        self.processpha = nn.Sequential(
            nn.Conv2d(nc, nc, 1, 1, 0),  # 1x1卷积保持特征图大小不变
            nn.LeakyReLU(0.1, inplace=True),  # LeakyReLU激活函数
            SELayer(channel=nc),  # 加入SE层进行通道加权
            nn.Conv2d(nc, nc, 1, 1, 0))  # 另一个1x1卷积

    def forward(self, x):
        _, _, H, W = x.shape
        # 使用了PyTorch的快速傅里叶变换(FFT)函数rfft2来对输入张量x执行二维离散傅里叶变换。以下是每个参数的详细说明：
        # torch.fft.rfft2(x): 计算输入张量x的二维实数快速傅里叶变换。
        # 这个函数只计算频谱中的正频率部分，因为输入数据是实数，频谱在正负频率上具有对称性。这种变换在处理图像、信号的频域分析时非常有用。
        # norm = 'backward': 设定了傅里叶变换的归一化方式。norm
        # 参数可以取以下值：
        # 'backward'(默认值): 将输入值不做归一化变换。
        # 'forward': 将结果除以总数，适合与逆傅里叶变换对称配合使用。
        # 'ortho': 提供单位能量的正交归一化。
        x = x.to(torch.float32)  # 或者 torch.float64
        x_freq = torch.fft.rfft2(x, norm='backward')

        # 获取输入张量的幅度和相位信息
        ori_mag = torch.abs(x_freq)  # 计算复数张量的幅度
        ori_pha = torch.angle(x_freq)  # 计算复数张量的相位

        # 处理幅度信息
        mag = self.processmag(ori_mag)  # 使用处理幅度的网络
        mag = ori_mag + mag  # 将处理后的结果与原始幅度相加

        # 处理相位信息
        pha = self.processpha(ori_pha)  # 使用处理相位的网络
        pha = ori_pha + pha  # 将处理后的结果与原始相位相加

        # 重建复数形式的输出
        real = mag * torch.cos(pha)  # 实部：幅度 * cos(相位)
        imag = mag * torch.sin(pha)  # 虚部：幅度 * sin(相位)
        x_out = torch.complex(real, imag)  # 组合成复数输出

        x_freq_spatial = torch.fft.irfft2(x_out, s=(H, W), norm='backward')

        return x_freq_spatial  # 返回处理后的复数张量


class Bottleneck_FSDA(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Frequency_Spectrum_Dynamic_Aggregation(c_)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f_FSDA(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck_FSDA(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

# 定义一个通道压缩注意力模块类
class ChannelReductionAttention(nn.Module):
    def __init__(self, dim1, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., pool_ratio=2):
        super().__init__()

        # 确保dim1可以被head数量整除
        assert dim1 % num_heads == 0, f"dim {dim1} should be divided by num_heads {num_heads}."

        self.dim1 = dim1
        self.pool_ratio = pool_ratio  # 用于池化的比例
        self.num_heads = num_heads  # 注意力头数
        head_dim = dim1 // num_heads  # 每个注意力头的维度

        # 设置缩放因子，如果未提供qk_scale，则使用head_dim的倒数平方根
        self.scale = qk_scale or head_dim ** -0.5

        # 定义查询（q）、键（k）、值（v）的线性层
        self.q = nn.Linear(dim1, self.num_heads, bias=qkv_bias)
        self.k = nn.Linear(dim1, self.num_heads, bias=qkv_bias)
        self.v = nn.Linear(dim1, dim1, bias=qkv_bias)

        # 定义注意力和投影的dropout层
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim1, dim1)
        self.proj_drop = nn.Dropout(proj_drop)

        # 定义池化和卷积操作，平均池化降低空间维度，卷积保持通道数
        self.pool = nn.AvgPool2d(pool_ratio, pool_ratio)
        self.sr = nn.Conv2d(dim1, dim1, kernel_size=1, stride=1)  # 1x1卷积保持输入和输出通道一致

        # 定义LayerNorm和激活函数
        self.norm = nn.LayerNorm(dim1)
        self.act = nn.GELU()

        # 初始化权重
        self.apply(self._init_weights)

    # 定义初始化函数，适用于线性层、LayerNorm和卷积层
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)  # 截断正态分布初始化
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)  # 偏置初始化为0
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)  # LayerNorm的偏置初始化为0
            nn.init.constant_(m.weight, 1.0)  # LayerNorm的权重初始化为1
        elif isinstance(m, nn.Conv2d):
            # 使用Kaiming方法初始化卷积层
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()  # 偏置初始化为0

    # 前向传播过程
    def forward(self, x):

        n_, _, h_, w_ = x.shape

        x = x.flatten(2).transpose(1, 2)

        B, N, C = x.shape  # 获取batch大小，序列长度和通道数

        # 计算查询q，将输入x通过线性层生成多头的查询向量
        q = self.q(x).reshape(B, N, self.num_heads).permute(0, 2, 1).unsqueeze(-1)

        # 将输入x调整为卷积所需的形状，并通过池化和卷积层处理
        x_ = x.permute(0, 2, 1).reshape(B, C, h_, w_)
        x_ = self.sr(self.pool(x_)).reshape(B, C, -1).permute(0, 2, 1)

        # 归一化并激活处理后的x_
        x_ = self.norm(x_)
        x_ = self.act(x_)

        # 计算键k和值v，类似于查询q的过程
        k = self.k(x_).reshape(B, -1, self.num_heads).permute(0, 2, 1).unsqueeze(-1)
        v = self.v(x_).reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        # 计算注意力得分，使用缩放因子进行缩放，然后应用softmax
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)  # 加入dropout

        # 将注意力分数和v相乘，得到注意力加权输出
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)

        # 投影输出并添加投影的dropout
        x = self.proj(x)
        x = self.proj_drop(x)

        x = x.permute(0, 2, 1).reshape(n_, -1, h_, w_)
        return x


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))


class Bottleneck_CRA(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = ChannelReductionAttention(c_)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f_CRA(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck_CRA(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class LayerNorm2d(nn.Module):
    # 自定义二维层归一化类
    def __init__(self, normalized_shape, eps=1e-6, elementwise_affine=True):
        super().__init__()
        # 初始化LayerNorm
        self.norm = nn.LayerNorm(normalized_shape, eps, elementwise_affine)

    def forward(self, x):
        # 将输入张量从 (B, C, H, W) 重新排列为 (B, H, W, C)
        x = rearrange(x, 'b c h w -> b h w c').contiguous()
        # 进行归一化
        x = self.norm(x)
        # 再次排列回 (B, C, H, W)
        x = rearrange(x, 'b h w c -> b c h w').contiguous()
        return x

def get_norm(norm_layer='in_1d'):
    # 根据输入获取归一化层
    eps = 1e-6
    norm_dict = {
        'none': nn.Identity,
        'in_1d': partial(nn.InstanceNorm1d, eps=eps),
        'in_2d': partial(nn.InstanceNorm2d, eps=eps),
        'in_3d': partial(nn.InstanceNorm3d, eps=eps),
        'bn_1d': partial(nn.BatchNorm1d, eps=eps),
        'bn_2d': partial(nn.BatchNorm2d, eps=eps),
        # 'bn_2d': partial(nn.SyncBatchNorm, eps=eps),
        'bn_3d': partial(nn.BatchNorm3d, eps=eps),
        'gn': partial(nn.GroupNorm, eps=eps),
        'ln_1d': partial(nn.LayerNorm, eps=eps),
        'ln_2d': partial(LayerNorm2d, eps=eps),
    }
    return norm_dict[norm_layer]


class ConvNormAct(nn.Module):
    # 卷积 + 归一化 + 激活类
    def __init__(self, dim_in, dim_out, kernel_size, stride=1, dilation=1, groups=1, bias=False,
                 skip=False, norm_layer='bn_2d', act_layer='relu', inplace=True, drop_path_rate=0.):
        super(ConvNormAct, self).__init__()
        # 是否使用跳跃连接
        self.has_skip = skip and dim_in == dim_out
        # 计算填充大小
        padding = math.ceil((kernel_size - stride) / 2)
        # 定义卷积层
        self.conv = nn.Conv2d(dim_in, dim_out, kernel_size, stride, padding, dilation, groups, bias)
        # 获取归一化层
        self.norm = get_norm(norm_layer)(dim_out)
        # 获取激活层
        self.act = get_act(act_layer)(inplace=inplace)
        # 定义DropPath层
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate else nn.Identity()

    def forward(self, x):
        # 保存跳跃连接的输入
        shortcut = x
        # 执行卷积
        x = self.conv(x)
        # 执行归一化
        x = self.norm(x)
        # 执行激活函数
        x = self.act(x)
        # 如果有跳跃连接，则将其添加到输出
        if self.has_skip:
            x = self.drop_path(x) + shortcut
        return x


def get_act(act_layer='relu'):
    # 根据输入获取激活函数
    act_dict = {
        'none': nn.Identity,
        'sigmoid': nn.Sigmoid,
        'mish': nn.Mish,
        'tanh': nn.Tanh,
        'relu': nn.ReLU,
        'relu6': nn.ReLU6,
        'prelu': nn.PReLU,
        'gelu': nn.GELU,
        'silu': nn.SiLU
    }
    return act_dict[act_layer]


class iRMB(nn.Module):
    # 自定义iRMB类
    def __init__(self, dim_in, dim_out, norm_in=True, has_skip=True, exp_ratio=1.0, norm_layer='bn_2d',
                 act_layer='relu', v_proj=True, dw_ks=3, stride=1, dilation=1, se_ratio=0.0, dim_head=64, window_size=7,
                 attn_s=True, qkv_bias=False, attn_drop=0., drop=0., drop_path=0., v_group=False, attn_pre=False,
                 inplace=True):
        super().__init__()
        # 根据输入决定是否使用归一化
        self.norm = get_norm(norm_layer)(dim_in) if norm_in else nn.Identity()
        # 计算中间维度
        dim_mid = int(dim_in * exp_ratio)
        # 是否使用跳跃连接
        self.has_skip = (dim_in == dim_out and stride == 1) and has_skip
        self.attn_s = attn_s
        if self.attn_s:
            # 确保输入维度可被头数整除
            assert dim_in % dim_head == 0, 'dim should be divisible by num_heads'
            self.dim_head = dim_head
            self.window_size = window_size
            self.num_head = dim_in // dim_head
            self.scale = self.dim_head ** -0.5
            self.attn_pre = attn_pre
            # 定义查询和键的卷积层
            self.qk = ConvNormAct(dim_in, int(dim_in * 2), kernel_size=1, bias=qkv_bias, norm_layer='none',
                                  act_layer='none')
            # 定义值的卷积层
            self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, groups=self.num_head if v_group else 1, bias=qkv_bias,
                                 norm_layer='none', act_layer=act_layer, inplace=inplace)
            self.attn_drop = nn.Dropout(attn_drop)
        else:
            if v_proj:
                # 如果需要，定义值的卷积层
                self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, bias=qkv_bias, norm_layer='none',
                                     act_layer=act_layer, inplace=inplace)
            else:
                # 否则，使用身份映射
                self.v = nn.Identity()  # 返回输入的原样输出，即不对输入进行任何操作或修改。
        # 定义局部卷积层
        self.conv_local = ConvNormAct(dim_mid, dim_mid, kernel_size=dw_ks, stride=stride, dilation=dilation,
                                      groups=dim_mid, norm_layer='bn_2d', act_layer='silu', inplace=inplace)
        # 定义Squeeze-Excite层
        self.se = SE(dim_mid, rd_ratio=se_ratio, act_layer=get_act(act_layer)) if se_ratio > 0.0 else nn.Identity()

        self.proj_drop = nn.Dropout(drop)
        # 定义投影层
        self.proj = ConvNormAct(dim_mid, dim_out, kernel_size=1, norm_layer='none', act_layer='none', inplace=inplace)
        self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()

    def forward(self, x):
        # 保存跳跃连接的输入
        shortcut = x
        # 执行归一化
        x = self.norm(x)
        B, C, H, W = x.shape
        if self.attn_s:
            # 进行填充以满足窗口大小
            # 判断窗口大小，如果小于等于0，则使用输入张量的宽度和高度作为窗口大小
            if self.window_size <= 0:
                window_size_W, window_size_H = W, H
            else:
                window_size_W, window_size_H = self.window_size, self.window_size
            # 初始化左和上填充量为0
            pad_l, pad_t = 0, 0
            # 计算右侧和底部的填充量
            pad_r = (window_size_W - W % window_size_W) % window_size_W  # 右侧填充量
            pad_b = (window_size_H - H % window_size_H) % window_size_H  # 底部填充量
            # 填充输入张量，按照顺序填充左、右、上、下
            x = F.pad(x, (pad_l, pad_r, pad_t, pad_b, 0, 0,))
            # 计算填充后，每个窗口将包含的块数
            n1, n2 = (H + pad_b) // window_size_H, (W + pad_r) // window_size_W
            # 重新排列输入张量，将其形状调整为适合后续操作的形式
            x = rearrange(x, 'b c (h1 n1) (w1 n2) -> (b n1 n2) c h1 w1', n1=n1, n2=n2).contiguous()
            # 注意力计算
            # 获取输入张量的形状，b 为批量大小，c 为通道数，h 为高度，w 为宽度
            b, c, h, w = x.shape
            # 使用 qk 线性层处理输入张量 x，得到 qk
            qk = self.qk(x)
            # 重新排列 qk 张量的维度
            # 将 qk 的形状调整为 (qk, b, heads, h*w, dim_head)，其中 qk 为 2，表示查询和键
            qk = rearrange(qk, 'b (qk heads dim_head) h w -> qk b heads (h w) dim_head', qk=2, heads=self.num_head,
                           dim_head=self.dim_head).contiguous()
            # 将查询和键分开
            q, k = qk[0], qk[1]
            # 计算空间注意力
            # 使用矩阵乘法计算 q 和 k 的注意力得分，并乘以缩放因子
            attn_spa = (q @ k.transpose(-2, -1)) * self.scale
            # 对注意力得分进行 softmax 归一化
            attn_spa = attn_spa.softmax(dim=-1)
            # 应用 dropout，防止过拟合
            attn_spa = self.attn_drop(attn_spa)
            if self.attn_pre: # 前处理注意力是在计算注意力之前进行特征优化，而后处理注意力则是在计算注意力之后对特征进行加权处理
                # 前处理注意力
                x = rearrange(x, 'b (heads dim_head) h w -> b heads (h w) dim_head', heads=self.num_head).contiguous()
                x_spa = attn_spa @ x
                x_spa = rearrange(x_spa, 'b heads (h w) dim_head -> b (heads dim_head) h w', heads=self.num_head, h=h,
                                  w=w).contiguous()
                x_spa = self.v(x_spa)
            else:
                # 后处理注意力
                v = self.v(x)
                v = rearrange(v, 'b (heads dim_head) h w -> b heads (h w) dim_head', heads=self.num_head).contiguous()
                x_spa = attn_spa @ v
                x_spa = rearrange(x_spa, 'b heads (h w) dim_head -> b (heads dim_head) h w', heads=self.num_head, h=h,
                                  w=w).contiguous()
            # 去填充
            x = rearrange(x_spa, '(b n1 n2) c h1 w1 -> b c (h1 n1) (w1 n2)', n1=n1, n2=n2).contiguous()
            if pad_r > 0 or pad_b > 0:
                # 截断到原始尺寸
                x = x[:, :, :H, :W].contiguous()
        else:
            x = self.v(x)

        # 将局部卷积输出与输入相加
        x = x + self.se(self.conv_local(x)) if self.has_skip else self.se(self.conv_local(x))

        x = self.proj_drop(x)
        x = self.proj(x)

        # 如果有跳跃连接，则将其与输入相加
        x = (shortcut + self.drop_path(x)) if self.has_skip else x
        return x

class Bottleneck_iRMB(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = iRMB(c_,c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))



def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p

class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))


class C2f_iRMB(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck_iRMB(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class BasicConv(nn.Module):
    def __init__(
        self,
        in_planes,  # 输入通道数
        out_planes,  # 输出通道数
        kernel_size,  # 卷积核大小
        stride=1,  # 步长
        padding=0,  # 填充
        dilation=1,  # 膨胀系数
        groups=1,  # 组数，用于分组卷积
        relu=True,  # 是否使用ReLU激活函数
        bn=True,  # 是否使用Batch Normalization
        bias=False,  # 是否使用偏置
    ):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        # 卷积层定义
        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        # 定义BN层（可选）
        self.bn = (
            nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True)
            if bn
            else None
        )
        # 定义ReLU激活函数（可选）
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class ChannelPool(nn.Module):
    """用于通道池化，生成两个特征图：最大池化图和平均池化图。"""
    def forward(self, x):
        return torch.cat(
            (torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1
        )


class SpatialGate(nn.Module):
    """生成空间注意力的门控机制，基于输入特征的空间分布生成注意力图。"""
    def __init__(self):
        super(SpatialGate, self).__init__()
        kernel_size = 7  # 卷积核大小
        # 使用ChannelPool压缩通道维度后，使用BasicConv层生成空间注意力图
        self.compress = ChannelPool()
        self.spatial = BasicConv(
            2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False
        )

    def forward(self, x):
        x_compress = self.compress(x)  # 通道池化
        x_out = self.spatial(x_compress)  # 生成注意力图
        scale = torch.sigmoid_(x_out)  # 使用sigmoid激活以限制范围在0到1
        return x * scale  # 将输入乘以注意力权重


class TripletAttention(nn.Module):
    """三重注意力模块，通过通道方向和空间方向对特征图生成注意力。"""
    def __init__(
        self,
        no_spatial=False,  # 是否禁用空间注意力
    ):
        super(TripletAttention, self).__init__()
        self.ChannelGateH = SpatialGate()  # 水平方向注意力
        self.ChannelGateW = SpatialGate()  # 垂直方向注意力
        self.no_spatial = no_spatial  # 控制是否使用空间注意力
        if not no_spatial:
            self.SpatialGate = SpatialGate()  # 空间注意力

    def forward(self, x):
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()  # 将通道和宽度维度互换
        x_out1 = self.ChannelGateH(x_perm1)  # 计算水平方向注意力
        x_out11 = x_out1.permute(0, 2, 1, 3).contiguous()  # 恢复原始维度顺序

        x_perm2 = x.permute(0, 3, 2, 1).contiguous()  # 将通道和高度维度互换
        x_out2 = self.ChannelGateW(x_perm2)  # 计算垂直方向注意力
        x_out21 = x_out2.permute(0, 3, 2, 1).contiguous()  # 恢复原始维度顺序

        if not self.no_spatial:
            x_out = self.SpatialGate(x)  # 计算空间注意力
            x_out = (1 / 3) * (x_out + x_out11 + x_out21)  # 三种注意力的平均加权
        else:
            x_out = (1 / 2) * (x_out11 + x_out21)  # 两种注意力的平均加权
        return x_out  # 输出加权后的特征图



def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p

class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))


class Bottleneck_TripletAttention(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = TripletAttention()
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f_TripletAttention(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck_TripletAttention(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class MSFF(nn.Module):
    def __init__(self, inchannel, mid_channel):
        super(MSFF, self).__init__()

        # 卷积1x1，保持输入通道数不变，激活函数使用ReLU
        self.conv1 = nn.Sequential(
            nn.Conv2d(inchannel, inchannel, 1, stride=1, bias=False),
            nn.BatchNorm2d(inchannel),
            nn.ReLU(inplace=True)
        )

        # 卷积1x1 + 3x3卷积，扩大特征图的通道数，经过中间层后再降回原通道数
        self.conv2 = nn.Sequential(
            nn.Conv2d(inchannel, mid_channel, 1, stride=1, bias=False),
            nn.BatchNorm2d(mid_channel),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channel, mid_channel, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(mid_channel),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channel, inchannel, 1, stride=1, bias=False),
            nn.BatchNorm2d(inchannel),
            nn.ReLU(inplace=True)
        )

        # 卷积1x1 + 5x5卷积，再经过1x1卷积
        self.conv3 = nn.Sequential(
            nn.Conv2d(inchannel, mid_channel, 1, stride=1, bias=False),
            nn.BatchNorm2d(mid_channel),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channel, mid_channel, 5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(mid_channel),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channel, inchannel, 1, stride=1, bias=False),
            nn.BatchNorm2d(inchannel),
            nn.ReLU(inplace=True)
        )

        # 卷积1x1 + 7x7卷积，再经过1x1卷积
        self.conv4 = nn.Sequential(
            nn.Conv2d(inchannel, mid_channel, 1, stride=1, bias=False),
            nn.BatchNorm2d(mid_channel),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channel, mid_channel, 7, stride=1, padding=3, bias=False),
            nn.BatchNorm2d(mid_channel),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channel, inchannel, 1, stride=1, bias=False),
            nn.BatchNorm2d(inchannel),
            nn.ReLU(inplace=True)
        )

        # 将多尺度的特征图（四个卷积的输出）拼接在一起，并进行融合卷积
        self.convmix = nn.Sequential(
            nn.Conv2d(4 * inchannel, inchannel, 1, stride=1, bias=False),
            nn.BatchNorm2d(inchannel),
            nn.ReLU(inplace=True),
            nn.Conv2d(inchannel, inchannel, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(inchannel),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # 四个不同尺度的卷积操作
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x)

        # 将不同尺度的特征图拼接
        x_f = torch.cat([x1, x2, x3, x4], dim=1)

        # 通过融合卷积得到输出特征图
        out = self.convmix(x_f)

        return out


# 自动填充函数：确保卷积操作后输出的特征图尺寸与输入一致
def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


# 标准卷积模块：包括卷积、批量归一化、激活函数等
class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        # 定义卷积层
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        # 定义批量归一化
        self.bn = nn.BatchNorm2d(c2)
        # 默认激活函数（SiLU）或用户自定义的激活函数
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        # 卷积、批量归一化和激活函数的顺序操作
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        # 只做卷积操作（无批量归一化、激活函数）
        return self.act(self.conv(x))


# 多尺度特征融合模块（MDFM）
class MDFM(nn.Module):
    def __init__(self, in_d, out_d):
        super(MDFM, self).__init__()
        self.in_d = in_d
        self.out_d = out_d
        # 定义多尺度特征融合（MSFF）模块
        self.MPFL = MSFF(inchannel=in_d, mid_channel=64)  ##64

        # 差异增强卷积：对输入特征进行增强
        self.conv_diff_enh = nn.Sequential(
            nn.Conv2d(self.in_d, self.in_d, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.in_d),
            nn.ReLU(inplace=True)
        )

        # 差异增强后的卷积操作，得到输出特征图
        self.conv_dr = nn.Sequential(
            nn.Conv2d(self.in_d, self.out_d, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.out_d),
            nn.ReLU(inplace=True)
        )

        # 差异计算卷积：计算输入特征图之间的差异
        self.conv_sub = nn.Sequential(
            nn.Conv2d(self.in_d, self.in_d, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.in_d),
            nn.ReLU(inplace=True),
        )

        # 融合卷积：将差异特征图进行融合
        self.convmix = nn.Sequential(
            nn.Conv2d(2 * self.in_d, self.in_d, 3, groups=self.in_d, padding=1, bias=False),
            nn.BatchNorm2d(self.in_d),
            nn.ReLU(inplace=True),
        )

        # 卷积上采样：对输入特征图进行上采样
        self.conv_up = Conv(int(in_d * 0.5), in_d, 1, act=nn.ReLU())

    def forward(self, x):
        # 输入x是一个包含两个特征图的元组，x[0]和x[1]
        x1, x2 = x[0], x[1]
        b, c, h, w = x1.shape[0], x1.shape[1], x1.shape[2], x1.shape[3]

        # 对x2进行上采样
        x2 = self.conv_up(x2)

        # 计算特征图之间的差异，并使用卷积模块进行处理
        x_sub = torch.abs(x1 - x2)
        x_att = torch.sigmoid(self.conv_sub(x_sub))

        # 对x1和x2进行差异增强
        x1 = (x1 * x_att) + self.MPFL(self.conv_diff_enh(x1))
        x2 = (x2 * x_att) + self.MPFL(self.conv_diff_enh(x2))

        # 特征图融合：将x1和x2堆叠到一起
        x_f = torch.stack((x1, x2), dim=2)
        x_f = torch.reshape(x_f, (b, -1, h, w))
        x_f = self.convmix(x_f)

        # 根据注意力机制（x_att）对融合后的特征图进行加权
        x_f = x_f * x_att

        # 最终卷积操作，得到输出特征图
        out = self.conv_dr(x_f)

        return out

class SimpleSAFM(nn.Module):
    def __init__(self, dim, ratio=4):
        """
        初始化SimpleSAFM模块。
        dim: 输入的特征图通道数。
        ratio: 将通道数分为两部分的比例。
        """
        super().__init__()
        self.dim = dim
        self.chunk_dim = dim // ratio  # 将输入通道数划分为两部分

        # 卷积层，用于特征映射的投影
        self.proj = nn.Conv2d(dim, dim, 3, 1, 1, bias=False)

        # 深度卷积，用于处理分割后的特征
        self.dwconv = nn.Conv2d(self.chunk_dim, self.chunk_dim, 3, 1, 1, groups=self.chunk_dim, bias=False)

        # 输出卷积层
        self.out = nn.Conv2d(dim, dim, 1, 1, 0, bias=False)

        # 激活函数
        self.act = nn.GELU()

    def forward(self, x):
        """
        前向传播：进行特征提取与调制
        x: 输入特征图，大小为 (batch_size, dim, H, W)
        """
        h, w = x.size()[-2:]  # 获取输入的高度和宽度

        # 将输入分为两部分，x0 和 x1
        x0, x1 = self.proj(x).split([self.chunk_dim, self.dim - self.chunk_dim], dim=1)

        # 对x0进行池化，并通过深度卷积进行处理
        x2 = F.adaptive_max_pool2d(x0, (h // 8, w // 8))  # 自适应池化，缩小为原图的1/8大小
        x2 = self.dwconv(x2)  # 深度卷积
        x2 = F.interpolate(x2, size=(h, w), mode='bilinear')  # 上采样恢复到原尺寸
        x2 = self.act(x2) * x0  # 激活并与x0相乘，进行特征调制

        # 将x1和调制后的x2合并，进行后续处理
        x = torch.cat([x1, x2], dim=1)
        x = self.out(self.act(x))  # 输出
        return x


# Convolutional Channel Mixer 模块
class CCM(nn.Module):
    def __init__(self, dim, ffn_scale, use_se=False):
        """
        初始化CCM模块。
        dim: 输入的特征图通道数。
        ffn_scale: 用于计算隐藏层维度的比例。
        use_se: 是否使用Squeeze-and-Excitation（SE）模块
        """
        super().__init__()
        self.use_se = use_se
        hidden_dim = int(dim * ffn_scale)  # 隐藏层通道数

        # 卷积层1：进行通道扩展
        self.conv1 = nn.Conv2d(dim, hidden_dim, 3, 1, 1, bias=False)

        # 卷积层2：将通道恢复到原始维度
        self.conv2 = nn.Conv2d(hidden_dim, dim, 1, 1, 0, bias=False)

        self.act = nn.GELU()  # 激活函数

    def forward(self, x):
        """
        前向传播：进行特征混合
        x: 输入特征图，大小为 (batch_size, dim, H, W)
        """
        x = self.act(self.conv1(x))  # 经过卷积和激活
        x = self.conv2(x)  # 经过第二层卷积
        return x


# Attention Block 模块
class AttBlock(nn.Module):
    def __init__(self, dim, ffn_scale, use_se=False):
        """
        初始化Attention Block模块，该模块包含SimpleSAFM和CCM
        """
        super().__init__()

        # SimpleSAFM：空间自适应特征调制
        self.conv1 = SimpleSAFM(dim, ratio=3)

        # CCM：卷积通道混合
        self.conv2 = CCM(dim, ffn_scale, use_se)

    def forward(self, x):
        """
        前向传播：依次经过SimpleSAFM和CCM模块
        x: 输入特征图，大小为 (batch_size, dim, H, W)
        """
        out = self.conv1(x)  # 经过SimpleSAFM模块
        out = self.conv2(out)  # 经过CCM模块
        return out + x  # 残差连接


# SAFM与NPP（Non-Local Prior Pooling）结合的超分辨率网络
class SAFMNPP(nn.Module):
    def __init__(self, input_dim, dim, n_blocks=3, ffn_scale=1.5, use_se=False, upscaling_factor=2):
        """
        初始化SAFMNPP超分辨率模型。
        input_dim: 输入图像的通道数。
        dim: 网络中间层的通道数。
        n_blocks: 注意力块的数量。
        ffn_scale: 用于计算通道数的比例。
        use_se: 是否使用Squeeze-and-Excitation（SE）模块。
        upscaling_factor: 超分辨率放大因子。
        """
        super().__init__()
        self.scale = upscaling_factor  # 设置上采样因子

        # 输入特征图转换
        self.to_feat = nn.Conv2d(input_dim, dim, 3, 1, 1, bias=False)

        # 堆叠多个Attention块
        self.feats = nn.Sequential(*[AttBlock(dim, ffn_scale, use_se) for _ in range(n_blocks)])

        # 输出恢复图像的卷积层
        self.to_img = nn.Sequential(
            nn.Conv2d(dim, input_dim * upscaling_factor ** 2, 3, 1, 1, bias=False),
            nn.PixelShuffle(upscaling_factor)  # 用PixelShuffle进行上采样
        )

    def forward(self, x):
        """
        前向传播：输入图像经过多个模块进行超分辨率恢复
        x: 输入图像，大小为 (batch_size, input_dim, H, W)
        """
        # 首先通过插值进行上采样
        res = F.interpolate(x, scale_factor=self.scale, mode='bilinear', align_corners=False)

        # 通过to_feat模块将输入特征转换到中间层
        x = self.to_feat(x)

        # 通过多个Attention块进行特征处理
        x = self.feats(x)

        # 通过to_img模块进行恢复图像
        return self.to_img(x) + res  # 最终输出图像加上残差


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))  # 可学习的缩放参数，初始化为1
        self.bias = nn.Parameter(torch.zeros(normalized_shape))  # 可学习的偏移参数，初始化为0
        self.eps = eps  # 防止除零的微小值
        self.data_format = data_format  # 数据格式
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError  # 如果数据格式不支持则抛出异常
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            # 使用F.layer_norm进行归一化
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            # 手动实现归一化
            u = x.mean(1, keepdim=True)  # 计算均值
            s = (x - u).pow(2).mean(1, keepdim=True)  # 计算方差
            x = (x - u) / torch.sqrt(s + self.eps)  # 标准化
            x = self.weight[:, None, None] * x + self.bias[:, None, None]  # 应用缩放和偏移
            return x


# 特征细化模块，用于特征增强和提取
class FeatureRefinementModule(nn.Module):
    def __init__(self, in_dim=128, out_dim=128, down_kernel=5, down_stride=4):
        super().__init__()

        # 深度可分离卷积层，用于低频和高频特征提取
        self.lconv = nn.Conv2d(in_dim, in_dim, kernel_size=3, stride=1, padding=1, groups=in_dim)
        self.hconv = nn.Conv2d(in_dim, in_dim, kernel_size=3, stride=1, padding=1, groups=in_dim)
        self.norm1 = LayerNorm(in_dim, eps=1e-6, data_format="channels_first")  # 用于低频特征的归一化
        self.norm2 = LayerNorm(in_dim, eps=1e-6, data_format="channels_first")  # 用于高频特征的归一化
        self.act = nn.GELU()  # 激活函数

        # 下采样层，用于减少特征图的尺寸 低频特征通常代表图像中的平滑或全局信息，它们可以通过对输入特征进行下采样、滤波和归一化等操作来提取

        self.down = nn.Conv2d(in_dim, in_dim, kernel_size=down_kernel, stride=down_stride, padding=down_kernel // 2,
                              groups=in_dim)
        self.proj = nn.Conv2d(in_dim * 2, out_dim, kernel_size=1, stride=1, padding=0)  # 投影层，用于合并低频和高频特征

        self.apply(self._init_weights)  # 初始化权重

    def _init_weights(self, m):
        # 初始化权重的方法
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)  # 使用截断正态分布初始化
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)  # 偏置初始化为0

        elif isinstance(m, (LayerNorm, nn.LayerNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        B, C, H, W = x.shape
        # 首先对输入特征进行下采样（通过卷积操作）。下采样减少了特征图的空间分辨率，保留了图像的粗略结构，这有助于捕捉低频信息。
        dx = self.down(x)  # 下采样特征
        # 将下采样的特征图恢复到原始尺寸，近似地保留了原图的低频信息。
        udx = F.interpolate(dx, size=(H, W), mode='bilinear', align_corners=False)  # 恢复特征图尺寸
        # 利用低频特征（udx）与输入特征（x）的乘积进行卷积，进一步提取低频信息。norm1和act操作帮助稳定训练并增强非线性特征。
        lx = self.norm1(self.lconv(self.act(x * udx)))  # 低频特征细化
        hx = self.norm2(self.hconv(self.act(x - udx)))  # 高频特征细化

        out = self.act(self.proj(torch.cat([lx, hx], dim=1)))  # 合并并投影特征

        return out


# 自适应特征增强模块
class AFE(nn.Module):
    def __init__(self, dim, kernel_size=3):
        super().__init__()

        # 深度可分离卷积，用于初步特征提取
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim // 2, 1, padding=0)  # 将通道数减半
        self.proj2 = nn.Conv2d(dim, dim, 1, padding=0)  # 恢复通道数

        # 上下文卷积层，用于提取全局上下文信息
        self.ctx_conv = nn.Conv2d(dim // 2, dim // 2, kernel_size=7, padding=3, groups=4)

        # 归一化层
        self.norm1 = LayerNorm(dim, eps=1e-6, data_format="channels_first")
        self.norm2 = LayerNorm(dim // 2, eps=1e-6, data_format="channels_first")
        self.norm3 = LayerNorm(dim // 2, eps=1e-6, data_format="channels_first")

        # 特征细化模块
        self.enhance = FeatureRefinementModule(in_dim=dim // 2, out_dim=dim // 2, down_kernel=3, down_stride=2)

        self.act = nn.GELU()  # 激活函数

    def forward(self, x):
        B, C, H, W = x.shape

        x = x + self.norm1(self.act(self.dwconv(x)))  # 初步特征增强
        x = self.norm2(self.act(self.proj1(x)))  # 通道数减半后归一化

        ctx = self.norm3(self.act(self.ctx_conv(x)))  # 提取全局上下文信息

        enh_x = self.enhance(x)  # 细化特征
        x = self.act(self.proj2(torch.cat([ctx, enh_x], dim=1)))  # 合并上下文和细化特征

        return x


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))


class Bottleneck_AFE(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.cv3 = AFE(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv3(self.cv2(self.cv1(x))) if self.add else self.cv3(self.cv2(self.cv1(x)))


class C2f_AFE(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(
            Bottleneck_AFE(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class LayerNorm(nn.Module):
    r"""支持两种数据格式的LayerNorm：channels_last（默认）或channels_first。
    输入的维度顺序。channels_last对应形状为(batch_size, height, width, channels)的输入，
    而channels_first对应形状为(batch_size, channels, height, width)的输入。
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        # 初始化参数，包括标准化参数weight和bias
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError  # 如果格式无效，则抛出异常
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        # 对于channels_last格式，使用F.layer_norm进行标准化
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        # 对于channels_first格式，手动计算均值和方差进行标准化
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)  # 计算均值
            s = (x - u).pow(2).mean(1, keepdim=True)  # 计算方差
            x = (x - u) / torch.sqrt(s + self.eps)  # 标准化
            x = self.weight[:, None, None] * x + self.bias[:, None, None]  # 加上可学习的权重和偏置
            return x


class MLKA_Ablation(nn.Module):
    def __init__(self, n_feats, k=2, squeeze_factor=15):
        super().__init__()
        i_feats = 2 * n_feats  # 输入特征维度是n_feats的两倍

        self.n_feats = n_feats
        self.i_feats = i_feats

        # 初始化归一化层
        self.norm = LayerNorm(n_feats, data_format='channels_first')
        # 用于缩放的可学习参数
        self.scale = nn.Parameter(torch.zeros((1, n_feats, 1, 1)), requires_grad=True)

        # 定义不同尺度的大核注意力（Large Kernel Attention）模块
        # LKA7: 使用7x7卷积，9x9卷积（膨胀为4），以及1x1卷积
        self.LKA7 = nn.Sequential(
            nn.Conv2d(n_feats // k, n_feats // k, 7, 1, 7 // 2, groups=n_feats // k),
            nn.Conv2d(n_feats // k, n_feats // k, 9, stride=1, padding=(9 // 2) * 4, groups=n_feats // k, dilation=4),
            nn.Conv2d(n_feats // k, n_feats // k, 1, 1, 0))

        # LKA5: 使用5x5卷积，7x7卷积（膨胀为3），以及1x1卷积
        self.LKA5 = nn.Sequential(
            nn.Conv2d(n_feats // k, n_feats // k, 5, 1, 5 // 2, groups=n_feats // k),
            nn.Conv2d(n_feats // k, n_feats // k, 7, stride=1, padding=(7 // 2) * 3, groups=n_feats // k, dilation=3),
            nn.Conv2d(n_feats // k, n_feats // k, 1, 1, 0))

        # 其它模块，未启用
        '''self.LKA3 = nn.Sequential(
            nn.Conv2d(n_feats//k, n_feats//k, 3, 1, 1, groups= n_feats//k),  
            nn.Conv2d(n_feats//k, n_feats//k, 5, stride=1, padding=(5//2)*2, groups=n_feats//k, dilation=2),
            nn.Conv2d(n_feats//k, n_feats//k, 1, 1, 0))'''

        # 定义其它卷积层（不同尺寸）
        self.X5 = nn.Conv2d(n_feats // k, n_feats // k, 5, 1, 5 // 2, groups=n_feats // k)
        self.X7 = nn.Conv2d(n_feats // k, n_feats // k, 7, 1, 7 // 2, groups=n_feats // k)

        # 用于将输入特征映射到更高维度的卷积层
        self.proj_first = nn.Sequential(
            nn.Conv2d(n_feats, i_feats, 1, 1, 0))

        # 用于最终输出映射回n_feats维度的卷积层
        self.proj_last = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 1, 1, 0))

    def forward(self, x, pre_attn=None, RAA=None):
        # 保留输入数据作为shortcut，进行跳跃连接
        shortcut = x.clone()

        # 对输入进行归一化
        x = self.norm(x)

        # 映射到更高维度
        x = self.proj_first(x)

        # 将特征图分成两部分（a和x）
        a, x = torch.chunk(x, 2, dim=1)

        # 将a进一步分成两部分（a_1和a_2）
        a_1, a_2 = torch.chunk(a, 2, dim=1)

        # 分别对a_1和a_2进行多尺度大核注意力操作，结合不同卷积结果
        a = torch.cat([self.LKA7(a_1) * self.X7(a_1), self.LKA5(a_2) * self.X5(a_2)], dim=1)

        # 最后一步将加权后的x和a做卷积变换，将多尺度信息融入到特征图中并进行跳跃连接
        x = self.proj_last(x * a) * self.scale + shortcut

        return x

class LayerNorm(nn.Module):
    r""" From ConvNeXt (https://arxiv.org/pdf/2201.03545.pdf)
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class ConvMod(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_first")
        self.a = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 11, padding=5, groups=dim)
        )

        self.v = nn.Conv2d(dim, dim, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        B, C, H, W = x.shape

        x = self.norm(x)
        a = self.a(x)
        x = a * self.v(x)
        x = self.proj(x)

        return x


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p

class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))

class Bottleneck_ConvMod(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.cv3 = ConvMod(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv3(self.cv2(self.cv1(x))) if self.add else self.cv3(self.cv2(self.cv1(x)))

class C2f_ConvMod(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(
            Bottleneck_ConvMod(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """自动计算并返回填充值，以确保卷积后的输出大小与输入一致 ('same' padding)。"""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # 考虑膨胀（dilation）时计算实际的卷积核大小
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # 如果未提供填充值，默认根据卷积核大小自动计算填充值
    return p


class Conv(nn.Module):
    """标准卷积模块，包含卷积层、批归一化层和激活函数。"""

    default_act = nn.SiLU()  # 默认激活函数为SiLU（Sigmoid Linear Unit）

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """初始化卷积层，包含卷积核大小、步幅、填充、分组卷积、膨胀等参数。
        可选激活函数，可传入自定义激活函数或使用默认的SiLU激活函数。
        """
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)  # 卷积层
        self.bn = nn.BatchNorm2d(c2)  # 批归一化层，帮助加速训练并稳定网络
        # 如果传入的激活函数为True，则使用默认的SiLU激活函数，否则使用自定义激活函数或无激活函数
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """前向传播：首先经过卷积层、批归一化层，然后应用激活函数。"""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """前向传播（融合版本）：跳过批归一化，只进行卷积和激活，适用于某些优化情境。"""
        return self.act(self.conv(x))


class DWConv(Conv):
    """深度可分离卷积（Depth-wise Convolution），每个输入通道使用独立卷积核进行卷积。"""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):  # ch_in, ch_out, kernel, stride, dilation, activation
        """初始化深度可分离卷积层，与标准卷积的区别在于使用了深度可分离卷积。
        深度可分离卷积减少了参数量，适用于轻量化网络。
        """
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)  # 通过gcd确定groups参数


# 轻量级级联多接收域模块（Lightweight Cascade Multi-Receptive Fields Module）
class CMRF(nn.Module):
    """CMRF模块，支持多个输入输出通道数，使用级联结构结合多个接收域（receptive fields）。"""

    def __init__(self, c1, c2, N=8, shortcut=True, g=1, e=0.5):
        """初始化CMRF模块。
        N：模块中的深度卷积数量，默认8。
        shortcut：是否使用shortcut连接，即直接将输入加到输出中（默认True）。
        g：分组卷积的分组数，通常为1。
        e：通道扩展因子，默认0.5。
        """
        super().__init__()

        self.N = N  # 模块的深度卷积数量
        self.c = int(c2 * e / self.N)  # 计算每个深度卷积的输出通道数
        self.add = shortcut and c1 == c2  # 如果需要shortcut连接且输入输出通道相同，则启用shortcut连接

        # pwconv1：1x1卷积，用于通道压缩
        self.pwconv1 = Conv(c1, c2 // self.N, 1, 1)
        # pwconv2：1x1卷积，用于恢复通道数
        self.pwconv2 = Conv(c2 // 2, c2, 1, 1)
        # 深度卷积（Depthwise Convolution），生成多个深度卷积层
        self.m = nn.ModuleList(DWConv(self.c, self.c, k=3, act=False) for _ in range(N - 1))

    def forward(self, x):
        """前向传播：首先经过1x1卷积压缩通道，然后经过N个深度卷积，最后将结果进行通道恢复。"""
        x_residual = x  # 保存输入，稍后可能会加回
        x = self.pwconv1(x)  # 经过pwconv1压缩通道

        # 将输入x拆分为两部分，分别进行处理并扩展
        x = [x[:, 0::2, :, :], x[:, 1::2, :, :]]  # 拆分为奇数和偶数通道
        # 将x中的每一部分通过N个深度卷积进行处理
        x.extend(m(x[-1]) for m in self.m)
        x[0] = x[0] + x[1]  # 将两个部分相加
        x.pop(1)  # 删除第二部分

        # 将所有的输出连接在一起
        y = torch.cat(x, dim=1)
        y = self.pwconv2(y)  # 通过pwconv2恢复通道数
        return x_residual + y if self.add else y  # 如果使用shortcut连接，则加上输入，否则直接返回输出

def rotate_every_two(x):
    # 对输入张量x在最后一个维度上进行旋转（每两个元素交换位置）
    x1 = x[:, :, :, :, ::2]  # 取奇数列
    x2 = x[:, :, :, :, 1::2]  # 取偶数列
    x = torch.stack([-x2, x1], dim=-1)  # 将奇数列与偶数列交换，并变为负数的偶数列
    return x.flatten(-2)  # 将倒数第二维度展平


def theta_shift(x, sin, cos):
    # 对输入x进行旋转变换，其中sin和cos为旋转角度的正弦和余弦值
    return (x * cos) + (rotate_every_two(x) * sin)


class DWConv2d(nn.Module):
    # Depthwise Convolution Layer（深度卷积层）
    def __init__(self, dim, kernel_size, stride, padding):
        super().__init__()
        # depthwise卷积，输入和输出的通道数相同，groups=dim表示每个输入通道独立卷积
        self.conv = nn.Conv2d(dim, dim, kernel_size, stride, padding, groups=dim)

    def forward(self, x: torch.Tensor):
        '''
        x: 输入张量，形状为 (b h w c)，
        b: batch size，h: 高度，w: 宽度，c: 通道数
        '''
        x = x.permute(0, 3, 1, 2)  # 将x从 (b h w c) 转换为 (b c h w)，以适应卷积的格式
        x = self.conv(x)  # 对x进行深度卷积
        x = x.permute(0, 2, 3, 1)  # 将输出从 (b c h w) 转回 (b h w c)
        return x


class RetNetRelPos2d(nn.Module):
    # 用于生成相对位置编码的模块
    def __init__(self, embed_dim, num_heads, initial_value, heads_range):
        '''
        recurrent_chunk_size: (clh clw)
        num_chunks: (nch ncw)
        clh * clw == cl
        nch * ncw == nc

        default: clh==clw, clh != clw is not implemented
        '''
        super().__init__()
        angle = 1.0 / (10000 ** torch.linspace(0, 1, embed_dim // num_heads // 2))  # 计算角度
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()  # 将角度展开
        self.initial_value = initial_value
        self.heads_range = heads_range
        self.num_heads = num_heads
        decay = torch.log(
            1 - 2 ** (-initial_value - heads_range * torch.arange(num_heads, dtype=torch.float) / num_heads))  # 计算衰减
        self.register_buffer('angle', angle)  # 注册角度作为模型参数
        self.register_buffer('decay', decay)  # 注册衰减作为模型参数

    def generate_2d_decay(self, H: int, W: int):
        '''
        生成2D衰减掩码，结果形状为 (HW)*(HW)
        '''
        index_h = torch.arange(H).to(self.decay)  # 高度方向的索引
        index_w = torch.arange(W).to(self.decay)  # 宽度方向的索引
        grid = torch.meshgrid([index_h, index_w])  # 生成网格坐标
        grid = torch.stack(grid, dim=-1).reshape(H * W, 2)  # 将坐标堆叠并展平
        mask = grid[:, None, :] - grid[None, :, :]  # 计算网格点之间的差异
        mask = (mask.abs()).sum(dim=-1)  # 计算距离
        mask = mask * self.decay[:, None, None]  # 应用衰减
        return mask

    def generate_1d_decay(self, l: int):
        '''
        生成1D衰减掩码，结果形状为 l*l
        '''
        index = torch.arange(l).to(self.decay)  # 生成索引
        mask = index[:, None] - index[None, :]  # 计算差异
        mask = mask.abs()  # 获取绝对值
        mask = mask * self.decay[:, None, None]  # 应用衰减
        return mask

    def forward(self, slen: Tuple[int], activate_recurrent=False, chunkwise_recurrent=False):
        '''
        slen: (h, w)
        h * w == l
        recurrent is not implemented
        '''
        if activate_recurrent:
            sin = torch.sin(self.angle * (slen[0] * slen[1] - 1))  # 计算正弦值
            cos = torch.cos(self.angle * (slen[0] * slen[1] - 1))  # 计算余弦值
            retention_rel_pos = ((sin, cos), self.decay.exp())  # 返回旋转的相对位置编码

        elif chunkwise_recurrent:
            index = torch.arange(slen[0] * slen[1]).to(self.decay)
            sin = torch.sin(index[:, None] * self.angle[None, :])  # 计算正弦值
            sin = sin.reshape(slen[0], slen[1], -1)  # 将其调整为 (h w d1) 形状
            cos = torch.cos(index[:, None] * self.angle[None, :])  # 计算余弦值
            cos = cos.reshape(slen[0], slen[1], -1)  # 将其调整为 (h w d1) 形状

            mask_h = self.generate_1d_decay(slen[0])  # 生成高度方向的衰减掩码
            mask_w = self.generate_1d_decay(slen[1])  # 生成宽度方向的衰减掩码

            retention_rel_pos = ((sin, cos), (mask_h, mask_w))  # 返回包含 sin, cos 和掩码的元组

        else:
            index = torch.arange(slen[0] * slen[1]).to(self.decay)
            sin = torch.sin(index[:, None] * self.angle[None, :])  # 计算正弦值
            sin = sin.reshape(slen[0], slen[1], -1)  # 将其调整为 (h w d1) 形状
            cos = torch.cos(index[:, None] * self.angle[None, :])  # 计算余弦值
            cos = cos.reshape(slen[0], slen[1], -1)  # 将其调整为 (h w d1) 形状
            mask = self.generate_2d_decay(slen[0], slen[1])  # 生成2D衰减掩码
            retention_rel_pos = ((sin, cos), mask)  # 返回旋转后的相对位置编码及掩码

        return retention_rel_pos
class VisionRetentionChunk(nn.Module):
    # Vision Retention Chunk，利用卷积与注意力机制提取图像特征
    def __init__(self, embed_dim, num_heads=4, value_factor=1):
        super().__init__()
        self.factor = value_factor  # 用于控制v_proj的输出维度
        self.embed_dim = embed_dim  # 嵌入维度
        self.num_heads = num_heads  # 注意力头数
        self.head_dim = self.embed_dim * self.factor // num_heads  # 每个头的维度
        self.key_dim = self.embed_dim // num_heads  # 键的维度
        self.scaling = self.key_dim ** -0.5  # 缩放因子，用于归一化注意力分数
        # 查询、键、值投影层
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim * self.factor, bias=True)
        # 使用深度卷积处理值（v）
        self.lepe = DWConv2d(embed_dim, 5, 1, 2)

        # 输出投影层
        self.out_proj = nn.Linear(embed_dim * self.factor, embed_dim, bias=True)
        self.reset_parameters()

        self.Relpos = RetNetRelPos2d(embed_dim, num_heads, 2, 4)

    def reset_parameters(self):
        # 对投影层参数进行初始化
        nn.init.xavier_normal_(self.q_proj.weight, gain=2 ** -2.5)
        nn.init.xavier_normal_(self.k_proj.weight, gain=2 ** -2.5)
        nn.init.xavier_normal_(self.v_proj.weight, gain=2 ** -2.5)
        nn.init.xavier_normal_(self.out_proj.weight)
        nn.init.constant_(self.out_proj.bias, 0.0)

    def forward(self, x: torch.Tensor):
        '''
        x: 输入张量，形状为 (b h w c)
        rel_pos: 相对位置编码，包含sin和cos的值，以及掩码（mask_h, mask_w）
        '''
        x = x.permute(0, 2, 3, 1)

        bsz, h, w, _ = x.size()  # 获取批大小、图像高度、宽度

        rel_pos = self.Relpos((h, w), chunkwise_recurrent=True)

        (sin, cos), (mask_h, mask_w) = rel_pos  # 从输入的相对位置中获取sin、cos和掩码

        # 通过查询、键、值投影层获取q, k, v
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        lepe = self.lepe(v)  # 通过深度卷积处理值（v）

        k *= self.scaling  # 对键进行缩放
        # 重塑q和k，准备进行注意力计算
        q = q.view(bsz, h, w, self.num_heads, self.key_dim).permute(0, 3, 1, 2, 4)  # (b n h w d1)
        k = k.view(bsz, h, w, self.num_heads, self.key_dim).permute(0, 3, 1, 2, 4)  # (b n h w d1)

        # 对q和k进行旋转变换
        qr = theta_shift(q, sin, cos)  # (b n h w d1)
        kr = theta_shift(k, sin, cos)  # (b n h w d1)

        # 计算水平维度的注意力
        qr_w = qr.transpose(1, 2)  # (b h n w d1)
        kr_w = kr.transpose(1, 2)  # (b h n w d1)
        v = v.reshape(bsz, h, w, self.num_heads, -1).permute(0, 1, 3, 2, 4)  # (b h n w d2)

        qk_mat_w = qr_w @ kr_w.transpose(-1, -2)  # (b h n w w)
        qk_mat_w = qk_mat_w + mask_w  # 加上掩码
        qk_mat_w = torch.softmax(qk_mat_w, -1)  # 归一化注意力分数
        v = torch.matmul(qk_mat_w, v)  # (b h n w d2)

        # 计算垂直维度的注意力
        qr_h = qr.permute(0, 3, 1, 2, 4)  # (b w n h d1)
        kr_h = kr.permute(0, 3, 1, 2, 4)  # (b w n h d1)
        v = v.permute(0, 3, 2, 1, 4)  # (b w n h d2)

        qk_mat_h = qr_h @ kr_h.transpose(-1, -2)  # (b w n h h)
        qk_mat_h = qk_mat_h + mask_h  # 加上掩码
        qk_mat_h = torch.softmax(qk_mat_h, -1)  # 归一化注意力分数
        output = torch.matmul(qk_mat_h, v)  # (b w n h d2)

        # 将输出展平并通过最终的投影层
        output = output.permute(0, 3, 1, 2, 4).flatten(-2, -1)  # (b h w n*d2)
        output = output + lepe  # 加上深度卷积的输出
        output = self.out_proj(output)  # 最后的投影层

        output = output.permute(0, 3, 1, 2)

        return output

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p

class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))

class Bottleneck_VRC(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.cv3 = VisionRetentionChunk(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv3(self.cv2(self.cv1(x))) if self.add else self.cv3(self.cv2(self.cv1(x)))

class C2f_VRC(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(
            Bottleneck_VRC(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

def get_filter_tensors(
        wavelet,
        flip: bool,
        device: Union[torch.device, str] = 'cpu',
        dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """将输入的wavelet转换为滤波器张量。

    参数：
        wavelet (Wavelet 或 str): 一个pywt wavelet兼容的对象，或者是一个pywt wavelet的名称。
        flip (bool): 如果为True，滤波器将被翻转。
        device (torch.device): PyTorch目标设备。默认值为'cpu'。
        dtype (torch.dtype): 数据类型，设置计算的精度。默认是torch.float32。

    返回：
        tuple: 返回包含四个滤波器张量的元组（dec_lo, dec_hi, rec_lo, rec_hi）。
    """
    wavelet = _as_wavelet(wavelet)

    # 用于创建滤波器张量的辅助函数
    def _create_tensor(filter: Sequence[float]) -> torch.Tensor:
        if flip:
            # 如果需要翻转滤波器
            if isinstance(filter, torch.Tensor):
                return filter.flip(-1).unsqueeze(0).to(device)
            else:
                return torch.tensor(filter[::-1], device=device, dtype=dtype).unsqueeze(0)
        else:
            # 不翻转滤波器
            if isinstance(filter, torch.Tensor):
                return filter.unsqueeze(0).to(device)
            else:
                return torch.tensor(filter, device=device, dtype=dtype).unsqueeze(0)

    # 获取小波滤波器
    dec_lo, dec_hi, rec_lo, rec_hi = wavelet.filter_bank
    dec_lo_tensor = _create_tensor(dec_lo)
    dec_hi_tensor = _create_tensor(dec_hi)
    rec_lo_tensor = _create_tensor(rec_lo)
    rec_hi_tensor = _create_tensor(rec_hi)
    return dec_lo_tensor, dec_hi_tensor, rec_lo_tensor, rec_hi_tensor


# 将波形转换为pywt wavelet对象的辅助函数
def _as_wavelet(wavelet):
    if isinstance(wavelet, str):
        return pywt.Wavelet(wavelet)
    else:
        return wavelet


# ShuffleBlock模块，用于通道重排
class ShuffleBlock(nn.Module):
    def __init__(self, groups=2):
        super(ShuffleBlock, self).__init__()
        self.groups = groups

    def forward(self, x):
        # 重排张量的维度
        x = rearrange(x, 'b (g f) h w -> b g f h w', g=self.groups)
        x = rearrange(x, 'b g f h w -> b f g h w')
        x = rearrange(x, 'b f g h w -> b (f g) h w')
        return x


# 计算外积的辅助函数
def _outer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """torch实现的numpy的outer函数，用于计算1D向量的外积。"""
    a_flat = torch.reshape(a, [-1])
    b_flat = torch.reshape(b, [-1])
    a_mul = torch.unsqueeze(a_flat, dim=-1)
    b_mul = torch.unsqueeze(b_flat, dim=0)
    return a_mul * b_mul


# 构造二维滤波器的函数
def construct_2d_filt(lo, hi) -> torch.Tensor:
    """通过外积构造二维滤波器。

    参数：
        lo (torch.Tensor): 低通滤波器。
        hi (torch.Tensor): 高通滤波器。

    返回：
        torch.Tensor: 四个二维滤波器的堆叠（ll, lh, hl, hh）。
    """
    ll = _outer(lo, lo)
    lh = _outer(hi, lo)
    hl = _outer(lo, hi)
    hh = _outer(hi, hi)
    filt = torch.stack([ll, lh, hl, hh], 0)
    return filt


# 计算填充大小的函数
def _get_pad(data_len: int, filt_len: int) -> Tuple[int, int]:
    """计算所需的填充量。

    参数：
        data_len (int): 输入数据的长度。
        filt_len (int): 滤波器的长度。

    返回：
        tuple: 要加在输入数据两边的填充量。
    """
    padr = (2 * filt_len - 3) // 2
    padl = (2 * filt_len - 3) // 2

    # 对于奇数长度的数据，右边填充1
    if data_len % 2 != 0:
        padr += 1

    return padr, padl


# 对数据进行2D FWT填充的函数
def fwt_pad2(
        data: torch.Tensor, wavelet, mode: str = "replicate"
) -> torch.Tensor:
    """对数据进行2D FWT填充。

    参数：
        data (torch.Tensor): 输入数据（4维）。
        wavelet (Wavelet 或 str): pywt wavelet对象或wavelet名称。
        mode (str): 填充模式（支持'reflect', 'zero', 'constant', 'periodic'等模式，默认为'replicate'）。

    返回：
        torch.Tensor: 填充后的数据。
    """
    wavelet = _as_wavelet(wavelet)
    padb, padt = _get_pad(data.shape[-2], len(wavelet.dec_lo))
    padr, padl = _get_pad(data.shape[-1], len(wavelet.dec_lo))

    # 使用PyTorch的pad函数进行填充
    data_pad = F.pad(data, [padl, padr, padt, padb], mode=mode)
    return data_pad


# DWT（离散小波变换）模块
class DWT(nn.Module):
    def __init__(self, dec_lo, dec_hi, wavelet='haar', level=1, mode="replicate"):
        """
        初始化DWT类，定义小波滤波器和其他参数。

        参数:
        - dec_lo: 低频滤波器
        - dec_hi: 高频滤波器
        - wavelet: 小波类型（默认是Haar小波）
        - level: 小波分解的层数
        - mode: 填充模式（默认为"replicate"）
        """
        super(DWT, self).__init__()
        self.wavelet = _as_wavelet(wavelet)  # 将wavelet转换为小波对象
        self.dec_lo = dec_lo  # 低频滤波器
        self.dec_hi = dec_hi  # 高频滤波器
        self.level = level  # 小波分解的层数
        self.mode = mode  # 填充模式

    def forward(self, x):
        """
        执行小波变换。将输入图像进行多层小波分解。

        参数:
        - x: 输入的图像（形状为 [batch_size, channels, height, width]）

        返回:
        - wavelet_component: 小波变换后的结果，包含低频和高频分量
        """
        b, c, h, w = x.shape  # 获取输入图像的尺寸
        if self.level is None:
            self.level = pywt.dwtn_max_level([h, w], self.wavelet)  # 自动计算最大分解层数

        # 存储每一层的小波分量
        wavelet_component: List[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []

        # 初始低频分量为输入图像
        l_component = x
        # 构造小波变换的卷积核
        dwt_kernel = construct_2d_filt(lo=self.dec_lo, hi=self.dec_hi)
        dwt_kernel = dwt_kernel.repeat(c, 1, 1)  # 对每个通道重复滤波器
        dwt_kernel = dwt_kernel.unsqueeze(dim=1)  # 添加额外的维度以便进行卷积操作

        # 进行多层小波分解
        for _ in range(self.level):
            l_component = fwt_pad2(l_component, self.wavelet, mode=self.mode)  # 填充并执行前向小波变换
            h_component = F.conv2d(l_component, dwt_kernel, stride=2, groups=c)  # 执行卷积以获取高频分量
            res = rearrange(h_component, 'b (c f) h w -> b c f h w', f=4)  # 重排列以分离低频和高频分量
            l_component, lh_component, hl_component, hh_component = res.split(1, 2)  # 分离低频和三个高频分量
            # 将高频分量存储到列表中
            wavelet_component.append((lh_component.squeeze(2), hl_component.squeeze(2), hh_component.squeeze(2)))

        # 添加最后的低频分量
        wavelet_component.append(l_component.squeeze(2))
        return wavelet_component[::-1]  # 反转顺序以从高频到低频返回结果


# IDWT（离散小波逆变换）模块
class IDWT(nn.Module):
    def __init__(self, rec_lo, rec_hi, wavelet='haar', level=1, mode="constant"):
        """
        初始化IDWT类，定义逆小波滤波器和其他参数。

        参数:
        - rec_lo: 低频重建滤波器
        - rec_hi: 高频重建滤波器
        - wavelet: 小波类型（默认是Haar小波）
        - level: 小波逆变换的层数
        - mode: 填充模式（默认为"constant"）
        """
        super(IDWT, self).__init__()
        self.rec_lo = rec_lo  # 低频重建滤波器
        self.rec_hi = rec_hi  # 高频重建滤波器
        self.wavelet = wavelet  # 小波类型
        self.level = level  # 小波逆变换的层数
        self.mode = mode  # 填充模式

    def forward(self, x, weight=None):
        """
        执行小波逆变换。根据输入的小波分量重建图像。

        参数:
        - x: 小波分量列表，包括低频和高频分量
        - weight: 可选的加权参数（默认为None，表示使用软正交）

        返回:
        - l_component: 重建后的图像
        """
        l_component = x[0]  # 取第一个元素作为初始低频分量
        _, c, _, _ = l_component.shape  # 获取通道数
        if weight is None:  # 如果没有指定权重，使用软正交
            idwt_kernel = construct_2d_filt(lo=self.rec_lo, hi=self.rec_hi)  # 构造逆小波滤波器
            idwt_kernel = idwt_kernel.repeat(c, 1, 1)  # 对每个通道重复滤波器
            idwt_kernel = idwt_kernel.unsqueeze(dim=1)  # 添加额外的维度以便进行卷积操作
        else:  # 如果指定了权重，使用硬正交
            idwt_kernel = torch.flip(weight, dims=[-1, -2])  # 对权重进行翻转

        # 进行小波逆变换
        self.filt_len = idwt_kernel.shape[-1]  # 获取滤波器长度
        for c_pos, component_lh_hl_hh in enumerate(x[1:]):  # 遍历每一层的小波分量
            # 将低频和高频分量拼接成一个tensor
            l_component = torch.cat([l_component.unsqueeze(2), component_lh_hl_hh[0].unsqueeze(2),
                                     component_lh_hl_hh[1].unsqueeze(2), component_lh_hl_hh[2].unsqueeze(2)], 2)
            l_component = rearrange(l_component, 'b c f h w -> b (c f) h w')  # 重排列

            # 执行卷积转置以重建图像
            l_component = F.conv_transpose2d(l_component, idwt_kernel, stride=2, groups=c)
            l_component = l_component.squeeze(1)  # 去除多余的维度

        return l_component  # 返回重建后的图像


# class LWN(nn.Module):
#     def __init__(self, dim, wavelet='haar', initialize=True, head=4, drop_rate=0., use_ca=False, use_sa=False):
#         super(LWN, self).__init__()
#
#         # 初始化参数
#         self.dim = dim  # 输入特征的通道数
#         self.wavelet = _as_wavelet(wavelet)  # 小波函数，转换为小波系数
#
#         # 获取小波滤波器
#         dec_lo, dec_hi, rec_lo, rec_hi = get_filter_tensors(wavelet, flip=True)
#
#         # 根据initialize选择如何初始化小波滤波器
#         if initialize:
#             self.dec_lo = nn.Parameter(dec_lo, requires_grad=True)  # 分解低频滤波器
#             self.dec_hi = nn.Parameter(dec_hi, requires_grad=True)  # 分解高频滤波器
#             self.rec_lo = nn.Parameter(rec_lo.flip(-1), requires_grad=True)  # 重建低频滤波器，翻转
#             self.rec_hi = nn.Parameter(rec_hi.flip(-1), requires_grad=True)  # 重建高频滤波器，翻转
#         else:
#             # 随机初始化滤波器
#             self.dec_lo = nn.Parameter(torch.rand_like(dec_lo) * 2 - 1, requires_grad=True)
#             self.dec_hi = nn.Parameter(torch.rand_like(dec_hi) * 2 - 1, requires_grad=True)
#             self.rec_lo = nn.Parameter(torch.rand_like(rec_lo) * 2 - 1, requires_grad=True)
#             self.rec_hi = nn.Parameter(torch.rand_like(rec_hi) * 2 - 1, requires_grad=True)
#
#         # 定义DWT和IDWT模块
#         self.wavedec = DWT(self.dec_lo, self.dec_hi, wavelet=wavelet, level=1)  # 离散小波变换（DWT）
#         self.waverec = IDWT(self.rec_lo, self.rec_hi, wavelet=wavelet, level=1)  # 逆小波变换（IDWT）
#
#         # 卷积层，conv1和conv2用来提取特征
#         self.conv1 = nn.Conv2d(dim * 4, dim * 6, 1)  # 卷积1：从小波变换结果的4个分量提取特征
#         self.conv2 = nn.Conv2d(dim * 6, dim * 6, 7, padding=3, groups=dim * 6)  # 卷积2：深度可分离卷积
#         self.act = nn.GELU()  # 激活函数
#         self.conv3 = nn.Conv2d(dim * 6, dim * 4, 1)  # 卷积3：将通道数压缩回原始数量
#
#         # 是否使用空间注意力和通道注意力
#         self.use_sa = use_sa
#         self.use_ca = use_ca
#
#         if self.use_sa:
#             # 如果启用空间注意力，定义水平和垂直方向的空间注意力模块
#             self.sa_h = nn.Sequential(
#                 nn.PixelShuffle(2),  # 上采样
#                 nn.Conv2d(dim // 4, 1, kernel_size=1, padding=0, stride=1, bias=True)  # 输出通道1
#             )
#             self.sa_v = nn.Sequential(
#                 nn.PixelShuffle(2),
#                 nn.Conv2d(dim // 4, 1, kernel_size=1, padding=0, stride=1, bias=True)
#             )
#
#         if self.use_ca:
#             # 如果启用通道注意力，定义水平和垂直方向的通道注意力模块
#             self.ca_h = nn.Sequential(
#                 nn.AdaptiveAvgPool2d(1),  # 全局池化
#                 nn.Conv2d(dim, dim, 1, padding=0, stride=1, groups=1, bias=True),  # 1x1卷积
#             )
#             self.ca_v = nn.Sequential(
#                 nn.AdaptiveAvgPool2d(1),
#                 nn.Conv2d(dim, dim, 1, padding=0, stride=1, groups=1, bias=True)
#             )
#             self.shuffle = ShuffleBlock(2)  # 用于通道重排的ShuffleBlock
#
#     def forward(self, x):
#         # 获取输入张量的形状
#         _, _, H, W = x.shape
#
#         # 执行小波分解，得到低频和高频分量
#         ya, (yh, yv, yd) = self.wavedec(x)
#         dec_x = torch.cat([ya, yh, yv, yd], dim=1)  # 将四个分量拼接起来
#
#         # 通过卷积网络进行特征提取
#         x = self.conv1(dec_x)
#         x = self.conv2(x)
#         x = self.act(x)
#         x = self.conv3(x)
#
#         # 将输出分成四个部分
#         ya, yh, yv, yd = torch.chunk(x, 4, dim=1)
#
#         # 执行小波重建
#         y = self.waverec([ya, (yh, yv, yd)], None)
#
#         # 如果启用空间注意力，进行加权
#         if self.use_sa:
#             sa_yh = self.sa_h(yh)
#             sa_yv = self.sa_v(yv)
#             y = y * (sa_yv + sa_yh)  # 将加权后的特征与输出相乘
#
#         # 如果启用通道注意力，进行加权
#         if self.use_ca:
#             # 通过上采样恢复较小的特征图
#             yh = torch.nn.functional.interpolate(yh, scale_factor=2, mode='area')
#             yv = torch.nn.functional.interpolate(yv, scale_factor=2, mode='area')
#
#             # 计算通道注意力
#             ca_yh = self.ca_h(yh)
#             ca_yv = self.ca_v(yv)
#             ca = self.shuffle(torch.cat([ca_yv, ca_yh], 1))  # 通道重排
#             ca_1, ca_2 = ca.chunk(2, dim=1)  # 分割成两个部分
#             ca = ca_1 * ca_2  # gated channel attention
#             y = y * ca  # 将加权后的特征与输出相乘
#
#         return y

class LWN(nn.Module):
    def __init__(self, dim, wavelet='haar', initialize=True, head=4, drop_rate=0., use_ca=False, use_sa=False):
        super(LWN, self).__init__()
        self.dim = dim
        self.wavelet = _as_wavelet(wavelet)

        # 获取小波滤波器
        dec_lo, dec_hi, rec_lo, rec_hi = get_filter_tensors(wavelet, flip=True)

        if initialize:
            self.dec_lo = nn.Parameter(dec_lo, requires_grad=True)
            self.dec_hi = nn.Parameter(dec_hi, requires_grad=True)
            self.rec_lo = nn.Parameter(rec_lo.flip(-1), requires_grad=True)
            self.rec_hi = nn.Parameter(rec_hi.flip(-1), requires_grad=True)
        else:
            self.dec_lo = nn.Parameter(torch.rand_like(dec_lo) * 2 - 1, requires_grad=True)
            self.dec_hi = nn.Parameter(torch.rand_like(dec_hi) * 2 - 1, requires_grad=True)
            self.rec_lo = nn.Parameter(torch.rand_like(rec_lo) * 2 - 1, requires_grad=True)
            self.rec_hi = nn.Parameter(torch.rand_like(rec_hi) * 2 - 1, requires_grad=True)

        # 定义DWT和IDWT模块
        self.wavedec = DWT(self.dec_lo, self.dec_hi, wavelet=wavelet, level=1)
        self.waverec = IDWT(self.rec_lo, self.rec_hi, wavelet=wavelet, level=1)

        # 卷积层
        self.conv1 = nn.Conv2d(dim * 4, dim * 6, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(dim * 6, dim * 6, kernel_size=3, padding=1, groups=dim * 6)
        self.act = nn.GELU()
        self.conv3 = nn.Conv2d(dim * 6, dim * 4, kernel_size=3, padding=1)

        # 是否使用空间注意力和通道注意力
        self.use_sa = use_sa
        self.use_ca = use_ca

        if self.use_sa:
            self.sa_h = nn.Sequential(
                nn.PixelShuffle(2),
                nn.Conv2d(dim // 4, 1, kernel_size=1, padding=0, stride=1, bias=True)
            )
            self.sa_v = nn.Sequential(
                nn.PixelShuffle(2),
                nn.Conv2d(dim // 4, 1, kernel_size=1, padding=0, stride=1, bias=True)
            )

        if self.use_ca:
            self.ca_h = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(dim, dim, 1, padding=0, stride=1, groups=1, bias=True),
            )
            self.ca_v = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(dim, dim, 1, padding=0, stride=1, groups=1, bias=True)
            )
            self.shuffle = ShuffleBlock(2)

    def forward(self, x):
        _, _, H, W = x.shape

        # 执行小波分解
        ya, (yh, yv, yd) = self.wavedec(x)
        dec_x = torch.cat([ya, yh, yv, yd], dim=1)

        # 通过卷积网络进行特征提取
        x = self.conv1(dec_x)
        x = self.conv2(x)
        x = self.act(x)
        x = self.conv3(x)

        # 将输出分成四个部分
        ya, yh, yv, yd = torch.chunk(x, 4, dim=1)

        # 执行小波重建
        y = self.waverec([ya, (yh, yv, yd)], None)

        # 如果形状不一致，调整输出形状
        if y.shape[2:] != (H, W):
            y = torch.nn.functional.interpolate(y, size=(H, W), mode='bilinear', align_corners=False)

        return y

    def get_wavelet_loss(self):
        # 返回小波重建损失
        return self.perfect_reconstruction_loss()[0] + self.alias_cancellation_loss()[0]

    def perfect_reconstruction_loss(self):
        """
        完美重建损失：确保小波分解和重建过程能够完美重建原始信号。
        理论上，滤波器应该满足P(z) + P(-z) = 2的条件。这里采用软约束。
        """
        # 计算P(z)的多项式乘积
        pad = self.dec_lo.shape[-1] - 1
        p_lo = F.conv1d(
            self.dec_lo.flip(-1).unsqueeze(0),
            self.rec_lo.flip(-1).unsqueeze(0),
            padding=pad)
        pad = self.dec_hi.shape[-1] - 1
        p_hi = F.conv1d(
            self.dec_hi.flip(-1).unsqueeze(0),
            self.rec_hi.flip(-1).unsqueeze(0),
            padding=pad)

        p_test = p_lo + p_hi

        two_at_power_zero = torch.zeros(p_test.shape, device=p_test.device,
                                        dtype=p_test.dtype)
        two_at_power_zero[..., p_test.shape[-1] // 2] = 2
        # 计算误差的平方
        errs = (p_test - two_at_power_zero) * (p_test - two_at_power_zero)
        return torch.sum(errs), p_test, two_at_power_zero

    def alias_cancellation_loss(self):
        """
        alias cancellation损失：确保小波滤波器满足F0(z)H0(-z) + F1(z)H1(-z) = 0的条件
        """
        m1 = torch.tensor([-1], device=self.dec_lo.device, dtype=self.dec_lo.dtype)
        length = self.dec_lo.shape[-1]
        mask = torch.tensor([torch.pow(m1, n) for n in range(length)][::-1],
                            device=self.dec_lo.device, dtype=self.dec_lo.dtype)
        # 计算多项式乘积
        pad = self.dec_lo.shape[-1] - 1
        p_lo = torch.nn.functional.conv1d(
            self.dec_lo.flip(-1).unsqueeze(0) * mask,
            self.rec_lo.flip(-1).unsqueeze(0),
            padding=pad)

        pad = self.dec_hi.shape[-1] - 1
        p_hi = torch.nn.functional.conv1d(
            self.dec_hi.flip(-1).unsqueeze(0) * mask,
            self.rec_hi.flip(-1).unsqueeze(0),
            padding=pad)

        p_test = p_lo + p_hi
        zeros = torch.zeros(p_test.shape, device=p_test.device,
                            dtype=p_test.dtype)
        errs = (p_test - zeros) * (p_test - zeros)
        return torch.sum(errs), p_test, zeros


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p

class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))

# class Bottleneck_LWN(nn.Module):
#     """Standard bottleneck."""
#
#     def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
#         """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
#         super().__init__()
#         c_ = int(c2 * e)  # hidden channels
#         self.cv1 = Conv(c1, c_, k[0], 1)
#         self.cv2 = Conv(c_, c2, k[1], 1, g=g)
#         self.cv3 = LWN(c2)
#         self.add = shortcut and c1 == c2
#
#
#     def forward(self, x):
#         """Applies the YOLO FPN to input data."""
#         return x + self.cv3(self.cv2(self.cv1(x))) if self.add else self.cv3(self.cv2(self.cv1(x)))

class Bottleneck_LWN(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.cv3 = LWN(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        identity = x
        out = self.cv1(x)
        out = self.cv2(out)
        out = self.cv3(out)

        # 如果形状不一致，调整 out 的形状
        if out.shape != identity.shape:
            out = torch.nn.functional.interpolate(out, size=identity.shape[2:], mode='bilinear', align_corners=False)

        return identity + out if self.add else out

class C2f_LWN(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(
            Bottleneck_LWN(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))