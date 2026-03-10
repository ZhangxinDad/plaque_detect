# -*- coding: utf-8 -*-
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
from functools import partial
from pathlib import Path
import urllib.request
import torch
from torch import nn

from .modeling import (
    ImageEncoderViT,
    MaskDecoder,
    PromptEncoder,
    Sam,
    TwoWayTransformer,
)


def build_sam_vit_h(checkpoint=None):
    return _build_sam(
        encoder_embed_dim=1280,
        encoder_depth=32,
        encoder_num_heads=16,
        encoder_global_attn_indexes=[7, 15, 23, 31],
        checkpoint=checkpoint,
        ########## 新增/修改开始：传递U-Net模式所需的参数 ##########
        output_indices=[7, 15, 23, 31],
        ########## 新增/修改结束 ##########
    )


build_sam = build_sam_vit_h


def build_sam_vit_l(checkpoint=None):
    return _build_sam(
        encoder_embed_dim=1024,
        encoder_depth=24,
        encoder_num_heads=16,
        encoder_global_attn_indexes=[5, 11, 17, 23],
        checkpoint=checkpoint,
        ########## 新增/修改开始：传递U-Net模式所需的参数 ##########
        output_indices=[5, 11, 17, 23],
        ########## 新增/修改结束 ##########
    )


def build_sam_vit_b(checkpoint=None):
    return _build_sam(
        encoder_embed_dim=768,
        encoder_depth=12,
        encoder_num_heads=12,
        encoder_global_attn_indexes=[2, 5, 8, 11],
        checkpoint=checkpoint,
        ########## 新增/修改开始：传递U-Net模式所需的参数 ##########
        output_indices=[5, 11, 17, 23],
        ########## 新增/修改结束 ##########
    )


sam_model_registry = {
    "default": build_sam_vit_h,
    "vit_h": build_sam_vit_h,
    "vit_l": build_sam_vit_l,
    "vit_b": build_sam_vit_b,
}


def _build_sam(
    encoder_embed_dim,
    encoder_depth,
    encoder_num_heads,
    encoder_global_attn_indexes,
    ########## 新增/修改开始：传递U-Net模式所需的参数 ##########
    output_indices,
    ########## 新增/修改结束 ##########
    checkpoint=None,
):
    prompt_embed_dim = 256
    image_size = 1024
    vit_patch_size = 16
    image_embedding_size = image_size // vit_patch_size
    sam = Sam(
        image_encoder=ImageEncoderViT(
            depth=encoder_depth,
            embed_dim=encoder_embed_dim,
            img_size=image_size,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=encoder_num_heads,
            patch_size=vit_patch_size,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=encoder_global_attn_indexes,
            window_size=14,
            out_chans=prompt_embed_dim,
            ########## 新增/修改开始：显式激活U-Net模式 ##########
            unet_mode=True,
            output_indices=output_indices,
            ########## 新增/修改结束 ##########

        ),
        prompt_encoder=PromptEncoder(
            embed_dim=prompt_embed_dim,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(image_size, image_size),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            # 配合单个mask decoder输出，把这里修改了，原来的多个mask decoder输出需要这句代码
            # num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=prompt_embed_dim,
                mlp_dim=2048,
                # 这里原来是 8，后来改成了 16
                # num_heads=8,
                num_heads=16,
            ),
            transformer_dim=prompt_embed_dim,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
            ########## 新增/修改开始：显式激活U-Net模式 ##########
            unet_mode=True,
            encoder_embed_dim=encoder_embed_dim,
            ########## 新增/修改结束 ##########

        ),
        pixel_mean=[123.675, 116.28, 103.53],
        pixel_std=[58.395, 57.12, 57.375],
    )
    sam.eval()
    checkpoint = Path(checkpoint)
    if checkpoint.name == "sam_vit_b_01ec64.pth" and not checkpoint.exists():
        cmd = input("Download sam_vit_b_01ec64.pth from facebook AI? [y]/n: ")
        if len(cmd) == 0 or cmd.lower() == "y":
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            print("Downloading SAM ViT-B checkpoint...")
            urllib.request.urlretrieve(
                "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
                checkpoint,
            )
            print(checkpoint.name, " is downloaded!")
    elif checkpoint.name == "sam_vit_h_4b8939.pth" and not checkpoint.exists():
        cmd = input("Download sam_vit_h_4b8939.pth from facebook AI? [y]/n: ")
        if len(cmd) == 0 or cmd.lower() == "y":
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            print("Downloading SAM ViT-H checkpoint...")
            urllib.request.urlretrieve(
                "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
                checkpoint,
            )
            print(checkpoint.name, " is downloaded!")
    elif checkpoint.name == "sam_vit_l_0b3195.pth" and not checkpoint.exists():
        cmd = input("Download sam_vit_l_0b3195.pth from facebook AI? [y]/n: ")
        if len(cmd) == 0 or cmd.lower() == "y":
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            print("Downloading SAM ViT-L checkpoint...")
            urllib.request.urlretrieve(
                "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
                checkpoint,
            )
            print(checkpoint.name, " is downloaded!")

    # 不包含unet的代码
    # if checkpoint is not None:
    #     with open(checkpoint, "rb") as f:
    #         state_dict = torch.load(f, map_location=torch.device('cpu'))
    #     # sam.load_state_dict(state_dict)
    #     # 这里权重中缺少适配器层的键所以添加
    #     sam.load_state_dict(state_dict, strict=False)

    ########## unet使用的代码，修改开始：在加载权重前，剔除不匹配的解码器权重 ##########
    if checkpoint is not None:
        with open(checkpoint, "rb") as f:
            # 加上 weights_only=True 是更安全的做法
            state_dict = torch.load(f, map_location='cpu')

        # 创建一个新的 state_dict，只包含我们需要的权重
        filtered_state_dict = {}
        for k, v in state_dict.items():
            # 只要不是 mask_decoder 的权重，就保留下来
            if not k.startswith('mask_decoder.'):
                filtered_state_dict[k] = v
        # 使用过滤后的 state_dict 进行加载
        sam.load_state_dict(filtered_state_dict, strict=False)
    ########## 修改结束 ##########


    return sam


# # -*- coding: utf-8 -*-
# # Copyright (c) Meta Platforms, Inc. and affiliates.
# # All rights reserved.
#
# # This source code is licensed under the license found in the
# # LICENSE file in the root directory of this source tree.
#
# import argparse
# from functools import partial
# from pathlib import Path
# import urllib.request
# import torch
#
# from .modeling import (
#     ImageEncoderViT,
#     MaskDecoder,
#     PromptEncoder,
#     Sam,
#     TwoWayTransformer,
# )
#
# # 假设这是你的命令行参数解析
# def parse_args():
#     parser = argparse.ArgumentParser(description="SAM Model Arguments")
#     # 添加你的参数
#     parser.add_argument('--some_param', type=int, default=42, help="Some parameter")  # 示例参数
#     return parser.parse_args()
#
# # build_sam = build_sam_vit_h
#
# def build_sam_vit_h(args, checkpoint=None):  # 添加 args 作为参数
#     return _build_sam(
#         args,  # 传递 args
#         encoder_embed_dim=1280,
#         encoder_depth=32,
#         encoder_num_heads=16,
#         encoder_global_attn_indexes=[7, 15, 23, 31],
#         checkpoint=checkpoint,
#     )
#
# def build_sam_vit_l(args, checkpoint=None):  # 添加 args 作为参数
#     return _build_sam(
#         args,  # 传递 args
#         encoder_embed_dim=1024,
#         encoder_depth=24,
#         encoder_num_heads=16,
#         encoder_global_attn_indexes=[5, 11, 17, 23],
#         checkpoint=checkpoint,
#     )
#
# def build_sam_vit_b(args, checkpoint=None):  # 添加 args 作为参数
#     return _build_sam(
#         args,  # 传递 args
#         encoder_embed_dim=768,
#         encoder_depth=12,
#         encoder_num_heads=12,
#         encoder_global_attn_indexes=[2, 5, 8, 11],
#         checkpoint=checkpoint,
#     )
#
# sam_model_registry = {
#     "default": build_sam_vit_h,
#     "vit_h": build_sam_vit_h,
#     "vit_l": build_sam_vit_l,
#     "vit_b": build_sam_vit_b,
# }
#
# # 修改 _build_sam，确保它接收 args 参数
# def _build_sam(
#     args,  # 添加 args
#     encoder_embed_dim,
#     encoder_depth,
#     encoder_num_heads,
#     encoder_global_attn_indexes,
#     checkpoint=None,
# ):
#     prompt_embed_dim = 256
#     image_size = 1024
#     vit_patch_size = 16
#     image_embedding_size = image_size // vit_patch_size
#     sam = Sam(
#         image_encoder=ImageEncoderViT(
#             args=args,  # 传递 args
#             depth=encoder_depth,
#             embed_dim=encoder_embed_dim,
#             img_size=image_size,
#             mlp_ratio=4,
#             norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
#             num_heads=encoder_num_heads,
#             patch_size=vit_patch_size,
#             qkv_bias=True,
#             use_rel_pos=True,
#             global_attn_indexes=encoder_global_attn_indexes,
#             window_size=14,
#             out_chans=prompt_embed_dim,
#         ),
#         prompt_encoder=PromptEncoder(
#             embed_dim=prompt_embed_dim,
#             image_embedding_size=(image_embedding_size, image_embedding_size),
#             input_image_size=(image_size, image_size),
#             mask_in_chans=16,
#         ),
#         mask_decoder=MaskDecoder(
#             num_multimask_outputs=3,
#             transformer=TwoWayTransformer(
#                 depth=2,
#                 embedding_dim=prompt_embed_dim,
#                 mlp_dim=2048,
#                 num_heads=8,
#             ),
#             transformer_dim=prompt_embed_dim,
#             iou_head_depth=3,
#             iou_head_hidden_dim=256,
#         ),
#         pixel_mean=[123.675, 116.28, 103.53],
#         pixel_std=[58.395, 57.12, 57.375],
#     )
#     sam.eval()
#
#     checkpoint = Path(checkpoint)
#     if checkpoint.name == "sam_vit_b_01ec64.pth" and not checkpoint.exists():
#         cmd = input("Download sam_vit_b_01ec64.pth from facebook AI? [y]/n: ")
#         if len(cmd) == 0 or cmd.lower() == "y":
#             checkpoint.parent.mkdir(parents=True, exist_ok=True)
#             print("Downloading SAM ViT-B checkpoint...")
#             urllib.request.urlretrieve(
#                 "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
#                 checkpoint,
#             )
#             print(checkpoint.name, " is downloaded!")
#     elif checkpoint.name == "sam_vit_h_4b8939.pth" and not checkpoint.exists():
#         cmd = input("Download sam_vit_h_4b8939.pth from facebook AI? [y]/n: ")
#         if len(cmd) == 0 or cmd.lower() == "y":
#             checkpoint.parent.mkdir(parents=True, exist_ok=True)
#             print("Downloading SAM ViT-H checkpoint...")
#             urllib.request.urlretrieve(
#                 "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
#                 checkpoint,
#             )
#             print(checkpoint.name, " is downloaded!")
#     elif checkpoint.name == "sam_vit_l_0b3195.pth" and not checkpoint.exists():
#         cmd = input("Download sam_vit_l_0b3195.pth from facebook AI? [y]/n: ")
#         if len(cmd) == 0 or cmd.lower() == "y":
#             checkpoint.parent.mkdir(parents=True, exist_ok=True)
#             print("Downloading SAM ViT-L checkpoint...")
#             urllib.request.urlretrieve(
#                 "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
#                 checkpoint,
#             )
#             print(checkpoint.name, " is downloaded!")
#
#     if checkpoint is not None:
#         with open(checkpoint, "rb") as f:
#             state_dict = torch.load(f, map_location=torch.device('cpu'))
#         sam.load_state_dict(state_dict, strict=False)
#     return sam
