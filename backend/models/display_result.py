# # 这段代码可以正常显示，但是叠加显示的时候对原始图像有滤镜
# import os
# import matplotlib.pyplot as plt
# from skimage import io
#
# def extract_number(filename):
#     """从文件名中提取数字部分"""
#     if filename.startswith("seg_"):
#         return int(filename.split("_")[1])
#     else:
#         return int(filename.split(".")[0])
#
# def display_segmentations(original_folder, segmentation_folders, display_all=False, start_from_number=None):
#     """
#     显示原始图像及多个分割结果
#
#     参数：
#     original_folder: 原始图像文件夹路径
#     segmentation_folders: 分割结果文件夹路径列表
#     display_all: 是否同时显示所有分割结果（默认逐个显示）
#     start_from_number: 从指定数字的图片开始显示（例如88表示从88.png开始）
#     """
#     # 获取排序后的原始文件列表
#     original_files = sorted(
#         [f for f in os.listdir(original_folder) if f.endswith(".png")],
#         key=extract_number
#     )
#
#     # 处理起始文件设置
#     if start_from_number is not None:
#         target_file = f"{start_from_number}.png"
#         if target_file in original_files:
#             start_index = original_files.index(target_file)
#             original_files = original_files[start_index:]
#             print(f"从 {target_file} 开始显示...")
#         else:
#             print(f"警告：未找到起始文件 {target_file}，将从第一个文件开始显示。")
#
#     # 为每个分割文件夹创建文件映射
#     seg_maps = {}
#     for seg_folder in segmentation_folders:
#         seg_files = sorted(
#             [f for f in os.listdir(seg_folder) if f.endswith(".png")],
#             key=extract_number
#         )
#
#         seg_map = {}
#         for seg_file in seg_files:
#             original_name = seg_file[4:].split("_")[0] + ".png" if seg_file.startswith("seg_") else seg_file
#             if original_name not in seg_map:
#                 seg_map[original_name] = []
#             seg_map[original_name].append(seg_file)
#
#         # 使用文件夹名称作为键
#         folder_name = os.path.basename(seg_folder)
#         seg_maps[folder_name] = seg_map
#
#     # 遍历所有原始文件
#     for orig_file in original_files:
#         # 收集所有分割结果
#         all_seg_files = []
#         for folder_name, seg_map in seg_maps.items():
#             if orig_file in seg_map:
#                 all_seg_files.extend([(folder_name, f) for f in seg_map[orig_file]])
#
#         if not all_seg_files:
#             print(f"没有找到 {orig_file} 的分割结果，跳过")
#             continue
#
#         # 加载原始图像
#         orig_path = os.path.join(original_folder, orig_file)
#         orig_img = io.imread(orig_path)
#
#         # 显示模式选择
#         if display_all:
#             # 同时显示所有分割结果
#             fig, axes = plt.subplots(1, len(all_seg_files) + 1, figsize=(4 * (len(all_seg_files) + 1), 4))
#             axes[0].imshow(orig_img)
#             axes[0].set_title(f"Original\n{orig_file}")
#             axes[0].axis('off')
#
#             for idx, (folder_name, seg_file) in enumerate(all_seg_files, 1):
#                 # 获取当前分割结果的完整路径
#                 seg_path = os.path.join(
#                     [s for s in segmentation_folders if folder_name in os.path.basename(s)][0],
#                     seg_file
#                 )
#                 seg_img = io.imread(seg_path)
#
#                 # 显示分割结果，并在标题中标注来源文件夹和位置
#                 title = f"{folder_name} (Pos {chr(64 + idx)})\n{seg_file}"  # 使用 A, B, C... 表示位置
#                 axes[idx].imshow(orig_img)
#                 axes[idx].imshow(seg_img, alpha=0.5, cmap="jet")
#                 axes[idx].set_title(title)
#                 axes[idx].axis('off')
#
#             plt.tight_layout()
#             plt.show()
#         else:
#             # 逐个显示分割结果
#             for folder_name, seg_file in all_seg_files:
#                 fig, axes = plt.subplots(1, 4, figsize=(12, 6))
#
#                 # 原始图像
#                 axes[0].imshow(orig_img)
#                 axes[0].set_title(f"Original\n{orig_file}")
#                 axes[0].axis('off')
#
#                 # 分割结果
#                 seg_path = os.path.join(
#                     [s for s in segmentation_folders if folder_name in os.path.basename(s)][0],
#                     seg_file
#                 )
#                 seg_img = io.imread(seg_path)
#
#                 # 显示分割结果，并在标题中标注来源文件夹和位置
#                 title = f"{folder_name} (Right)\n{seg_file}"  # 右侧显示
#                 axes[1].imshow(orig_img)
#                 axes[1].imshow(seg_img, alpha=0.5, cmap="jet")
#                 axes[1].set_title(title)
#                 axes[1].axis('off')
#
#                 plt.tight_layout()
#                 plt.show()
#
# if __name__ == "__main__":
#     # original_folder = r"F:\BeeViewer\MedSAM_dataset\MedSAM_img"
#     # original_folder = r"C:\Users\18324\Desktop\Cerebrovascular_plaque_segmentation\合并斑块分割结果\WangChunXia_合并斑块分割结果\WangChunXia_斑块局部切片"
#     # original_folder = r"C:\Users\18324\Desktop\Cerebrovascular_plaque_segmentation\合并斑块分割结果\JiaoLiJun_合并斑块分割结果\JiaoLiJun_斑块局部切片"
#     original_folder = r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\test"
#     # original_folder = r"C:\Users\18324\Desktop\1"
#     seg_folders = [
#         # r"F:\BeeViewer\MedSAM_dataset\MedSAM_gt",
#         # r"C:\Users\18324\Desktop\1_a6000",
#         # r"C:\Users\18324\Desktop\r=128",
#         # r"C:\Users\18324\Desktop\Cerebrovascular_plaque_segmentation\合并斑块分割结果\WangChunXia_合并斑块分割结果\WangChunXia_血管壁局部分割结果切片",
#         # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\result_r=128",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\result_1_a6000",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\result_r=64",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\result_r=128",
#         # r"F:\BeeViewer\MedSAM_dataset\484_gt_result",
#         # r"F:\BeeViewer\MedSAM_dataset\No5",
#         # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\result_1_a6000",
#         # r"F:\BeeViewer\MedSAM_dataset\以medsam的权重为预训练模型\seg_results_LoRA(r=16)(qkv分支)(lora添加残差链接)+提升预测头+修改损失函数(TVloss)+只使用边界框提示",
#         # r"F:\BeeViewer\MedSAM_dataset\unet_dataset\train\mask",
#     ]
#
#     display_segmentations(original_folder, seg_folders, display_all=True, start_from_number=1)

# 这个代码overlap为红色，无滤镜，但是所有图片显示在一行
# import os
# import numpy as np
# import matplotlib.pyplot as plt
# from skimage import io
#
# def extract_number(filename):
#     """从文件名中提取数字部分"""
#     if filename.startswith("seg_"):
#         return int(filename.split("_")[1])
#     else:
#         return int(filename.split(".")[0])
#
# def display_segmentations(original_folder, segmentation_folders, display_all=False, start_from_number=None):
#     """
#     显示原始图像及多个分割结果
#
#     参数：
#     original_folder: 原始图像文件夹路径
#     segmentation_folders: 分割结果文件夹路径列表
#     display_all: 是否同时显示所有分割结果（默认逐个显示）
#     start_from_number: 从指定数字的图片开始显示（例如88表示从88.png开始）
#     """
#     # 获取排序后的原始文件列表
#     original_files = sorted(
#         [f for f in os.listdir(original_folder) if f.endswith(".png")],
#         key=extract_number
#     )
#
#     # 处理起始文件设置
#     if start_from_number is not None:
#         target_file = f"{start_from_number}.png"
#         if target_file in original_files:
#             start_index = original_files.index(target_file)
#             original_files = original_files[start_index:]
#             print(f"从 {target_file} 开始显示...")
#         else:
#             print(f"警告：未找到起始文件 {target_file}，将从第一个文件开始显示。")
#
#     # 为每个分割文件夹创建文件映射
#     seg_maps = {}
#     for seg_folder in segmentation_folders:
#         seg_files = sorted(
#             [f for f in os.listdir(seg_folder) if f.endswith(".png")],
#             key=extract_number
#         )
#
#         seg_map = {}
#         for seg_file in seg_files:
#             original_name = seg_file[4:].split("_")[0] + ".png" if seg_file.startswith("seg_") else seg_file
#             if original_name not in seg_map:
#                 seg_map[original_name] = []
#             seg_map[original_name].append(seg_file)
#
#         # 使用文件夹名称作为键
#         folder_name = os.path.basename(seg_folder)
#         seg_maps[folder_name] = seg_map
#
#     # 遍历所有原始文件
#     for orig_file in original_files:
#         # 收集所有分割结果
#         all_seg_files = []
#         for folder_name, seg_map in seg_maps.items():
#             if orig_file in seg_map:
#                 all_seg_files.extend([(folder_name, f) for f in seg_map[orig_file]])
#
#         if not all_seg_files:
#             print(f"没有找到 {orig_file} 的分割结果，跳过")
#             continue
#
#         # 加载原始图像
#         orig_path = os.path.join(original_folder, orig_file)
#         orig_img = io.imread(orig_path)
#
#         # 显示模式选择
#         if display_all:
#             # 同时显示所有分割结果
#             fig, axes = plt.subplots(1, len(all_seg_files) + 1, figsize=(4 * (len(all_seg_files) + 1), 4))
#             axes[0].imshow(orig_img, cmap='gray' if len(orig_img.shape) == 2 else None)
#             axes[0].set_title(f"Original\n{orig_file}")
#             axes[0].axis('off')
#
#             for idx, (folder_name, seg_file) in enumerate(all_seg_files, 1):
#                 # 获取当前分割结果的完整路径
#                 seg_path = os.path.join(
#                     [s for s in segmentation_folders if folder_name in os.path.basename(s)][0],
#                     seg_file
#                 )
#                 seg_img = io.imread(seg_path)
#
#                 # 处理分割图像为二值并创建红色覆盖层
#                 if len(seg_img.shape) == 3:
#                     seg_img = seg_img[:, :, 0]  # 取第一个通道
#                 seg_binary = (seg_img > 0).astype(int)
#                 overlay = np.zeros((seg_binary.shape[0], seg_binary.shape[1], 4))
#                 overlay[seg_binary > 0] = [1, 0, 0, 1]  # 红色，不透明
#
#                 # 显示分割结果
#                 axes[idx].imshow(orig_img, cmap='gray' if len(orig_img.shape) == 2 else None)
#                 axes[idx].imshow(overlay)
#                 axes[idx].set_title(f"{folder_name} (Pos {chr(64 + idx)})\n{seg_file}")
#                 axes[idx].axis('off')
#
#             plt.tight_layout()
#             plt.show()
#         else:
#             # 逐个显示分割结果
#             for folder_name, seg_file in all_seg_files:
#                 fig, axes = plt.subplots(1, 2, figsize=(6, 3))  # 调整为两列显示
#
#                 # 原始图像
#                 axes[0].imshow(orig_img, cmap='gray' if len(orig_img.shape) == 2 else None)
#                 axes[0].set_title(f"Original\n{orig_file}")
#                 axes[0].axis('off')
#
#                 # 分割结果
#                 seg_path = os.path.join(
#                     [s for s in segmentation_folders if folder_name in os.path.basename(s)][0],
#                     seg_file
#                 )
#                 seg_img = io.imread(seg_path)
#
#                 # 处理分割图像为二值并创建红色覆盖层
#                 if len(seg_img.shape) == 3:
#                     seg_img = seg_img[:, :, 0]  # 取第一个通道
#                 seg_binary = (seg_img > 0).astype(int)
#                 overlay = np.zeros((seg_binary.shape[0], seg_binary.shape[1], 4))
#                 overlay[seg_binary > 0] = [1, 0, 0, 1]  # 红色，不透明
#
#                 # 显示分割结果
#                 axes[1].imshow(orig_img, cmap='gray' if len(orig_img.shape) == 2 else None)
#                 axes[1].imshow(overlay)
#                 axes[1].set_title(f"{folder_name}\n{seg_file}")
#                 axes[1].axis('off')
#
#                 plt.tight_layout()
#                 plt.show()
#
# if __name__ == "__main__":
#     original_folder = r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\test"
#     # original_folder = r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\result_gt_备份"
#     # original_folder = r"C:\Users\18324\Desktop\gt需要修改的图片"
#     seg_folders = [
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\result_gt",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\消融实验结果\1_a6000",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\UNet",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\nnUNet",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Attention-Unet",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Swin-UNet",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SwinUNETR",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\nnFormer",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SAM_baseline",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\MedSAM_baseline",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SAM-Med2D",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\LiteMedSAM",
#     ]
#
#     # 显示所有分割结果（同时显示）
#     display_segmentations(original_folder, seg_folders, display_all=True, start_from_number=1)

# 多行显示，但是没有显示评价指标
# import os
# import numpy as np
# import matplotlib.pyplot as plt
# from skimage import io
#
#
# def extract_number(filename):
#     """从文件名中提取数字部分"""
#     if filename.startswith("seg_"):
#         return int(filename.split("_")[1])
#     else:
#         return int(filename.split(".")[0])
#
#
# def display_segmentations(original_folder, segmentation_folders, display_all=False, start_from_number=None):
#     """
#     显示原始图像及多个分割结果（优化多行显示版）
#     """
#     # 获取排序后的原始文件列表
#     original_files = sorted(
#         [f for f in os.listdir(original_folder) if f.endswith(".png")],
#         key=extract_number
#     )
#
#     # 处理起始文件设置
#     if start_from_number is not None:
#         target_file = f"{start_from_number}.png"
#         if target_file in original_files:
#             start_index = original_files.index(target_file)
#             original_files = original_files[start_index:]
#             print(f"从 {target_file} 开始显示...")
#         else:
#             print(f"警告：未找到起始文件 {target_file}，将从第一个文件开始显示。")
#
#     # 为每个分割文件夹创建文件映射
#     seg_maps = {}
#     for seg_folder in segmentation_folders:
#         seg_files = sorted(
#             [f for f in os.listdir(seg_folder) if f.endswith(".png")],
#             key=extract_number
#         )
#
#         seg_map = {}
#         for seg_file in seg_files:
#             original_name = seg_file[4:].split("_")[0] + ".png" if seg_file.startswith("seg_") else seg_file
#             if original_name not in seg_map:
#                 seg_map[original_name] = []
#             seg_map[original_name].append(seg_file)
#
#         # 使用文件夹名称作为键
#         folder_name = os.path.basename(seg_folder)
#         seg_maps[folder_name] = seg_map
#
#     # 遍历所有原始文件
#     for orig_file in original_files:
#         # 收集所有分割结果
#         all_seg_files = []
#         for folder_name, seg_map in seg_maps.items():
#             if orig_file in seg_map:
#                 all_seg_files.extend([(folder_name, f) for f in seg_map[orig_file]])
#
#         if not all_seg_files:
#             print(f"没有找到 {orig_file} 的分割结果，跳过")
#             continue
#
#         # 加载原始图像
#         orig_path = os.path.join(original_folder, orig_file)
#         orig_img = io.imread(orig_path)
#
#         # 显示模式选择
#         if display_all:
#             # 计算显示布局
#             total_images = len(all_seg_files) + 1  # 原图 + 所有分割结果
#             max_cols = 5  # 每行最多显示3个子图
#             n_rows = (total_images + max_cols - 1) // max_cols  # 计算行数
#             n_cols = min(max_cols, total_images)  # 实际列数
#
#             # 创建多行布局
#             fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
#             axes = axes.ravel()  # 将多维数组转换为一维
#
#             # 显示原始图像（始终在左上角）
#             axes[0].imshow(orig_img, cmap='gray' if len(orig_img.shape) == 2 else None)
#             axes[0].set_title(f"Original\n{orig_file}")
#             axes[0].axis('off')
#
#             # 显示所有分割结果
#             for idx, (folder_name, seg_file) in enumerate(all_seg_files, 1):
#                 if idx >= len(axes):  # 防止索引超出范围
#                     break
#
#                 # 获取分割结果路径
#                 seg_path = os.path.join(
#                     [s for s in segmentation_folders if folder_name in os.path.basename(s)][0],
#                     seg_file
#                 )
#                 seg_img = io.imread(seg_path)
#
#                 # 处理分割图像
#                 if len(seg_img.shape) == 3:
#                     seg_img = seg_img[:, :, 0]
#                 seg_binary = (seg_img > 0).astype(int)
#                 overlay = np.zeros((seg_binary.shape[0], seg_binary.shape[1], 4))
#                 overlay[seg_binary > 0] = [1, 0, 0, 1]  # 红色不透明
#
#                 # 显示结果
#                 axes[idx].imshow(orig_img, cmap='gray' if len(orig_img.shape) == 2 else None)
#                 axes[idx].imshow(overlay)
#                 axes[idx].set_title(f"{folder_name}\n{seg_file}")
#                 axes[idx].axis('off')
#
#             # 隐藏多余的空子图
#             for j in range(total_images, len(axes)):
#                 axes[j].axis('off')
#
#             plt.tight_layout()
#             plt.show()
#         else:
#             # 逐个显示分割结果（保持原样）
#             for folder_name, seg_file in all_seg_files:
#                 fig, axes = plt.subplots(1, 2, figsize=(6, 3))
#                 axes[0].imshow(orig_img, cmap='gray' if len(orig_img.shape) == 2 else None)
#                 axes[0].set_title(f"Original\n{orig_file}")
#                 axes[0].axis('off')
#
#                 seg_path = os.path.join(
#                     [s for s in segmentation_folders if folder_name in os.path.basename(s)][0],
#                     seg_file
#                 )
#                 seg_img = io.imread(seg_path)
#
#                 if len(seg_img.shape) == 3:
#                     seg_img = seg_img[:, :, 0]
#                 seg_binary = (seg_img > 0).astype(int)
#                 overlay = np.zeros((seg_binary.shape[0], seg_binary.shape[1], 4))
#                 overlay[seg_binary > 0] = [1, 0, 0, 1]
#
#                 axes[1].imshow(orig_img, cmap='gray' if len(orig_img.shape) == 2 else None)
#                 axes[1].imshow(overlay)
#                 axes[1].set_title(f"{folder_name}\n{seg_file}")
#                 axes[1].axis('off')
#
#                 plt.tight_layout()
#                 plt.show()
#
#
# if __name__ == "__main__":
#     original_folder = r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\test"
#     seg_folders = [
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\result_gt",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\消融实验结果\1_a6000",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\UNet",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\nnUNet",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Attention-Unet",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Swin-UNet",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SwinUNETR",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\nnFormer",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SAM_baseline",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\MedSAM_baseline",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SAM-Med2D",
#         r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\LiteMedSAM",
#     ]
#
#     # 显示所有分割结果（多行显示）
#     display_segmentations(original_folder, seg_folders, display_all=True, start_from_number=1)


import os
import numpy as np
import matplotlib.pyplot as plt
from skimage import io
from scipy.ndimage import binary_dilation, distance_transform_edt

# 配置参数
PIXEL_SPACING = (0.1, 0.1)  # 单位：毫米/像素 (根据实际DICOM参数修改)
GT_PREFIX = "seg_"  # ground truth文件前缀


def extract_number(filename):
    """优化版数字提取，支持 seg_xxx_y.png 格式"""
    # 从类似 seg_123_0.png 的文件名中提取123
    parts = filename.split('_')
    if len(parts) >= 2 and parts[0] == 'seg':
        return int(parts[1]) if parts[1].isdigit() else 0
    # 从普通文件名如 123.png 提取
    return int(filename.split('.')[0]) if filename.split('.')[0].isdigit() else 0




def calculate_metrics(pred_mask, gt_mask):
    """增强鲁棒性的指标计算"""
    try:
        pred = (pred_mask > 0).astype(np.uint8)
        gt = (gt_mask > 0).astype(np.uint8)

        # 处理全零情况
        if np.all(pred == 0) and np.all(gt == 0):
            return 100.0, 100.0, 0.0, 100.0

        # 计算DSC
        intersection = np.logical_and(pred, gt)
        union = np.logical_or(pred, gt)
        dsc = (2.0 * np.sum(intersection)) / (np.sum(pred) + np.sum(gt) + 1e-7) * 100

        # 计算IoU
        iou = np.sum(intersection) / (np.sum(union) + 1e-7) * 100

        # 计算HD95
        if np.any(pred) and np.any(gt):
            pred_points = np.argwhere(pred)
            gt_points = np.argwhere(gt)
            distances = np.array([np.min(np.linalg.norm(p - gt_points, axis=1))
                                  for p in pred_points])
            hd95 = np.percentile(distances, 95) * PIXEL_SPACING[0]
        else:
            hd95 = 0.0

        return np.round([dsc, iou, hd95], 2)
    except Exception as e:
        print(f"指标计算错误: {str(e)}")
        return np.nan, np.nan, np.nan, np.nan


def display_segmentations(original_folder, segmentation_folders, display_all=False, start_from_number=None):
    # 初始化路径
    # gt_folder = next((f for f in segmentation_folders if "result_gt" in f.lower()), None)
    gt_folder = segmentation_folders[0]
    if not gt_folder:
        raise ValueError("必须包含result_gt文件夹")

    # 获取原始文件列表
    original_files = sorted(
        [f for f in os.listdir(original_folder) if f.endswith(".png")],
        key=lambda x: extract_number(x)
    )

    # 处理起始文件
    if start_from_number is not None:
        original_files = [f for f in original_files if extract_number(f) >= start_from_number]

    # 构建分割文件映射
    seg_maps = {}
    for seg_folder in segmentation_folders:
        seg_files = sorted(
            [f for f in os.listdir(seg_folder) if f.startswith(GT_PREFIX)],
            key=extract_number
        )
        folder_name = os.path.basename(seg_folder)
        seg_maps[folder_name] = {extract_number(f): f for f in seg_files}

    # 主处理循环
    for orig_file in original_files:
        orig_num = extract_number(orig_file)
        orig_path = os.path.join(original_folder, orig_file)

        # 加载原始图像
        try:
            orig_img = io.imread(orig_path)
        except Exception as e:
            print(f"无法加载原始图像: {orig_path} - {str(e)}")
            continue

        # 加载ground truth
        gt_file = f"{GT_PREFIX}{orig_num}_0.png"
        gt_path = os.path.join(gt_folder, gt_file)
        if not os.path.exists(gt_path):
            print(f"警告：未找到 {orig_num} 的ground truth: {gt_file}")
            continue

        try:
            gt_img = io.imread(gt_path)
            gt_mask = (gt_img[:, :, 0] if gt_img.ndim == 3 else gt_img) > 0
        except Exception as e:
            print(f"加载GT失败: {gt_path} - {str(e)}")
            continue

        # 收集所有分割结果
        all_segments = []
        for model_name, num_map in seg_maps.items():
            if orig_num in num_map:
                all_segments.append((model_name, num_map[orig_num]))

        if not all_segments:
            print(f"跳过 {orig_file}（无分割结果）")
            continue

        # 显示处理
        if display_all:
            # 动态布局
            total = len(all_segments) + 1  # 原图 + 分割结果
            cols = 5  # 每行最多显示5个子图
            rows = (total + cols - 1) // cols

            # 设置物理尺寸（3cm x 3cm）
            cm_to_inch = 1
            subplot_size = 3 * cm_to_inch
            fig_width = cols * subplot_size + 0.5
            fig_height = rows * subplot_size + 0.5

            fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height))
            axes = axes.ravel() if isinstance(axes, np.ndarray) else [axes]

            # 调整子图间距
            plt.subplots_adjust(
                left=0.05,
                right=0.95,
                bottom=0.05,
                top=0.90,
                wspace=0.05,  # 水平间距
                hspace=0.3  # 垂直间距
            )

            # 显示原始图像
            axes[0].imshow(orig_img, cmap='gray' if orig_img.ndim == 2 else None)
            axes[0].set_title(f"Original\n{orig_file}")
            axes[0].axis('off')

            # 处理每个分割结果
            metrics_summary = {}
            for idx, (model_name, seg_file) in enumerate(all_segments, 1):
                if idx >= len(axes):
                    break

                # 加载分割结果
                seg_path = os.path.join(
                    next(f for f in segmentation_folders if model_name in os.path.basename(f)),
                    seg_file
                )
                try:
                    seg_img = io.imread(seg_path)
                    pred_mask = (seg_img[:, :, 0] if seg_img.ndim == 3 else seg_img) > 0
                except Exception as e:
                    print(f"加载分割结果失败: {seg_path} - {str(e)}")
                    continue

                # 计算指标
                dsc, iou, hd95= calculate_metrics(pred_mask, gt_mask)
                metrics_summary[model_name] = (dsc, iou, hd95)

                # 创建覆盖层
                overlay = np.zeros((*pred_mask.shape, 4))
                overlay[pred_mask] = [1, 0, 0, 0.5]  # 红色半透明

                # 显示结果
                ax = axes[idx]
                ax.imshow(orig_img, cmap='gray' if orig_img.ndim == 2 else None)
                ax.imshow(overlay)

                # 格式化指标显示
                info = (
                    f"{model_name}\n"
                    f"DSC: {dsc:.2f}%; IoU: {iou:.2f}%\n"
                    f"HD95: {hd95:.3f}mm"
                )
                ax.set_title(info, fontsize=8)
                ax.axis('off')

            # 隐藏多余子图
            for j in range(len(all_segments) + 1, len(axes)):
                axes[j].axis('off')

            plt.tight_layout()
            plt.show()

            # 打印汇总结果
            print(f"\n评估汇总 - {orig_file}:")
            print("模型名称".ljust(20), "DSC%".rjust(6), "IoU%".rjust(6), "HD95(mm)".rjust(9))
            for name, (d, i, h) in metrics_summary.items():
                print(f"{name.ljust(20)} {d:6.3f} {i:6.3f} {h:9.3f}")
            print("=" * 80)


if __name__ == "__main__":
    # 路径配置
    original_folder = r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\test"
    # original_folder = r"C:\Users\18324\Desktop\MedSAM_img"
    # original_folder = r"F:\BeeViewer\MedSAM_dataset\YOLO_dataset\test"
    # original_folder = r"F:\BeeViewer\MedSAM_dataset\MedSAM_train\MedSAM_img"
    seg_folders = [
        r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\result_gt",
        # r"F:\BeeViewer\MedSAM_dataset\YOLO_dataset\test_gt",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\doctor_label\2",
        r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\ablation_result\1_a6000",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\UNet",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\nn-UNet",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Swin-UNet",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SwinUNETR",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\nnFormer",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\MedSAM_baseline",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Inception-Unet",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Fractal-UNet",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\CFPNet-M",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\DL-CIMT",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Su-Net",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SegNet",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\nnUNet",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Inception-Unet",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Swin-UNet",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SwinUNETR",

        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SAM_baseline",

        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SAM-Med2D",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\LiteMedSAM",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\消融实验结果\15_Prompt_encoder_frozen",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\消融实验结果\16_Mask_decoder_frozen",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\消融实验结果\18_Both_frozen",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\消融实验结果\1_a6000",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\doctor_label\1",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\doctor_label\2",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\doctor_label\3",
        # r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\doctor_label\4",

    ]

    # 运行程序
    display_segmentations(
        original_folder=original_folder,
        segmentation_folders=seg_folders,
        display_all=True,
        start_from_number=1
    )
