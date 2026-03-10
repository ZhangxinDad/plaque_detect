import os
import numpy as np
from PIL import Image
from skimage import measure
from skimage.segmentation import find_boundaries
from scipy.ndimage import distance_transform_edt
from scipy.stats import wilcoxon  # <--- 导入Wilcoxon检验函数
import pandas as pd  # <--- 导入pandas库，用于美观地展示结果


# ----------------- 区域重叠度量指标 (保持不变) -----------------
def dice_coefficient(mask1, mask2):
    intersection = np.sum(mask1 * mask2)
    epsilon = 1e-6
    return (2 * intersection + epsilon) / (np.sum(mask1) + np.sum(mask2) + epsilon)


def intersection_over_union(mask1, mask2):
    intersection = np.sum(mask1 * mask2)
    union = np.sum(mask1) + np.sum(mask2) - intersection
    epsilon = 1e-6
    return (intersection + epsilon) / (union + epsilon)


# ----------------- 分类度量指标 (保持不变) -----------------
def precision(mask_pred, mask_gt):
    true_positive = np.sum(mask_pred * mask_gt)
    predicted_positive = np.sum(mask_pred)
    epsilon = 1e-6
    return (true_positive + epsilon) / (predicted_positive + epsilon)


def recall(mask_pred, mask_gt):
    true_positive = np.sum(mask_pred * mask_gt)
    actual_positive = np.sum(mask_gt)
    epsilon = 1e-6
    return (true_positive + epsilon) / (actual_positive + epsilon)


def accuracy(mask_pred, mask_gt):
    pred_bool = mask_pred.astype(bool)
    gt_bool = mask_gt.astype(bool)
    tp = np.sum(pred_bool & gt_bool)
    tn = np.sum(~pred_bool & ~gt_bool)
    total_pixels = mask_pred.size
    return (tp + tn) / total_pixels


# ----------------- 边界/表面距离度量指标 (保持不变) -----------------
def hausdorff_distance_95(mask1, mask2):
    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)
    bounds1 = find_boundaries(mask1, mode='outer')
    bounds2 = find_boundaries(mask2, mode='outer')
    if not np.any(bounds1) or not np.any(bounds2):
        # HD95在一方为空时未定义，返回一个较大的值或np.nan
        # 返回0可能会误导，因为0是最好的结果
        return np.nan
    dist_map1 = distance_transform_edt(~bounds1)
    dist_map2 = distance_transform_edt(~bounds2)
    dists_2_to_1 = dist_map1[bounds2]
    dists_1_to_2 = dist_map2[bounds1]
    all_dists = np.concatenate([dists_1_to_2, dists_2_to_1])
    hd95 = np.percentile(all_dists, 95)
    return hd95


def normalized_surface_dice(mask1, mask2, tau=1):
    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)
    boundary1 = find_boundaries(mask1, mode='outer')
    boundary2 = find_boundaries(mask2, mode='outer')
    num_surface_pixels1 = np.sum(boundary1)
    num_surface_pixels2 = np.sum(boundary2)
    if num_surface_pixels1 == 0 and num_surface_pixels2 == 0:
        return 1.0
    if num_surface_pixels1 == 0 or num_surface_pixels2 == 0:
        return 0.0
    dist_map1 = distance_transform_edt(~boundary1)
    dist_map2 = distance_transform_edt(~boundary2)
    tp1 = np.sum(dist_map2[boundary1] <= tau)
    tp2 = np.sum(dist_map1[boundary2] <= tau)
    return (tp1 + tp2) / (num_surface_pixels1 + num_surface_pixels2)


# ----------------- 主计算函数 (重构) -----------------
def load_png_image(image_path):
    return np.array(Image.open(image_path))


# def compute_all_scores_for_folder(pred_folder, gt_folder):
#     """
#     为单个预测文件夹计算所有样本的各项指标分数。
#     返回一个字典，键是指标名，值是该指标的分数列表。
#     """

#     pred_png= [f for f in os.listdir(pred_folder) if f.endswith('.png')]
#     gt_png= [f for f in os.listdir(gt_folder) if f.endswith('.png')]
#     common_files = sorted(set(pred_png) & set(gt_png))  # 取交集，确保文件名一致


    
#     # 初始化分数列表的字典
#     scores = {
#         'DSC': [], 'IoU': [], 'HD95': [], 'NSD': [],
#         'PRE': [], 'REC': [], 'ACC': []
#     }

#     valid_filenames = []  # 存储实际处理的文件名，用于配对
#     pairs = []
#     for filename in files_to_process:
#         gt_path = os.path.join(gt_folder, filename)
#         pred_path = os.path.join(pred_folder, filename)

#         if not os.path.exists(gt_path) or filename not in pred_files_available:
#             continue

#         pred_mask = (load_png_image(pred_path) > 0).astype(np.float32)
#         gt_mask = (load_png_image(gt_path) > 0).astype(np.float32)

#         if np.sum(gt_mask) == 0:
#             continue

#         # 如果预测掩码全黑，这对于HD95等指标是灾难性的
#         if np.sum(pred_mask) == 0:
#             # 记录最差情况，而不是跳过
#             scores['DSC'].append(0.0)
#             scores['IoU'].append(0.0)
#             scores['PRE'].append(0.0)
#             scores['REC'].append(0.0)
#             # HD95可以设为一个很大的惩罚值或NaN，这里我们用NaN并在之后处理
#             scores['HD95'].append(np.nan)
#             scores['NSD'].append(0.0)
#             scores['ACC'].append(accuracy(pred_mask, gt_mask))  # ACC仍然可以计算
#         else:
#             # 正常计算
#             scores['DSC'].append(dice_coefficient(pred_mask, gt_mask))
#             scores['IoU'].append(intersection_over_union(pred_mask, gt_mask))
#             scores['HD95'].append(hausdorff_distance_95(pred_mask, gt_mask))
#             scores['NSD'].append(normalized_surface_dice(pred_mask, gt_mask, tau=1))
#             scores['PRE'].append(precision(pred_mask, gt_mask))
#             scores['REC'].append(recall(pred_mask, gt_mask))
#             scores['ACC'].append(accuracy(pred_mask, gt_mask))

#         valid_filenames.append(filename)

#     return scores, valid_filenames
def compute_all_scores_for_folder(pred_folder, gt_folder, nsd_tolerance_px: float = 1.0):
    # ... existing code ...
    """
    返回每项指标的“逐图列表”，并附带有效文件名列表。
    自动配对规则：
      1) 同名 PNG 优先；
      2) 若各目录仅有一个 PNG，则兜底配对；
      3) 可选：如需兼容固定命名，可在此处追加策略。
    只计算：DSC、IoU、HD95、NSD、PRE。
    """
    import os
    import numpy as np

    # 列出 PNG 文件
    pred_files = [f for f in os.listdir(pred_folder) if f.lower().endswith('.png')]
    gt_files = [f for f in os.listdir(gt_folder) if f.lower().endswith('.png')]
    pred_set = set(pred_files)
    gt_set = set(gt_files)

    # 1) 同名优先
    same_name = sorted(list(pred_set & gt_set))
    pairs = [(os.path.join(pred_folder, fn), os.path.join(gt_folder, fn)) for fn in same_name]

    # 2) 单文件兜底
    if not pairs and len(pred_files) == 1 and len(gt_files) == 1:
        pairs = [(os.path.join(pred_folder, pred_files[0]), os.path.join(gt_folder, gt_files[0]))]

    # 如需 3) 固定命名兜底（例如 seg_{i}_0.png），可在此追加：
    # if not pairs:
    #     files_to_process = [f"seg_{i}_0.png" for i in range(1, 151)]
    #     for filename in files_to_process:
    #         if filename in pred_set and filename in gt_set:
    #             pairs.append((os.path.join(pred_folder, filename), os.path.join(gt_folder, filename)))

    if not pairs:
        # 返回空结构，保持后端兼容
        return {'DSC': [], 'IoU': [], 'HD95': [], 'NSD': [], 'PRE': []}, []

    # 逐对计算（统一用已有的指标函数，保持语义一致）
    dsc_list, iou_list, hd95_list, nsd_list, pre_list = [], [], [], [], []
    valid_filenames = []

    for pred_path, gt_path in pairs:
        pred = (load_png_image(pred_path) > 0).astype(np.float32)
        gt = (load_png_image(gt_path) > 0).astype(np.float32)

        # 形状检查，防止广播/索引错误
        if pred.shape != gt.shape:
            # 尺寸不一致时跳过，并可按需记录日志
            continue

        # GT全黑：与之前行为保持一致（跳过）
        if np.sum(gt) == 0:
            continue

        # 正常计算
        dsc_list.append(dice_coefficient(pred, gt))
        iou_list.append(intersection_over_union(pred, gt))
        hd95_list.append(hausdorff_distance_95(pred, gt))  # 顶部实现：边界缺失返回 NaN
        nsd_list.append(normalized_surface_dice(pred, gt, tau=nsd_tolerance_px))
        pre_list.append(precision(pred, gt))

        # 用配对文件名（同名）记录有效样本
        valid_filenames.append(os.path.basename(gt_path))

    scores = {
        'DSC': dsc_list,
        'IoU': iou_list,
        'HD95': hd95_list,
        'NSD': nsd_list,
        'PRE': pre_list
    }
    return scores, valid_filenames
# ... existing code ...

# ----------------- 脚本执行部分 (重构) -----------------
if __name__ == "__main__":
    # --- 1. 请在这里设置您的文件夹路径 ---
    # gt_folder = r"F:\BeeViewer\YOLO_dataset\test\gt"
    # gt_folder = r"F:\BeeViewer\YOLO_dataset\test\gt_备用"
    gt_folder = r"F:\BeeViewer\YOLO_dataset\test\gt_Ours"
    # 定义您要对比的模型和它们对应的预测文件夹路径
    # "Ours" 应该是您的主模型
    models_to_compare = {
        # "Ours": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\ablation_result\1_a6000",
        # "U-Net": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\UNet",
        # "nn-UNet": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\nn-UNet",
        # "Swin-UNet": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Swin-UNet",
        # "SwinUNETR": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SwinUNETR",
        # "nnFormer": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\nnFormer",
        # "MedSAM": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\MedSAM_baseline",
        # "I-MedSAM": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\I-MedSAM",
        # "SegVol": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\SegVol",
        # "Medical-SAM-Adapter": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Medical-SAM-Adapter",
        # "Inception-UNet": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Inception-UNet",
        # "Fractal-UNet": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\Fractal-UNet",
        # "CFPNet-M": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\CFPNet-M",
        # "DL-CIMT": r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\comparison_result\DL-CIMT",

        # "Ours": r"F:\BeeViewer\YOLO_dataset\test\多种结构测试结果\unet+AG+CBAM+SE+laplacian_loss_new_500",
        # "U-Net": r"F:\BeeViewer\YOLO_dataset\comparison_result\UNet",
        # "nn-UNet": r"F:\BeeViewer\YOLO_dataset\comparison_result\nnUNet",
        # "TransUNet": r"F:\BeeViewer\YOLO_dataset\comparison_result\TransUNet_50",
        # "Semi-Mamba-UNet": r"F:\BeeViewer\YOLO_dataset\comparison_result\Semi-Mamba-UNet",
        # "nnFormer": r"F:\BeeViewer\YOLO_dataset\comparison_result\nnFormer",
        # "DCSAU-Net": r"F:\BeeViewer\YOLO_dataset\comparison_result\DCSAU-Net",
        # "MedSAM": r"F:\BeeViewer\YOLO_dataset\comparison_result\MedSAM_baseline",
        # "Med-SA": r"F:\BeeViewer\YOLO_dataset\comparison_result\Medical-SAM-Adapter",
        # "I-MedSAM": r"F:\BeeViewer\YOLO_dataset\comparison_result\I-MedSAM",
        # "S-SAM": r"F:\BeeViewer\YOLO_dataset\comparison_result\S-SAM",
        # # "DenseNets": r"F:\BeeViewer\YOLO_dataset\comparison_result\DenseNets",
        # "CFPNet-M": r"F:\BeeViewer\YOLO_dataset\comparison_result\CFPNet-Medicine",
        # "ICTC": r"F:\BeeViewer\YOLO_dataset\comparison_result\ICTC",
        # "DL-CIMT": r"F:\BeeViewer\YOLO_dataset\comparison_result\DL-CIMT",

        # 'case1': r"F:\BeeViewer\YOLO_dataset\test\doudong\result_case1",
        # 'case2': r"F:\BeeViewer\YOLO_dataset\test\doudong\result_case2",
        # 'case3': r"F:\BeeViewer\YOLO_dataset\test\doudong\result_case3",
        # 'case4': r"F:\BeeViewer\YOLO_dataset\test\doudong\result_case4",
        # 'case5': r"F:\BeeViewer\YOLO_dataset\test\doudong\result_case5",

        # 'result_original': r"F:\BeeViewer\YOLO_dataset\ablation_study\component_in_detection_module\result_original",
        # 'result_OAttehtion': r"F:\BeeViewer\YOLO_dataset\ablation_study\component_in_detection_module\result_OAttehtion",
        # 'result_SEAttention_OAttehtion': r"F:\BeeViewer\YOLO_dataset\ablation_study\component_in_detection_module\result_SEAttention_OAttehtion",
        # 'result_SEAttention_OAttehtion_NonLocalBlockND': r"F:\BeeViewer\YOLO_dataset\ablation_study\component_in_detection_module\result_SEAttention_OAttehtion_NonLocalBlockND",
        # "result_SEAttention_OAttehtion_NonLocalBlockND+MSAA": r"F:\BeeViewer\YOLO_dataset\test\多种结构测试结果\unet+AG+CBAM+SE+laplacian_loss_new_500",


        # 'Baseline (Dice + BCE)': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_function_combinations\noLaplacianLoss_new_noTVLoss",
        # '+ TV Loss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_function_combinations\noLaplacianLoss_new",
        # '+ TV Loss + Laplacian Loss': r"F:\BeeViewer\YOLO_dataset\test\多种结构测试结果\unet+AG+CBAM+SE+laplacian_loss_new_500",

        # 'MedSAM_baseline': r"F:\BeeViewer\YOLO_dataset\ablation_study\component_in_segmentation_module\MedSAM_baseline_epoch30",
        # 'MedSAM_baseline_ARMLP': r"F:\BeeViewer\YOLO_dataset\ablation_study\component_in_segmentation_module\MedSAM_baseline_ARMLP",
        # 'MedSAM_baseline_ARMLP_Lora': r"F:\BeeViewer\YOLO_dataset\ablation_study\component_in_segmentation_module\MedSAM_baseline_ARMLP_Lora",
        # 'MedSAM_baseline_ARMLP_Lora_AG': r"F:\BeeViewer\YOLO_dataset\ablation_study\component_in_segmentation_module\MedSAM_baseline_ARMLP_Lora_AG_60",
        # 'MedSAM_baseline_ARMLP_Lora_AG_CBAM': r"F:\BeeViewer\YOLO_dataset\ablation_study\component_in_segmentation_module\MedSAM_baseline_ARMLP_Lora_AG_CBAM_60",
        # "MedSAM_baseline_ARMLP_Lora_AG_CBAM_SEAttention": r"F:\BeeViewer\YOLO_dataset\test\多种结构测试结果\unet+AG+CBAM+SE+laplacian_loss_new_500",

        '0.1TVLoss_0.1LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.1TVLoss_0.1LaplacianLoss",
        '0.1TVLoss_0.3LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.1TVLoss_0.3LaplacianLoss",
        '0.1TVLoss_0.5LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.1TVLoss_0.5LaplacianLoss",
        '0.1TVLoss_0.7LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.1TVLoss_0.7LaplacianLoss",
        '0.1TVLoss_0.9LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.1TVLoss_0.9LaplacianLoss",
        '0.3TVLoss_0.1LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.3TVLoss_0.1LaplacianLoss",
        '0.3TVLoss_0.3LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.3TVLoss_0.3LaplacianLoss",
        '0.3TVLoss_0.5LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.3TVLoss_0.5LaplacianLoss",
        '0.3TVLoss_0.7LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.3TVLoss_0.7LaplacianLoss",
        '0.3TVLoss_0.9LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.3TVLoss_0.9LaplacianLoss",
        '0.5TVLoss_0.1LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.5TVLoss_0.1LaplacianLoss",
        '0.5TVLoss_0.3LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.5TVLoss_0.3LaplacianLoss",
        '0.5TVLoss_0.5LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.5TVLoss_0.5LaplacianLoss",
        "*0.5TVLoss_0.5LaplacianLoss*": r"F:\BeeViewer\YOLO_dataset\test\多种结构测试结果\unet+AG+CBAM+SE+laplacian_loss_new_500",
        '0.5TVLoss_0.7LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.5TVLoss_0.7LaplacianLoss",
        '0.5TVLoss_0.9LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.5TVLoss_0.9LaplacianLoss",
        '0.7TVLoss_0.1LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.7TVLoss_0.1LaplacianLoss",
        '0.7TVLoss_0.3LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.7TVLoss_0.3LaplacianLoss",
        '0.7TVLoss_0.5LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.7TVLoss_0.5LaplacianLoss",
        '0.7TVLoss_0.7LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.7TVLoss_0.7LaplacianLoss",
        '0.7TVLoss_0.9LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.7TVLoss_0.9LaplacianLoss",
        '0.9TVLoss_0.1LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.9TVLoss_0.1LaplacianLoss",
        '0.9TVLoss_0.3LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.9TVLoss_0.3LaplacianLoss",
        '0.9TVLoss_0.5LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.9TVLoss_0.5LaplacianLoss",
        '0.9TVLoss_0.7LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.9TVLoss_0.7LaplacianLoss",
        '0.9TVLoss_0.9LaplacianLoss': r"F:\BeeViewer\YOLO_dataset\ablation_study\loss_hyper-parameters\0.9TVLoss_0.9LaplacianLoss",
    }


    our_model_name = "Ours"

    # --- 2. 计算每个模型的所有样本分数 ---
    all_model_scores = {}
    valid_files_for_test = None

    for model_name, pred_folder in models_to_compare.items():
        print(f"\n正在处理模型: {model_name}...")
        if not os.path.exists(pred_folder):
            print(f"警告：找不到文件夹 {pred_folder}，跳过此模型。")
            continue

        scores, valid_files = compute_all_scores_for_folder(pred_folder, gt_folder)
        all_model_scores[model_name] = scores

        if valid_files_for_test is None:
            valid_files_for_test = valid_files
        elif set(valid_files_for_test) != set(valid_files):
            print(f"警告：模型 {model_name} 处理的文件列表与其他模型不一致！统计检验可能不准确。")

    print(f"\n共在 {len(valid_files_for_test)} 个有效样本上进行评估。")

    # --- 3. 计算并展示平均值和标准差 ---
    results_summary = []
    metrics_order = ['DSC', 'IoU', 'HD95', 'NSD', 'PRE', 'REC', 'ACC']

    for model_name, scores in all_model_scores.items():
        model_results = {'Method': model_name}
        for metric in metrics_order:
            # 使用 np.nanmean 和 np.nanstd 来忽略NaN值 (主要针对HD95)
            mean_val = np.nanmean(scores[metric])
            std_val = np.nanstd(scores[metric])
            # 对于HD95，越小越好；其他指标越大越好
            model_results[metric] = f"{mean_val:.4f} ({std_val:.4f})"
        results_summary.append(model_results)

    df_summary = pd.DataFrame(results_summary)
    print("\n---------- 评价指标汇总 (Mean (Std)) ----------")
    print(df_summary.to_string(index=False))
    print("-------------------------------------------\n")

    # --- 4. 执行并展示 Wilcoxon 符号秩检验 ---
    if our_model_name not in all_model_scores:
        print(f"错误：找不到主模型 '{our_model_name}' 的结果，无法进行统计检验。")
    else:
        our_scores = all_model_scores[our_model_name]

        print("\n---------- Wilcoxon 符号秩检验 (p-value) vs. 'Ours' ----------")
        # 只对比主要指标
        test_metrics = ['DSC', 'IoU']
        stats_results = []

        for model_name, scores in all_model_scores.items():
            if model_name == our_model_name:
                continue

            model_stats = {'Compare with': model_name}
            for metric in test_metrics:
                # 获取两个模型的分数列表
                s1 = np.array(our_scores[metric])
                s2 = np.array(scores[metric])

                # 清理NaN值，确保配对正确
                valid_indices = ~np.isnan(s1) & ~np.isnan(s2)
                s1_clean = s1[valid_indices]
                s2_clean = s2[valid_indices]

                # 对于HD95，我们希望我们的分数更低
                # 对于其他指标，我们希望我们的分数更高
                alternative = 'less' if metric == 'HD95' else 'greater'

                if len(s1_clean) < 10:  # 样本太少，检验无意义
                    p_value = 'N/A'
                else:
                    try:
                        stat, p = wilcoxon(s1_clean, s2_clean, alternative=alternative)
                        # 格式化p值
                        if p < 0.0001:
                            p_value = "< 0.0001"
                        else:
                            p_value = f"{p:.3f}"
                    except ValueError:
                        # 如果所有差异都为0，Wilcoxon会报错
                        p_value = '1.000'

                model_stats[f'p-value ({metric})'] = p_value
            stats_results.append(model_stats)

        if stats_results:
            df_stats = pd.DataFrame(stats_results)
            print(df_stats.to_string(index=False))
        else:
            print("没有其他模型可供比较。")
        print("----------------------------------------------------------------\n")

# import os
# import numpy as np
# from PIL import Image
# from skimage import measure
# from skimage.segmentation import find_boundaries
# from scipy.ndimage import distance_transform_edt
#
#
# # ----------------- 区域重叠度量指标 -----------------
# def dice_coefficient(mask1, mask2):
#     """计算Dice系数"""
#     intersection = np.sum(mask1 * mask2)
#     epsilon = 1e-6
#     return (2 * intersection + epsilon) / (np.sum(mask1) + np.sum(mask2) + epsilon)
#
#
# def intersection_over_union(mask1, mask2):
#     """计算交并比 (IoU)"""
#     intersection = np.sum(mask1 * mask2)
#     union = np.sum(mask1) + np.sum(mask2) - intersection
#     epsilon = 1e-6
#     return (intersection + epsilon) / (union + epsilon)
#
#
# # ----------------- 分类度量指标 -----------------
# def precision(mask_pred, mask_gt):
#     """计算精确率 (Precision)"""
#     true_positive = np.sum(mask_pred * mask_gt)
#     predicted_positive = np.sum(mask_pred)
#     epsilon = 1e-6
#     return (true_positive + epsilon) / (predicted_positive + epsilon)
#
#
# def recall(mask_pred, mask_gt):
#     """计算召回率 (Recall)"""
#     true_positive = np.sum(mask_pred * mask_gt)
#     actual_positive = np.sum(mask_gt)
#     epsilon = 1e-6
#     return (true_positive + epsilon) / (actual_positive + epsilon)
#
#
# def accuracy(mask_pred, mask_gt):
#     """计算准确率 (Accuracy)"""
#     pred_bool = mask_pred.astype(bool)
#     gt_bool = mask_gt.astype(bool)
#     tp = np.sum(pred_bool & gt_bool)
#     tn = np.sum(~pred_bool & ~gt_bool)
#     total_pixels = mask_pred.size
#     return (tp + tn) / total_pixels
#
#
# # ----------------- 边界/表面距离度量指标 -----------------
# def hausdorff_distance_95(mask1, mask2):
#     """计算95% Hausdorff距离，这是一个更鲁棒的指标"""
#     mask1 = mask1.astype(bool)
#     mask2 = mask2.astype(bool)
#
#     # 获取边界
#     bounds1 = find_boundaries(mask1, mode='outer')
#     bounds2 = find_boundaries(mask2, mode='outer')
#
#     # 如果任一掩码没有边界，则无法计算
#     if not np.any(bounds1) or not np.any(bounds2):
#         return 0
#
#     # 使用距离变换来高效计算点到面的距离
#     dist_map1 = distance_transform_edt(~bounds1)
#     dist_map2 = distance_transform_edt(~bounds2)
#
#     # 计算从 boundary2 到 boundary1 的所有点对最近距离
#     dists_2_to_1 = dist_map1[bounds2]
#     # 计算从 boundary1 到 boundary2 的所有点对最近距离
#     dists_1_to_2 = dist_map2[bounds1]
#
#     # 合并所有距离并计算95百分位
#     all_dists = np.concatenate([dists_1_to_2, dists_2_to_1])
#     hd95 = np.percentile(all_dists, 95)
#
#     return hd95
#
#
# def normalized_surface_dice(mask1, mask2, tau=1):
#     """计算归一化表面Dice (NSD)"""
#     mask1 = mask1.astype(bool)
#     mask2 = mask2.astype(bool)
#
#     boundary1 = find_boundaries(mask1, mode='outer')
#     boundary2 = find_boundaries(mask2, mode='outer')
#
#     num_surface_pixels1 = np.sum(boundary1)
#     num_surface_pixels2 = np.sum(boundary2)
#
#     if num_surface_pixels1 + num_surface_pixels2 == 0:
#         return 1.0
#     elif num_surface_pixels1 == 0 or num_surface_pixels2 == 0:
#         return 0.0
#
#     dist_map1 = distance_transform_edt(~boundary1)
#     dist_map2 = distance_transform_edt(~boundary2)
#
#     tp1 = np.sum(dist_map2[boundary1] <= tau)
#     tp2 = np.sum(dist_map1[boundary2] <= tau)
#
#     return (tp1 + tp2) / (num_surface_pixels1 + num_surface_pixels2)
#
#
# # ----------------- 主计算函数 -----------------
# def load_png_image(image_path):
#     """加载PNG图像并转为numpy数组"""
#     return np.array(Image.open(image_path))
#
#
# def compute_metrics(pred_folder, gt_folder):
#     """计算并返回所有指标的平均值和标准差"""
#
#     # --- 核心修改点：根据您的命名格式 "seg_i_0.png" 生成文件名列表 ---
#     files_to_process = [f"seg_{i}_0.png" for i in range(1, 151)]
#
#     # 获取预测文件夹中实际存在的文件，用于后续检查
#     pred_files_available = set(os.listdir(pred_folder))
#
#     # 初始化所有指标的分数列表
#     dsc_scores, iou_scores, hd95_scores, nsd_scores = [], [], [], []
#     pre_scores, rec_scores, acc_scores = [], [], []
#
#     processed_count = 0
#     for filename in files_to_process:
#         # 检查预测文件和GT文件是否都存在
#         gt_path = os.path.join(gt_folder, filename)
#         pred_path = os.path.join(pred_folder, filename)
#
#         if not os.path.exists(gt_path):
#             # print(f"警告：真值文件夹中未找到 {filename}，跳过。") # 如果GT是全的，可以注释掉这行
#             continue
#         if filename not in pred_files_available:
#             print(f"警告：预测文件夹中未找到 {filename}，跳过。")
#             continue
#
#         # 加载图像并进行二值化处理
#         pred_mask = load_png_image(pred_path)
#         gt_mask = load_png_image(gt_path)
#         pred_mask = (pred_mask > 0).astype(np.float32)
#         gt_mask = (gt_mask > 0).astype(np.float32)
#
#         # 如果GT掩码是全黑的，则跳过该样本
#         if np.sum(gt_mask) == 0:
#             print(f"警告：{filename} 的真值(GT)掩码为空，跳过此样本。")
#             continue
#
#         # 计算各项指标并添加到列表中
#         dsc_scores.append(dice_coefficient(pred_mask, gt_mask))
#         iou_scores.append(intersection_over_union(pred_mask, gt_mask))
#         hd95_scores.append(hausdorff_distance_95(pred_mask, gt_mask))
#         nsd_scores.append(normalized_surface_dice(pred_mask, gt_mask, tau=1))
#         pre_scores.append(precision(pred_mask, gt_mask))
#         rec_scores.append(recall(pred_mask, gt_mask))
#         acc_scores.append(accuracy(pred_mask, gt_mask))
#         processed_count += 1
#
#     print(f"共处理了 {processed_count} 个有效样本。")
#
#     # 计算每个指标的平均值和标准差
#     metrics = {
#         'DSC': dsc_scores, 'IoU': iou_scores, 'HD95': hd95_scores, 'NSD': nsd_scores,
#         'PRE': pre_scores, 'REC': rec_scores, 'ACC': acc_scores
#     }
#
#     results = {}
#     for name, scores in metrics.items():
#         if scores:
#             results[f'avg_{name}'] = np.mean(scores)
#             results[f'std_{name}'] = np.std(scores)
#         else:
#             results[f'avg_{name}'] = 0
#             results[f'std_{name}'] = 0
#
#     return results
#
#
# # ----------------- 脚本执行部分 -----------------
# if __name__ == "__main__":
#     # --- 请在这里设置您的文件夹路径 ---
#     gt_folder = r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\result_gt"
#     # gt_folder = r"F:\BeeViewer\YOLO_dataset\test\gt_备用"
#     # gt_folder = r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\ablation_result\11_r=4"
#     # pred_folder = r"F:\BeeViewer\YOLO_dataset\test\unet+AG+CBAM+SE+laplacian_loss_new_500"
#     pred_folder = r"F:\BeeViewer\MedSAM_dataset\MedSAM_test\ablation_result\1_a6000"
#     # pred_folder = r"F:\BeeViewer\YOLO_dataset\test\unet+AG+CBAM+laplacian_loss"
#
#     print(f"正在计算文件夹 '{os.path.basename(pred_folder)}' 的指标...")
#
#     # 计算指标
#     all_metrics = compute_metrics(pred_folder, gt_folder)
#
#     # --- 核心修改点：更新打印格式，直接显示小数 ---
#     print("\n---------- 评价指标结果 (小数表示) ----------")
#     # 使用 .4f 保留四位小数，更符合学术惯例
#     print(f"平均骰子相似系数 (DSC): {all_metrics['avg_DSC']:.4f} ({all_metrics['std_DSC']:.4f})")
#     print(f"平均交并比 (IoU): {all_metrics['avg_IoU']:.4f} ({all_metrics['std_IoU']:.4f})")
#     # HD95 本来就是小数，保留原样
#     print(f"平均95% Hausdorff 距离 (HD95): {all_metrics['avg_HD95']:.2f} ({all_metrics['std_HD95']:.2f})")
#     print(f"平均归一化表面骰子 (NSD): {all_metrics['avg_NSD']:.4f} ({all_metrics['std_NSD']:.4f})")
#     print(f"平均精确率 (PRE): {all_metrics['avg_PRE']:.4f} ({all_metrics['std_PRE']:.4f})")
#     print(f"平均召回率 (REC): {all_metrics['avg_REC']:.4f} ({all_metrics['std_REC']:.4f})")
#     print(f"平均准确率 (ACC): {all_metrics['avg_ACC']:.4f} ({all_metrics['std_ACC']:.4f})")
#     print("-------------------------------------------\n")


