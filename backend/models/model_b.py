import os
import sys
from typing import List, Dict, Any

import numpy as np
import cv2


class ModelB:
    """
    模型B：使用 MedSAM 根据给定位置框生成实例分割掩码并叠加到原图。
    输入为 BGR 图像与一组以 x,y,width,height 表示的矩形框，输出为叠加分割结果的标注图。
    """

    def __init__(self):
        """初始化并加载 MedSAM 模型"""
        try:
            print("开始初始化模型B...")
            
            # 将本地 MedSAM 包加入路径
            current_dir = os.path.dirname(os.path.abspath(__file__))
            medsam_dir = os.path.join(current_dir, 'MedSAM')
            if medsam_dir not in sys.path:
                sys.path.insert(0, medsam_dir)
            print(f"MedSAM路径: {medsam_dir}")

            try:
                import torch  # 延迟导入以减少启动时间
                from segment_anything import build_sam_vit_h, build_sam_vit_b, build_sam_vit_l, SamPredictor  # type: ignore[reportMissingImports]
                print("成功导入SAM相关模块")
            except Exception as import_err:
                print(f"导入SAM模块失败: {import_err}")
                raise RuntimeError(f'无法导入 MedSAM，本地路径 {medsam_dir} 可能不完整: {import_err}')

            # 设备选择
            self._torch = torch
            self.device = self._torch.device('cuda' if self._torch.cuda.is_available() else 'cpu')
            print(f"使用设备: {self.device}")

            # 权重路径（LoRA/MedSAM 最优权重）
            self.checkpoint_path = os.path.join(medsam_dir, 'medsam_lora_best.pth')
            print(f"权重文件路径: {self.checkpoint_path}")
            
            if not os.path.exists(self.checkpoint_path):
                # 若找不到权重，给出明确报错，避免静默使用未训练权重
                print(f"错误：权重文件不存在: {self.checkpoint_path}")
                raise FileNotFoundError(f'未找到 MedSAM 权重文件: {self.checkpoint_path}')
            else:
                print("权重文件存在")

            # 构建与加载模型（支持通过环境变量MEDSAM_BACKBONE选择vit_h/vit_l/vit_b）
            backbone = os.getenv('MEDSAM_BACKBONE', 'vit_h').lower()
            print(f"使用backbone: {backbone}")
            
            if backbone == 'vit_b':
                self._build_sam_fn = build_sam_vit_b
            elif backbone == 'vit_l':
                self._build_sam_fn = build_sam_vit_l
            else:
                self._build_sam_fn = build_sam_vit_h
                
            print("开始构建SAM模型...")
            self.sam = self._build_sam_fn(checkpoint=self.checkpoint_path)
            print("SAM模型构建完成")
            
            self.sam.to(self.device)
            self.sam.eval()
            print("SAM模型已移动到设备并设置为评估模式")

            # 预测器封装（支持重复提示推理）
            self.SamPredictor = SamPredictor
            self.predictor = self.SamPredictor(self.sam)
            print("SAM预测器创建完成")

            print('模型B（MedSAM）已初始化，设备:', self.device)
            
        except Exception as e:
            print(f"模型B初始化失败: {e}")
            import traceback
            traceback.print_exc()
            raise

    def predict(self, image: np.ndarray, bounding_boxes: List[Dict[str, Any]]) -> np.ndarray:
        """
        根据位置框信息生成标注图片。

        Args:
            image: 原始图片 (BGR格式)
            bounding_boxes: 位置框信息列表，包含 x, y, width, height, 可选 confidence, class_name

        Returns:
            np.ndarray: 标注后的 BGR 图片
        """
        try:
            print(f"调试信息 - 模型B开始处理，图像形状: {image.shape}, 检测框数量: {len(bounding_boxes)}")
            
            if image is None or not isinstance(image, np.ndarray):
                print("错误：输入图像无效")
                return image

            if not bounding_boxes:
                print("警告：没有检测框，返回原图")
                return image.copy()

            # 创建标注图像副本
            annotated = image.copy()
            print(f"调试信息 - 创建标注图像副本，形状: {annotated.shape}")

            for idx, box in enumerate(bounding_boxes):
                try:
                    print(f"\n=== 处理第{idx}个检测框 ===")
                    print(f"检测框数据: {box}")
                    
                    # 确保所有值都是标量
                    x_val = box['x']
                    y_val = box['y']
                    w_val = box['width']
                    h_val = box['height']
                    
                    print(f"原始值: x={x_val}({type(x_val)}), y={y_val}({type(y_val)}), w={w_val}({type(w_val)}), h={h_val}({type(h_val)})")
                    
                    # 检查是否为数组，如果是则取第一个元素
                    def safe_convert(val, name):
                        try:
                            if hasattr(val, '__len__') and len(val) > 0:
                                if hasattr(val, '__getitem__'):
                                    result = int(float(val[0]))
                                    print(f"{name}是数组，取第一个元素: {val[0]} -> {result}")
                                else:
                                    result = int(float(val))
                                    print(f"{name}有长度但无索引，直接转换: {val} -> {result}")
                            else:
                                result = int(float(val))
                                print(f"{name}是标量，直接转换: {val} -> {result}")
                            return result
                        except Exception as e:
                            print(f"错误：转换{name}时出错: {e}, 值: {val}, 类型: {type(val)}")
                            raise
                    
                    x = safe_convert(x_val, 'x')
                    y = safe_convert(y_val, 'y')
                    w = safe_convert(w_val, 'w')
                    h = safe_convert(h_val, 'h')
                    
                    print(f"转换后值: x={x}, y={y}, w={w}, h={h}")
                    
                    # 坐标边界检查
                    x1, y1 = max(0, x), max(0, y)
                    x2, y2 = min(image.shape[1], x + w), min(image.shape[0], y + h)
                    
                    # 确保框有合理的尺寸
                    if x2 <= x1 + 5 or y2 <= y1 + 5:
                        print(f"警告：框 {idx} 尺寸太小: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
                        # 绘制最小尺寸的框
                        x2 = min(x1 + 10, image.shape[1])
                        y2 = min(y1 + 10, image.shape[0])
                    
                    print(f"调整后坐标: x1={x1}, y1={y1}, x2={x2}, y2={y2}")

                    # 只绘制框和标签，不进行SAM分割
                    print("开始绘制框和标签...")
                    self._draw_box_and_label(annotated, box)
                    print("框和标签绘制完成")
                    
                    print(f"框 {idx} 处理完成")

                except Exception as e:
                    print(f"处理框 {idx} 时出错: {e}")
                    print(f"错误详情: box={box}")
                    import traceback
                    traceback.print_exc()
                    continue

            print("所有检测框处理完成")
            
            # 验证结果图像是否被修改
            if np.array_equal(annotated, image):
                print("警告：结果图像与原图像相同，可能没有进行任何标注")
            else:
                print("结果图像已成功修改")
                
            return annotated
            
        except Exception as e:
            print(f"模型B预测过程中发生异常: {e}")
            print(f"异常类型: {type(e)}")
            import traceback
            traceback.print_exc()
            # 返回原图而不是崩溃
            return image.copy()

    # ------------------------ 简化的绘制函数 ------------------------
    def _draw_box_and_label(self, image_bgr: np.ndarray, box: Dict[str, Any]) -> None:
        """只绘制检测框，不绘制标签"""
        try:
            x = int(box.get('x', 0))
            y = int(box.get('y', 0))
            w = int(box.get('width', 0))
            h = int(box.get('height', 0))

            # 只绘制检测框，不绘制标签
            cv2.rectangle(image_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
        except Exception as e:
            print(f"绘制检测框时出错: {e}")
            import traceback
            traceback.print_exc()

    def _color_from_index(self, index: int) -> tuple:
        """颜色调色板（保留以备将来使用）"""
        palette = [
            (0, 255, 255),     # 青色
            (255, 0, 255),     # 洋红色
            (0, 255, 0),       # 绿色
            (255, 0, 0),       # 蓝色
            (0, 0, 255),       # 红色
            (255, 255, 0),     # 黄色
            (128, 0, 255),     # 紫色
            (255, 128, 0),     # 橙色
        ]
        return palette[index % len(palette)]
    
    # 在模型处理完成后调用评估
# from .statistical_test import dice_coefficient, intersection_over_union, \
#     hausdorff_distance_95, normalized_surface_dice, precision, recall, accuracy

# def evaluate_prediction(predicted_mask_path, ground_truth_path):
#     """评估单个预测结果"""
#     pred_mask = (load_png_image(predicted_mask_path) > 0).astype(np.float32)
#     gt_mask = (load_png_image(ground_truth_path) > 0).astype(np.float32)
    
#     metrics = {
#         'dice': dice_coefficient(pred_mask, gt_mask),
#         'iou': intersection_over_union(pred_mask, gt_mask),
#         'hd95': hausdorff_distance_95(pred_mask, gt_mask),
#         'nsd': normalized_surface_dice(pred_mask, gt_mask),
#         'precision': precision(pred_mask, gt_mask),
#         'recall': recall(pred_mask, gt_mask),
#         'accuracy': accuracy(pred_mask, gt_mask)
#     }
    
#     return metrics