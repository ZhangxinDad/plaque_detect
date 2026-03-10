import os
import sys
from typing import List, Dict, Any

import numpy as np
import cv2


class ModelA:
    """
    模型A：使用本地 Ultralytics YOLO v8.3.2 与权重 yolo11n.pt 进行目标检测
    返回符合后端规范的检测框列表：x, y, width, height, confidence, class_id, class_name
    """




    def __init__(self):
        """初始化并加载YOLO模型"""
        # 将本地 ultralytics 包加入路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        ultra_dir = os.path.join(current_dir, 'ultralytics')
        if ultra_dir not in sys.path:
            sys.path.insert(0, ultra_dir)

        try:
            from ultralytics import YOLO  # type: ignore[reportMissingImports]  # pylint: disable=import-error
        except Exception as import_err:
            raise RuntimeError(f'无法导入本地Ultralytics包，请检查路径 {ultra_dir} 是否完整: {import_err}')

        weights_path = os.path.join(ultra_dir, 'best.pt')
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f'未找到权重文件: {weights_path}')

        # 加载模型
        self._yolo_cls = YOLO
        self.model = self._yolo_cls(weights_path)
        # names: id->label 映射
        self.class_names = getattr(self.model, 'names', {}) or {}

        print('模型A（Ultralytics YOLO）已初始化')

    def predict(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        对输入BGR图像执行目标检测，并返回标准化的框信息

        Args:
            image: np.ndarray, BGR格式

        Returns:
            List[Dict[str, Any]]: 每个元素包含 x, y, width, height, confidence, class_id, class_name
        """
        if image is None or not isinstance(image, np.ndarray):
            return []

        # YOLO常用RGB输入，这里将BGR转为RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 推理
        # 第一次推理：常规阈值
        results = self.model(image_rgb, imgsz=640, conf=0.25, iou=0.45, verbose=False)
        if not results:
            return []
        result = results[0]


        boxes = getattr(result, 'boxes', None)
        if boxes is None or (hasattr(boxes, 'xyxy') and len(boxes.xyxy) == 0):
            # 若未检测到，进行一次更低阈值、更大分辨率的二次推理提升召回
            results = self.model(image_rgb, imgsz=960, conf=0.05, iou=0.45, verbose=False)
            if not results:
                return []
            result = results[0]
            boxes = getattr(result, 'boxes', None)
            if boxes is None:
                return []

        # 解析检测结果
        try:
            xyxy = boxes.xyxy.cpu().numpy()  # (N, 4): x1, y1, x2, y2
            confs = boxes.conf.cpu().numpy() if hasattr(boxes, 'conf') else np.ones((xyxy.shape[0],), dtype=float)
            cls_ids = boxes.cls.cpu().numpy().astype(int) if hasattr(boxes, 'cls') else np.zeros((xyxy.shape[0],), dtype=int)

            print(f"调试信息 - xyxy形状: {xyxy.shape}, confs形状: {confs.shape}, cls_ids形状: {cls_ids.shape}")

            #找出置信度最高的
            best_idx = np.argmax(confs)
            best_conf = confs[best_idx]
            best_cls_id = cls_ids[best_idx]
            best_xyxy = xyxy[best_idx]

            # 提取最佳框的坐标
            x1, y1, x2, y2 = map(float, best_xyxy[:4])
            x = max(0, int(round(x1)))
            y = max(0, int(round(y1)))
            w = max(0, int(round(x2 - x1)))
            h = max(0, int(round(y2 - y1)))

            class_name = self.class_names.get(best_cls_id, 'object')
            print(f"最佳检测框: x={x}, y={y}, w={w}, h={h}, conf={best_conf}, cls={best_cls_id}")

            return [{
                'x': x,
                'y': y,
                'width': w,
                'height': h,
                'confidence': float(best_conf),
                'class_id': int(best_cls_id),
                'class_name': class_name
            }]


        except Exception as e:
            print(f"解析检测结果时出错: {e}")
            print(f"错误类型: {type(e)}")
            import traceback
            traceback.print_exc()


        return []

    def load_model(self, model_path: str):
        """（可选）加载自定义权重"""
        current_dir = os.path.dirname(os.path.abspath(__file__))
        ultra_dir = os.path.join(current_dir, 'ultralytics-8.3.2')
        if ultra_dir not in sys.path:
            sys.path.insert(0, ultra_dir)
        from ultralytics import YOLO  # pylint: disable=import-error
        self.model = YOLO(model_path)
        self.class_names = getattr(self.model, 'names', {}) or {}

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """（保留占位）根据需要做预处理"""
        return image