# -*- coding: utf-8 -*-
"""
交通信号灯检测器
================
整合粗检测、特征提取和分类的完整检测流程。
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import Config
from preprocessing import CoarseDetector
from feature_extraction import QFAPHFMExtractor
from classification import SVMClassifier
from .detection import Detection
from .visualizer import Visualizer


class TrafficLightDetector:
    """
    交通信号灯检测器
    """

    def __init__(self):
        """
        初始化检测器
        """
        # 粗检测器 - 使用优化版
        self.coarse_detector = CoarseDetector(
            use_brightness_detection=True,
            use_color_detection=True,
            brightness_max_area=2000,
            brightness_min_area=20,
            color_max_area=3000,
            color_min_area=15
        )

        # 特征提取器（加载模型后初始化）
        self.feature_extractor = None

        # 分类器
        self.classifier = SVMClassifier()

        # 可视化器
        self.visualizer = Visualizer()

        # 模型是否已加载
        self.model_loaded = False

        if Config.DEBUG_MODE:
            print("[TrafficLightDetector] 初始化完成")
            print(f"  颜色检测:  {self.coarse_detector.use_color_detection}")

    def load_model(self, model_path: str = None) -> bool:
        """
        加载分类模型
        """
        if model_path is None:
            model_path = str(Config.SVM_MODEL_PATH)

        if not Path(model_path).exists():
            print(f"模型文件不存在: {model_path}")
            return False

        # 加载分类器
        if not self.classifier.load_model(model_path):
            print("分类器加载失败")
            return False

        # 默认参数
        target_size = (32, 32)
        max_order = 6
        feature_mode = 'separate'

        # 尝试从分类器获取参数
        if hasattr(self.classifier, 'model_info') and self.classifier.model_info:
            info = self.classifier.model_info
            target_size = info.get('target_size', target_size)
            max_order = info.get('max_order', max_order)
            feature_mode = info.get('feature_mode', feature_mode)
        elif hasattr(self.classifier, 'metadata') and self.classifier.metadata:
            info = self.classifier.metadata
            target_size = info.get('target_size', target_size)
            max_order = info.get('max_order', max_order)
            feature_mode = info.get('feature_mode', feature_mode)

        # 确保 target_size 是元组
        if isinstance(target_size, list):
            target_size = tuple(target_size)

        # 创建特征提取器
        self.feature_extractor = QFAPHFMExtractor(
            target_size=target_size,
            max_order=max_order,
            feature_mode=feature_mode
        )

        self.model_loaded = True

        print(f"[TrafficLightDetector] 模型加载成功")

        return True

    def detect(
            self,
            image: np.ndarray,
            confidence_threshold: float = None
    ) -> List[Detection]:
        """
        检测图像中的交通信号灯
        """
        if not self.model_loaded:
            print("警告:  模型未加载，请先调用 load_model()")
            return []

        if confidence_threshold is None:
            confidence_threshold = Config.CONFIDENCE_THRESHOLD

        detections = []

        # 1. 粗检测
        rois = self.coarse_detector.detect(image)

        # 2. 特征提取和分类
        for roi in rois:
            roi_image = roi.image
            if roi_image is None or roi_image.size == 0:
                continue

            # 特征提取
            try:
                features = self.feature_extractor.extract(roi_image)
            except Exception as e:
                continue

            # 分类
            result = self.classifier.predict(roi_image)

            if result is None:
                continue

            # 过滤
            if result.confidence < confidence_threshold:
                continue

            if result.class_name == 'negative':
                continue

            # 创建检测结果
            detection = Detection(
                bbox=roi.bbox,
                class_name=result.class_name,
                confidence=result.confidence,
                label=result.label,
                features=features,
                roi_image=roi_image
            )

            detections.append(detection)

        # 3. NMS去重
        detections = self._apply_nms(detections)

        return detections

    def _apply_nms(
            self,
            detections: List[Detection],
            iou_threshold: float = None
    ) -> List[Detection]:
        """
        应用非极大值抑制
        """
        if not detections:
            return []

        if iou_threshold is None:
            iou_threshold = getattr(Config, 'NMS_IOU_THRESHOLD', 0.3)

        detections = sorted(detections, key=lambda x: x.confidence, reverse=True)

        keep = []

        while detections:
            best = detections.pop(0)
            keep.append(best)

            remaining = []
            for det in detections:
                iou = self._compute_iou(best.bbox, det.bbox)
                if iou < iou_threshold:
                    remaining.append(det)

            detections = remaining

        return keep

    def _compute_iou(
            self,
            bbox1: Tuple[int, int, int, int],
            bbox2: Tuple[int, int, int, int]
    ) -> float:
        """
        计算两个边界框的IoU
        """
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2

        inter_x1 = max(x1, x2)
        inter_y1 = max(y1, y2)
        inter_x2 = min(x1 + w1, x2 + w2)
        inter_y2 = min(y1 + h1, y2 + h2)

        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0.0

        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)

        area1 = w1 * h1
        area2 = w2 * h2
        union_area = area1 + area2 - inter_area

        if union_area <= 0:
            return 0.0

        return inter_area / union_area

    def detect_and_visualize(
            self,
            image: np.ndarray,
            confidence_threshold: float = None,
            with_panel: bool = True
    ) -> Tuple[List[Detection], np.ndarray]:
        """
        检测并可视化结果
        """
        detections = self.detect(image, confidence_threshold)

        vis_image = self.visualizer.draw_detections(
            image, detections, with_panel=with_panel
        )

        return detections, vis_image