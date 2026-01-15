# -*- coding: utf-8 -*-
"""
检测结果数据结构模块
====================
定义统一的检测结果格式和相关工具函数。

主要内容：
1. Detection 数据类：单个检测结果
2. DetectionList 类：检测结果列表，支持过滤和NMS
3. 工具函数：IoU计算、NMS等
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Config


@dataclass
class Detection:
    """
    单个检测结果数据类

    属性：
        bbox: 边界框 (x, y, width, height)
        class_name: 类别名称 ('red', 'green', 'yellow', 'negative')
        confidence:  置信度 (0-1)
        label: 类别标签（数值）
        features: 特征向量（可选，用于调试）
        roi_image: ROI小图（可选，用于调试）
    """
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    class_name: str
    confidence: float
    label: int = 0
    features: Optional[np.ndarray] = None
    roi_image: Optional[np.ndarray] = None

    @property
    def x(self) -> int:
        """边界框左上角x坐标"""
        return self.bbox[0]

    @property
    def y(self) -> int:
        """边界框左上角y坐标"""
        return self.bbox[1]

    @property
    def width(self) -> int:
        """边界框宽度"""
        return self.bbox[2]

    @property
    def height(self) -> int:
        """边界框高度"""
        return self.bbox[3]

    @property
    def center(self) -> Tuple[int, int]:
        """边界框中心点坐标"""
        return (self.x + self.width // 2, self.y + self.height // 2)

    @property
    def area(self) -> int:
        """边界框面积"""
        return self.width * self.height

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        """返回 (x1, y1, x2, y2) 格式"""
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            'bbox': self.bbox,
            'class_name': self.class_name,
            'confidence': self.confidence,
            'label': self.label,
            'center': self.center,
            'area': self.area
        }

    def __repr__(self) -> str:
        return (f"Detection(class={self.class_name}, "
                f"conf={self.confidence:.2f}, "
                f"bbox={self.bbox})")


def compute_iou(box1: Tuple[int, int, int, int],
                box2: Tuple[int, int, int, int]) -> float:
    """
    计算两个边界框的IoU（交并比）

    参数：
        box1: 第一个边界框 (x, y, w, h)
        box2: 第二个边界框 (x, y, w, h)

    返回：
        iou: 交并比 (0-1)
    """
    # 转换为 (x1, y1, x2, y2) 格式
    x1_1, y1_1 = box1[0], box1[1]
    x2_1, y2_1 = box1[0] + box1[2], box1[1] + box1[3]

    x1_2, y1_2 = box2[0], box2[1]
    x2_2, y2_2 = box2[0] + box2[2], box2[1] + box2[3]

    # 计算交集区域
    inter_x1 = max(x1_1, x1_2)
    inter_y1 = max(y1_1, y1_2)
    inter_x2 = min(x2_1, x2_2)
    inter_y2 = min(y2_1, y2_2)

    # 计算交集面积
    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    inter_area = inter_width * inter_height

    # 计算并集面积
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union_area = area1 + area2 - inter_area

    # 计算IoU
    if union_area == 0:
        return 0.0

    return inter_area / union_area


def non_max_suppression(
        detections: List[Detection],
        iou_threshold: float = None
) -> List[Detection]:
    """
    非极大值抑制（NMS）

    去除重叠度过高的检测框，保留置信度最高的。

    参数：
        detections: 检测结果列表
        iou_threshold: IoU阈值，超过此值视为重叠

    返回：
        filtered:  过滤后的检测结果列表
    """
    if not detections:
        return []

    iou_threshold = iou_threshold or Config.NMS_IOU_THRESHOLD

    # 按置信度降序排序
    sorted_detections = sorted(detections, key=lambda d: d.confidence, reverse=True)

    keep = []

    while sorted_detections:
        # 取出置信度最高的
        best = sorted_detections.pop(0)
        keep.append(best)

        # 过滤掉与best重叠度过高的检测框
        remaining = []
        for det in sorted_detections:
            iou = compute_iou(best.bbox, det.bbox)
            if iou < iou_threshold:
                remaining.append(det)

        sorted_detections = remaining

    return keep


class DetectionList:
    """
    检测结果列表类

    封装检测结果列表的常用操作。

    使用示例：
        det_list = DetectionList(detections)
        det_list.filter_by_confidence(0.5)
        det_list. apply_nms()

        for det in det_list:
            print(det)
    """

    def __init__(self, detections: List[Detection] = None):
        """
        初始化检测结果列表

        参数：
            detections: 检测结果列表
        """
        self._detections: List[Detection] = detections or []

    def __len__(self) -> int:
        return len(self._detections)

    def __iter__(self):
        return iter(self._detections)

    def __getitem__(self, index) -> Detection:
        return self._detections[index]

    def append(self, detection: Detection):
        """添加检测结果"""
        self._detections.append(detection)

    def extend(self, detections: List[Detection]):
        """批量添加检测结果"""
        self._detections.extend(detections)

    @property
    def detections(self) -> List[Detection]:
        """获取检测结果列表"""
        return self._detections

    def filter_by_confidence(self, threshold: float = None) -> 'DetectionList':
        """
        按置信度过滤

        参数：
            threshold:  置信度阈值

        返回：
            self: 支持链式调用
        """
        threshold = threshold or Config.CONFIDENCE_THRESHOLD
        self._detections = [d for d in self._detections if d.confidence >= threshold]
        return self

    def filter_by_class(self, class_names: List[str]) -> 'DetectionList':
        """
        按类别过滤

        参数：
            class_names: 要保留的类别名称列表

        返回：
            self: 支持链式调用
        """
        self._detections = [d for d in self._detections if d.class_name in class_names]
        return self

    def exclude_class(self, class_names: List[str]) -> 'DetectionList':
        """
        排除指定类别

        参数：
            class_names: 要排除的类别名称列表

        返回：
            self: 支持链式调用
        """
        self._detections = [d for d in self._detections if d.class_name not in class_names]
        return self

    def apply_nms(self, iou_threshold: float = None) -> 'DetectionList':
        """
        应用非极大值抑制

        参数：
            iou_threshold:  IoU阈值

        返回：
            self:  支持链式调用
        """
        self._detections = non_max_suppression(self._detections, iou_threshold)
        return self

    def sort_by_confidence(self, descending: bool = True) -> 'DetectionList':
        """
        按置信度排序

        参数：
            descending: 是否降序

        返回：
            self: 支持链式调用
        """
        self._detections.sort(key=lambda d: d.confidence, reverse=descending)
        return self

    def get_by_class(self, class_name: str) -> List[Detection]:
        """
        获取指定类别的所有检测结果

        参数：
            class_name: 类别名称

        返回：
            detections: 该类别的检测结果列表
        """
        return [d for d in self._detections if d.class_name == class_name]

    def count_by_class(self) -> Dict[str, int]:
        """
        统计各类别的检测数量

        返回：
            counts: 类别计数字典
        """
        counts = {}
        for det in self._detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1
        return counts

    def to_list(self) -> List[Dict]:
        """
        转换为字典列表格式

        返回：
            list_of_dicts: 字典列表
        """
        return [d.to_dict() for d in self._detections]

    def summary(self) -> str:
        """
        生成摘要信息

        返回：
            summary: 摘要字符串
        """
        counts = self.count_by_class()
        lines = [f"检测结果:  共 {len(self._detections)} 个目标"]
        for class_name, count in counts.items():
            lines.append(f"  - {class_name}:  {count}")
        return "\n".join(lines)