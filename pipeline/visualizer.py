# -*- coding: utf-8 -*-
"""
可视化模块
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import Config


class Visualizer:
    """
    检测结果可视化器
    """

    # 颜色定义 (BGR格式)
    COLORS = {
        'red': (0, 0, 255),
        'yellow': (0, 255, 255),
        'green': (0, 255, 0),
        'off': (128, 128, 128),
        'unknown': (255, 255, 255),
        'negative': (128, 128, 128)
    }

    def __init__(self):
        """初始化可视化器"""
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.6
        self.thickness = 2

    def draw_detections(
            self,
            image: np.ndarray,
            detections: List,
            with_panel: bool = False  # 添加这个参数
    ) -> np.ndarray:
        """
        在图像上绘制检测结果

        参数：
            image: 输入图像
            detections: 检测结果列表
            with_panel:  是否添加信息面板

        返回：
            vis_image: 可视化结果
        """
        vis_image = image.copy()

        for i, det in enumerate(detections):
            # 获取颜色
            color = self.COLORS.get(det.class_name, (255, 255, 255))

            # 绘制边界框
            x, y, w, h = det.bbox
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, 2)

            # 绘制标签
            label = f"{det.class_name}:  {det.confidence:.1%}"

            # 标签背景
            (label_w, label_h), baseline = cv2.getTextSize(
                label, self.font, self.font_scale, self.thickness
            )

            cv2.rectangle(
                vis_image,
                (x, y - label_h - 10),
                (x + label_w + 10, y),
                color,
                -1
            )

            # 标签文字
            cv2.putText(
                vis_image,
                label,
                (x + 5, y - 5),
                self.font,
                self.font_scale,
                (0, 0, 0),
                self.thickness
            )

            # 绘制序号
            cv2.putText(
                vis_image,
                str(i + 1),
                (x + w - 20, y + 20),
                self.font,
                0.7,
                color,
                2
            )

        # 添加信息面板
        if with_panel and detections:
            vis_image = self._add_info_panel(vis_image, detections)

        return vis_image

    def _add_info_panel(
            self,
            image: np.ndarray,
            detections: List
    ) -> np.ndarray:
        """
        添加信息面板
        """
        h, w = image.shape[:2]

        # 创建面板
        panel_height = 40 + len(detections) * 25
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        panel[:] = (50, 50, 50)  # 深灰背景

        # 标题
        cv2.putText(
            panel,
            f"Detected:  {len(detections)} traffic light(s)",
            (10, 25),
            self.font,
            0.7,
            (255, 255, 255),
            2
        )

        # 各检测结果信息
        for i, det in enumerate(detections):
            color = self.COLORS.get(det.class_name, (255, 255, 255))
            text = f"  [{i + 1}] {det.class_name}: {det.confidence:.1%}"
            cv2.putText(
                panel,
                text,
                (10, 50 + i * 25),
                self.font,
                0.5,
                color,
                1
            )

        # 合并图像和面板
        result = np.vstack([image, panel])

        return result