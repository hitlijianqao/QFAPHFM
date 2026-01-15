# -*- coding: utf-8 -*-
"""
预处理模块
==========
包含图像增强、光斑提取、ROI选择和颜色检测功能。
采用优化的掩码合并策略，避免信号灯被大面积亮区吞并。
"""

from .image_enhancer import ImageEnhancer
from .blob_extractor import BlobExtractor
from .roi_selector import ROISelector, ROI
from .color_detector import ColorDetector

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import Config


class CoarseDetector:
    """
    粗检测器（优化版混合检测策略）
    """

    def __init__(
            self,
            use_brightness_detection: bool = True,
            use_color_detection: bool = True,
            brightness_max_area: int = 2000,
            brightness_min_area: int = 20,
            color_max_area: int = 3000,
            color_min_area: int = 15
    ):
        """
        初始化粗检测器
        """
        self.use_brightness_detection = use_brightness_detection
        self.use_color_detection = use_color_detection
        self.brightness_max_area = brightness_max_area
        self.brightness_min_area = brightness_min_area
        self.color_max_area = color_max_area
        self.color_min_area = color_min_area

        # 亮度检测组件
        self.enhancer = ImageEnhancer()
        self.extractor = BlobExtractor()

        # 颜色检测组件
        self.color_detector = ColorDetector()

        # ROI筛选器
        self.selector = ROISelector()

        # 亮度检测形态学核
        self.brightness_open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.brightness_erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        if Config.DEBUG_MODE:
            print("[CoarseDetector] 初始化完成")
            print(f"  亮度检测:  {use_brightness_detection}")
            print(f"  颜色检测: {use_color_detection}")

    def _filter_by_area(
            self,
            mask: np.ndarray,
            min_area: int,
            max_area: int
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        按面积过滤掩码中的区域
        """
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        filtered_mask = np.zeros_like(mask)
        valid_contours = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area <= area <= max_area:
                cv2.drawContours(filtered_mask, [contour], -1, 255, -1)
                valid_contours.append(contour)

        return filtered_mask, valid_contours

    def _optimize_brightness_mask(
            self,
            mask: np.ndarray
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        优化亮度掩码
        """
        # 腐蚀 - 分离粘连区域
        eroded = cv2.erode(mask, self.brightness_erode_kernel, iterations=1)

        # 开运算 - 去除噪点
        opened = cv2.morphologyEx(eroded, cv2.MORPH_OPEN, self.brightness_open_kernel)

        # 面积过滤
        optimized_mask, contours = self._filter_by_area(
            opened,
            self.brightness_min_area,
            self.brightness_max_area
        )

        return optimized_mask, contours

    def _optimize_color_mask(
            self,
            mask: np.ndarray,
            color_name: str = ""
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        优化颜色掩码

        处理步骤：
        1. 开运算：去除噪点和小突出部分
        2. 闭运算：填充信号灯内部的小孔洞
        3. 高斯模糊 + 二值化：平滑边缘，消除不规则突出
        4. 面积过滤：去除过大/过小区域
        """
        # 记录原始轮廓数
        if Config.DEBUG_MODE and color_name:
            original_contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            original_count = len(original_contours)

        # 1. 开运算 - 去除噪点和突出部分
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=2)

        # 2. 闭运算 - 填充孔洞
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel, iterations=1)

        # 3. 高斯模糊 + 二值化 - 平滑边缘
        blurred = cv2.GaussianBlur(closed, (5, 5), sigmaX=0)
        _, smoothed = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

        # 4. 面积过滤
        optimized_mask, contours = self._filter_by_area(
            smoothed,
            self.color_min_area,
            self.color_max_area
        )

        if Config.DEBUG_MODE and color_name:
            print(f"      {color_name}: 原始 {original_count} -> 优化后 {len(contours)}")

        return optimized_mask, contours

    def _detect_by_brightness(
            self,
            image: np.ndarray
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
        """
        基于亮度的检测
        """
        enhance_result = self.enhancer.enhance(image)
        extract_result = self.extractor.extract(enhance_result['enhanced'])
        raw_mask = extract_result['final_binary']

        optimized_mask, contours = self._optimize_brightness_mask(raw_mask)

        if Config.DEBUG_MODE:
            raw_count = len(extract_result['contours'])
            print(f"    亮度检测: 原始 {raw_count} -> 优化后 {len(contours)}")

        return contours, optimized_mask, raw_mask

    def _detect_by_color(
            self,
            image: np.ndarray
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, Dict]:
        """
        基于颜色的检测
        """
        color_results = self.color_detector.detect_all_colors(image)

        h, w = image.shape[:2]
        raw_mask = np.zeros((h, w), dtype=np.uint8)
        optimized_mask = np.zeros((h, w), dtype=np.uint8)
        all_contours = []
        color_info = {}

        if Config.DEBUG_MODE:
            print("    颜色检测优化:")

        for color in ['red', 'yellow', 'green']:
            color_raw_mask = color_results[color]['mask']
            raw_mask = cv2.bitwise_or(raw_mask, color_raw_mask)

            # 优化该颜色掩码
            color_optimized_mask, contours = self._optimize_color_mask(
                color_raw_mask,
                color_name=color
            )

            optimized_mask = cv2.bitwise_or(optimized_mask, color_optimized_mask)
            all_contours.extend(contours)
            color_info[color] = len(contours)

        if Config.DEBUG_MODE:
            total_raw = sum(color_results[c]['count'] for c in ['red', 'yellow', 'green'])
            total_opt = sum(color_info.values())
            print(f"    颜色总计: 原始 {total_raw} -> 优化后 {total_opt}")

        return all_contours, optimized_mask, raw_mask, color_info

    def _smart_merge(
            self,
            brightness_contours: List[np.ndarray],
            color_contours: List[np.ndarray],
            image_shape: Tuple[int, int],
            iou_threshold: float = 0.3
    ) -> List[np.ndarray]:
        """
        智能合并轮廓
        """
        if not brightness_contours and not color_contours:
            return []

        h, w = image_shape
        merged_mask = np.zeros((h, w), dtype=np.uint8)

        # 颜色优先
        for contour in color_contours:
            cv2.drawContours(merged_mask, [contour], -1, 255, -1)

        # 添加不重叠的亮度轮廓
        for contour in brightness_contours:
            contour_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(contour_mask, [contour], -1, 255, -1)

            intersection = cv2.bitwise_and(merged_mask, contour_mask)
            intersection_area = np.sum(intersection > 0)
            contour_area = np.sum(contour_mask > 0)

            if contour_area > 0:
                overlap_ratio = intersection_area / contour_area
                if overlap_ratio < iou_threshold:
                    cv2.drawContours(merged_mask, [contour], -1, 255, -1)

        # 轻微膨胀合并接近轮廓
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        merged_mask = cv2.dilate(merged_mask, dilate_kernel, iterations=1)

        merged_contours, _ = cv2.findContours(
            merged_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        return list(merged_contours)

    def detect(
            self,
            image: np.ndarray,
            return_debug: bool = False
    ):
        """
        执行粗检测
        """
        h, w = image.shape[:2]

        brightness_contours = []
        color_contours = []

        debug_info = {
            'image_size': (w, h),
            'brightness_contours': 0,
            'color_contours': {},
            'merged_contours': 0,
            'num_selected': 0,
            'num_rejected': 0
        }

        # 亮度检测
        if self.use_brightness_detection:
            if Config.DEBUG_MODE:
                print("  [亮度检测]")
            brightness_contours, brightness_mask_opt, brightness_mask_raw = \
                self._detect_by_brightness(image)
            debug_info['brightness_contours'] = len(brightness_contours)
            debug_info['brightness_mask'] = brightness_mask_opt
            debug_info['brightness_mask_raw'] = brightness_mask_raw

        # 颜色检测
        if self.use_color_detection:
            if Config.DEBUG_MODE:
                print("  [颜色检测]")
            color_contours, color_mask_opt, color_mask_raw, color_info = \
                self._detect_by_color(image)
            debug_info['color_contours'] = color_info
            debug_info['color_mask'] = color_mask_opt
            debug_info['color_mask_raw'] = color_mask_raw

        # 智能合并
        if Config.DEBUG_MODE:
            print("  [智能合并]")
        merged_contours = self._smart_merge(
            brightness_contours, color_contours, (h, w)
        )
        debug_info['merged_contours'] = len(merged_contours)

        # 合并掩码
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        for contour in merged_contours:
            cv2.drawContours(combined_mask, [contour], -1, 255, -1)
        debug_info['combined_mask'] = combined_mask

        if Config.DEBUG_MODE:
            print(f"    合并后:  {len(merged_contours)} 个候选")

        # ROI筛选
        if Config.DEBUG_MODE:
            print("  [ROI筛选]")
        rois, rejected = self.selector.select(image, merged_contours)

        debug_info['num_candidates'] = len(merged_contours)
        debug_info['num_selected'] = len(rois)
        debug_info['num_rejected'] = len(rejected)
        debug_info['rejected_info'] = rejected

        if Config.DEBUG_MODE:
            print(f"    通过:  {len(rois)}, 拒绝: {len(rejected)}")

        if return_debug:
            return rois, debug_info
        return rois

    def visualize_detection(
            self,
            image: np.ndarray,
            rois: List,
            debug_info: Dict = None
    ) -> np.ndarray:
        """
        可视化检测结果
        """
        vis_image = image.copy()

        for i, roi in enumerate(rois):
            x, y, w, h = roi.bbox
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(vis_image, str(i + 1), (x + 5, y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if debug_info and 'rejected_info' in debug_info:
            for idx, contour, reason in debug_info['rejected_info']:
                cv2.drawContours(vis_image, [contour], -1, (0, 0, 255), 1)

        return vis_image


# 导出接口
__all__ = [
    'ImageEnhancer',
    'BlobExtractor',
    'ROISelector',
    'ROI',
    'ColorDetector',
    'CoarseDetector'
]