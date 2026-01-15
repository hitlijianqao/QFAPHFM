# -*- coding: utf-8 -*-
"""
颜色检测器模块
==============
基于HSV颜色空间检测红、黄、绿色信号灯区域。
解决单纯使用亮度检测导致红灯/黄灯漏检的问题。
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import Config


class ColorDetector:
    """
    基于HSV颜色空间的信号灯检测器

    针对红、黄、绿三种颜色分别进行检测，
    弥补亮度检测对红灯/黄灯不敏感的问题。
    """

    def __init__(
            self,
            red_ranges: List[Tuple] = None,
            yellow_range: Tuple = None,
            green_range: Tuple = None,
            min_saturation: int = 70,
            min_value: int = 70
    ):
        """
        初始化颜色检测器

        参数：
            red_ranges: 红色HSV范围列表
            yellow_range: 黄色HSV范围
            green_range:  绿色HSV范围
            min_saturation:  最小饱和度
            min_value: 最小明度
        """
        # HSV颜色范围定义
        # OpenCV的HSV范围:  H:  0-180, S: 0-255, V: 0-255

        self.min_saturation = min_saturation
        self.min_value = min_value

        # 红色范围（红色在HSV中跨越0度，需要两个范围）
        if red_ranges is None:
            self.red_ranges = [
                (np.array([0, min_saturation, min_value]),
                 np.array([10, 255, 255])),
                (np.array([160, min_saturation, min_value]),
                 np.array([180, 255, 255]))
            ]
        else:
            self.red_ranges = red_ranges

        # 黄色范围
        if yellow_range is None:
            self.yellow_range = (
                np.array([15, min_saturation, min_value]),
                np.array([35, 255, 255])
            )
        else:
            self.yellow_range = yellow_range

        # 绿色范围
        if green_range is None:
            self.green_range = (
                np.array([35, min_saturation, min_value]),
                np.array([85, 255, 255])
            )
        else:
            self.green_range = green_range

        # 形态学操作核
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        if Config.DEBUG_MODE:
            print("[ColorDetector] 初始化完成")
            print(f"  最小饱和度: {min_saturation}")
            print(f"  最小明度: {min_value}")

    def detect_red(self, hsv_image: np.ndarray) -> np.ndarray:
        """
        检测红色区域

        参数：
            hsv_image:  HSV格式图像

        返回：
            mask: 红色区域掩码
        """
        mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)

        for lower, upper in self.red_ranges:
            m = cv2.inRange(hsv_image, lower, upper)
            mask = cv2.bitwise_or(mask, m)

        return mask

    def detect_yellow(self, hsv_image: np.ndarray) -> np.ndarray:
        """
        检测黄色区域
        """
        lower, upper = self.yellow_range
        mask = cv2.inRange(hsv_image, lower, upper)
        return mask

    def detect_green(self, hsv_image: np.ndarray) -> np.ndarray:
        """
        检测绿色区域
        """
        lower, upper = self.green_range
        mask = cv2.inRange(hsv_image, lower, upper)
        return mask

    def apply_morphology(self, mask: np.ndarray) -> np.ndarray:
        """
        应用形态学处理

        参数：
            mask: 二值掩码

        返回：
            processed:  处理后的掩码
        """
        # 开运算去除噪点
        processed = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)
        # 闭运算填充空洞
        processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, self.close_kernel)

        return processed

    def detect_single_color(
            self,
            image: np.ndarray,
            color: str
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        检测单一颜色

        参数：
            image:  BGR格式图像
            color: 颜色名称 ('red', 'yellow', 'green')

        返回：
            mask: 颜色掩码
            contours: 轮廓列表
        """
        # 转换到HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # 检测颜色
        if color == 'red':
            mask = self.detect_red(hsv)
        elif color == 'yellow':
            mask = self.detect_yellow(hsv)
        elif color == 'green':
            mask = self.detect_green(hsv)
        else:
            raise ValueError(f"未知颜色:  {color}")

        # 形态学处理
        mask = self.apply_morphology(mask)

        # 查找轮廓
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        return mask, list(contours)

    def detect_all_colors(
            self,
            image: np.ndarray
    ) -> Dict[str, Dict]:
        """
        检测所有颜色的信号灯区域

        参数：
            image: BGR格式图像

        返回：
            results: 各颜色的检测结果字典
        """
        # 转换到HSV（只转换一次）
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        results = {}
        total_contours = 0

        for color in ['red', 'yellow', 'green']:
            # 检测颜色
            if color == 'red':
                mask = self.detect_red(hsv)
            elif color == 'yellow':
                mask = self.detect_yellow(hsv)
            else:
                mask = self.detect_green(hsv)

            # 形态学处理
            mask = self.apply_morphology(mask)

            # 查找轮廓
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            results[color] = {
                'mask': mask,
                'contours': list(contours),
                'count': len(contours)
            }

            total_contours += len(contours)

            if Config.DEBUG_MODE:
                print(f"    {color}:  {len(contours)} 个候选区域")

        results['total'] = total_contours

        return results

    def get_combined_mask(
            self,
            image: np.ndarray
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        获取合并的颜色掩码和所有轮廓

        参数：
            image: BGR格式图像

        返回：
            combined_mask: 合并后的掩码
            all_contours: 所有颜色的轮廓列表
        """
        color_results = self.detect_all_colors(image)

        h, w = image.shape[:2]
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        all_contours = []

        for color in ['red', 'yellow', 'green']:
            combined_mask = cv2.bitwise_or(
                combined_mask,
                color_results[color]['mask']
            )
            all_contours.extend(color_results[color]['contours'])

        return combined_mask, all_contours


# 测试代码
if __name__ == '__main__':
    import matplotlib.pyplot as plt

    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 创建测试图像
    test_image = np.zeros((200, 400, 3), dtype=np.uint8)
    test_image[:, :] = (80, 80, 80)  # 灰色背景

    # 添加红、黄、绿色圆形
    cv2.circle(test_image, (80, 100), 30, (0, 0, 255), -1)  # 红色
    cv2.circle(test_image, (200, 100), 30, (0, 255, 255), -1)  # 黄色
    cv2.circle(test_image, (320, 100), 30, (0, 255, 0), -1)  # 绿色

    # 测试检测器
    detector = ColorDetector()
    results = detector.detect_all_colors(test_image)

    print("颜色检测测试:")
    for color in ['red', 'yellow', 'green']:
        print(f"  {color}: {results[color]['count']} 个")

    print("\n测试通过!")