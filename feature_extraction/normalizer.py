# -*- coding: utf-8 -*-
"""
图像归一化模块
==============
负责将ROI图像归一化到统一尺寸和数值范围。

主要功能：
1. 尺寸归一化：统一缩放到固定大小（如32x32）
2. 强度归一化：将像素值映射到[0,1]区间
3. 可选的直方图均衡化增强

归一化的重要性：
- 保证不同距离拍摄的信号灯具有可比性
- 消除光照强度变化的影响
- 为后续的矩计算提供标准化输入
"""

import cv2
import numpy as np
import sys
from pathlib import Path
from typing import Tuple, Optional, List

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Config


class Normalizer:
    """
    图像归一化器类

    将ROI图像归一化到统一的尺寸和数值范围，
    为特征提取提供标准化的输入。

    属性：
        target_size: 目标尺寸 (width, height)
        normalize_intensity: 是否进行强度归一化
        equalize_hist: 是否进行直方图均衡化

    使用示例：
        normalizer = Normalizer(target_size=(32, 32))
        normalized = normalizer.normalize(roi_image)
    """

    def __init__(
            self,
            target_size: Tuple[int, int] = None,
            normalize_intensity: bool = True,
            equalize_hist: bool = False
    ):
        """
        初始化归一化器

        参数：
            target_size: 目标尺寸，默认从配置读取
            normalize_intensity: 是否归一化到[0,1]
            equalize_hist: 是否进行直方图均衡化
        """
        self.target_size = target_size or Config.ROI_SIZE
        self.normalize_intensity = normalize_intensity
        self.equalize_hist = equalize_hist

        if Config.DEBUG_MODE:
            print(f"[Normalizer] 初始化完成")
            print(f"  - 目标尺寸: {self.target_size}")
            print(f"  - 强度归一化:  {self.normalize_intensity}")

    def resize(self, image: np.ndarray, interpolation: int = None) -> np.ndarray:
        """
        将图像缩放到目标尺寸

        根据图像是放大还是缩小，自动选择最佳插值方法：
        - 缩小：使用 INTER_AREA（抗锯齿效果好）
        - 放大：使用 INTER_CUBIC（平滑效果好）

        参数：
            image: 输入图像
            interpolation: 插值方法，None表示自动选择

        返回：
            resized:  缩放后的图像
        """
        h, w = image.shape[:2]
        target_w, target_h = self.target_size

        # 自动选择插值方法
        if interpolation is None:
            if h * w > target_h * target_w:
                # 缩小图像，使用INTER_AREA
                interpolation = cv2.INTER_AREA
            else:
                # 放大图像，使用INTER_CUBIC
                interpolation = cv2.INTER_CUBIC

        resized = cv2.resize(image, (target_w, target_h), interpolation=interpolation)

        return resized

    def normalize_to_float(self, image: np.ndarray) -> np.ndarray:
        """
        将图像像素值归一化到[0, 1]区间

        参数：
            image: 输入图像（uint8类型，范围0-255）

        返回：
            normalized: 归一化后的图像（float32类型，范围0-1）
        """
        if image.dtype == np.float32 or image.dtype == np.float64:
            # 已经是浮点类型，检查范围
            if image.max() > 1.0:
                return (image / 255.0).astype(np.float32)
            return image.astype(np.float32)

        # 转换为float32并归一化
        normalized = image.astype(np.float32) / 255.0

        # 确保值在[0, 1]范围内
        normalized = np.clip(normalized, 0.0, 1.0)

        return normalized

    def equalize_histogram(self, image: np.ndarray) -> np.ndarray:
        """
        对图像进行直方图均衡化

        对于彩色图像，转换到LAB空间，只对L通道均衡化，
        保持颜色信息不变。

        参数：
            image: 输入图像（BGR格式）

        返回：
            equalized: 均衡化后的图像
        """
        if len(image.shape) == 2:
            # 灰度图直接均衡化
            return cv2.equalizeHist(image)

        # 彩色图：转换到LAB空间
        # 如果是浮点图像，先转换回uint8
        if image.dtype == np.float32 or image.dtype == np.float64:
            image_uint8 = (image * 255).astype(np.uint8)
        else:
            image_uint8 = image

        lab = cv2.cvtColor(image_uint8, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # 只对L通道均衡化
        l_eq = cv2.equalizeHist(l)

        # 合并通道并转回BGR
        lab_eq = cv2.merge([l_eq, a, b])
        equalized = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

        return equalized

    def bgr_to_rgb(self, image: np.ndarray) -> np.ndarray:
        """
        将BGR图像转换为RGB

        OpenCV读取的图像是BGR格式，但四元数编码需要RGB格式

        参数：
            image: BGR格式图像

        返回：
            rgb: RGB格式图像
        """
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def normalize(self, image: np.ndarray, to_rgb: bool = True) -> np.ndarray:
        """
        执行完整的归一化流程

        流程：
        1. 缩放到目标尺寸
        2. 可选的直方图均衡化
        3. 强度归一化到[0, 1]
        4. 可选的BGR转RGB

        参数：
            image:  输入的BGR图像
            to_rgb: 是否转换为RGB格式

        返回：
            normalized: 归一化后的图像
        """
        # 步骤1：缩放
        result = self.resize(image)

        # 步骤2：可选的直方图均衡化
        if self.equalize_hist:
            result = self.equalize_histogram(result)

        # 步骤3：BGR转RGB（在归一化之前，因为cvtColor需要uint8）
        if to_rgb and len(result.shape) == 3:
            result = self.bgr_to_rgb(result)

        # 步骤4：强度归一化
        if self.normalize_intensity:
            result = self.normalize_to_float(result)

        return result

    def normalize_batch(self, images: List[np.ndarray], to_rgb: bool = True) -> List[np.ndarray]:
        """
        批量归一化多个图像

        参数：
            images: 图像列表
            to_rgb: 是否转换为RGB

        返回：
            normalized_list: 归一化后的图像列表
        """
        return [self.normalize(img, to_rgb) for img in images]


class NormalizerDemo:
    """
    归一化器演示类
    """

    @staticmethod
    def run_demo():
        """
        运行演示
        """
        import matplotlib.pyplot as plt

        # 创建测试图像（模拟不同大小的ROI）
        test_images = []
        sizes = [(20, 25), (50, 45), (100, 80), (15, 18)]
        colors = [
            (0, 0, 255),  # 红色
            (0, 255, 0),  # 绿色
            (0, 255, 255),  # 黄色
            (255, 100, 100)  # 浅蓝（干扰）
        ]

        for size, color in zip(sizes, colors):
            img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            # 画一个圆形模拟信号灯
            center = (size[0] // 2, size[1] // 2)
            radius = min(size) // 3
            cv2.circle(img, center, radius, color, -1)
            # 添加一些渐变效果
            cv2.circle(img, center, radius // 2,
                       tuple(min(255, c + 50) for c in color), -1)
            test_images.append(img)

        # 创建归一化器
        normalizer = Normalizer(target_size=(32, 32))

        # 归一化所有图像
        normalized_images = normalizer.normalize_batch(test_images)

        # 可视化
        fig, axes = plt.subplots(2, len(test_images), figsize=(12, 6))

        for i, (original, normalized) in enumerate(zip(test_images, normalized_images)):
            # 原图（BGR转RGB显示）
            axes[0, i].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
            axes[0, i].set_title(f'原图\n{original.shape[1]}x{original.shape[0]}')
            axes[0, i].axis('off')

            # 归一化后（已经是RGB，直接显示）
            axes[1, i].imshow(normalized)
            axes[1, i].set_title(f'归一化\n32x32')
            axes[1, i].axis('off')

        axes[0, 0].set_ylabel('原始ROI', fontsize=12)
        axes[1, 0].set_ylabel('归一化后', fontsize=12)

        plt.suptitle('ROI归一化演示', fontsize=14)
        plt.tight_layout()
        plt.savefig('normalizer_demo_result.png', dpi=150)
        plt.show()

        print("演示完成，结果已保存到 normalizer_demo_result.png")


# 模块测试入口
if __name__ == '__main__':
    NormalizerDemo.run_demo()