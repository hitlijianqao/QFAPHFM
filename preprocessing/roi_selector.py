# -*- coding: utf-8 -*-
"""
ROI选择器模块
=============
根据几何特征筛选候选区域，裁剪出待识别的感兴趣区域(ROI)。

主要功能：
1. 计算轮廓的几何特征（面积、长宽比、圆形度等）
2. 根据预设规则过滤不符合条件的轮廓
3. 从原图中裁剪ROI小图

筛选规则：
- 面积过小 → 噪点，丢弃
- 面积过大 → 路牌等大物体，丢弃
- 太细长 → 灯杆等，丢弃
- 圆形度过低 → 非圆形物体，丢弃
"""

import cv2
import numpy as np
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Config


@dataclass
class ROI:
    """
    ROI数据结构

    存储一个候选区域的所有信息

    属性：
        image: 裁剪出的ROI图像
        bbox: 边界框 (x, y, width, height)
        contour: 原始轮廓点集
        features: 几何特征字典
    """
    image: np.ndarray  # 裁剪的小图
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    contour: np.ndarray  # 原始轮廓
    features: dict  # 几何特征


class ROISelector:
    """
    ROI选择器类

    根据几何特征筛选候选轮廓，并从原图中裁剪ROI。

    属性：
        min_area: 最小面积阈值
        max_area: 最大面积阈值
        min_aspect_ratio: 最小长宽比
        max_aspect_ratio: 最大长宽比
        min_circularity: 最小圆形度
        padding_ratio: ROI边界扩展比例

    使用示例：
        selector = ROISelector()
        rois = selector.select(image, contours)
    """

    def __init__(
            self,
            min_area=None,
            max_area=None,
            min_aspect_ratio=None,
            max_aspect_ratio=None,
            min_circularity=None,
            padding_ratio=None
    ):
        """
        初始化ROI选择器

        所有参数默认从配置文件读取，也可以手动指定
        """
        self.min_area = min_area if min_area is not None else Config.MIN_AREA
        self.max_area = max_area if max_area is not None else Config.MAX_AREA
        self.min_aspect_ratio = min_aspect_ratio if min_aspect_ratio is not None else Config.MIN_ASPECT_RATIO
        self.max_aspect_ratio = max_aspect_ratio if max_aspect_ratio is not None else Config.MAX_ASPECT_RATIO
        self.min_circularity = min_circularity if min_circularity is not None else Config.MIN_CIRCULARITY
        self.padding_ratio = padding_ratio if padding_ratio is not None else Config.ROI_PADDING_RATIO

        if Config.DEBUG_MODE:
            print(f"[ROISelector] 初始化完成")
            print(f"  - 面积范围: {self.min_area} - {self.max_area}")
            print(f"  - 长宽比范围:  {self.min_aspect_ratio} - {self.max_aspect_ratio}")
            print(f"  - 最小圆形度: {self.min_circularity}")

    def calculate_features(self, contour):
        """
        计算单个轮廓的几何特征

        特征包括：
        - area: 轮廓面积
        - perimeter: 轮廓周长
        - bbox:  外接矩形 (x, y, w, h)
        - aspect_ratio: 长宽比 (h/w)
        - circularity:  圆形度 = 4π×面积/周长²
        - rectangularity: 矩形度 = 面积/外接矩形面积
        - center:  质心坐标 (cx, cy)

        参数：
            contour: 轮廓点集

        返回：
            features:  特征字典
        """
        features = {}

        # 面积
        area = cv2.contourArea(contour)
        features['area'] = area

        # 周长
        perimeter = cv2.arcLength(contour, closed=True)
        features['perimeter'] = perimeter

        # 外接矩形
        x, y, w, h = cv2.boundingRect(contour)
        features['bbox'] = (x, y, w, h)

        # 长宽比（高度/宽度）
        # 避免除以零
        aspect_ratio = h / w if w > 0 else 0
        features['aspect_ratio'] = aspect_ratio

        # 圆形度
        # 圆形度 = 4π × 面积 / 周长²
        # 完美圆形 = 1. 0，越不规则值越小
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2)
        else:
            circularity = 0
        features['circularity'] = circularity

        # 矩形度（填充率）
        # 矩形度 = 轮廓面积 / 外接矩形面积
        rect_area = w * h
        if rect_area > 0:
            rectangularity = area / rect_area
        else:
            rectangularity = 0
        features['rectangularity'] = rectangularity

        # 质心
        moments = cv2.moments(contour)
        if moments['m00'] != 0:
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
        else:
            cx, cy = x + w // 2, y + h // 2
        features['center'] = (cx, cy)

        # 最小外接圆
        (circle_x, circle_y), radius = cv2.minEnclosingCircle(contour)
        features['min_enclosing_circle'] = ((circle_x, circle_y), radius)

        return features

    def check_geometry(self, features):
        """
        检查几何特征是否符合筛选条件

        参数：
            features:  几何特征字典

        返回：
            is_valid: 是否通过筛选
            reject_reason: 如果未通过，返回拒绝原因；否则为None
        """
        area = features['area']
        aspect_ratio = features['aspect_ratio']
        circularity = features['circularity']

        # 检查面积
        if area < self.min_area:
            return False, f"面积过小: {area:.1f} < {self.min_area}"

        if area > self.max_area:
            return False, f"面积过大:  {area:.1f} > {self.max_area}"

        # 检查长宽比
        if aspect_ratio < self.min_aspect_ratio:
            return False, f"长宽比过小:  {aspect_ratio:.2f} < {self.min_aspect_ratio}"

        if aspect_ratio > self.max_aspect_ratio:
            return False, f"长宽比过大: {aspect_ratio:.2f} > {self.max_aspect_ratio}"

        # 检查圆形度
        if circularity < self.min_circularity:
            return False, f"圆形度过低: {circularity:.2f} < {self.min_circularity}"

        return True, None

    def filter_contours(self, contours):
        """
        批量筛选轮廓

        参数：
            contours: 轮廓列表

        返回：
            valid_contours: 通过筛选的轮廓列表
            valid_features: 对应的特征列表
            rejected:  被拒绝的轮廓及原因列表
        """
        valid_contours = []
        valid_features = []
        rejected = []

        for i, contour in enumerate(contours):
            # 计算特征
            features = self.calculate_features(contour)

            # 检查是否符合条件
            is_valid, reason = self.check_geometry(features)

            if is_valid:
                valid_contours.append(contour)
                valid_features.append(features)
            else:
                rejected.append((i, contour, reason))
                if Config.DEBUG_MODE:
                    print(f"  轮廓 {i} 被拒绝:  {reason}")

        if Config.DEBUG_MODE:
            print(f"[ROISelector] 筛选完成")
            print(f"  - 输入轮廓:  {len(contours)}")
            print(f"  - 通过筛选:  {len(valid_contours)}")
            print(f"  - 被拒绝: {len(rejected)}")

        return valid_contours, valid_features, rejected

    def extract_roi(self, image, contour, features, padding_ratio=None):
        """
        从原图中裁剪单个ROI

        参数：
            image: 原始图像
            contour: 轮廓
            features: 几何特征
            padding_ratio: 边界扩展比例

        返回：
            roi:  ROI数据对象
        """
        if padding_ratio is None:
            padding_ratio = self.padding_ratio

        x, y, w, h = features['bbox']
        img_h, img_w = image.shape[:2]

        # 计算扩展后的边界
        pad_w = int(w * padding_ratio)
        pad_h = int(h * padding_ratio)

        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(img_w, x + w + pad_w)
        y2 = min(img_h, y + h + pad_h)

        # 裁剪图像
        roi_image = image[y1:y2, x1:x2].copy()

        # 更新bbox为扩展后的坐标
        expanded_bbox = (x1, y1, x2 - x1, y2 - y1)

        # 创建ROI对象
        roi = ROI(
            image=roi_image,
            bbox=expanded_bbox,
            contour=contour,
            features=features
        )

        return roi

    def select(self, image, contours):
        """
        执行完整的ROI选择流程

        流程：
        1. 计算所有轮廓的几何特征
        2. 根据几何规则筛选
        3. 从原图裁剪ROI

        参数：
            image: 原始BGR图像
            contours: 轮廓列表

        返回：
            rois: ROI对象列表
            rejected:  被拒绝的轮廓信息列表
        """
        # 筛选轮廓
        valid_contours, valid_features, rejected = self.filter_contours(contours)

        # 裁剪ROI
        rois = []
        for contour, features in zip(valid_contours, valid_features):
            roi = self.extract_roi(image, contour, features)
            rois.append(roi)

        return rois, rejected

    def visualize_selection(self, image, rois, rejected=None):
        """
        可视化筛选结果

        参数：
            image:  原始图像
            rois:  通过筛选的ROI列表
            rejected: 被拒绝的轮廓列表

        返回：
            vis_image: 标注后的图像
        """
        vis_image = image.copy()

        # 绘制被拒绝的轮廓（红色）
        if rejected:
            for idx, contour, reason in rejected:
                cv2.drawContours(vis_image, [contour], -1, (0, 0, 255), 1)

        # 绘制通过筛选的ROI（绿色边框）
        for i, roi in enumerate(rois):
            x, y, w, h = roi.bbox
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # 标注序号和特征信息
            label = f"#{i}"
            cv2.putText(
                vis_image, label, (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )

            # 在框内标注圆形度
            circularity = roi.features['circularity']
            info = f"C:{circularity:.2f}"
            cv2.putText(
                vis_image, info, (x + 2, y + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1
            )

        return vis_image


class ROISelectorDemo:
    """
    ROI选择器演示类
    """

    @staticmethod
    def run_demo(image_path=None):
        """
        运行演示
        """
        import matplotlib.pyplot as plt
        from preprocessing.image_enhancer import ImageEnhancer, ImageEnhancerDemo
        from preprocessing.blob_extractor import BlobExtractor

        # 创建或加载测试图像
        if image_path and Path(image_path).exists():
            image = cv2.imread(str(image_path))
            print(f"加载图像: {image_path}")
        else:
            image = ImageEnhancerDemo._create_test_image()
            print("使用模拟测试图像")

        # 图像增强
        enhancer = ImageEnhancer()
        enhance_result = enhancer.enhance(image)

        # 光斑提取
        extractor = BlobExtractor()
        extract_result = extractor.extract(enhance_result['enhanced'])

        # ROI选择
        selector = ROISelector()
        rois, rejected = selector.select(image, extract_result['contours'])

        # 可视化筛选结果
        vis_image = selector.visualize_selection(image, rois, rejected)

        # 显示结果
        fig = plt.figure(figsize=(16, 10))

        # 原图与筛选结果
        ax1 = fig.add_subplot(2, 3, 1)
        ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax1.set_title('原始图像')
        ax1.axis('off')

        ax2 = fig.add_subplot(2, 3, 2)
        ax2.imshow(cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB))
        ax2.set_title(f'筛选结果 (绿色=通过, 红色=拒绝)')
        ax2.axis('off')

        # 显示提取的ROI
        ax3 = fig.add_subplot(2, 3, 3)
        if rois:
            # 创建ROI拼接图
            roi_display = ROISelectorDemo._create_roi_mosaic(rois)
            ax3.imshow(cv2.cvtColor(roi_display, cv2.COLOR_BGR2RGB))
            ax3.set_title(f'提取的ROI ({len(rois)}个)')
        else:
            ax3.text(0.5, 0.5, '没有提取到ROI', ha='center', va='center')
            ax3.set_title('提取的ROI')
        ax3.axis('off')

        # 显示各个ROI的详细信息
        for i, roi in enumerate(rois[: 3]):  # 最多显示3个
            ax = fig.add_subplot(2, 3, 4 + i)
            ax.imshow(cv2.cvtColor(roi.image, cv2.COLOR_BGR2RGB))

            features = roi.features
            info = f"ROI #{i}\n"
            info += f"面积: {features['area']:.0f}\n"
            info += f"长宽比:  {features['aspect_ratio']:.2f}\n"
            info += f"圆形度: {features['circularity']:.2f}"
            ax.set_title(info, fontsize=9)
            ax.axis('off')

        plt.tight_layout()
        plt.savefig('roi_selector_demo_result.png', dpi=150)
        plt.show()

        # 打印统计信息
        print(f"\n统计信息:")
        print(f"  - 原始轮廓数:  {len(extract_result['contours'])}")
        print(f"  - 通过筛选:  {len(rois)}")
        print(f"  - 被拒绝: {len(rejected)}")

        if rois:
            print(f"\n各ROI特征:")
            for i, roi in enumerate(rois):
                f = roi.features
                print(f"  ROI #{i}:  面积={f['area']:.0f}, "
                      f"长宽比={f['aspect_ratio']:.2f}, "
                      f"圆形度={f['circularity']:.2f}")

        print("\n结果已保存到 roi_selector_demo_result.png")

    @staticmethod
    def _create_roi_mosaic(rois, max_cols=4, cell_size=64):
        """
        创建ROI拼接展示图

        参数：
            rois: ROI列表
            max_cols: 最大列数
            cell_size: 每个单元格的大小

        返回：
            mosaic:  拼接后的图像
        """
        n = len(rois)
        if n == 0:
            return np.zeros((cell_size, cell_size, 3), dtype=np.uint8)

        cols = min(n, max_cols)
        rows = (n + cols - 1) // cols

        mosaic = np.zeros((rows * cell_size, cols * cell_size, 3), dtype=np.uint8)

        for i, roi in enumerate(rois):
            row = i // cols
            col = i % cols

            # 缩放ROI到cell_size
            resized = cv2.resize(roi.image, (cell_size, cell_size))

            y1 = row * cell_size
            x1 = col * cell_size
            mosaic[y1:y1 + cell_size, x1:x1 + cell_size] = resized

        return mosaic


# 模块测试入口
if __name__ == '__main__':
    ROISelectorDemo.run_demo()