# -*- coding:  utf-8 -*-
"""
光斑提取模块
============
负责从增强后的图像中提取亮斑区域。

主要功能：
1. 阈值分割（二值化）
2. 形态学闭运算（填充孔洞）
3. 形态学开运算（去除噪点，可选）
4. 轮廓检测

处理流程：
增强图像 → 二值化 → 闭运算 → 开运算 → 轮廓检测 → 候选区域列表
"""

import cv2
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Config


class BlobExtractor:
    """
    光斑提取器类

    从增强后的灰度图像中提取亮斑的轮廓。

    属性：
        threshold_method: 二值化方法
        threshold_value:  固定阈值
        close_kernel:  闭运算形态学核
        open_kernel: 开运算形态学核（可选）

    使用示例：
        extractor = BlobExtractor()
        binary, contours = extractor.extract(enhanced_image)
    """

    def __init__(self, threshold_method=None, threshold_value=None):
        """
        初始化光斑提取器

        参数：
            threshold_method:  二值化方法 ('fixed', 'adaptive', 'otsu')
            threshold_value: 固定阈值（仅当method='fixed'时使用）
        """
        self.threshold_method = threshold_method or Config.THRESHOLD_METHOD
        self.threshold_value = threshold_value or Config.BINARY_THRESHOLD

        # 创建闭运算核
        close_shape = Config.get_morph_kernel_shape(Config.MORPH_CLOSE_KERNEL_SHAPE)
        self.close_kernel = cv2.getStructuringElement(
            close_shape,
            (Config.MORPH_CLOSE_KERNEL_SIZE, Config.MORPH_CLOSE_KERNEL_SIZE)
        )

        # 创建开运算核（用于去噪）
        if Config.ENABLE_MORPH_OPEN:
            self.open_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (Config.MORPH_OPEN_KERNEL_SIZE, Config.MORPH_OPEN_KERNEL_SIZE)
            )
        else:
            self.open_kernel = None

        if Config.DEBUG_MODE:
            print(f"[BlobExtractor] 初始化完成")
            print(f"  - 二值化方法:  {self.threshold_method}")
            print(f"  - 阈值:  {self.threshold_value}")

    def threshold_segment(self, enhanced_image):
        """
        对增强后的图像进行阈值分割

        将灰度图像转换为二值图像：
        - 亮斑区域 → 白色 (255)
        - 背景区域 → 黑色 (0)

        参数：
            enhanced_image: 增强后的灰度图像（顶帽变换结果）

        返回：
            binary_image: 二值化图像
        """
        if self.threshold_method == 'fixed':
            # 固定阈值法
            _, binary = cv2.threshold(
                enhanced_image,
                self.threshold_value,
                255,
                cv2.THRESH_BINARY
            )

        elif self.threshold_method == 'otsu':
            # 大津法（自动确定阈值）
            _, binary = cv2.threshold(
                enhanced_image,
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

        elif self.threshold_method == 'adaptive':
            # 自适应阈值法
            binary = cv2.adaptiveThreshold(
                enhanced_image,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                Config.ADAPTIVE_BLOCK_SIZE,
                Config.ADAPTIVE_C
            )

        else:
            raise ValueError(f"不支持的二值化方法:  {self.threshold_method}")

        return binary

    def morphological_close(self, binary_image):
        """
        对二值图像执行闭运算

        闭运算 = 先膨胀后腐蚀
        作用：
        - 填充亮斑内部的小孔洞
        - 连接邻近的小区域
        - 平滑轮廓边缘

        参数：
            binary_image: 二值图像

        返回：
            closed_image: 闭运算后的图像
        """
        closed = cv2.morphologyEx(
            binary_image,
            cv2.MORPH_CLOSE,
            self.close_kernel
        )

        return closed

    def morphological_open(self, binary_image):
        """
        对二值图像执行开运算（可选）

        开运算 = 先腐蚀后膨胀
        作用：
        - 去除小的噪点
        - 分离轻微连接的区域

        参数：
            binary_image:  二值图像

        ���回：
            opened_image: 开运算后的图像
        """
        if self.open_kernel is None:
            return binary_image

        opened = cv2.morphologyEx(
            binary_image,
            cv2.MORPH_OPEN,
            self.open_kernel
        )

        return opened

    def find_contours(self, binary_image):
        """
        在二值图像中查找所有轮廓

        参数：
            binary_image: 二值图像

        返回：
            contours:  轮廓列表，每个轮廓是一个点集
            hierarchy: 轮廓的层级关系
        """
        # OpenCV 4.x 返回两个值，3.x 返回三个值
        result = cv2.findContours(
            binary_image,
            cv2.RETR_EXTERNAL,  # 只检测最外层轮廓
            cv2.CHAIN_APPROX_SIMPLE  # 压缩轮廓点
        )

        # 兼容不同版本的OpenCV
        if len(result) == 3:
            _, contours, hierarchy = result
        else:
            contours, hierarchy = result

        return contours, hierarchy

    def extract(self, enhanced_image):
        """
        执行完整的光斑提取流程

        流程：
        1. 阈值分割
        2. 闭运算填充孔洞
        3. 开运算去除噪点（可选）
        4. 轮廓检测

        参数：
            enhanced_image:  增强后的灰度图像

        返回：
            result: 包含各阶段结果的字典
                - 'binary': 二值化结果
                - 'closed': 闭运算结果
                - 'opened':  开运算结���（如果启用）
                - 'final_binary': 最终二值图像
                - 'contours': 轮廓列表
                - 'hierarchy':  轮廓层级
        """
        result = {}

        # 步骤1:  阈值分割
        binary = self.threshold_segment(enhanced_image)
        result['binary'] = binary

        # 步骤2: 闭运算
        closed = self.morphological_close(binary)
        result['closed'] = closed

        # 步骤3: 开运算（可选）
        if Config.ENABLE_MORPH_OPEN:
            opened = self.morphological_open(closed)
            result['opened'] = opened
            final_binary = opened
        else:
            final_binary = closed

        result['final_binary'] = final_binary

        # 步骤4: 轮廓检测
        contours, hierarchy = self.find_contours(final_binary)
        result['contours'] = contours
        result['hierarchy'] = hierarchy

        if Config.DEBUG_MODE:
            print(f"[BlobExtractor] 提取完成")
            print(f"  - 检测到轮廓数量: {len(contours)}")

        return result


class BlobExtractorDemo:
    """
    光斑提取器演示类
    """

    @staticmethod
    def run_demo(image_path=None):
        """
        运行演示

        参数：
            image_path: 测试图像路径
        """
        import matplotlib.pyplot as plt
        from preprocessing.image_enhancer import ImageEnhancer, ImageEnhancerDemo

        # 创建或加载测试图像
        if image_path and Path(image_path).exists():
            image = cv2.imread(str(image_path))
            print(f"加载图像: {image_path}")
        else:
            image = ImageEnhancerDemo._create_test_image()
            print("使用模拟测试图像")

        # 先进行图像增强
        enhancer = ImageEnhancer()
        enhance_result = enhancer.enhance(image)
        enhanced = enhance_result['enhanced']

        # 进行光斑提取
        extractor = BlobExtractor()
        extract_result = extractor.extract(enhanced)

        # 在原图上绘制检测到的轮廓
        image_with_contours = image.copy()
        cv2.drawContours(
            image_with_contours,
            extract_result['contours'],
            -1,  # 绘制所有轮廓
            (0, 255, 0),  # 绿色
            2  # 线宽
        )

        # 可视化
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('原始图像')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(enhanced, cmap='gray')
        axes[0, 1].set_title('顶帽变换结果')
        axes[0, 1].axis('off')

        axes[0, 2].imshow(extract_result['binary'], cmap='gray')
        axes[0, 2].set_title('二值化结果')
        axes[0, 2].axis('off')

        axes[1, 0].imshow(extract_result['closed'], cmap='gray')
        axes[1, 0].set_title('闭运算结果')
        axes[1, 0].axis('off')

        axes[1, 1].imshow(extract_result['final_binary'], cmap='gray')
        axes[1, 1].set_title('最终二值图')
        axes[1, 1].axis('off')

        axes[1, 2].imshow(cv2.cvtColor(image_with_contours, cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title(f'检测到的轮廓 ({len(extract_result["contours"])}个)')
        axes[1, 2].axis('off')

        plt.tight_layout()
        plt.savefig('blob_extractor_demo_result.png', dpi=150)
        plt.show()

        print(f"演示完成，检测到 {len(extract_result['contours'])} 个轮廓")
        print("结果已保存到 blob_extractor_demo_result.png")


# 模块测试入口
if __name__ == '__main__':
    BlobExtractorDemo.run_demo()