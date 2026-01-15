# -*- coding: utf-8 -*-
"""
图像增强模块
============
负责图像预处理，通过色彩空间转换和顶帽变换突出亮斑区域。

主要功能：
1. BGR 转 LAB 色彩空间
2. 顶帽变换提取亮斑
3. 可选的对比度增强

原理说明：
- LAB色彩空间将亮度(L)与颜色(A、B)分离，便于单独处理亮度
- 顶帽变换 = 原图 - 开运算(原图)，能够提取比周围背景更亮的小区域
"""

import cv2
import numpy as np
import sys
from pathlib import Path

# 添加项目根目录到路径，确保能导入config模块
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Config


class ImageEnhancer:
    """
    图像增强器类

    用于预处理输入图像，突出信号灯等亮斑区域。

    属性：
        kernel_size:  顶帽变换的核大小
        kernel_shape: 核的形状（椭圆、矩形、十字）
        kernel:  预创建的形态学核

    使用示例：
        enhancer = ImageEnhancer()
        enhanced = enhancer.enhance(image)
    """

    def __init__(self, kernel_size=None, kernel_shape=None):
        """
        初始化图像增强器

        参数：
            kernel_size: 顶帽变换核大小，默认从配置读取
            kernel_shape: 核形状名称，默认从配置读取
        """
        # 从配置文件读取默认值，也可以手动指定
        self.kernel_size = kernel_size or Config.TOP_HAT_KERNEL_SIZE
        self.kernel_shape = kernel_shape or Config.TOP_HAT_KERNEL_SHAPE

        # 预创建形态学核，避免每次调用时重复创建
        shape_code = Config.get_morph_kernel_shape(self.kernel_shape)
        self.kernel = cv2.getStructuringElement(
            shape_code,
            (self.kernel_size, self.kernel_size)
        )

        if Config.DEBUG_MODE:
            print(f"[ImageEnhancer] 初始化完成")
            print(f"  - 核大小: {self.kernel_size}")
            print(f"  - 核形状: {self.kernel_shape}")

    def bgr_to_lab(self, image):
        """
        将BGR图像转换为LAB色彩空间

        LAB色彩空间的优点：
        - L通道：亮度，范围0-255
        - A通道：绿色到红色
        - B通道：蓝色到黄色
        - 亮度与颜色分离，便于单独处理

        参数：
            image: BGR格式的输入图像 (numpy数组)

        返回：
            lab_image: LAB格式的图像
            l_channel: 单独的亮度通道
        """
        # 检查输入
        if image is None:
            raise ValueError("输入图像为空")

        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError("输入必须是3通道BGR图像")

        # BGR 转 LAB
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        # 分离通道，只需要L通道
        l_channel, a_channel, b_channel = cv2.split(lab_image)

        return lab_image, l_channel

    def apply_tophat(self, l_channel):
        """
        对亮度通道应用顶帽变��

        顶帽变换原理：
        TopHat(I) = I - Opening(I)
        其中 Opening(I) = Dilate(Erode(I))

        效果：
        - 提取比周围背景更亮的小区域
        - 去除大面积的均匀亮区（如天空）
        - 保留信号灯这样的局部亮斑

        参数：
            l_channel: 亮度通道图像（单通道灰度图）

        返回：
            tophat_result: 顶帽变换结果
        """
        # 执行顶帽变换
        tophat_result = cv2.morphologyEx(
            l_channel,
            cv2.MORPH_TOPHAT,
            self.kernel
        )

        return tophat_result

    def enhance_contrast(self, image, clip_limit=2.0, grid_size=(8, 8)):
        """
        使用CLAHE增强对比度（可选步骤）

        CLAHE:  限制对比度自适应直方图均衡化
        对局部区域进行直方图均衡，避免过度增强

        参数：
            image: 输入的灰度图像
            clip_limit:  对比度限制阈值
            grid_size:  分块大小

        返回：
            enhanced:  增强后的图像
        """
        # 创建CLAHE对象
        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=grid_size
        )

        # 应用CLAHE
        enhanced = clahe.apply(image)

        return enhanced

    def enhance(self, image, use_clahe=False):
        """
        执行完整的图像增强流程

        流程：
        1. BGR 转 LAB
        2. 提取 L 通道
        3. （可选）CLAHE 对比度增强
        4. 顶帽变换提取亮斑

        参数：
            image: BGR格式的输入图像
            use_clahe: 是否使用CLAHE增强，默认False

        返回：
            result: 包含各阶段结果的字典
                - 'original': 原始图像
                - 'lab': LAB图像
                - 'l_channel': 亮度通道
                - 'enhanced': 顶帽变换结果（最终输出）
        """
        # 保存原图
        result = {'original': image.copy()}

        # 步骤1-2: BGR 转 LAB，提取 L 通道
        lab_image, l_channel = self.bgr_to_lab(image)
        result['lab'] = lab_image
        result['l_channel'] = l_channel

        # 步骤3: 可选的CLAHE增强
        if use_clahe:
            l_channel = self.enhance_contrast(l_channel)
            result['clahe'] = l_channel

        # 步骤4: 顶帽变换
        enhanced = self.apply_tophat(l_channel)
        result['enhanced'] = enhanced

        if Config.DEBUG_MODE:
            print(f"[ImageEnhancer] 增强完成")
            print(f"  - 输入尺寸: {image.shape}")
            print(f"  - 亮度范围: {l_channel.min()} - {l_channel.max()}")
            print(f"  - 增强后范围: {enhanced.min()} - {enhanced.max()}")

        return result


class ImageEnhancerDemo:
    """
    图像增强器演示类

    用于测试和可视化图像增强效果
    """

    @staticmethod
    def run_demo(image_path=None):
        """
        运行演示

        参数：
            image_path: 测试图像路径，如果为None则创建测试图像
        """
        import matplotlib.pyplot as plt

        # 创建或加载测试图像
        if image_path and Path(image_path).exists():
            image = cv2.imread(str(image_path))
            print(f"加载图像: {image_path}")
        else:
            # 创建模拟图像：深色背景上有几个亮斑
            image = ImageEnhancerDemo._create_test_image()
            print("使用模拟测试图像")

        # 创建增强器并处理
        enhancer = ImageEnhancer()
        result = enhancer.enhance(image, use_clahe=False)

        # 可视化结果
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # 原图（BGR转RGB显示）
        axes[0, 0].imshow(cv2.cvtColor(result['original'], cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('原始图像')
        axes[0, 0].axis('off')

        # L通道
        axes[0, 1].imshow(result['l_channel'], cmap='gray')
        axes[0, 1].set_title('L通道（亮度）')
        axes[0, 1].axis('off')

        # 顶帽变换结果
        axes[1, 0].imshow(result['enhanced'], cmap='gray')
        axes[1, 0].set_title('顶帽变换结果')
        axes[1, 0].axis('off')

        # 顶帽变换结果（热力图显示）
        axes[1, 1].imshow(result['enhanced'], cmap='hot')
        axes[1, 1].set_title('顶帽变换结果（热力图）')
        axes[1, 1].axis('off')

        plt.tight_layout()
        plt.savefig('enhancer_demo_result.png', dpi=150)
        plt.show()

        print("演示完成，结果已保存到 enhancer_demo_result.png")

    @staticmethod
    def _create_test_image():
        """
        创建用于测试的模拟图像

        返回：
            模拟的交通场景图像
        """
        # 创建深蓝色背景（模拟天空）
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        image[:, :] = (80, 60, 40)  # 深蓝灰色背景

        # 添加渐变天空
        for i in range(240):
            color = (80 + i // 3, 60 + i // 4, 40)
            image[i, :] = color

        # 添加模拟的红色信号灯（亮斑）
        cv2.circle(image, (200, 150), 15, (50, 50, 255), -1)  # 红灯
        cv2.circle(image, (200, 150), 12, (100, 100, 255), -1)  # 内圈更亮

        # 添加模拟的绿色信号灯
        cv2.circle(image, (440, 150), 15, (50, 255, 50), -1)  # 绿灯
        cv2.circle(image, (440, 150), 12, (100, 255, 100), -1)

        # 添加模拟的黄色信号灯
        cv2.circle(image, (320, 180), 12, (50, 255, 255), -1)  # 黄灯

        # 添加一些干扰物
        cv2.circle(image, (100, 350), 8, (100, 100, 200), -1)  # 车尾灯
        cv2.circle(image, (540, 350), 8, (100, 100, 200), -1)  # 车尾灯
        cv2.rectangle(image, (280, 300), (360, 380), (150, 150, 150), -1)  # 路牌

        return image


# 模块测试入口
if __name__ == '__main__':
    # 运行演示
    ImageEnhancerDemo.run_demo()