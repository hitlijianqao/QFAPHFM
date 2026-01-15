# -*- coding: utf-8 -*-
"""
四元数编码模块
==============
将RGB图像编码为四元数表示，实现颜色与形状的联合编码。

四元数基础：
- 四元数形式：q = w + xi + yj + zk
- 其中 i, j, k 是虚数单位，满足 i² = j² = k² = ijk = -1
- 对于彩色图像，我们使用纯四元数：q = 0 + R·i + G·j + B·k

四元数编码的优势：
1. 将RGB三通道作为整体处理，保持颜色通道间的关联性
2. 支持四元数傅里叶变换，可以同时分析颜色和空间特征
3. 对于信号灯识别，能有效区分红、绿、黄三种颜色
"""

import numpy as np
import sys
from pathlib import Path
from typing import Tuple, Optional, Union

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Config


class QuaternionEncoder:
    """
    四元数编码器类

    将RGB图像编码为四元数格式，支持四元数的基本运算。

    四元数表示：
    - 标量部分（w）：设为0（纯四元数）
    - 向量部分（x, y, z）：对应R, G, B通道

    数据格式：
    - 单个四元数：shape = (4,)，顺序为 [w, x, y, z] 即 [0, R, G, B]
    - 四元数图像：shape = (H, W, 4)

    使用示例：
        encoder = QuaternionEncoder()
        q_image = encoder.encode_image(rgb_image)
    """

    def __init__(self, use_pure_quaternion: bool = True):
        """
        初始化四元数编码器

        参数：
            use_pure_quaternion: 是否使用纯四元数（w=0）
                                 True: q = 0 + Ri + Gj + Bk
                                 False:  q = 灰度 + Ri + Gj + Bk
        """
        self.use_pure_quaternion = use_pure_quaternion

        if Config.DEBUG_MODE:
            print(f"[QuaternionEncoder] 初始化完成")
            print(f"  - 使用纯四元数:  {self.use_pure_quaternion}")

    def encode_pixel(self, r: float, g: float, b: float) -> np.ndarray:
        """
        将单个RGB像素编码为四元数

        参数：
            r: 红色通道值 (0-1)
            g: 绿色通道值 (0-1)
            b: 蓝色通道值 (0-1)

        返回：
            q: 四元数 [w, x, y, z] = [0, r, g, b]
        """
        if self.use_pure_quaternion:
            w = 0.0
        else:
            # 使用灰度值作为标量部分
            w = 0.299 * r + 0.587 * g + 0.114 * b

        return np.array([w, r, g, b], dtype=np.float32)

    def encode_image(self, rgb_image: np.ndarray) -> np.ndarray:
        """
        将RGB图像编码为四元数图像

        参数：
            rgb_image: RGB格式图像，shape=(H, W, 3)，值域[0, 1]

        返回：
            q_image: 四元数图像，shape=(H, W, 4)
                     通道顺序：[w, i, j, k] = [0, R, G, B]
        """
        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise ValueError(f"输入必须是RGB图像，当前shape:  {rgb_image.shape}")

        h, w, _ = rgb_image.shape

        # 创建四元数图像
        q_image = np.zeros((h, w, 4), dtype=np.float32)

        if self.use_pure_quaternion:
            # 纯四元数：w = 0
            q_image[..., 0] = 0.0
        else:
            # 使用灰度值作为标量部分
            q_image[..., 0] = (0.299 * rgb_image[..., 0] +
                               0.587 * rgb_image[..., 1] +
                               0.114 * rgb_image[..., 2])

        # 向量部分：R, G, B
        q_image[..., 1] = rgb_image[..., 0]  # i 分量 = R
        q_image[..., 2] = rgb_image[..., 1]  # j 分量 = G
        q_image[..., 3] = rgb_image[..., 2]  # k 分量 = B

        return q_image

    @staticmethod
    def quaternion_conjugate(q: np.ndarray) -> np.ndarray:
        """
        计算四元数的共轭

        共轭定义：q* = w - xi - yj - zk

        参数：
            q: 四元数或四元数图像

        返回：
            q_conj: 共轭四元数
        """
        q_conj = q.copy()
        q_conj[..., 1:] = -q_conj[..., 1:]
        return q_conj

    @staticmethod
    def quaternion_norm(q: np.ndarray) -> np.ndarray:
        """
        计算四元数的模

        模定义：|q| = sqrt(w² + x² + y² + z²)

        参数：
            q: 四元数或四元数图像

        返回：
            norm:  四元数的模
        """
        return np.sqrt(np.sum(q ** 2, axis=-1))

    @staticmethod
    def quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """
        四元数乘法

        乘法规则：
        (w1 + x1i + y1j + z1k)(w2 + x2i + y2j + z2k)
        = (w1w2 - x1x2 - y1y2 - z1z2)
        + (w1x2 + x1w2 + y1z2 - z1y2)i
        + (w1y2 - x1z2 + y1w2 + z1x2)j
        + (w1z2 + x1y2 - y1x2 + z1w2)k

        参数：
            q1: 第一个四元数
            q2: 第二个四元数

        返回：
            result: 乘积四元数
        """
        w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
        w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]

        result = np.zeros_like(q1)
        result[..., 0] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        result[..., 1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        result[..., 2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        result[..., 3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

        return result

    @staticmethod
    def quaternion_to_rgb(q_image: np.ndarray) -> np.ndarray:
        """
        将四元数图像转换回RGB图像

        参数：
            q_image: 四元数图像，shape=(H, W, 4)

        返回：
            rgb_image: RGB图像，shape=(H, W, 3)
        """
        return q_image[..., 1:4].copy()

    def get_color_magnitude(self, q_image: np.ndarray) -> np.ndarray:
        """
        获取四元数图像的颜色幅度

        颜色幅度 = sqrt(R² + G² + B²)
        表示该像素的颜色"强度"

        参数：
            q_image: 四元数图像

        返回：
            magnitude:  颜色幅度图，shape=(H, W)
        """
        return np.sqrt(np.sum(q_image[..., 1:4] ** 2, axis=-1))


class QuaternionEncoderDemo:
    """
    四元数编码器演示类
    """

    @staticmethod
    def run_demo():
        """
        运行演示
        """
        import matplotlib.pyplot as plt
        import cv2

        # 创建测试图像：红绿黄三种颜色的圆形
        test_images = []
        labels = ['红灯', '绿灯', '黄灯']
        colors_bgr = [
            (0, 0, 255),  # 红色 (BGR)
            (0, 255, 0),  # 绿色
            (0, 255, 255),  # 黄色
        ]

        for color in colors_bgr:
            img = np.zeros((32, 32, 3), dtype=np.uint8)
            img[:, :] = (30, 30, 30)  # 深色背景
            cv2.circle(img, (16, 16), 12, color, -1)
            cv2.circle(img, (16, 16), 8,
                       tuple(min(255, c + 80) for c in color), -1)
            test_images.append(img)

        # 创建编码器
        encoder = QuaternionEncoder()

        # 可视化
        fig, axes = plt.subplots(3, 4, figsize=(14, 10))

        for i, (img, label) in enumerate(zip(test_images, labels)):
            # 转换为RGB并归一化
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

            # 四元数编码
            q_image = encoder.encode_image(rgb)

            # 显示原图
            axes[i, 0].imshow(rgb)
            axes[i, 0].set_title(f'{label} - 原图')
            axes[i, 0].axis('off')

            # 显示R通道（四元数i分量）
            axes[i, 1].imshow(q_image[..., 1], cmap='Reds')
            axes[i, 1].set_title('R通道 (i分量)')
            axes[i, 1].axis('off')

            # 显示G通道（四元数j分量）
            axes[i, 2].imshow(q_image[..., 2], cmap='Greens')
            axes[i, 2].set_title('G通道 (j分量)')
            axes[i, 2].axis('off')

            # 显示B通道（四元数k分量）
            axes[i, 3].imshow(q_image[..., 3], cmap='Blues')
            axes[i, 3].set_title('B通道 (k分量)')
            axes[i, 3].axis('off')

            # 打印四元数统计信息
            print(f"\n{label}的四元数统计:")
            print(f"  w分量范围: [{q_image[..., 0].min():.3f}, {q_image[..., 0].max():.3f}]")
            print(f"  i分量(R)范围: [{q_image[..., 1].min():.3f}, {q_image[..., 1].max():.3f}]")
            print(f"  j分量(G)范围: [{q_image[..., 2].min():.3f}, {q_image[..., 2].max():.3f}]")
            print(f"  k分量(B)范围: [{q_image[..., 3].min():.3f}, {q_image[..., 3].max():.3f}]")

        plt.suptitle('四元数编码演示 - RGB到四元数分量', fontsize=14)
        plt.tight_layout()
        plt.savefig('quaternion_demo_result.png', dpi=150)
        plt.show()

        print("\n演示完成，结果已保存到 quaternion_demo_result. png")


# 模块测试入口
if __name__ == '__main__':
    QuaternionEncoderDemo.run_demo()