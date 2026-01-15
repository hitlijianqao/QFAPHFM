# -*- coding: utf-8 -*-
"""
特征提取模块
============
封装归一化、四元数编码、QFAPHFM计算的完整流程。

使用示例：
    from feature_extraction import QFAPHFMExtractor

    extractor = QFAPHFMExtractor()
    features = extractor.extract(image)
    batch_features = extractor.extract_batch(image_list)

或者单独使用各组件：
    from feature_extraction import Normalizer, QuaternionEncoder, QFAPHFM
"""

from .normalizer import Normalizer
from .quaternion import QuaternionEncoder
from .qfaphfm import QFAPHFM, QFAPHFMExtractor, PolarGridCache

import numpy as np
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Config


class FeatureExtractorDemo:
    """
    特征提取模块完整演示
    """

    @staticmethod
    def run_demo():
        """
        运行完整的特征提取演示
        """
        import cv2
        import matplotlib.pyplot as plt

        # 创建测试图像集
        print("=" * 50)
        print("QFAPHFM 特征提取完整演示")
        print("=" * 50)

        # 1. 创建测试样本
        test_samples = FeatureExtractorDemo._create_test_samples()

        # 2. 初始化提取器
        extractor = QFAPHFMExtractor(
            target_size=(32, 32),
            max_order=6
        )
        print(f"\n特征提取器配置:")
        print(f"  - 目标尺寸: {extractor.target_size}")
        print(f"  - 最大阶数: {extractor.max_order}")
        print(f"  - 特征维度: {extractor.feature_dim}")

        # 3. 提取所有样本的特征
        all_features = []
        for sample in test_samples:
            features = extractor.extract(sample['image'])
            sample['features'] = features
            all_features.append(features)

        # 4. 分析特征
        print("\n特征分析:")
        for sample in test_samples:
            print(f"\n  [{sample['label']}]")
            print(f"    特征范围:  [{sample['features'].min():.4f}, {sample['features'].max():.4f}]")
            print(f"    特征均值: {sample['features'].mean():.4f}")
            print(f"    特征标准差:  {sample['features'].std():.4f}")

        # 5. 计算类内/类间距离
        print("\n类间距离分析:")
        classes = ['red', 'green', 'yellow', 'negative']
        for i, c1 in enumerate(classes):
            for j, c2 in enumerate(classes):
                if i < j:
                    s1 = next(s for s in test_samples if s['class'] == c1)
                    s2 = next(s for s in test_samples if s['class'] == c2)
                    dist = np.linalg.norm(s1['features'] - s2['features'])
                    print(f"  {c1} vs {c2}: {dist:.4f}")

        # 6. 可视化
        FeatureExtractorDemo._visualize_results(test_samples)

        print("\n演示完成!")

    @staticmethod
    def _create_test_samples() -> List[dict]:
        """
        创建测试样本
        """
        import cv2

        samples = []

        configs = [
            {'class': 'red', 'label': '红灯', 'color': (0, 0, 255)},
            {'class': 'green', 'label': '绿灯', 'color': (0, 255, 0)},
            {'class': 'yellow', 'label': '黄灯', 'color': (0, 255, 255)},
            {'class': 'negative', 'label': '干扰(车尾灯)', 'color': (50, 50, 180)},
        ]

        for cfg in configs:
            # 创建图像
            img = np.zeros((48, 48, 3), dtype=np.uint8)
            img[:, :] = (30, 30, 40)

            # 绘制圆形
            cv2.circle(img, (24, 24), 16, cfg['color'], -1)
            cv2.circle(img, (24, 24), 11,
                       tuple(min(255, c + 70) for c in cfg['color']), -1)

            samples.append({
                'class': cfg['class'],
                'label': cfg['label'],
                'image': img,
                'features': None
            })

        return samples

    @staticmethod
    def _visualize_results(samples: List[dict]):
        """
        可视化结果
        """
        import cv2
        import matplotlib.pyplot as plt

        n = len(samples)
        fig, axes = plt.subplots(3, n, figsize=(n * 3, 9))

        for i, sample in enumerate(samples):
            # 第一行：原图
            axes[0, i].imshow(cv2.cvtColor(sample['image'], cv2.COLOR_BGR2RGB))
            axes[0, i].set_title(sample['label'])
            axes[0, i].axis('off')

            # 第二行：特征柱状图
            features = sample['features']
            axes[1, i].bar(range(len(features)), features, color='steelblue')
            axes[1, i].set_title('QFAPHFM特征')
            axes[1, i].set_xlabel('��征索引')
            axes[1, i].set_ylabel('特征值')
            axes[1, i].set_ylim([0, max(0.5, features.max() * 1.1)])

            # 第三行：特征热力图（重塑为二维显示）
            # 将特征向量重塑为近似正方形
            feat_len = len(features)
            side = int(np.ceil(np.sqrt(feat_len)))
            # 填充到完整的正方形
            padded = np.zeros(side * side)
            padded[: feat_len] = features
            feat_2d = padded.reshape(side, side)

            im = axes[2, i].imshow(feat_2d, cmap='hot', aspect='auto')
            axes[2, i].set_title('特征热力图')
            axes[2, i].axis('off')

        # 添加行标签
        axes[0, 0].set_ylabel('原始图像', fontsize=12)
        axes[1, 0].set_ylabel('特征分布', fontsize=12)
        axes[2, 0].set_ylabel('特��热力图', fontsize=12)

        plt.suptitle('QFAPHFM 特征提取结果对比', fontsize=14)
        plt.tight_layout()
        plt.savefig('feature_extraction_demo_result.png', dpi=150)
        plt.show()

        print("可视化结果已保存到 feature_extraction_demo_result.png")


# 导出接口
__all__ = [
    'Normalizer',
    'QuaternionEncoder',
    'QFAPHFM',
    'QFAPHFMExtractor',
    'PolarGridCache',
    'FeatureExtractorDemo'
]

# 模块测试入口
if __name__ == '__main__':
    FeatureExtractorDemo.run_demo()