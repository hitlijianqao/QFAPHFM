# -*- coding: utf-8 -*-
"""
四元数快速极谐波傅里叶矩 (QFAPHFM) 计算模块
=============================================
【重要修复】保留RGB通道的独立特征，使不同颜色可区分
"""

import numpy as np
from scipy.special import factorial
from typing import Dict, Optional, Tuple, List
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Config


class PolarGridCache:
    """
    极坐标网格缓存类
    """

    def __init__(self, height: int, width: int, max_order: int):
        self.height = height
        self.width = width
        self.max_order = max_order

        self.rho, self.theta, self.mask = self._compute_polar_grid()
        self.radial_table = self._build_radial_table()
        self.angular_table = self._build_angular_table()

    def _compute_polar_grid(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        H, W = self.height, self.width

        xs = np.linspace(-1.0, 1.0, W, dtype = np.float32)
        ys = np.linspace(-1.0, 1.0, H, dtype=np.float32)
        X, Y = np.meshgrid(xs, ys)

        rho = np.sqrt(X ** 2 + Y ** 2)
        theta = np.arctan2(Y, X)
        mask = rho <= 1.0

        return rho, theta, mask

    def _compute_zernike_radial(self, n: int, m: int) -> np.ndarray:
        m_abs = abs(m)

        if n < m_abs or (n - m_abs) % 2 != 0:
            return np.zeros_like(self.rho, dtype=np.float32)

        R = np.zeros_like(self.rho, dtype=np.float32)

        num_terms = (n - m_abs) // 2 + 1
        for s in range(num_terms):
            sign = (-1) ** s
            numerator = factorial(n - s, exact=True)
            denominator = (factorial(s, exact=True) *
                           factorial((n + m_abs) // 2 - s, exact=True) *
                           factorial((n - m_abs) // 2 - s, exact=True))
            coef = sign * numerator / denominator
            power = n - 2 * s
            R = R + coef * np.power(self.rho, power)

        return R.astype(np.float32)

    def _build_radial_table(self) -> np.ndarray:
        P = self.max_order
        H, W = self.height, self.width

        table = np.zeros((P + 1, P + 1, H, W), dtype=np.float32)

        for n in range(P + 1):
            for m in range(n + 1):
                if (n - m) % 2 == 0:
                    table[n, m] = self._compute_zernike_radial(n, m)

        return table

    def _build_angular_table(self) -> np.ndarray:
        M = self.max_order
        H, W = self.height, self.width

        table = np.zeros((M + 1, H, W), dtype=np.complex64)

        for m in range(M + 1):
            table[m] = np.exp(-1j * m * self.theta)

        return table

    def get_basis_function(self, n: int, m: int) -> np.ndarray:
        if n > self.max_order or m > self.max_order:
            raise ValueError(f"阶数超出范围: n={n}, m={m}, max={self.max_order}")

        R_nm = self.radial_table[n, m]
        exp_m = self.angular_table[m]
        basis = R_nm * exp_m
        basis = basis * self.mask

        return basis


class QFAPHFM:
    """
    四元数快速极谐波傅里叶矩计算器

    【关键改进】：
    - 保留RGB三通道的独立特征，而不是合并为单一模值
    - 这样红灯、绿灯等不同颜色可以被正确区分
    """

    def __init__(
            self,
            max_order: int = None,
            image_size: Tuple[int, int] = None,
            use_cache: bool = True,
            feature_mode: str = 'separate'  # 新增：特征模式
    ):
        """
        初始化QFAPHFM计算器

        参数：
            max_order:  最大阶数
            image_size:  输入图像尺寸
            use_cache:  是否使用缓存
            feature_mode: 特征模式
                - 'separate': 分离RGB通道（推荐，可区分颜色）
                - 'magnitude': 合并为模值（原始方式，无法区分颜色）
                - 'both': 同时包含分离特征和模值特征
        """
        self.max_order = max_order or Config.QFAPHFM_MAX_ORDER
        self.image_size = image_size or Config.ROI_SIZE
        self.use_cache = use_cache
        self.feature_mode = feature_mode

        self._cache: Optional[PolarGridCache] = None
        if self.use_cache:
            self._init_cache()

        self.feature_dim = self._compute_feature_dim()

        if Config.DEBUG_MODE:
            print(f"[QFAPHFM] 初始化完成")
            print(f"  - 最大阶数: {self.max_order}")
            print(f"  - 特征模式: {self.feature_mode}")
            print(f"  - 特征维度: {self.feature_dim}")

    def _init_cache(self):
        H, W = self.image_size
        self._cache = PolarGridCache(H, W, self.max_order)

    def _get_cache(self, height: int, width: int) -> PolarGridCache:
        if (self._cache is None or
                self._cache.height != height or
                self._cache.width != width):
            self._cache = PolarGridCache(height, width, self.max_order)
        return self._cache

    def _compute_feature_dim(self) -> int:
        """计算特征维度"""
        # 计算有效的(n,m)对数量
        n_moments = 0
        for n in range(self.max_order + 1):
            for m in range(n + 1):
                if (n - m) % 2 == 0:
                    n_moments += 1

        # 根据特征模式确定最终维度
        if self.feature_mode == 'separate':
            # 每个矩有3个通道的特征（R, G, B各自的模值）
            return n_moments * 3
        elif self.feature_mode == 'magnitude':
            # 每个矩只有1个合并的模值
            return n_moments
        elif self.feature_mode == 'both':
            # 3个分离特征 + 1个合并模值
            return n_moments * 4
        else:
            return n_moments * 3  # 默认使用separate

    def compute_single_moment(
            self,
            q_image: np.ndarray,
            n: int,
            m: int,
            cache: PolarGridCache
    ) -> np.ndarray:
        """
        计算单个(n, m)阶的四元数矩

        返回：
            moment: 三分量矩系数向量，shape=(3,)，复数类型
        """
        basis = cache.get_basis_function(n, m)
        weighted_basis = basis * cache.rho * cache.mask

        moments = np.zeros(3, dtype=np.complex64)

        for c in range(3):
            component = q_image[..., c + 1]  # i, j, k分量
            moments[c] = np.sum(component * weighted_basis)

        # 归一化
        norm_factor = np.sum(cache.mask)
        if norm_factor > 0:
            moments = moments / norm_factor

        return moments

    def compute_all_moments(self, q_image: np.ndarray) -> List[Tuple[int, int, np.ndarray]]:
        """计算所有阶数的四元数矩"""
        H, W, _ = q_image.shape
        cache = self._get_cache(H, W)

        moments = []

        for n in range(self.max_order + 1):
            for m in range(n + 1):
                if (n - m) % 2 != 0:
                    continue

                moment = self.compute_single_moment(q_image, n, m, cache)
                moments.append((n, m, moment))

        return moments

    def moments_to_features(
            self,
            moments: List[Tuple[int, int, np.ndarray]],
            mode: str = None
    ) -> np.ndarray:
        """
        将矩系数转换为特征向量

        【关键改进】：
        - 'separate' 模式保留各通道独立的模值，使颜色可区分

        参数：
            moments: 矩系数列表
            mode: 转换模式
                - 'separate': 分离RGB通道的模值 [|R|, |G|, |B|]
                - 'magnitude':  合并为单一模值 sqrt(|R|²+|G|²+|B|²)
                - 'both': 两者都包含

        返回：
            features: 特征向量
        """
        mode = mode or self.feature_mode

        if mode == 'separate':
            # 【推荐】分离各通道，保留颜色信息
            features = []
            for n, m, moment in moments:
                # 分别取R, G, B通道的模值
                for c in range(3):
                    features.append(np.abs(moment[c]))
            return np.array(features, dtype=np.float32)

        elif mode == 'magnitude':
            # 合并模式（原始方式，会丢失颜色区分能力）
            features = []
            for n, m, moment in moments:
                magnitude = np.linalg.norm(np.abs(moment))
                features.append(magnitude)
            return np.array(features, dtype=np.float32)

        elif mode == 'both':
            # 同时包含分离特征和合并特征
            features = []
            for n, m, moment in moments:
                # 先添加分离的通道模值
                for c in range(3):
                    features.append(np.abs(moment[c]))
                # 再添加合并的模值
                features.append(np.linalg.norm(np.abs(moment)))
            return np.array(features, dtype=np.float32)

        else:
            raise ValueError(f"未知的特征模式: {mode}")

    def normalize_features(
            self,
            features: np.ndarray,
            method: str = None
    ) -> np.ndarray:
        """对特征向量进行归一化"""
        method = method or Config.FEATURE_NORMALIZATION

        if method == 'none' or method is None:
            return features

        elif method == 'l2':
            norm = np.linalg.norm(features)
            if norm > 0:
                return features / norm
            return features

        elif method == 'minmax':
            min_val = np.min(features)
            max_val = np.max(features)
            if max_val - min_val > 0:
                return (features - min_val) / (max_val - min_val)
            return features

        elif method == 'zscore':
            mean_val = np.mean(features)
            std_val = np.std(features)
            if std_val > 0:
                return (features - mean_val) / std_val
            return features

        else:
            return features

    def extract_features(
            self,
            q_image: np.ndarray,
            normalize: bool = True
    ) -> np.ndarray:
        """
        从四元数图像提取QFAPHFM特征
        """
        moments = self.compute_all_moments(q_image)
        features = self.moments_to_features(moments)

        if normalize:
            features = self.normalize_features(features)

        return features

    def get_feature_names(self) -> List[str]:
        """获取特征名称列表"""
        names = []
        for n in range(self.max_order + 1):
            for m in range(n + 1):
                if (n - m) % 2 == 0:
                    if self.feature_mode == 'separate':
                        names.append(f"QFAPHFM_{n}_{m}_R")
                        names.append(f"QFAPHFM_{n}_{m}_G")
                        names.append(f"QFAPHFM_{n}_{m}_B")
                    elif self.feature_mode == 'magnitude':
                        names.append(f"QFAPHFM_{n}_{m}")
                    elif self.feature_mode == 'both':
                        names.append(f"QFAPHFM_{n}_{m}_R")
                        names.append(f"QFAPHFM_{n}_{m}_G")
                        names.append(f"QFAPHFM_{n}_{m}_B")
                        names.append(f"QFAPHFM_{n}_{m}_mag")
        return names


class QFAPHFMExtractor:
    """
    QFAPHFM特征提取器（封装完整流程）
    """

    def __init__(
            self,
            target_size: Tuple[int, int] = None,
            max_order: int = None,
            feature_mode: str = 'separate'  # 新增参数
    ):
        from .normalizer import Normalizer
        from .quaternion import QuaternionEncoder

        self.target_size = target_size or Config.ROI_SIZE
        self.max_order = max_order or Config.QFAPHFM_MAX_ORDER
        self.feature_mode = feature_mode

        self.normalizer = Normalizer(target_size=self.target_size)
        self.encoder = QuaternionEncoder()
        self.qfaphfm = QFAPHFM(
            max_order=self.max_order,
            image_size=self.target_size,
            feature_mode=self.feature_mode
        )

        if Config.DEBUG_MODE:
            print(f"[QFAPHFMExtractor] 初始化完成")
            print(f"  - 特征维度: {self.qfaphfm.feature_dim}")
            print(f"  - 特征模式: {self.feature_mode}")

    @property
    def feature_dim(self) -> int:
        return self.qfaphfm.feature_dim

    def extract(self, image: np.ndarray, is_bgr: bool = True) -> np.ndarray:
        normalized = self.normalizer.normalize(image, to_rgb=is_bgr)
        q_image = self.encoder.encode_image(normalized)
        features = self.qfaphfm.extract_features(q_image)
        return features

    def extract_batch(
            self,
            images: List[np.ndarray],
            is_bgr: bool = True,
            show_progress: bool = False
    ) -> np.ndarray:
        n_samples = len(images)
        features = np.zeros((n_samples, self.feature_dim), dtype=np.float32)

        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(enumerate(images), total=n_samples, desc="提取特征")
            except ImportError:
                iterator = enumerate(images)
        else:
            iterator = enumerate(images)

        for i, image in iterator:
            features[i] = self.extract(image, is_bgr)

        return features


# 演示类
class QFAPHFMDemo:
    @staticmethod
    def run_demo():
        import matplotlib.pyplot as plt
        import cv2

        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False

        # 创建测试图像
        test_images = []
        labels = ['红灯', '绿灯', '黄灯', '干扰']
        colors_bgr = [(0, 0, 255), (0, 255, 0), (0, 255, 255), (50, 50, 180)]

        for color in colors_bgr:
            img = np.zeros((48, 48, 3), dtype=np.uint8)
            img[:, :] = (30, 30, 30)
            cv2.circle(img, (24, 24), 16, color, -1)
            cv2.circle(img, (24, 24), 10,
                       tuple(min(255, c + 60) for c in color), -1)
            test_images.append(img)

        # 使用新的特征提取器
        extractor = QFAPHFMExtractor(max_order=6, feature_mode='separate')

        print(f"特征维度: {extractor.feature_dim}")
        print(f"特征名称示例: {extractor.qfaphfm.get_feature_names()[:6]}...")

        all_features = []
        for img, label in zip(test_images, labels):
            features = extractor.extract(img)
            all_features.append(features)
            print(f"\n{label}:")
            print(f"  特征范围: [{features.min():.6f}, {features.max():.6f}]")
            print(f"  前9维 (前3个矩的RGB): {features[:9]}")

        # 计算距离
        print("\n特征距离:")
        for i in range(len(all_features)):
            for j in range(i + 1, len(all_features)):
                dist = np.linalg.norm(all_features[i] - all_features[j])
                print(f"  {labels[i]} vs {labels[j]}: {dist:.4f}")

        # 可视化
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))

        for i, (img, label, features) in enumerate(zip(test_images, labels, all_features)):
            axes[0, i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[0, i].set_title(label)
            axes[0, i].axis('off')

            axes[1, i].bar(range(len(features)), features)
            axes[1, i].set_title('QFAPHFM特征')
            axes[1, i].set_xlabel('特征索引')
            axes[1, i].set_ylabel('特征值')

        plt.suptitle('QFAPHFM特征提取（修复后 - 颜色可区分）', fontsize=14)
        plt.tight_layout()
        plt.savefig('qfaphfm_fixed_demo.png', dpi=150)
        plt.show()

        print("\n结果已保存到 qfaphfm_fixed_demo.png")


if __name__ == '__main__':
    QFAPHFMDemo.run_demo()