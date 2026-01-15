# -*- coding: utf-8 -*-
"""
批量混合检测脚本
================
基于 test_hybrid_detection 的检测流程，对图像进行批量检测。

确保与 test_hybrid_detection 使用完全相同的检测流程和参数。

使用方法：
    python batch_detect_hybrid.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cv2
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from typing import List, Tuple, Dict, Optional
import json

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

from config.settings import Config
from preprocessing import CoarseDetector, ColorDetector
from feature_extraction import QFAPHFMExtractor
from classification import SVMClassifier
import matplotlib
import matplotlib.pyplot as plt


# 设置中文字体 - 更完善的方式
def setup_chinese_font():
    """设置中文字体"""
    import platform
    system = platform.system()

    if system == 'Windows':
        # Windows系统
        font_list = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi']
    elif system == 'Darwin':
        # macOS系统
        font_list = ['Arial Unicode MS', 'Heiti TC', 'STHeiti']
    else:
        # Linux系统
        font_list = ['WenQuanYi Micro Hei', 'Droid Sans Fallback', 'Noto Sans CJK']

    # 尝试设置字体
    for font in font_list:
        try:
            matplotlib.rcParams['font.sans-serif'] = [font] + matplotlib.rcParams['font.sans-serif']
            break
        except:
            continue

    matplotlib.rcParams['axes.unicode_minus'] = False


# 调用字体设置
setup_chinese_font()


class HybridBatchDetector:
    """
    混合批量检测器

    使用与 test_hybrid_detection 完全相同的检测流程
    """

    def __init__(self, model_path: str = None):
        """
        初始化检测器

        参数：
            model_path:  模型文件路径
        """
        print("=" * 60)
        print("初始化混合批量检测器")
        print("=" * 60)

        # 粗检测器 - 与 test_hybrid_detection 完全相同的参数
        self.coarse_detector = CoarseDetector(
            use_brightness_detection=True,
            use_color_detection=True,
            brightness_max_area=2000,
            brightness_min_area=20,
            color_max_area=3000,
            color_min_area=15
        )

        print("✓ 粗检测器初始化完成")
        print(f"  - 亮度检测:  {self.coarse_detector.use_brightness_detection}")
        print(f"  - 颜色检测: {self.coarse_detector.use_color_detection}")

        # 特征提取器
        self.feature_extractor = QFAPHFMExtractor(
            target_size=(32, 32),
            max_order=6,
            feature_mode='separate'
        )
        print("✓ 特征提取器初始化完成")

        # 分类器
        self.classifier = SVMClassifier()
        self.model_loaded = False

        # 加载模型
        if model_path is None:
            model_path = str(Config.SVM_MODEL_PATH)

        if Path(model_path).exists():
            if self.classifier.load_model(model_path):
                self.model_loaded = True
                print(f"✓ 分类模型加载成功: {model_path}")
            else:
                print(f"✗ 分类模型加载失败: {model_path}")
        else:
            print(f"✗ 模型文件不存在:  {model_path}")

        # 颜色定义
        self.colors = {
            'red': (0, 0, 255),
            'yellow': (0, 255, 255),
            'green': (0, 255, 0),
            'off': (128, 128, 128),
            'unknown': (255, 255, 255)
        }

        print("=" * 60)

    def detect_single(
            self,
            image: np.ndarray,
            confidence_threshold: float = 0.5
    ) -> Tuple[List[Dict], Dict]:
        """
        检测单张图像

        使用与 test_hybrid_detection 完全相同的流程

        参数：
            image: 输入图像 (BGR)
            confidence_threshold: 置信度阈值

        返回：
            detections: 检测结果列表
            debug_info: 调试信息
        """
        # 1. 粗检测 - 与 test_hybrid_detection 完全相同
        rois, debug_info = self.coarse_detector.detect(image, return_debug=True)

        detections = []

        # 如果模型未加载，只返回粗检测结果
        if not self.model_loaded:
            for i, roi in enumerate(rois):
                detections.append({
                    'id': i + 1,
                    'bbox': roi.bbox,
                    'class_name': 'unknown',
                    'confidence': 0.0,
                    'roi_image': roi.image
                })
            return detections, debug_info

        # 2. 对每个ROI进行特征提取和分类
        for i, roi in enumerate(rois):
            roi_image = roi.image

            if roi_image is None or roi_image.size == 0:
                continue

            # 特征提取
            try:
                features = self.feature_extractor.extract(roi_image)
            except Exception as e:
                print(f"    特征提取失败: {e}")
                continue

            # 分类
            try:
                result = self.classifier.predict(roi_image)
            except Exception as e:
                print(f"    分类失败: {e}")
                continue

            if result is None:
                continue

            # 过滤
            if result.confidence < confidence_threshold:
                continue

            if result.class_name == 'negative':
                continue

            detections.append({
                'id': len(detections) + 1,
                'bbox': roi.bbox,
                'class_name': result.class_name,
                'confidence': result.confidence,
                'roi_image': roi_image,
                'features': features
            })

        # 3. NMS去重
        detections = self._apply_nms(detections)

        return detections, debug_info

    def _apply_nms(
            self,
            detections: List[Dict],
            iou_threshold: float = 0.3
    ) -> List[Dict]:
        """
        应用非极大值抑制
        """
        if not detections:
            return []

        # 按置信度排序
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)

        keep = []

        while detections:
            best = detections.pop(0)
            keep.append(best)

            remaining = []
            for det in detections:
                iou = self._compute_iou(best['bbox'], det['bbox'])
                if iou < iou_threshold:
                    remaining.append(det)

            detections = remaining

        # 重新编号
        for i, det in enumerate(keep):
            det['id'] = i + 1

        return keep

    def _compute_iou(
            self,
            bbox1: Tuple[int, int, int, int],
            bbox2: Tuple[int, int, int, int]
    ) -> float:
        """
        计算IoU
        """
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2

        inter_x1 = max(x1, x2)
        inter_y1 = max(y1, y2)
        inter_x2 = min(x1 + w1, x2 + w2)
        inter_y2 = min(y1 + h1, y2 + h2)

        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0.0

        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        area1 = w1 * h1
        area2 = w2 * h2
        union_area = area1 + area2 - inter_area

        if union_area <= 0:
            return 0.0

        return inter_area / union_area

    def visualize(
            self,
            image: np.ndarray,
            detections: List[Dict],
            debug_info: Dict = None
    ) -> np.ndarray:
        """
        可视化检测结果
        """
        vis_image = image.copy()

        # # 绘制被拒绝的轮廓（如果有调试信息）
        # if debug_info and 'rejected_info' in debug_info:
        #     for idx, contour, reason in debug_info['rejected_info']:
        #         cv2.drawContours(vis_image, [contour], -1, (0, 0, 255), 1)

        # 绘制检测结果
        for det in detections:
            x, y, w, h = det['bbox']
            class_name = det['class_name']
            confidence = det['confidence']

            # 颜色
            color = self.colors.get(class_name, (255, 255, 255))

            # 边框
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, 2)

            # 标签
            label = f"{class_name}:  {confidence:.1%}"
            (label_w, label_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )

            cv2.rectangle(vis_image, (x, y - label_h - 10),
                          (x + label_w + 10, y), color, -1)
            cv2.putText(vis_image, label, (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # 序号
            cv2.putText(vis_image, str(det['id']), (x + w - 20, y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return vis_image

    def process_batch(
            self,
            image_dir: str,
            output_dir: str = None,
            confidence_threshold: float = 0.5,
            save_visualization: bool = True,
            save_detail_plot: bool = False,
            max_images: int = None
    ) -> List[Dict]:
        """
        批量处理图像

        参数：
            image_dir:  图像目录
            output_dir: 输出目录
            confidence_threshold:  置信度阈值
            save_visualization: 是否保存可视化结果
            save_detail_plot: 是否保存详细处理流程图
            max_images: 最大处理数量

        返回：
            all_results: 所有检测结果
        """
        image_path = Path(image_dir)
        if not image_path.exists():
            print(f"目录不存在: {image_dir}")
            return []

        # 收集图像
        extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = sorted([
            f for f in image_path.iterdir()
            if f.is_file() and f.suffix.lower() in extensions
        ])

        if max_images:
            image_files = image_files[:max_images]

        if not image_files:
            print("未找到图像文件")
            return []

        # 创建输出目录
        if output_dir is None:
            output_dir = image_path / f"detection_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        else:
            output_dir = Path(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 60}")
        print(f"批量检测开始")
        print(f"{'=' * 60}")
        print(f"输入目录: {image_dir}")
        print(f"输出目录: {output_dir}")
        print(f"图像数量:  {len(image_files)}")
        print(f"置信度阈值: {confidence_threshold}")
        print(f"{'=' * 60}\n")

        all_results = []

        for i, img_file in enumerate(image_files):
            print(f"[{i + 1}/{len(image_files)}] 处理:  {img_file.name}")

            # 读取图像
            image = cv2.imread(str(img_file))
            if image is None:
                print(f"  ✗ 无法读取图像")
                continue

            # 检测
            try:
                detections, debug_info = self.detect_single(
                    image, confidence_threshold
                )
            except Exception as e:
                print(f"  ✗ 检测失败: {e}")
                continue

            # 统计
            color_info = debug_info.get('color_contours', {})
            print(f"  粗检测: 亮度={debug_info.get('brightness_contours', 0)}, "
                  f"颜色(红={color_info.get('red', 0)}, "
                  f"黄={color_info.get('yellow', 0)}, "
                  f"绿={color_info.get('green', 0)}), "
                  f"合并={debug_info.get('merged_contours', 0)}")
            print(f"  最终检测: {len(detections)} 个目标")

            # 保存结果
            result = {
                'filename': img_file.name,
                'image_size': (image.shape[1], image.shape[0]),
                'num_detections': len(detections),
                'detections': [
                    {
                        'id': d['id'],
                        'bbox': d['bbox'],
                        'class_name': d['class_name'],
                        'confidence': float(d['confidence'])
                    }
                    for d in detections
                ],
                'debug': {
                    'brightness_contours': debug_info.get('brightness_contours', 0),
                    'color_contours': color_info,
                    'merged_contours': debug_info.get('merged_contours', 0),
                    'num_rejected': debug_info.get('num_rejected', 0)
                }
            }
            all_results.append(result)

            # 保存可视化
            if save_visualization:
                vis_image = self.visualize(image, detections, debug_info)
                vis_path = output_dir / f"detect_{img_file.stem}.jpg"
                cv2.imwrite(str(vis_path), vis_image)

            # 保存详细流程图
            if save_detail_plot:
                self._save_detail_plot(
                    image, detections, debug_info,
                    output_dir / f"detail_{img_file.stem}.png",
                    img_file.name
                )

            # 打印检测结果
            for det in detections:
                print(f"    [{det['id']}] {det['class_name']}: {det['confidence']:.1%}")

        # 保存汇总
        summary_path = output_dir / "detection_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

        # 打印汇总
        self._print_summary(all_results, output_dir)

        return all_results

    def _save_detail_plot(
            self,
            image: np.ndarray,
            detections: List[Dict],
            debug_info: Dict,
            output_path: Path,
            image_name: str
    ):
        """
        保存详细处理流程图（与 test_hybrid_detection 相同的可视化）
        """
        h, w = image.shape[:2]
        color_info = debug_info.get('color_contours', {})

        fig, axes = plt.subplots(2, 4, figsize=(20, 10))

        # 原图
        axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('1. 原始图像')
        axes[0, 0].axis('off')

        # 亮度掩码
        if 'brightness_mask' in debug_info:
            axes[0, 1].imshow(debug_info['brightness_mask'], cmap='gray')
            axes[0, 1].set_title(f'2. 亮度掩码\n候选: {debug_info.get("brightness_contours", 0)}')
        axes[0, 1].axis('off')

        # 颜色掩码
        if 'color_mask' in debug_info:
            axes[0, 2].imshow(debug_info['color_mask'], cmap='gray')
            axes[0, 2].set_title(f'3. 颜色掩码\n红:{color_info.get("red", 0)} '
                                 f'黄:{color_info.get("yellow", 0)} '
                                 f'绿:{color_info.get("green", 0)}')
        axes[0, 2].axis('off')

        # 合并掩码
        if 'combined_mask' in debug_info:
            axes[0, 3].imshow(debug_info['combined_mask'], cmap='gray')
            axes[0, 3].set_title(f'4. 合并掩码\n候选: {debug_info.get("merged_contours", 0)}')
        axes[0, 3].axis('off')

        # 候选区域
        img_candidates = image.copy()
        if 'rejected_info' in debug_info:
            for idx, contour, reason in debug_info['rejected_info']:
                cv2.drawContours(img_candidates, [contour], -1, (0, 0, 255), 1)
        for det in detections:
            x, y, w_roi, h_roi = det['bbox']
            cv2.rectangle(img_candidates, (x, y), (x + w_roi, y + h_roi), (0, 255, 0), 2)

        axes[1, 0].imshow(cv2.cvtColor(img_candidates, cv2.COLOR_BGR2RGB))
        axes[1, 0].set_title(f'5. 候选区域\n绿=通过, 红=拒绝')
        axes[1, 0].axis('off')

        # 最终结果
        vis_image = self.visualize(image, detections)
        axes[1, 1].imshow(cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB))
        axes[1, 1].set_title(f'6. 最终结果\n检测到: {len(detections)} 个')
        axes[1, 1].axis('off')

        # ROI展示
        if detections:
            roi_images = []
            max_size = 60
            for det in detections[: 6]:
                roi_img = det.get('roi_image')
                if roi_img is not None and roi_img.size > 0:
                    h_roi, w_roi = roi_img.shape[:2]
                    if h_roi > 0 and w_roi > 0:
                        scale = min(max_size / max(h_roi, 1), max_size / max(w_roi, 1))
                        new_size = (max(1, int(w_roi * scale)), max(1, int(h_roi * scale)))
                        roi_resized = cv2.resize(roi_img, new_size)
                        roi_images.append(roi_resized)

            if roi_images:
                max_h = max(img.shape[0] for img in roi_images)
                padded = []
                for img in roi_images:
                    pad_h = max_h - img.shape[0]
                    p = cv2.copyMakeBorder(img, 0, pad_h, 0, 0,
                                           cv2.BORDER_CONSTANT, value=(0, 0, 0))
                    padded.append(p)
                roi_concat = np.hstack(padded)
                axes[1, 2].imshow(cv2.cvtColor(roi_concat, cv2.COLOR_BGR2RGB))
                axes[1, 2].set_title('7. 检测到的ROI')
            else:
                axes[1, 2].text(0.5, 0.5, '无ROI', ha='center', va='center')
                axes[1, 2].set_title('7. 检测到的ROI')
        else:
            axes[1, 2].text(0.5, 0.5, '未检测到', ha='center', va='center')
            axes[1, 2].set_title('7. 检测到的ROI')
        axes[1, 2].axis('off')

        # 统计信息
        axes[1, 3].axis('off')
        stats_text = f"""
检测统计: 

亮度检测:  {debug_info.get('brightness_contours', 0)}

颜色检测: 
  红: {color_info.get('red', 0)}
  黄: {color_info.get('yellow', 0)}
  绿: {color_info.get('green', 0)}

合并后:  {debug_info.get('merged_contours', 0)}
通过:  {len(detections)}
拒绝: {debug_info.get('num_rejected', 0)}
        """
        axes[1, 3].text(0.1, 0.5, stats_text, fontsize=10,
                        verticalalignment='center', family='monospace',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 3].set_title('8. 统计信息')

        plt.suptitle(f'检测流程:  {image_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def _print_summary(self, all_results: List[Dict], output_dir: Path):
        """
        打印检测汇总
        """
        print(f"\n{'=' * 70}")
        print("检测汇总")
        print(f"{'=' * 70}")

        total_images = len(all_results)
        total_detections = sum(r['num_detections'] for r in all_results)

        # 统计各类别
        class_counts = {}
        for r in all_results:
            for d in r['detections']:
                cls = d['class_name']
                class_counts[cls] = class_counts.get(cls, 0) + 1

        print(f"\n处理图像: {total_images} 张")
        print(f"检测目标: {total_detections} 个")
        print(f"\n各类别统计:")
        for cls, count in sorted(class_counts.items()):
            print(f"  {cls}: {count} 个")

        # 详细列表
        print(f"\n{'文件名':<30} {'检测数':<10} {'详情':<30}")
        print("-" * 70)

        for r in all_results:
            details = ', '.join([
                f"{d['class_name']}({d['confidence']:.0%})"
                for d in r['detections']
            ]) or '无'
            print(f"{r['filename']:<30} {r['num_detections']:<10} {details:<30}")

        print("-" * 70)
        print(f"{'总计':<30} {total_detections: <10}")
        print(f"\n结果已保存到: {output_dir}")
        print(f"{'=' * 70}")


def main():
    print("=" * 60)
    print("混合检测批量处理工具")
    print("=" * 60)
    print("\n请选择:")
    print("  1. 批量检测（仅保存结果图）")
    print("  2. 批量检测（保存详细流程图）")
    print("  3. 测试单张图像")
    print("  0. 退出")
    print("-" * 40)

    try:
        choice = input("请选择 (0-3): ").strip()
    except EOFError:
        return

    if choice == '0':
        return

    # 创建检测器
    detector = HybridBatchDetector()

    if choice == '1' or choice == '2':
        # 批量检测
        try:
            image_dir = input("请输入图像目录:  ").strip()
        except EOFError:
            return

        if not image_dir or not Path(image_dir).exists():
            print(f"目录不存在:  {image_dir}")
            return

        try:
            threshold_input = input("置信度阈值 (默认0.5): ").strip()
            threshold = float(threshold_input) if threshold_input else 0.5
        except ValueError:
            threshold = 0.5

        try:
            max_input = input("最大处理数量 (回车=全部): ").strip()
            max_images = int(max_input) if max_input else None
        except ValueError:
            max_images = None

        save_detail = (choice == '2')

        detector.process_batch(
            image_dir=image_dir,
            confidence_threshold=threshold,
            save_visualization=True,
            save_detail_plot=save_detail,
            max_images=max_images
        )

    elif choice == '3':
        # 单张测试
        try:
            image_path = input("请输入图像路径: ").strip()
        except EOFError:
            return

        if not image_path or not Path(image_path).exists():
            print(f"文件不存在:  {image_path}")
            return

        image = cv2.imread(image_path)
        if image is None:
            print("无法读取图像")
            return

        detections, debug_info = detector.detect_single(image)

        print(f"\n检测结果:  {len(detections)} 个目标")
        for det in detections:
            print(f"  [{det['id']}] {det['class_name']}: {det['confidence']:.1%}")

        # 显示结果
        vis_image = detector.visualize(image, detections, debug_info)

        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB))
        plt.title(f"检测结果:  {len(detections)} 个目标")
        plt.axis('off')
        plt.tight_layout()
        plt.show()

    else:
        print("无效选择")


if __name__ == '__main__':
    main()