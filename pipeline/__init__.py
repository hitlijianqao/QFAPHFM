# -*- coding: utf-8 -*-
"""
主流程调度模块
==============
封装完整的交通信号灯检测流水线。

使用示例：

1. 基本使用：
    from pipeline import TrafficLightDetector

    detector = TrafficLightDetector()
    detector.load_model('models/svm_model. pkl')

    detections = detector.detect(image)
    for det in detections:
        print(f"{det.class_name}: {det.confidence:.2%}")

2. 可视化：
    detections, vis_image = detector.detect_and_visualize(image)
    cv2.imwrite("result.jpg", vis_image)

3. 视频处理：
    detector.detect_video("input.mp4", "output.mp4")

4. 批量处理：
    results = detector.process_directory("input_dir", "output_dir")
"""

from .detection import Detection, DetectionList, compute_iou, non_max_suppression
from .visualizer import Visualizer
from .detector import TrafficLightDetector

# 导出接口
__all__ = [
    'Detection',
    'DetectionList',
    'compute_iou',
    'non_max_suppression',
    'Visualizer',
    'TrafficLightDetector'
]

# 模块测试入口
if __name__ == '__main__':
    print("Pipeline模块加载成功！")
    print("\n可用组件:")
    print("  - TrafficLightDetector: 主检测器")
    print("  - Detection: 检测结果数据类")
    print("  - DetectionList: 检测结果列表")
    print("  - Visualizer: 可视化工具")