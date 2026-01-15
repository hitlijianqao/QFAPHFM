# -*- coding: utf-8 -*-
"""
训练入口脚本
============
用于训练SVM分类模型。

使用方法：
    在PyCharm中直接运行此脚本

训练数据目录结构：
    data/train/
    ├── red/        # 红灯样本
    ├── green/      # 绿灯样本
    ├── yellow/     # 黄灯样本
    └── negative/   # 负样本
"""

from pathlib import Path
import sys

# 确保能导入项目模块
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import Config
from classification import SVMTrainer


def main():
    """
    训练模型的主函数
    """
    print("=" * 60)
    print("交通信号灯识别系统 - 模型训练")
    print("=" * 60)

    # 确保目录存在
    Config.ensure_dirs()

    # 检查训练数据
    train_dir = Config.TRAIN_DATA_DIR
    if not train_dir.exists():
        print(f"\n错误: 训练数据目录不存在: {train_dir}")
        print("\n请创建以下目录结构并放入训练样本:")
        print("  data/train/")
        print("  ├── red/      (红灯样本)")
        print("  ├── green/    (绿灯样本)")
        print("  ├── yellow/   (黄灯样本)")
        print("  └── negative/ (负样本)")
        return

    # 创建训练器
    trainer = SVMTrainer()

    # 加载训练数据
    try:
        total, counts = trainer.load_data(str(train_dir))
    except ValueError as e:
        print(f"\n错误: {e}")
        return

    # 检查样本数量
    min_samples = min(counts.values()) if counts else 0
    if min_samples < 10:
        print(f"\n警告: 某些类别样本数量过少 (最少:  {min_samples})")
        print("建议每个类别至少有50个样本")

    # 训练模型
    print("\n" + "-" * 40)
    training_info = trainer.train(use_grid_search=True)

    # 评估模型
    print("\n" + "-" * 40)
    metrics = trainer.evaluate(detailed=True)

    # 保存模型
    print("\n" + "-" * 40)
    trainer.save_model()

    # 可视化结果
    print("\n" + "-" * 40)
    try:
        trainer.visualize_results('training_results.png')
    except Exception as e:
        print(f"可视化失败: {e}")

    # 打印总结
    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)
    print(f"\n模型已保存到: {Config.SVM_MODEL_PATH}")
    print(f"测试集准确率: {metrics['accuracy']:.2%}")
    print("\n下一步:  运行 detect.py 进行检测测试")


if __name__ == '__main__':
    main()