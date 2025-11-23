# CIFAR-10 CNN 图像分类

使用 PyTorch 实现简单卷积神经网络（CNN）对 CIFAR-10 数据集进行图像分类。

## 环境与安装

```bash
pip install -r requirements.txt
```

主要依赖：`torch`、`torchvision`、`matplotlib`、`scikit-learn`、`numpy`。首次运行会自动下载 CIFAR-10 到 `./data`。

## 运行

```bash
python main.py
```

脚本会自动完成：

- 训练 CNN 模型（默认 50 个 epoch）；
- 在验证集和测试集上评估；
- 在 `outputs/` 下生成：
  - `loss_curve.png` / `acc_curve.png`（训练/验证曲线）；
  - `confusion_matrix.png`（测试集混淆矩阵）；
  - `sample_predictions.png`（样本预测可视化）。

终端最后会输出类似：

```text
Test Loss: 0.5681, Test Acc: 0.8064
```

## 模型与设置（简要）

- 模型：3 个卷积块（Conv+BN+ReLU+MaxPool） + GlobalAvgPool + FC(256→10)
- 损失：交叉熵（`CrossEntropyLoss`）
- 优化器：SGD（`lr=0.01`，`momentum=0.9`，`weight_decay=5e-4`）
- 学习率调度：`StepLR(step_size=20, gamma=0.1)`
- 批大小：128，默认训练轮数：50