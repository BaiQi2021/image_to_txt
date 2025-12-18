# ViT-GPT2 图像描述生成模型

基于 Flickr8k 数据集的图像描述生成系统，使用 **Image-as-Prefix** 架构，结合 ViT 视觉编码器和 GPT-2 语言解码器。

## 🏗️ 架构说明

```
图像 → ViT Encoder → 投影层 → [视觉特征 + 文本Token] → GPT-2 Decoder → 生成描述
```

### 核心特点

- **预训练模型迁移学习**: 充分利用 ViT 和 GPT-2 的预训练知识
- **Image-as-Prefix**: 将图像特征作为视觉提示，引导 GPT-2 生成
- **小数据集友好**: 针对 Flickr8k (8000张图) 优化的训练策略
- **分阶段微调**: 先训练连接层，后解冻视觉编码器

## 📁 项目结构

```
Flickr8k/
├── config.py              # 配置文件
├── dataset.py             # 数据加载器
├── model.py               # ViT-GPT2 模型定义
├── train.py               # 训练脚本
├── evaluate.py            # 评估脚本
├── inference.py           # 推理脚本
├── requirements.txt       # 依赖包
├── Flicker8k_Dataset/     # 图像数据
├── Flickr8k_text/         # 标注数据
└── outputs/               # 输出目录
    ├── checkpoints/       # 模型检查点
    ├── logs/              # TensorBoard 日志
    └── results/           # 评估结果
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练模型

```bash
python train.py
```

训练配置 (在 `config.py` 中修改):
- Batch Size: 16 (根据显存调整)
- Epochs: 15
- Learning Rate: 5e-4
- ViT 解冻轮次: 第 5 轮

### 3. 评估模型

```bash
python evaluate.py
```

计算 BLEU-1/2/3/4 等指标。

### 4. 推理单张图像

```bash
python inference.py --image path/to/image.jpg --beam_search
```

可选参数:
- `--checkpoint`: 指定模型检查点路径
- `--beam_search`: 使用 Beam Search (生成质量更高)

## 📊 训练策略

### 阶段 1: 冻结 ViT (Epoch 1-5)
- 只训练投影层和 GPT-2
- 学习率: 5e-4
- 目标: 让 GPT-2 学会"理解"视觉特征

### 阶段 2: 解冻 ViT (Epoch 6-15)
- 端到端微调整个模型
- ViT 学习率: 1e-5 (更小，保持稳定)
- GPT-2 学习率: 5e-4
- 目标: 优化视觉-语言对齐

### 优化技术
- ✅ 线性预热 + 线性衰减
- ✅ 梯度裁剪 (max_norm=1.0)
- ✅ AdamW 优化器 (weight_decay=0.01)
- ✅ Label Smoothing (通过 -100 忽略图像部分的损失)

## 🎯 性能指标

训练完成后，模型将在测试集上评估以下指标:
- BLEU-1, BLEU-2, BLEU-3, BLEU-4
- 生成样例展示

## 🔧 超参数调优建议

如果遇到过拟合:
- 减少 epochs 到 10
- 增加 dropout (需修改模型代码)
- 使用数据增强

如果显存不足:
- 减小 batch_size 到 8 或 4
- 使用梯度累积 (需修改训练代码)

如果生成质量不佳:
- 增加 Beam Search 宽度到 7
- 调整 temperature
- 延长训练时间

## 📝 引用

如果使用本代码，请引用 Flickr8k 数据集:

```
M. Hodosh, P. Young and J. Hockenmaier (2013)
"Framing Image Description as a Ranking Task: Data, Models and Evaluation Metrics"
Journal of Artifical Intelligence Research, Volume 47, pages 853-899
```

## 📄 许可证

本项目仅供学习和研究使用。

