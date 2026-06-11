# 中文购物评论情感分类 - 脚本使用指南

## 目录结构

```
project-root/
├── scripts/                    # 可复用脚本
│   ├── 00_data_quality_check.py
│   ├── 01_train_ml_baseline.py
│   ├── 02_train_bilstm.py
│   ├── 03_finetune_transformer.py
│   └── 04_predict.py
├── notebooks/
│   └── model_comparison_report.ipynb
├── outputs/                    # 输出结果
│   ├── data_quality_report.txt
│   ├── ml_baseline/
│   ├── bilstm/
│   └── transformer/
└── requirements.txt
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

说明：原始 `shopping_comments` 数据集未随仓库提交。运行训练脚本时请显式提供本地数据目录，例如 `/path/to/shopping_comments`。

### 2. 数据质量检查

```bash
python scripts/00_data_quality_check.py --data_dir /path/to/shopping_comments
```

输出：`outputs/data_quality_report.txt`

### 3. 训练传统 ML 基线

```bash
python scripts/01_train_ml_baseline.py \
    --data_dir /path/to/shopping_comments \
    --output_dir outputs \
    --seed 42
```

输出：`outputs/ml_baseline/` 包含：
- `metrics.json` - 指标汇总
- `classification_report.txt` - 分类报告
- `confusion_matrix.png` - 混淆矩阵
- `best_model.pkl` - 最佳模型

### 4. 训练 BiLSTM

```bash
python scripts/02_train_bilstm.py \
    --data_dir /path/to/shopping_comments \
    --output_dir outputs \
    --max_len 128 \
    --min_freq 2 \
    --embed_dim 128 \
    --hidden_dim 128 \
    --epochs 10 \
    --batch_size 256
```

输出：`outputs/bilstm/` 包含：
- `metrics.json` - 指标汇总
- `classification_report.txt` - 分类报告
- `confusion_matrix.png` - 混淆矩阵
- `training_curves.png` - 训练曲线
- `best_checkpoint.pt` - 最佳检查点

### 5. 训练 Transformer

```bash
python scripts/03_finetune_transformer.py \
    --data_dir /path/to/shopping_comments \
    --output_dir outputs \
    --model_name hfl/chinese-macbert-base \
    --max_len 128 \
    --epochs 3 \
    --batch_size 16 \
    --lr 2e-5 \
    --hf_endpoint https://hf-mirror.com
```

输出：`outputs/transformer/` 包含：
- `metrics.json` - 指标汇总
- `classification_report.txt` - 分类报告
- `confusion_matrix.png` - 混淆矩阵
- `final_model/` - 最终模型和分词器

### 6. 使用预测接口

```bash
# 使用传统 ML 模型
python scripts/04_predict.py \
    --model_type ml \
    --model_path outputs/ml_baseline/best_model.pkl \
    --text "这个手机很好用" "质量太差了"

# 使用 BiLSTM 模型
python scripts/04_predict.py \
    --model_type bilstm \
    --model_path outputs/bilstm/best_checkpoint.pt \
    --text "物流很快，包装也不错"

# 使用 Transformer 模型
python scripts/04_predict.py \
    --model_type transformer \
    --model_path outputs/transformer/final_model \
    --text "性价比很高，推荐购买" "服务态度很差"
```

### 7. 查看对比报告

```bash
cd notebooks
jupyter notebook model_comparison_report.ipynb
```

## 常用参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_dir` | `shopping_comments` | 数据目录路径 |
| `--output_dir` | `outputs` | 输出目录路径 |
| `--seed` | `42` | 随机种子 |
| `--device` | `auto` | 设备选择 (auto/cpu/cuda/mps) |
| `--max_len` | `128` | 最大序列长度 |
| `--epochs` | 视模型 | 训练轮数 |
| `--batch_size` | 视模型 | 批次大小 |

## 快速测试模式

使用 `--fast_dev_run` 参数进行快速验证：

```bash
# 快速测试 BiLSTM
python scripts/02_train_bilstm.py --fast_dev_run

# 快速测试 Transformer
python scripts/03_finetune_transformer.py --fast_dev_run
```

## 设备选择

脚本会自动选择可用设备：
- **CUDA** (NVIDIA GPU) - 优先
- **MPS** (Apple Silicon) - 次选
- **CPU** - 兜底

手动指定设备：
```bash
--device cpu    # 强制使用 CPU
--device cuda   # 强制使用 CUDA
--device mps    # 强制使用 MPS
```

## 输出指标说明

| 指标 | 全称 | 说明 |
|------|------|------|
| accuracy | Accuracy | 准确率 |
| precision | Precision | 精确率 |
| recall | Recall | 召回率 |
| f1 | F1 Score | F1 分数 |
| mcc | Matthews Correlation Coefficient | 马修斯相关系数 |
| kappa | Cohen's Kappa | 科恩卡帕系数 |
| log_loss | Log Loss | 对数损失 |

## 故障排除

### 1. 模型下载失败

如果 HuggingFace 模型下载超时，尝试使用镜像：

```bash
--hf_endpoint https://hf-mirror.com
```

或使用其他预训练模型：

```bash
--model_name bert-base-chinese
```

### 2. 内存不足

减小批次大小：

```bash
--batch_size 8  # 或更小
```

### 3. 缺少依赖

```bash
pip install -r requirements.txt
```

## 目标指标

基于现有 notebook 的最佳成绩：
- **F1 Score ≈ 0.9091** (传统 ML 基线)

脚本实现应该能复现或超越这个指标。
