# machine-learning_final-project

中文购物评论情感分类机器学习期末大作业  
Final Project for Machine Learning: Chinese Shopping Review Sentiment Classification

## 中文说明

### 项目简介

本项目围绕中文购物评论二分类任务展开，目标是将评论判定为：

- `label = 1`：正向评论
- `label = 0`：负向评论

项目包含三类核心方案：

- 传统机器学习基线：TF-IDF + LinearSVC / Logistic Regression / Random Forest / Voting Ensemble
- 深度学习方案：BiLSTM
- 预训练语言模型方案：BERT/Transformer 微调

### 当前结果摘要

基于本地验收结果，当前保留的代表性指标如下：

| 模型 | Accuracy | F1 | MCC |
|------|----------|----|-----|
| ML Baseline | 0.9087 | 0.9096 | 0.8175 |
| BiLSTM | 0.8861 | 0.8886 | 0.7722 |
| Transformer | 0.9527 | 0.9532 | 0.9054 |

说明：

- 当前仓库保留了代码、图表、报告和轻量指标文件。
- 大模型权重文件未纳入普通 Git 历史，以避免 GitHub 大文件限制问题。
- 最终验收使用的 Transformer 指标可在 [outputs/transformer/metrics.json](./outputs/transformer/metrics.json) 中查看。

### 仓库内容

```text
.
├── README.md
├── requirements.txt
├── scripts/
│   ├── 00_data_quality_check.py
│   ├── 01_train_ml_baseline.py
│   ├── 02_train_bilstm.py
│   ├── 03_finetune_transformer.py
│   ├── 04_predict.py
│   ├── run_all.sh
│   └── USAGE_GUIDE.md
├── notebooks/
│   └── model_comparison_report.ipynb
├── outputs/
│   ├── ml_baseline/
│   ├── bilstm/
│   ├── transformer/
│   └── *.md
└── visualizations/
```

### 数据集说明

原始训练数据 `shopping_comments` **没有随本仓库一并提交**。  
如果你要复现实验，请准备本地数据目录，并通过 `--data_dir` 显式传入：

```bash
python scripts/01_train_ml_baseline.py --data_dir /path/to/shopping_comments
```

数据目录通常应包含：

- `train.txt` 或 `train.csv`
- `dev.txt` 或 `dev.csv`
- `test.txt` 或 `test.csv`

### 快速开始

1. 安装依赖

```bash
pip install -r requirements.txt
```

2. 运行数据质量检查

```bash
python scripts/00_data_quality_check.py \
  --data_dir /path/to/shopping_comments \
  --output_dir outputs
```

3. 运行传统机器学习基线

```bash
python scripts/01_train_ml_baseline.py \
  --data_dir /path/to/shopping_comments \
  --output_dir outputs \
  --seed 42
```

4. 运行 BiLSTM

```bash
python scripts/02_train_bilstm.py \
  --data_dir /path/to/shopping_comments \
  --output_dir outputs \
  --epochs 10
```

5. 运行 Transformer 微调

```bash
python scripts/03_finetune_transformer.py \
  --data_dir /path/to/shopping_comments \
  --output_dir outputs \
  --model_name bert-base-chinese \
  --epochs 3 \
  --batch_size 4
```

6. 使用预测接口

```bash
python scripts/04_predict.py \
  --model_type transformer \
  --model_path /path/to/final_model \
  --text "物流很快，质量也不错"
```

### 结果与报告

仓库中保留了：

- 模型指标文件：`outputs/*/metrics.json`
- 分类报告：`outputs/*/classification_report.txt`
- 混淆矩阵图：`outputs/*/confusion_matrix.png`
- 收官检查与对比报告：`outputs/*.md`
- 汇总图表：`visualizations/*.png`

### 备注

- 本项目为课程期末大作业整理版。
- 如需完整本地模型目录，请在作者本机或备份目录中配合使用，不建议直接提交到普通 GitHub 仓库。

## English

### Project Overview

This project focuses on binary sentiment classification for Chinese shopping reviews:

- `label = 1`: positive review
- `label = 0`: negative review

The repository includes three modeling tracks:

- Traditional ML baselines: TF-IDF + LinearSVC / Logistic Regression / Random Forest / Voting Ensemble
- Deep learning baseline: BiLSTM
- Transformer-based fine-tuning: BERT-style pretrained language models

### Current Result Snapshot

The accepted local validation summary is:

| Model | Accuracy | F1 | MCC |
|------|----------|----|-----|
| ML Baseline | 0.9087 | 0.9096 | 0.8175 |
| BiLSTM | 0.8861 | 0.8886 | 0.7722 |
| Transformer | 0.9527 | 0.9532 | 0.9054 |

Notes:

- This repository keeps code, reports, visualizations, and lightweight metrics artifacts.
- Large model weight files are intentionally excluded from regular Git history due to GitHub size limits.
- The finalized transformer metrics can be inspected in [outputs/transformer/metrics.json](./outputs/transformer/metrics.json).

### Dataset Availability

The original `shopping_comments` dataset is **not bundled in this repository**.  
To reproduce the experiments, provide your own local dataset path explicitly:

```bash
python scripts/01_train_ml_baseline.py --data_dir /path/to/shopping_comments
```

Expected files:

- `train.txt` or `train.csv`
- `dev.txt` or `dev.csv`
- `test.txt` or `test.csv`

### Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the main scripts with an explicit dataset directory:

```bash
python scripts/00_data_quality_check.py --data_dir /path/to/shopping_comments --output_dir outputs
python scripts/01_train_ml_baseline.py --data_dir /path/to/shopping_comments --output_dir outputs
python scripts/02_train_bilstm.py --data_dir /path/to/shopping_comments --output_dir outputs
python scripts/03_finetune_transformer.py --data_dir /path/to/shopping_comments --output_dir outputs
```

Run prediction:

```bash
python scripts/04_predict.py \
  --model_type transformer \
  --model_path /path/to/final_model \
  --text "Fast delivery and good quality."
```

### Included Artifacts

The repository includes:

- metric summaries in `outputs/*/metrics.json`
- classification reports
- confusion matrix plots
- acceptance and comparison reports
- visualization dashboards in `visualizations/`

### Author

Fang Xinzhe / 方昕哲  
Machine Learning Final Project
