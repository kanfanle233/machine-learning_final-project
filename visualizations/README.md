# 可视化分析报告

## 生成时间
2026-06-11 21:36

## 图表总览

共生成 **25 张**可视化图表，保存在 `visualizations/` 目录。

---

## 📊 模型性能对比 (01-06)

| 图表 | 文件名 | 说明 |
|------|--------|------|
| 01 | `01_model_performance_comparison.png` | 模型性能对比柱状图 (Accuracy/F1/MCC) |
| 02 | `02_radar_comparison.png` | 多维度雷达图对比 |
| 03 | `03_sample_confidence_comparison.png` | 7条样例置信度对比 |
| 04 | `04_correctness_heatmap.png` | 预测正确性热力图 |
| 05 | `05_metrics_table.png` | 详细指标表格 |
| 06 | `06_confusion_matrices.png` | 混淆矩阵对比 |

---

## 📈 改进与提升 (07-10)

| 图表 | 文件名 | 说明 |
|------|--------|------|
| 07 | `07_improvement_comparison.png` | 相对于ML Baseline的改进对比 |
| 08 | `08_sample_detail_table.png` | 7条样例详细预测对比表 |
| 09 | `09_sample_accuracy.png` | 样例准确率汇总 |
| 10 | `10_confidence_distribution.png` | 置信度分布对比 |

---

## 📋 数据分析 (11-13)

| 图表 | 文件名 | 说明 |
|------|--------|------|
| 11 | `11_dataset_distribution.png` | 数据集分布 (类别比例/样本数) |
| 12 | `12_text_length_distribution.png` | 文本长度分布分析 |
| 13 | `13_data_quality_issues.png` | 数据质量问题可视化 |

---

## 🎯 收官状态 (14-16)

| 图表 | 文件名 | 说明 |
|------|--------|------|
| 14 | `14_acceptance_progress.png` | 收官达标进度图 |
| 15 | `15_comprehensive_radar.png` | 模型综合评分雷达图 |
| 16 | `16_project_architecture.png` | 项目架构图 |

---

## ⚡ 效率分析 (17-20)

| 图表 | 文件名 | 说明 |
|------|--------|------|
| 17 | `17_training_efficiency.png` | 训练效率对比 (时间/大小) |
| 18 | `18_performance_efficiency_tradeoff.png` | 性能vs效率权衡图 |
| 19 | `19_model_strengths_weaknesses.png` | 模型优劣势对比表 |
| 20 | `20_summary_dashboard.png` | 项目总结仪表盘 |

---

## 🔍 详细分析 (21-25)

| 图表 | 文件名 | 说明 |
|------|--------|------|
| 21 | `21_sentiment_keywords.png` | 正面/负面关键词分析 |
| 22 | `22_feature_importance.png` | TF-IDF 特征重要性 |
| 23 | `23_confidence_boxplot.png` | 置信度分布箱线图 |
| 24 | `24_transformer_confusion_detail.png` | Transformer混淆矩阵详细版 |
| 25 | `25_final_acceptance_dashboard.png` | 最终验收状态仪表盘 |

---

## 使用建议

### 论文/报告引用
- **核心对比**: 01, 02, 05, 06
- **样例验证**: 03, 04, 08, 09, 10
- **数据分析**: 11, 12, 13
- **项目总结**: 14, 15, 16, 20, 25

### 演示/汇报
- **快速总览**: 20 (Summary Dashboard) → 01 (Performance) → 25 (Final Status)
- **详细对比**: 02 (Radar) → 07 (Improvement) → 18 (Trade-off)
- **数据质量**: 11 (Distribution) → 12 (Length) → 13 (Issues)

---

## 关键发现可视化

### 1. 模型性能对比
![01_model_performance_comparison](visualizations/01_model_performance_comparison.png)

**结论**: Transformer 在所有指标上都优于其他模型

### 2. 多维度对比
![02_radar_comparison](visualizations/02_radar_comparison.png)

**结论**: Transformer 在 Accuracy、F1、MCC 三个维度全面领先

### 3. 样例验证
![04_correctness_heatmap](visualizations/04_correctness_heatmap.png)

**结论**: 我们的模型 100% 正确，jackietung 只有 57.1%

### 4. 置信度对比
![10_confidence_distribution](visualizations/10_confidence_distribution.png)

**结论**: 我们的模型置信度最高 (99.83%)，远超外部模型

### 5. 收官进度
![14_acceptance_progress](visualizations/14_acceptance_progress.png)

**结论**: 8/10 标准已达标，2 项极接近 (差距 < 0.03‰)

---

## 文件清单

```
visualizations/
├── 01_model_performance_comparison.png    (50 KB)
├── 02_radar_comparison.png                (179 KB)
├── 03_sample_confidence_comparison.png    (97 KB)
├── 04_correctness_heatmap.png             (30 KB)
├── 05_metrics_table.png                   (51 KB)
├── 06_confusion_matrices.png              (85 KB)
├── 07_improvement_comparison.png          (55 KB)
├── 08_sample_detail_table.png             (98 KB)
├── 09_sample_accuracy.png                 (41 KB)
├── 10_confidence_distribution.png         (57 KB)
├── 11_dataset_distribution.png            (70 KB)
├── 12_text_length_distribution.png        (143 KB)
├── 13_data_quality_issues.png             (66 KB)
├── 14_acceptance_progress.png             (52 KB)
├── 15_comprehensive_radar.png             (219 KB)
├── 16_project_architecture.png            (131 KB)
├── 17_training_efficiency.png             (52 KB)
├── 18_performance_efficiency_tradeoff.png (67 KB)
├── 19_model_strengths_weaknesses.png      (155 KB)
├── 20_summary_dashboard.png               (181 KB)
├── 21_sentiment_keywords.png              (106 KB)
├── 22_feature_importance.png              (69 KB)
├── 23_confidence_boxplot.png              (52 KB)
├── 24_transformer_confusion_detail.png    (71 KB)
└── 25_final_acceptance_dashboard.png      (146 KB)
```

**总大小**: ~4.7 MB

---

**生成完成**: 2026-06-11 21:36
