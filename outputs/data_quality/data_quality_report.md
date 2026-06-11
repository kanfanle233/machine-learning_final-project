# Data Quality Report

Dataset: Chinese shopping comments sentiment classification.

## Split Profiles

### train

- Rows: 50219
- Label counts: {'0': 24892, '1': 25327}
- Bad labels: []
- Null text: 1
- Empty after strip: 1
- Empty after cleaning: 3
- Exact duplicate rows: 20
- Duplicate text rows: 31
- Text length quantiles: {'0.0': 0.0, '0.01': 6.0, '0.05': 11.0, '0.5': 34.0, '0.95': 183.0, '0.99': 370.82, '1.0': 2876.0}

### dev

- Rows: 6277
- Label counts: {'0': 3061, '1': 3216}
- Bad labels: []
- Null text: 0
- Empty after strip: 0
- Empty after cleaning: 0
- Exact duplicate rows: 0
- Duplicate text rows: 1
- Text length quantiles: {'0.0': 2.0, '0.01': 6.0, '0.05': 11.0, '0.5': 35.0, '0.95': 182.0, '0.99': 389.24, '1.0': 1328.0}

### test

- Rows: 6278
- Label counts: {'0': 3093, '1': 3185}
- Bad labels: []
- Null text: 0
- Empty after strip: 0
- Empty after cleaning: 0
- Exact duplicate rows: 0
- Duplicate text rows: 0
- Text length quantiles: {'0.0': 1.0, '0.01': 6.77, '0.05': 11.0, '0.5': 34.0, '0.95': 183.0, '0.99': 370.23, '1.0': 1131.0}

## Cross-Split Overlap

- train vs dev: 9 unique overlapping texts (0.1434% of dev unique texts)
- train vs test: 8 unique overlapping texts (0.1274% of test unique texts)
- dev vs test: 1 unique overlapping texts (0.0159% of test unique texts)

## Conflicting Labels

- Unique normalized texts with conflicting labels: 18
- Sample saved to `outputs/data_quality/conflicting_label_samples.csv`

## Recommended Checks

- Drop invalid labels, null text, and text that becomes empty after cleaning before modeling.
- Keep train/dev/test fixed for fair comparison with the original notebooks.
- Consider removing exact duplicate training rows and documenting cross-split overlaps before final reporting.
- Inspect conflicting labels because they can cap the apparent performance of stronger NLP models.
