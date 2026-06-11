#!/usr/bin/env python3
"""
00_data_quality_check.py - Data Quality Analysis for Chinese Shopping Comments

Generates a comprehensive report on data quality issues including:
- Row counts and class distribution
- Null/empty text detection
- Duplicate detection (within and across sets)
- Cross-set leakage (exact text overlap)
- Conflict labels (same text with different labels)
- Text length distribution statistics
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# Fix for pandas FutureWarning
pd.set_option('future.no_silent_downcasting', True)


def load_data(data_dir: str) -> dict[str, pd.DataFrame]:
    """Load train, dev, test datasets."""
    data_dir = Path(data_dir)
    datasets = {}

    for split in ['train', 'dev', 'test']:
        # Try .txt first, then .csv
        txt_path = data_dir / f'{split}.txt'
        csv_path = data_dir / f'{split}.csv'

        if txt_path.exists():
            filepath = txt_path
            df = pd.read_csv(filepath, sep='\t', encoding='utf-8')
        elif csv_path.exists():
            filepath = csv_path
            df = pd.read_csv(filepath, encoding='utf-8')
        else:
            print(f"ERROR: Neither {txt_path} nor {csv_path} found")
            sys.exit(1)

        # Normalize column names
        if 'text_a' in df.columns and 'text' not in df.columns:
            df = df.rename(columns={'text_a': 'text'})

        df['text'] = df['text'].astype(str).fillna('')
        datasets[split] = df

    return datasets


def analyze_basic_stats(datasets: dict[str, pd.DataFrame]) -> dict:
    """Compute basic statistics for each dataset."""
    stats = {}

    for split, df in datasets.items():
        stats[split] = {
            'total_rows': len(df),
            'columns': list(df.columns),
            'null_counts': df.isnull().sum().to_dict(),
            'class_distribution': df['label'].value_counts().to_dict(),
            'class_ratio': df['label'].value_counts(normalize=True).to_dict(),
        }

    return stats


def find_empty_texts(datasets: dict[str, pd.DataFrame]) -> dict:
    """Find empty or whitespace-only texts."""
    empty_texts = {}

    for split, df in datasets.items():
        mask = df['text'].str.strip().str.len() == 0
        empty_indices = df[mask].index.tolist()
        empty_texts[split] = {
            'count': len(empty_indices),
            'indices': empty_indices[:20]  # First 20 for reporting
        }

    return empty_texts


def find_duplicates(datasets: dict[str, pd.DataFrame]) -> dict:
    """Find duplicate texts within each dataset."""
    duplicates = {}

    for split, df in datasets.items():
        dup_mask = df.duplicated(subset=['text'], keep=False)
        dup_groups = df[dup_mask].groupby('text').size()
        duplicates[split] = {
            'total_duplicate_rows': dup_mask.sum(),
            'unique_duplicate_texts': len(dup_groups),
            'examples': dup_groups.head(10).to_dict()
        }

    return duplicates


def find_cross_set_leakage(datasets: dict[str, pd.DataFrame]) -> dict:
    """Find exact text overlaps between train/dev/test sets."""
    sets = {split: set(df['text'].values) for split, df in datasets.items()}
    overlaps = {}

    for split1 in ['train', 'dev', 'test']:
        for split2 in ['train', 'dev', 'test']:
            if split1 >= split2:
                continue
            key = f"{split1}-{split2}"
            overlap = sets[split1] & sets[split2]
            overlaps[key] = {
                'count': len(overlap),
                'examples': list(overlap)[:20]  # First 20 for reporting
            }

    return overlaps


def find_conflict_labels(datasets: dict[str, pd.DataFrame]) -> dict:
    """Find texts that appear with different labels across datasets."""
    all_texts = {}

    for split, df in datasets.items():
        for _, row in df.iterrows():
            text = row['text']
            if text not in all_texts:
                all_texts[text] = set()
            all_texts[text].add(row['label'])

    # Find texts with multiple labels
    conflicts = {text: labels for text, labels in all_texts.items() if len(labels) > 1}

    return {
        'count': len(conflicts),
        'examples': dict(list(conflicts.items())[:20])
    }


def analyze_text_length(datasets: dict[str, pd.DataFrame]) -> dict:
    """Compute text length statistics."""
    length_stats = {}

    for split, df in datasets.items():
        lengths = df['text'].str.len()
        length_stats[split] = {
            'mean': float(lengths.mean()),
            'std': float(lengths.std()),
            'min': int(lengths.min()),
            'max': int(lengths.max()),
            'median': float(lengths.median()),
            'percentiles': {
                '25': float(lengths.quantile(0.25)),
                '50': float(lengths.quantile(0.50)),
                '75': float(lengths.quantile(0.75)),
                '95': float(lengths.quantile(0.95)),
            }
        }

    return length_stats


def generate_report(stats, empty_texts, duplicates, overlaps, conflicts, length_stats) -> str:
    """Generate formatted text report."""
    lines = []
    lines.append("=" * 80)
    lines.append("DATA QUALITY REPORT")
    lines.append("=" * 80)
    lines.append("")

    # Basic statistics
    lines.append("1. BASIC STATISTICS")
    lines.append("-" * 40)
    for split in ['train', 'dev', 'test']:
        s = stats[split]
        lines.append(f"\n{split.upper()}:")
        lines.append(f"  Total rows: {s['total_rows']}")
        lines.append(f"  Columns: {', '.join(s['columns'])}")
        lines.append(f"  Class distribution: {s['class_distribution']}")
        lines.append(f"  Class ratio: {s['class_ratio']}")
    lines.append("")

    # Empty texts
    lines.append("2. EMPTY TEXTS")
    lines.append("-" * 40)
    for split in ['train', 'dev', 'test']:
        et = empty_texts[split]
        lines.append(f"\n{split.upper()}: {et['count']} empty/whitespace-only texts")
        if et['indices']:
            lines.append(f"  Examples at indices: {et['indices']}")
    lines.append("")

    # Duplicates
    lines.append("3. DUPLICATES WITHIN DATASETS")
    lines.append("-" * 40)
    for split in ['train', 'dev', 'test']:
        dup = duplicates[split]
        lines.append(f"\n{split.upper()}:")
        lines.append(f"  Total duplicate rows: {dup['total_duplicate_rows']}")
        lines.append(f"  Unique duplicate texts: {dup['unique_duplicate_texts']}")
        if dup['examples']:
            lines.append(f"  Examples: {list(dup['examples'].keys())[:5]}")
    lines.append("")

    # Cross-set leakage
    lines.append("4. CROSS-SET LEAKAGE (Exact Text Overlap)")
    lines.append("-" * 40)
    for key, overlap in overlaps.items():
        lines.append(f"\n{key}: {overlap['count']} shared texts")
        if overlap['examples']:
            lines.append(f"  Examples: {overlap['examples'][:5]}")
    lines.append("")

    # Conflict labels
    lines.append("5. CONFLICT LABELS")
    lines.append("-" * 40)
    lines.append(f"\nTotal conflicts: {conflicts['count']}")
    if conflicts['examples']:
        for text, labels in list(conflicts['examples'].items())[:5]:
            lines.append(f"  Text: {text[:50]}... → Labels: {labels}")
    lines.append("")

    # Text length distribution
    lines.append("6. TEXT LENGTH DISTRIBUTION")
    lines.append("-" * 40)
    for split in ['train', 'dev', 'test']:
        ls = length_stats[split]
        lines.append(f"\n{split.upper()}:")
        lines.append(f"  Mean: {ls['mean']:.1f} chars")
        lines.append(f"  Std: {ls['std']:.1f} chars")
        lines.append(f"  Min/Max: {ls['min']}/{ls['max']} chars")
        lines.append(f"  Median: {ls['median']:.1f} chars")
        lines.append(f"  25/75/95 percentiles: {ls['percentiles']['25']:.1f}/{ls['percentiles']['75']:.1f}/{ls['percentiles']['95']:.1f}")
    lines.append("")

    lines.append("=" * 80)
    lines.append("END OF REPORT")
    lines.append("=" * 80)

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Data Quality Check for Chinese Shopping Comments"
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default='shopping_comments',
        help='Path to data directory containing train.csv, dev.csv, test.csv'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs',
        help='Path to output directory for quality report'
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading datasets...")
    datasets = load_data(args.data_dir)

    # Run analyses
    print("Analyzing basic statistics...")
    stats = analyze_basic_stats(datasets)

    print("Finding empty texts...")
    empty_texts = find_empty_texts(datasets)

    print("Finding duplicates...")
    duplicates = find_duplicates(datasets)

    print("Finding cross-set leakage...")
    overlaps = find_cross_set_leakage(datasets)

    print("Finding conflict labels...")
    conflicts = find_conflict_labels(datasets)

    print("Analyzing text length distribution...")
    length_stats = analyze_text_length(datasets)

    # Generate report
    print("Generating report...")
    report = generate_report(stats, empty_texts, duplicates, overlaps, conflicts, length_stats)

    # Save report
    report_path = output_dir / 'data_quality_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"\nReport saved to: {report_path}")
    print("\n" + report)


if __name__ == '__main__':
    main()
