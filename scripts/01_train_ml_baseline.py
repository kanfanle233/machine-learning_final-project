#!/usr/bin/env python3
"""
01_train_ml_baseline.py - Traditional ML Baseline for Chinese Sentiment Classification

Implements multiple classical ML approaches:
- TF-IDF + LogisticRegression
- TF-IDF + LinearSVC
- TF-IDF + RandomForest
- Voting Ensemble of all three

Workflow: train → dev (model selection) → test (final evaluation)
"""

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, cohen_kappa_score, log_loss,
    classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import jieba

warnings.filterwarnings('ignore')


def load_data(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, dev, test datasets."""
    data_dir = Path(data_dir)

    def load_split(split: str) -> pd.DataFrame:
        txt_path = data_dir / f'{split}.txt'
        csv_path = data_dir / f'{split}.csv'

        if txt_path.exists():
            df = pd.read_csv(txt_path, sep='\t', encoding='utf-8')
        elif csv_path.exists():
            df = pd.read_csv(csv_path, encoding='utf-8')
        else:
            print(f"ERROR: Neither {txt_path} nor {csv_path} found")
            sys.exit(1)

        # Normalize column names
        if 'text_a' in df.columns and 'text' not in df.columns:
            df = df.rename(columns={'text_a': 'text'})

        df['text'] = df['text'].astype(str).fillna('')
        return df

    train_df = load_split('train')
    dev_df = load_split('dev')
    test_df = load_split('test')

    return train_df, dev_df, test_df


def tokenize_chinese(text: str) -> str:
    """Tokenize Chinese text using jieba."""
    return ' '.join(jieba.cut(text))


def preprocess_texts(texts: pd.Series) -> pd.Series:
    """Apply tokenization to a series of texts."""
    print("Tokenizing texts with jieba...")
    return texts.apply(tokenize_chinese)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray = None) -> dict:
    """Compute comprehensive classification metrics."""
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, average='binary')),
        'recall': float(recall_score(y_true, y_pred, average='binary')),
        'f1': float(f1_score(y_true, y_pred, average='binary')),
        'mcc': float(matthews_corrcoef(y_true, y_pred)),
        'kappa': float(cohen_kappa_score(y_true, y_pred)),
    }

    if y_proba is not None:
        metrics['log_loss'] = float(log_loss(y_true, y_proba))

    return metrics


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path, title: str = "Confusion Matrix"):
    """Generate and save confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative (0)', 'Positive (1)'],
                yticklabels=['Negative (0)', 'Positive (1)'])
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def build_models() -> dict[str, Pipeline]:
    """Build ML model pipelines."""
    models = {
        'logistic_regression': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=50000, ngram_range=(1, 2))),
            ('clf', LogisticRegression(C=1.0, max_iter=1000, random_state=42))
        ]),
        'linear_svc': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=50000, ngram_range=(1, 2))),
            ('clf', LinearSVC(C=1.0, max_iter=1000, random_state=42))
        ]),
        'random_forest': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=50000, ngram_range=(1, 2))),
            ('clf', RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42, n_jobs=-1))
        ]),
    }

    # Voting ensemble
    models['voting_ensemble'] = VotingClassifier(
        estimators=[
            ('lr', models['logistic_regression']),
            ('svc', models['linear_svc']),
            ('rf', models['random_forest'])
        ],
        voting='hard'
    )

    return models


def main():
    parser = argparse.ArgumentParser(
        description="Traditional ML Baseline for Chinese Sentiment Classification"
    )
    parser.add_argument('--data_dir', type=str, default='shopping_comments',
                        help='Path to data directory')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Path to output directory')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (cpu/cuda/mps/auto)')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir) / 'ml_baseline'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading datasets...")
    train_df, dev_df, test_df = load_data(args.data_dir)

    print(f"Train: {len(train_df)} samples")
    print(f"Dev: {len(dev_df)} samples")
    print(f"Test: {len(test_df)} samples")

    # Preprocess texts
    X_train = preprocess_texts(train_df['text'])
    X_dev = preprocess_texts(dev_df['text'])
    X_test = preprocess_texts(test_df['text'])

    y_train = train_df['label'].values
    y_dev = dev_df['label'].values
    y_test = test_df['label'].values

    # Build models
    print("\nBuilding models...")
    models = build_models()

    # Train and evaluate on dev set
    print("\nTraining and evaluating models on dev set...")
    dev_results = {}

    for name, model in tqdm(models.items(), desc="Training models"):
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        # Dev predictions
        y_dev_pred = model.predict(X_dev)

        # Get probabilities if available
        y_dev_proba = None
        if hasattr(model, 'predict_proba'):
            y_dev_proba = model.predict_proba(X_dev)[:, 1]

        dev_metrics = compute_metrics(y_dev, y_dev_pred, y_dev_proba)
        dev_results[name] = dev_metrics

        print(f"  Dev F1: {dev_metrics['f1']:.4f}")

    # Select best model on dev set
    best_model_name = max(dev_results, key=lambda k: dev_results[k]['f1'])
    best_model = models[best_model_name]
    print(f"\nBest model on dev: {best_model_name} (F1={dev_results[best_model_name]['f1']:.4f})")

    # Final evaluation on test set
    print("\nEvaluating best model on test set...")
    y_test_pred = best_model.predict(X_test)
    y_test_proba = None
    if hasattr(best_model, 'predict_proba'):
        y_test_proba = best_model.predict_proba(X_test)[:, 1]

    test_metrics = compute_metrics(y_test, y_test_pred, y_test_proba)

    # Generate outputs
    print("\nSaving outputs...")

    # Classification report
    report = classification_report(y_test, y_test_pred,
                                   target_names=['Negative (0)', 'Positive (1)'])
    report_path = output_dir / 'classification_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"Best Model: {best_model_name}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    # Metrics JSON
    metrics_output = {
        'best_model': best_model_name,
        'dev_results': dev_results,
        'test_metrics': test_metrics
    }
    metrics_path = output_dir / 'metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_output, f, indent=2, ensure_ascii=False)

    # Confusion matrix
    cm_path = output_dir / 'confusion_matrix.png'
    plot_confusion_matrix(y_test, y_test_pred, cm_path,
                          title=f"Test Set Confusion Matrix\nBest Model: {best_model_name}")

    # Save best model
    model_path = output_dir / 'best_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Best Model: {best_model_name}")
    print(f"\nDev Metrics:")
    for metric, value in dev_results[best_model_name].items():
        print(f"  {metric}: {value:.4f}")
    print(f"\nTest Metrics:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")

    print(f"\nOutputs saved to: {output_dir}")
    print(f"  - {report_path.name}")
    print(f"  - {metrics_path.name}")
    print(f"  - {cm_path.name}")
    print(f"  - {model_path.name}")


if __name__ == '__main__':
    main()
