#!/usr/bin/env python3
"""
03_finetune_transformer.py - Transformer Fine-tuning for Chinese Sentiment Classification

Fine-tunes pretrained Chinese models (default: hfl/chinese-macbert-base) for binary sentiment.

Features:
- HuggingFace Trainer with configurable hyperparameters
- Support for custom model names and mirror endpoints
- Automatic device selection
- Comprehensive evaluation and output generation
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, cohen_kappa_score, log_loss,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')


def get_device() -> str:
    """Get appropriate device string."""
    if torch.cuda.is_available():
        return 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'


class SentimentDataset(Dataset):
    """PyTorch Dataset for sentiment classification with transformers."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }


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


def compute_metrics(eval_pred) -> dict:
    """Compute metrics for Trainer."""
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=-1)
    probs = torch.softmax(torch.tensor(predictions), dim=-1)[:, 1].numpy()

    return {
        'accuracy': accuracy_score(labels, preds),
        'f1': f1_score(labels, preds, average='binary'),
        'precision': precision_score(labels, preds, average='binary'),
        'recall': recall_score(labels, preds, average='binary'),
    }


def compute_full_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """Compute comprehensive classification metrics."""
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, average='binary')),
        'recall': float(recall_score(y_true, y_pred, average='binary')),
        'f1': float(f1_score(y_true, y_pred, average='binary')),
        'mcc': float(matthews_corrcoef(y_true, y_pred)),
        'kappa': float(cohen_kappa_score(y_true, y_pred)),
        'log_loss': float(log_loss(y_true, y_proba))
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path,
                          title: str = "Confusion Matrix"):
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


def main():
    parser = argparse.ArgumentParser(
        description="Transformer Fine-tuning for Chinese Sentiment Classification"
    )
    parser.add_argument('--data_dir', type=str, default='shopping_comments',
                        help='Path to data directory')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Path to output directory')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (cpu/cuda/mps/auto)')
    parser.add_argument('--model_name', type=str, default='hfl/chinese-macbert-base',
                        help='Pretrained model name or path')
    parser.add_argument('--max_len', type=int, default=128,
                        help='Maximum sequence length')
    parser.add_argument('--epochs', type=int, default=3,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-5,
                        help='Learning rate')
    parser.add_argument('--hf_endpoint', type=str, default='https://hf-mirror.com',
                        help='HuggingFace endpoint for model download')
    parser.add_argument('--fast_dev_run', action='store_true',
                        help='Run one epoch with few steps for testing')
    parser.add_argument('--patience', type=int, default=2,
                        help='Early stopping patience')

    args = parser.parse_args()

    # Set environment variable for HuggingFace mirror
    if args.hf_endpoint:
        import os
        os.environ['HF_ENDPOINT'] = args.hf_endpoint

    # Get device
    if args.device == 'auto':
        device = get_device()
    else:
        device = args.device
    print(f"Using device: {device}")

    # Create output directory
    output_dir = Path(args.output_dir) / 'transformer'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\nLoading datasets...")
    train_df, dev_df, test_df = load_data(args.data_dir)

    print(f"Train: {len(train_df)} samples")
    print(f"Dev: {len(dev_df)} samples")
    print(f"Test: {len(test_df)} samples")

    # Load tokenizer
    print(f"\nLoading tokenizer: {args.model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        print(f"Trying fallback to bert-base-chinese...")
        try:
            tokenizer = AutoTokenizer.from_pretrained('bert-base-chinese')
            args.model_name = 'bert-base-chinese'
        except Exception as e2:
            print(f"Error: {e2}")
            sys.exit(1)

    # Create datasets
    print("\nCreating datasets...")
    train_dataset = SentimentDataset(
        train_df['text'].tolist(),
        train_df['label'].tolist(),
        tokenizer, args.max_len
    )
    dev_dataset = SentimentDataset(
        dev_df['text'].tolist(),
        dev_df['label'].tolist(),
        tokenizer, args.max_len
    )
    test_dataset = SentimentDataset(
        test_df['text'].tolist(),
        test_df['label'].tolist(),
        tokenizer, args.max_len
    )

    # Load model
    print(f"\nLoading model: {args.model_name}")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        problem_type="single_label_classification"
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir / 'checkpoints'),
        num_train_epochs=1 if args.fast_dev_run else args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        greater_is_better=True,
        save_total_limit=2,
        logging_dir=str(output_dir / 'logs'),
        logging_steps=50,
        report_to='none',
        seed=args.seed,
        fp16=device == 'cuda',  # Use fp16 only on CUDA
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)]
    )

    # Train
    print("\nTraining...")
    train_result = trainer.train()

    # Save training metrics
    train_metrics = train_result.metrics

    # Evaluate on dev set
    print("\nEvaluating on dev set...")
    dev_results = trainer.evaluate(dev_dataset)

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_predictions = trainer.predict(test_dataset)
    y_test = test_df['label'].values
    y_test_pred = np.argmax(test_predictions.predictions, axis=-1)
    y_test_proba = torch.softmax(torch.tensor(test_predictions.predictions), dim=-1)[:, 1].numpy()

    test_metrics = compute_full_metrics(y_test, y_test_pred, y_test_proba)

    # Generate outputs
    print("\nSaving outputs...")

    # Save model and tokenizer
    final_model_dir = output_dir / 'final_model'
    final_model_dir.mkdir(exist_ok=True)
    model.save_pretrained(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)

    # Classification report
    report = classification_report(y_test, y_test_pred,
                                   target_names=['Negative (0)', 'Positive (1)'])
    report_path = output_dir / 'classification_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"Model: {args.model_name}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    # Metrics JSON
    metrics_output = {
        'model_name': args.model_name,
        'train_metrics': train_metrics,
        'dev_results': dev_results,
        'test_metrics': test_metrics,
        'hyperparameters': {
            'max_len': args.max_len,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'patience': args.patience
        }
    }
    metrics_path = output_dir / 'metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_output, f, indent=2, ensure_ascii=False, default=str)

    # Confusion matrix
    cm_path = output_dir / 'confusion_matrix.png'
    plot_confusion_matrix(y_test, y_test_pred, cm_path,
                          title=f"Test Set Confusion Matrix\nModel: {args.model_name}")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Model: {args.model_name}")
    print(f"\nDev Results:")
    for metric, value in dev_results.items():
        print(f"  {metric}: {value:.4f}")
    print(f"\nTest Metrics:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")

    print(f"\nOutputs saved to: {output_dir}")
    print(f"  - {report_path.name}")
    print(f"  - {metrics_path.name}")
    print(f"  - {cm_path.name}")
    print(f"  - final_model/")


if __name__ == '__main__':
    main()
