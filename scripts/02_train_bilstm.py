#!/usr/bin/env python3
"""
02_train_bilstm.py - BiLSTM Sentiment Classification with PyTorch

Features:
- Custom vocabulary and tokenization
- BiLSTM model with configurable hyperparameters
- Dataset/DataLoader with padding and batching
- Early stopping with patience
- Training curves visualization
- Checkpoint saving and loading
- Comprehensive test set evaluation
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, cohen_kappa_score, log_loss,
    classification_report, confusion_matrix
)
import seaborn as sns
from tqdm import tqdm
import jieba

warnings.filterwarnings('ignore')


def get_device(device_arg: str) -> torch.device:
    """Get appropriate device based on argument."""
    if device_arg == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    else:
        return torch.device(device_arg)


class Vocabulary:
    """Build and manage vocabulary from training data."""

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx = {'<pad>': 0, '<unk>': 1}
        self.idx2word = {0: '<pad>', 1: '<unk>'}
        self.word_freq = {}
        self.n_words = 2  # pad and unk

    def build(self, texts: list[str]):
        """Build vocabulary from list of tokenized texts."""
        # Count word frequencies
        for text in tqdm(texts, desc="Building vocabulary"):
            words = text.split()
            for word in words:
                self.word_freq[word] = self.word_freq.get(word, 0) + 1

        # Add words with sufficient frequency
        for word, freq in sorted(self.word_freq.items(), key=lambda x: x[1], reverse=True):
            if freq >= self.min_freq:
                self.word2idx[word] = self.n_words
                self.idx2word[self.n_words] = word
                self.n_words += 1

        print(f"Vocabulary size: {self.n_words}")

    def encode(self, text: str, max_len: int) -> list[int]:
        """Convert text to indices, pad or truncate to max_len."""
        words = text.split()[:max_len]
        indices = [self.word2idx.get(word, 1) for word in words]  # 1 = <unk>

        # Pad to max_len
        if len(indices) < max_len:
            indices.extend([0] * (max_len - len(indices)))

        return indices


class SentimentDataset(Dataset):
    """PyTorch Dataset for sentiment classification."""

    def __init__(self, texts: list[str], labels: list[int], vocab: Vocabulary, max_len: int):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        # Tokenize and encode
        encoded = self.vocab.encode(text, self.max_len)

        return {
            'input_ids': torch.tensor(encoded, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long)
        }


class BiLSTMModel(nn.Module):
    """BiLSTM model for sentiment classification."""

    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int,
                 n_layers: int = 2, dropout: float = 0.3):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=n_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        # x: (batch_size, seq_len)
        embedded = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        output, (hidden, cell) = self.lstm(embedded)  # output: (batch_size, seq_len, hidden_dim * 2)

        # Concatenate final hidden states from both directions
        hidden = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        # hidden: (batch_size, hidden_dim * 2)

        hidden = self.dropout(hidden)
        hidden = torch.relu(self.fc1(hidden))
        output = self.fc2(hidden)

        return output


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


def preprocess_texts(texts: pd.Series) -> list[str]:
    """Apply tokenization to a series of texts."""
    print("Tokenizing texts with jieba...")
    return texts.apply(tokenize_chinese).tolist()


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


def plot_training_curves(train_losses: list, val_losses: list, val_f1s: list,
                         output_path: Path, title: str = "Training Curves"):
    """Generate and save training curves plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    ax1.plot(train_losses, label='Train Loss', marker='o')
    ax1.plot(val_losses, label='Val Loss', marker='s')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # F1 curve
    ax2.plot(val_f1s, label='Val F1', marker='o', color='green')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('F1 Score')
    ax2.set_title('Validation F1 Score')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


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


def train_epoch(model: nn.Module, dataloader: DataLoader, optimizer: optim.Optimizer,
                criterion: nn.Module, device: torch.device) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        input_ids = batch['input_ids'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model: nn.Module, dataloader: DataLoader, criterion: nn.Module,
             device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate model on dataset."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch['input_ids'].to(device)
            labels = batch['label'].to(device)

            outputs = model(input_ids)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    return np.array(all_labels), np.array(all_preds), np.array(all_probs), avg_loss


def main():
    parser = argparse.ArgumentParser(
        description="BiLSTM Sentiment Classification"
    )
    parser.add_argument('--data_dir', type=str, default='shopping_comments',
                        help='Path to data directory')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Path to output directory')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (cpu/cuda/mps/auto)')
    parser.add_argument('--max_len', type=int, default=128,
                        help='Maximum sequence length')
    parser.add_argument('--min_freq', type=int, default=2,
                        help='Minimum word frequency for vocabulary')
    parser.add_argument('--embed_dim', type=int, default=128,
                        help='Embedding dimension')
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='LSTM hidden dimension')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size')
    parser.add_argument('--patience', type=int, default=3,
                        help='Early stopping patience')
    parser.add_argument('--fast_dev_run', action='store_true',
                        help='Run one epoch for testing')

    args = parser.parse_args()

    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Get device
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Create output directory
    output_dir = Path(args.output_dir) / 'bilstm'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\nLoading datasets...")
    train_df, dev_df, test_df = load_data(args.data_dir)

    print(f"Train: {len(train_df)} samples")
    print(f"Dev: {len(dev_df)} samples")
    print(f"Test: {len(test_df)} samples")

    # Preprocess texts
    X_train = preprocess_texts(train_df['text'])
    X_dev = preprocess_texts(dev_df['text'])
    X_test = preprocess_texts(test_df['text'])

    y_train = train_df['label'].tolist()
    y_dev = dev_df['label'].tolist()
    y_test = test_df['label'].tolist()

    # Build vocabulary
    print("\nBuilding vocabulary...")
    vocab = Vocabulary(min_freq=args.min_freq)
    vocab.build(X_train)

    # Create datasets and dataloaders
    print("\nCreating datasets...")
    train_dataset = SentimentDataset(X_train, y_train, vocab, args.max_len)
    dev_dataset = SentimentDataset(X_dev, y_dev, vocab, args.max_len)
    test_dataset = SentimentDataset(X_test, y_test, vocab, args.max_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    # Build model
    print("\nBuilding BiLSTM model...")
    model = BiLSTMModel(
        vocab_size=vocab.n_words,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    print("\nTraining...")
    epochs = 1 if args.fast_dev_run else args.epochs

    train_losses = []
    val_losses = []
    val_f1s = []
    best_val_f1 = 0
    patience_counter = 0
    best_epoch = 0

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("-" * 40)

        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)

        # Evaluate on dev set
        y_val, y_val_pred, y_val_proba, val_loss = evaluate(model, dev_loader, criterion, device)
        val_losses.append(val_loss)
        val_metrics = compute_metrics(y_val, y_val_pred, y_val_proba)
        val_f1s.append(val_metrics['f1'])

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val F1: {val_metrics['f1']:.4f}")

        # Early stopping
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_epoch = epoch
            patience_counter = 0

            # Save best checkpoint
            checkpoint_path = output_dir / 'best_checkpoint.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': best_val_f1,
                'vocab': vocab
            }, checkpoint_path)
            print(f"Saved best checkpoint (F1={best_val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience and not args.fast_dev_run:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break

    # Load best model for final evaluation
    print("\nLoading best model for final evaluation...")
    checkpoint = torch.load(output_dir / 'best_checkpoint.pt', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Evaluate on test set
    print("\nEvaluating on test set...")
    y_test, y_test_pred, y_test_proba, test_loss = evaluate(model, test_loader, criterion, device)
    test_metrics = compute_metrics(y_test, y_test_pred, y_test_proba)

    # Generate outputs
    print("\nSaving outputs...")

    # Classification report
    report = classification_report(y_test, y_test_pred,
                                   target_names=['Negative (0)', 'Positive (1)'])
    report_path = output_dir / 'classification_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"Best Epoch: {best_epoch + 1}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    # Metrics JSON
    metrics_output = {
        'best_epoch': best_epoch + 1,
        'best_val_f1': best_val_f1,
        'test_metrics': test_metrics,
        'hyperparameters': {
            'max_len': args.max_len,
            'min_freq': args.min_freq,
            'embed_dim': args.embed_dim,
            'hidden_dim': args.hidden_dim,
            'batch_size': args.batch_size,
            'epochs': epochs
        }
    }
    metrics_path = output_dir / 'metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_output, f, indent=2, ensure_ascii=False)

    # Training curves
    curves_path = output_dir / 'training_curves.png'
    plot_training_curves(train_losses, val_losses, val_f1s, curves_path)

    # Confusion matrix
    cm_path = output_dir / 'confusion_matrix.png'
    plot_confusion_matrix(y_test, y_test_pred, cm_path, title="Test Set Confusion Matrix")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Best Epoch: {best_epoch + 1}")
    print(f"Best Val F1: {best_val_f1:.4f}")
    print(f"\nTest Metrics:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")

    print(f"\nOutputs saved to: {output_dir}")
    print(f"  - {report_path.name}")
    print(f"  - {metrics_path.name}")
    print(f"  - {curves_path.name}")
    print(f"  - {cm_path.name}")
    print(f"  - best_checkpoint.pt")


if __name__ == '__main__':
    main()
