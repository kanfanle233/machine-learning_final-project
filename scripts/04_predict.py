#!/usr/bin/env python3
"""
04_predict.py - Unified Prediction Interface for Sentiment Classification

Supports loading and using:
- Traditional ML models (from 01_train_ml_baseline.py)
- BiLSTM models (from 02_train_bilstm.py)
- Transformer models (from 03_finetune_transformer.py)

Handles edge cases: empty text, very long text, unknown words
"""

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import jieba

warnings.filterwarnings('ignore')


class Vocabulary:
    """Vocabulary class for BiLSTM (must match 02_train_bilstm.py)."""

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx = {'<pad>': 0, '<unk>': 1}
        self.idx2word = {0: '<pad>', 1: '<unk>'}
        self.word_freq = {}
        self.n_words = 2

    def build(self, texts: list[str]):
        """Build vocabulary from list of tokenized texts."""
        for text in texts:
            words = text.split()
            for word in words:
                self.word_freq[word] = self.word_freq.get(word, 0) + 1
        for word, freq in sorted(self.word_freq.items(), key=lambda x: x[1], reverse=True):
            if freq >= self.min_freq:
                self.word2idx[word] = self.n_words
                self.idx2word[self.n_words] = word
                self.n_words += 1

    def encode(self, text: str, max_len: int) -> list[int]:
        """Convert text to indices."""
        words = text.split()[:max_len]
        indices = [self.word2idx.get(word, 1) for word in words]
        if len(indices) < max_len:
            indices.extend([0] * (max_len - len(indices)))
        return indices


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


def preprocess_text_ml(text: str) -> str:
    """Preprocess text for traditional ML models."""
    # Clean and tokenize with jieba
    text = str(text).strip()
    if not text:
        return ""
    return ' '.join(jieba.cut(text))


def preprocess_text_lstm(text: str, vocab: object, max_len: int) -> torch.Tensor:
    """Preprocess text for BiLSTM model."""
    text = str(text).strip()
    if not text:
        # Return padding tokens
        return torch.zeros(max_len, dtype=torch.long)

    # Tokenize
    words = ' '.join(jieba.cut(text)).split()[:max_len]

    # Encode using vocabulary
    encoded = []
    for word in words:
        if word in vocab.word2idx:
            encoded.append(vocab.word2idx[word])
        else:
            encoded.append(1)  # <unk>

    # Pad to max_len
    if len(encoded) < max_len:
        encoded.extend([0] * (max_len - len(encoded)))

    return torch.tensor(encoded, dtype=torch.long)


def preprocess_text_transformer(text: str, tokenizer, max_len: int) -> dict:
    """Preprocess text for transformer model."""
    text = str(text).strip()
    if not text:
        text = "<empty>"

    encoding = tokenizer(
        text,
        max_length=max_len,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

    return {
        'input_ids': encoding['input_ids'],
        'attention_mask': encoding['attention_mask']
    }


class MLModelPredictor:
    """Predictor for traditional ML models."""

    def __init__(self, model_path: str):
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)

    def predict(self, texts: list[str]) -> list[dict]:
        """Predict sentiment for list of texts."""
        results = []

        # Preprocess
        processed_texts = [preprocess_text_ml(text) for text in texts]

        # Predict
        predictions = self.model.predict(processed_texts)

        # Get probabilities if available
        probas = None
        if hasattr(self.model, 'predict_proba'):
            probas = self.model.predict_proba(processed_texts)

        for i, text in enumerate(texts):
            result = {
                'text': text,
                'text_preview': text[:100] + '...' if len(text) > 100 else text,
                'prediction': int(predictions[i]),
                'sentiment': 'Positive' if predictions[i] == 1 else 'Negative'
            }
            if probas is not None:
                result['confidence'] = float(probas[i][predictions[i]])
                result['probabilities'] = {
                    'negative': float(probas[i][0]),
                    'positive': float(probas[i][1])
                }
            results.append(result)

        return results


class BiLSTMPredictor:
    """Predictor for BiLSTM models."""

    def __init__(self, checkpoint_path: str, device: torch.device):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.vocab = checkpoint['vocab']
        self.device = device

        # Reconstruct model
        model_state = checkpoint['model_state_dict']
        embed_dim = model_state['embedding.weight'].shape[1]
        hidden_dim = model_state['lstm.weight_ih_l0'].shape[0] // 4

        # Infer vocab size from embedding weight
        vocab_size = model_state['embedding.weight'].shape[0]

        self.model = BiLSTMModel(vocab_size, embed_dim, hidden_dim)
        self.model.load_state_dict(model_state)
        self.model.to(device)
        self.model.eval()

        self.max_len = 128  # Default, should be configurable

    def predict(self, texts: list[str]) -> list[dict]:
        """Predict sentiment for list of texts."""
        results = []

        with torch.no_grad():
            for text in texts:
                # Preprocess
                input_tensor = preprocess_text_lstm(text, self.vocab, self.max_len)
                input_tensor = input_tensor.unsqueeze(0).to(self.device)  # Add batch dim

                # Predict
                output = self.model(input_tensor)
                prob = torch.softmax(output, dim=1)[0]
                prediction = output.argmax(dim=1).item()

                results.append({
                    'text': text,
                    'text_preview': text[:100] + '...' if len(text) > 100 else text,
                    'prediction': prediction,
                    'sentiment': 'Positive' if prediction == 1 else 'Negative',
                    'confidence': float(prob[prediction]),
                    'probabilities': {
                        'negative': float(prob[0]),
                        'positive': float(prob[1])
                    }
                })

        return results


class TransformerPredictor:
    """Predictor for transformer models."""

    def __init__(self, model_path: str, device: torch.device, max_len: int = 128):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(device)
        self.model.eval()
        self.device = device
        self.max_len = max_len

    def predict(self, texts: list[str]) -> list[dict]:
        """Predict sentiment for list of texts."""
        results = []

        with torch.no_grad():
            for text in texts:
                # Preprocess
                encoding = preprocess_text_transformer(text, self.tokenizer, self.max_len)
                input_ids = encoding['input_ids'].to(self.device)
                attention_mask = encoding['attention_mask'].to(self.device)

                # Predict
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                prob = torch.softmax(outputs.logits, dim=1)[0]
                prediction = outputs.logits.argmax(dim=1).item()

                results.append({
                    'text': text,
                    'text_preview': text[:100] + '...' if len(text) > 100 else text,
                    'prediction': prediction,
                    'sentiment': 'Positive' if prediction == 1 else 'Negative',
                    'confidence': float(prob[prediction]),
                    'probabilities': {
                        'negative': float(prob[0]),
                        'positive': float(prob[1])
                    }
                })

        return results


class BiLSTMModel(nn.Module):
    """BiLSTM model definition (must match 02_train_bilstm.py)."""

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
        embedded = self.embedding(x)
        output, (hidden, cell) = self.lstm(embedded)
        hidden = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        hidden = self.dropout(hidden)
        hidden = torch.relu(self.fc1(hidden))
        output = self.fc2(hidden)
        return output


def load_predictor(model_type: str, model_path: str, device: torch.device,
                   max_len: int = 128):
    """Load appropriate predictor based on model type."""
    if model_type == 'ml':
        return MLModelPredictor(model_path)
    elif model_type == 'bilstm':
        return BiLSTMPredictor(model_path, device)
    elif model_type == 'transformer':
        return TransformerPredictor(model_path, device, max_len)
    else:
        print(f"Error: Unknown model type '{model_type}'")
        sys.exit(1)


def format_results(results: list[dict]) -> str:
    """Format prediction results as readable text."""
    lines = []
    lines.append("=" * 80)
    lines.append("PREDICTION RESULTS")
    lines.append("=" * 80)

    for i, result in enumerate(results, 1):
        lines.append(f"\n{i}. Text: {result['text_preview']}")
        lines.append(f"   Prediction: {result['sentiment']} (label={result['prediction']})")
        if 'confidence' in result:
            lines.append(f"   Confidence: {result['confidence']:.4f}")
        if 'probabilities' in result:
            lines.append(f"   Probabilities: Negative={result['probabilities']['negative']:.4f}, "
                        f"Positive={result['probabilities']['positive']:.4f}")

    lines.append("\n" + "=" * 80)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Unified Prediction Interface for Sentiment Classification"
    )
    parser.add_argument('--model_type', type=str, required=True,
                        choices=['ml', 'bilstm', 'transformer'],
                        help='Model type to load')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to model file or directory')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (cpu/cuda/mps/auto)')
    parser.add_argument('--max_len', type=int, default=128,
                        help='Maximum sequence length')
    parser.add_argument('--text', type=str, nargs='+',
                        help='Text(s) to predict')
    parser.add_argument('--input_file', type=str,
                        help='Input file with one text per line')
    parser.add_argument('--output_file', type=str,
                        help='Output JSON file for results')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for prediction')

    args = parser.parse_args()

    # Get device
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Load predictor
    print(f"\nLoading {args.model_type} model from {args.model_path}...")
    predictor = load_predictor(args.model_type, args.model_path, device, args.max_len)

    # Get input texts
    texts = []

    if args.text:
        texts.extend(args.text)
    elif args.input_file:
        with open(args.input_file, 'r', encoding='utf-8') as f:
            texts.extend([line.strip() for line in f if line.strip()])
    else:
        print("No input provided. Use --text or --input_file")
        sys.exit(1)

    print(f"Predicting {len(texts)} text(s)...")

    # Predict
    results = predictor.predict(texts)

    # Output
    formatted = format_results(results)
    print(formatted)

    if args.output_file:
        with open(args.output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {args.output_file}")


if __name__ == '__main__':
    main()
