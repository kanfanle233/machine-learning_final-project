#!/bin/bash
# run_all.sh - Run complete sentiment classification pipeline

set -e

echo "=========================================="
echo "Chinese Shopping Comment Sentiment Classification Pipeline"
echo "=========================================="

DATA_DIR="${1:-${DATA_DIR:-shopping_comments}}"

# Check if data directory exists
if [ ! -d "$DATA_DIR" ]; then
    echo "Error: dataset directory not found: $DATA_DIR"
    echo "Usage: bash scripts/run_all.sh /path/to/shopping_comments"
    echo "Or export DATA_DIR=/path/to/shopping_comments before running."
    exit 1
fi

# Create output directory
mkdir -p outputs

# Step 0: Data Quality Check
echo ""
echo "Step 0: Data Quality Check"
echo "-------------------------"
python scripts/00_data_quality_check.py --data_dir "$DATA_DIR" --output_dir outputs

# Step 1: Traditional ML Baseline
echo ""
echo "Step 1: Traditional ML Baseline"
echo "-------------------------------"
python scripts/01_train_ml_baseline.py --data_dir "$DATA_DIR" --output_dir outputs --seed 42

# Step 2: BiLSTM
echo ""
echo "Step 2: BiLSTM Training"
echo "----------------------"
python scripts/02_train_bilstm.py \
    --data_dir "$DATA_DIR" \
    --output_dir outputs \
    --max_len 128 \
    --min_freq 2 \
    --embed_dim 128 \
    --hidden_dim 128 \
    --epochs 10 \
    --batch_size 256

# Step 3: Transformer (optional - requires GPU and model download)
echo ""
echo "Step 3: Transformer Fine-tuning (Optional)"
echo "----------------------------------------"
echo "Skipping transformer training (requires GPU and model download)."
echo "To run manually:"
echo "  python scripts/03_finetune_transformer.py \\"
echo "      --data_dir $DATA_DIR \\"
echo "      --output_dir outputs \\"
echo "      --model_name hfl/chinese-macbert-base \\"
echo "      --epochs 3 \\"
echo "      --batch_size 16"

echo ""
echo "=========================================="
echo "Pipeline completed!"
echo "=========================================="
echo ""
echo "Output files:"
echo "  - outputs/data_quality_report.txt"
echo "  - outputs/ml_baseline/"
echo "  - outputs/bilstm/"
echo ""
echo "To compare models, open: notebooks/model_comparison_report.ipynb"
