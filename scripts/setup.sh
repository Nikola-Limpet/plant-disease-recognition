#!/bin/bash
# Setup script for Plant Disease Recognition project
# Usage: bash scripts/setup.sh [--with-dataset]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=============================================="
echo "Plant Disease Recognition - Project Setup"
echo "=============================================="
echo ""

# Parse arguments
DOWNLOAD_DATASET=false
for arg in "$@"; do
    case $arg in
        --with-dataset)
            DOWNLOAD_DATASET=true
            shift
            ;;
    esac
done

# Step 1: Create directory structure
echo "[1/4] Creating directory structure..."
mkdir -p "$PROJECT_ROOT/data/raw"
mkdir -p "$PROJECT_ROOT/data/processed"
mkdir -p "$PROJECT_ROOT/data/augmented"
mkdir -p "$PROJECT_ROOT/models/saved"
mkdir -p "$PROJECT_ROOT/logs"
mkdir -p "$PROJECT_ROOT/results"
echo "      Done."

# Step 2: Create virtual environment (optional)
echo ""
echo "[2/4] Checking Python environment..."
if [ -d "$PROJECT_ROOT/venv" ]; then
    echo "      Virtual environment already exists."
else
    read -p "      Create virtual environment? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "      Creating virtual environment..."
        python3 -m venv "$PROJECT_ROOT/venv"
        echo "      Done. Activate with: source venv/bin/activate"
    else
        echo "      Skipping virtual environment creation."
    fi
fi

# Step 3: Install dependencies
echo ""
echo "[3/4] Installing dependencies..."
if [ -f "$PROJECT_ROOT/requirements.txt" ]; then
    if [ -d "$PROJECT_ROOT/venv" ]; then
        source "$PROJECT_ROOT/venv/bin/activate"
    fi
    pip install -r "$PROJECT_ROOT/requirements.txt" --quiet
    echo "      Done."
else
    echo "      Warning: requirements.txt not found!"
fi

# Step 4: Download dataset (optional)
echo ""
echo "[4/4] Dataset setup..."
if [ "$DOWNLOAD_DATASET" = true ]; then
    echo "      Downloading dataset..."
    python "$SCRIPT_DIR/download_dataset.py"
else
    if [ -d "$PROJECT_ROOT/data/raw/PlantVillage" ] || [ -d "$PROJECT_ROOT/data/raw/plantvillage dataset" ]; then
        echo "      Dataset already exists."
    else
        echo "      Dataset not found."
        echo "      To download, run: python scripts/download_dataset.py"
        echo "      Or re-run setup with: bash scripts/setup.sh --with-dataset"
    fi
fi

echo ""
echo "=============================================="
echo "Setup Complete!"
echo "=============================================="
echo ""
echo "Next steps:"
echo "  1. Download dataset: python scripts/download_dataset.py"
echo "  2. Train model:      python src/train.py --model baseline --epochs 50"
echo "  3. Run web app:      python app/app.py"
echo ""
