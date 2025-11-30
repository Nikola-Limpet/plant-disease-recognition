# AI-Powered Plant Disease Recognition System
<img width="2880" height="1800" alt="image" src="https://github.com/user-attachments/assets/905a901a-10e1-4ad3-9175-9332546a79f3" />


## ITM-390: Machine Learning Final Project

An image classification system using CNNs and transfer learning to detect plant diseases from leaf images.

## Team Members
- Virakyuth SRUN (Team Leader, Model Training)
- Petnikola Lim (Prototype Development, Evaluation & Testing)
- Raksmeidaravid SOKHONN (Dataset Collection & Preprocessing)
- Sovichey Rim (Literature Review & Documentation)

## Project Structure

```
plant-disease-recognition/
├── data/
│   ├── raw/              # Original PlantVillage dataset
│   ├── processed/        # Cleaned and split data
│   └── augmented/        # Augmented training data
├── models/
│   ├── baseline/         # Custom CNN models
│   ├── transfer_learning/# ResNet, MobileNet models
│   └── saved/            # Trained model checkpoints
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_cnn.ipynb
│   └── 03_transfer_learning.ipynb
├── src/
│   ├── data/             # Data loading and preprocessing
│   ├── models/           # Model architectures
│   ├── evaluation/       # Metrics and visualization
│   └── utils/            # Helper functions
├── app/                  # Web/mobile prototype
├── configs/              # Configuration files
└── docs/                 # Documentation
```

## Quick Start

### Option 1: Automated Setup
```bash
# Run the setup script (creates directories + installs dependencies)
bash scripts/setup.sh

# Download the dataset
python scripts/download_dataset.py
```

### Option 2: Manual Setup

#### 1. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows
```

#### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 3. Download Dataset
```bash
# Option A: Using the download script
python scripts/download_dataset.py

# Option B: Using Kaggle CLI
kaggle datasets download -d emmarex/plantdisease -p data/raw/ --unzip

# Option C: Manual download
# Visit https://www.kaggle.com/datasets/emmarex/plantdisease
# Extract to data/raw/PlantVillage/
```

## Training

### Train Baseline CNN
```bash
python src/train.py --model baseline --epochs 50
```

### Train with Transfer Learning
```bash
# ResNet50 (recommended)
python src/train.py --model resnet50 --epochs 30

# MobileNetV2 (faster, mobile-friendly)
python src/train.py --model mobilenet_v2 --epochs 30

# EfficientNet-B0 (best accuracy)
python src/train.py --model efficientnet_b0 --epochs 30
```

### Training Options
```
--model        Model type: baseline, improved, resnet50, mobilenet_v2, efficientnet_b0
--epochs       Number of training epochs (default: 50)
--batch_size   Batch size (default: 32)
--lr           Learning rate (default: 0.001)
--data_dir     Path to dataset directory
--config       Path to config file
--resume       Resume from checkpoint
```

## Running the Web Application

### Option 1: Streamlit Demo (Recommended)
```bash
# Start the Streamlit app
streamlit run app/streamlit_app.py

# Access at http://localhost:8501
```

Features:
- Interactive image upload with drag & drop
- Real-time predictions with confidence visualization
- Model selection dropdown
- Demo mode for testing without trained model

### Option 2: Flask API
```bash
# Start the Flask app
python app/app.py

# Access at http://localhost:5000
```

**Note:** The web apps require a trained model. Train a model first:
```bash
# Train model
python src/train.py --model resnet50 --epochs 30

# For Flask, set environment variables:
export MODEL_PATH=models/saved/resnet50_best.pth
export MODEL_TYPE=resnet50
python app/app.py
```

## Notebooks

| Notebook | Description |
|----------|-------------|
| `01_data_exploration.ipynb` | Dataset analysis and visualization |
| `02_baseline_cnn.ipynb` | Baseline CNN model training |
| `03_transfer_learning.ipynb` | Transfer learning with pre-trained models |

```bash
jupyter notebook notebooks/
```

## Expected Results
- Target accuracy: >85% on plant disease classification
- Comparison between baseline CNN and transfer learning approaches

## References
1. Mohanty et al. (2016) - Deep learning for plant disease detection
2. Ferentinos (2018) - Deep learning models for plant disease diagnosis
3. Too et al. (2019) - Fine-tuning deep learning models for plant identification
