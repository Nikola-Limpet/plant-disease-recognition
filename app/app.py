"""
Flask Web Application for Plant Disease Recognition.
Simple prototype for testing model inference.
"""

import os
import io
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from torchvision import transforms

# Import models
import sys
sys.path.append(str(Path(__file__).parent.parent / 'src'))
from models.transfer_learning import create_transfer_model
from models.baseline_cnn import create_baseline_model

app = Flask(__name__)
CORS(app)

# Configuration
MODEL_PATH = os.environ.get('MODEL_PATH', '../models/saved/model_best.pth')
MODEL_TYPE = os.environ.get('MODEL_TYPE', 'resnet50')
NUM_CLASSES = int(os.environ.get('NUM_CLASSES', 38))
CLASS_NAMES_PATH = os.environ.get('CLASS_NAMES_PATH', '../configs/class_names.json')

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load class names
class_names = None
display_names = None

def load_class_names():
    """Load class names from config file."""
    global class_names, display_names

    if os.path.exists(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, 'r') as f:
            data = json.load(f)
            # Handle both list and dict formats
            if isinstance(data, list):
                class_names = data
            elif isinstance(data, dict):
                class_names = data.get('classes', [f"Class_{i}" for i in range(NUM_CLASSES)])
                display_names = data.get('display_names', {})
            else:
                class_names = [f"Class_{i}" for i in range(NUM_CLASSES)]
    else:
        # Default PlantVillage class names
        class_names = [f"Class_{i}" for i in range(NUM_CLASSES)]

    print(f"Loaded {len(class_names)} class names")

load_class_names()

# Load model
model = None


def load_model():
    """Load the trained model."""
    global model
    
    try:
        if MODEL_TYPE in ['baseline', 'improved']:
            model = create_baseline_model(
                num_classes=NUM_CLASSES,
                model_type=MODEL_TYPE
            )
        else:
            model = create_transfer_model(
                model_name=MODEL_TYPE,
                num_classes=NUM_CLASSES,
                pretrained=False  # We'll load our own weights
            )
        
        if os.path.exists(MODEL_PATH):
            checkpoint = torch.load(MODEL_PATH, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Model loaded from {MODEL_PATH}")
        else:
            print(f"Warning: Model file not found at {MODEL_PATH}")
            print("Using randomly initialized model for demo purposes")
        
        model = model.to(device)
        model.eval()
        
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(image: Image.Image) -> dict:
    """
    Make prediction on a single image.
    
    Args:
        image: PIL Image
        
    Returns:
        Dictionary with predictions
    """
    if model is None:
        return {'error': 'Model not loaded'}
    
    # Preprocess
    image = image.convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)
        
    # Get top-5 predictions
    top5_prob, top5_idx = torch.topk(probabilities, 5)
    top5_prob = top5_prob.cpu().numpy()[0]
    top5_idx = top5_idx.cpu().numpy()[0]
    
    predictions = []
    for prob, idx in zip(top5_prob, top5_idx):
        class_name = class_names[idx]
        # Use display name if available for better readability
        friendly_name = display_names.get(class_name, class_name) if display_names else class_name
        predictions.append({
            'class': friendly_name,
            'class_id': int(idx),
            'confidence': float(prob),
            'raw_class': class_name
        })
    
    # Get top prediction
    top_prediction = predictions[0]
    
    return {
        'prediction': top_prediction['class'],
        'confidence': top_prediction['confidence'],
        'top_5': predictions
    }


# HTML template
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Plant Disease Recognition</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 800px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            padding: 40px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        }
        h1 {
            color: #333;
            text-align: center;
            margin-bottom: 10px;
        }
        .subtitle {
            color: #666;
            text-align: center;
            margin-bottom: 30px;
        }
        .upload-area {
            border: 3px dashed #ddd;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s ease;
            margin-bottom: 20px;
        }
        .upload-area:hover {
            border-color: #667eea;
            background: #f8f9ff;
        }
        .upload-area.dragover {
            border-color: #764ba2;
            background: #f0f0ff;
        }
        #fileInput {
            display: none;
        }
        .preview-container {
            text-align: center;
            margin: 20px 0;
        }
        #preview {
            max-width: 100%;
            max-height: 300px;
            border-radius: 10px;
            display: none;
        }
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px 40px;
            font-size: 16px;
            border-radius: 30px;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
            display: block;
            margin: 20px auto;
        }
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
        }
        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        .results {
            display: none;
            margin-top: 30px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 15px;
        }
        .result-main {
            text-align: center;
            margin-bottom: 20px;
        }
        .result-class {
            font-size: 24px;
            font-weight: bold;
            color: #333;
        }
        .result-confidence {
            font-size: 18px;
            color: #667eea;
        }
        .top-5 {
            margin-top: 20px;
        }
        .top-5 h3 {
            color: #666;
            margin-bottom: 10px;
        }
        .prediction-bar {
            display: flex;
            align-items: center;
            margin: 8px 0;
        }
        .prediction-label {
            flex: 1;
            font-size: 14px;
            color: #333;
        }
        .prediction-value {
            width: 60px;
            text-align: right;
            font-size: 14px;
            color: #666;
        }
        .bar-container {
            flex: 2;
            height: 20px;
            background: #eee;
            border-radius: 10px;
            margin: 0 10px;
            overflow: hidden;
        }
        .bar {
            height: 100%;
            background: linear-gradient(90deg, #667eea, #764ba2);
            border-radius: 10px;
            transition: width 0.5s ease;
        }
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🌿 Plant Disease Recognition</h1>
        <p class="subtitle">Upload a plant leaf image to detect diseases</p>
        
        <div class="upload-area" id="uploadArea">
            <p>📷 Drag & drop an image here or click to select</p>
            <input type="file" id="fileInput" accept="image/*">
        </div>
        
        <div class="preview-container">
            <img id="preview" alt="Preview">
        </div>
        
        <button class="btn" id="analyzeBtn" disabled>Analyze Image</button>
        
        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>Analyzing...</p>
        </div>
        
        <div class="results" id="results">
            <div class="result-main">
                <div class="result-class" id="resultClass"></div>
                <div class="result-confidence" id="resultConfidence"></div>
            </div>
            <div class="top-5">
                <h3>Top 5 Predictions</h3>
                <div id="top5Container"></div>
            </div>
        </div>
    </div>
    
    <script>
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');
        const preview = document.getElementById('preview');
        const analyzeBtn = document.getElementById('analyzeBtn');
        const loading = document.getElementById('loading');
        const results = document.getElementById('results');
        
        let selectedFile = null;
        
        uploadArea.addEventListener('click', () => fileInput.click());
        
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });
        
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });
        
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFile(files[0]);
            }
        });
        
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });
        
        function handleFile(file) {
            if (!file.type.startsWith('image/')) {
                alert('Please select an image file');
                return;
            }
            
            selectedFile = file;
            const reader = new FileReader();
            reader.onload = (e) => {
                preview.src = e.target.result;
                preview.style.display = 'block';
                analyzeBtn.disabled = false;
                results.style.display = 'none';
            };
            reader.readAsDataURL(file);
        }
        
        analyzeBtn.addEventListener('click', async () => {
            if (!selectedFile) return;
            
            analyzeBtn.disabled = true;
            loading.style.display = 'block';
            results.style.display = 'none';
            
            const formData = new FormData();
            formData.append('image', selectedFile);
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                if (data.error) {
                    alert('Error: ' + data.error);
                } else {
                    displayResults(data);
                }
            } catch (error) {
                alert('Error analyzing image: ' + error.message);
            } finally {
                loading.style.display = 'none';
                analyzeBtn.disabled = false;
            }
        });
        
        function displayResults(data) {
            document.getElementById('resultClass').textContent = data.prediction;
            document.getElementById('resultConfidence').textContent = 
                `Confidence: ${(data.confidence * 100).toFixed(1)}%`;
            
            const top5Container = document.getElementById('top5Container');
            top5Container.innerHTML = '';
            
            data.top_5.forEach(pred => {
                const bar = document.createElement('div');
                bar.className = 'prediction-bar';
                bar.innerHTML = `
                    <span class="prediction-label">${pred.class}</span>
                    <div class="bar-container">
                        <div class="bar" style="width: ${pred.confidence * 100}%"></div>
                    </div>
                    <span class="prediction-value">${(pred.confidence * 100).toFixed(1)}%</span>
                `;
                top5Container.appendChild(bar);
            });
            
            results.style.display = 'block';
        }
    </script>
</body>
</html>
'''


@app.route('/')
def index():
    """Render the main page."""
    return HTML_TEMPLATE


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    try:
        # Read image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Make prediction
        result = predict_image(image)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device),
        'num_classes': NUM_CLASSES,
        'model_type': MODEL_TYPE
    })


@app.route('/status')
def status():
    """Detailed status endpoint."""
    model_exists = os.path.exists(MODEL_PATH)
    return jsonify({
        'model_loaded': model is not None,
        'model_file_exists': model_exists,
        'model_path': MODEL_PATH,
        'model_type': MODEL_TYPE,
        'num_classes': NUM_CLASSES,
        'device': str(device),
        'class_names_loaded': len(class_names) if class_names else 0,
        'message': 'Ready for predictions' if model is not None else 'No trained model loaded. Train a model first with: python src/train.py'
    })


if __name__ == '__main__':
    # Load model on startup
    load_model()
    
    # Run app
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
