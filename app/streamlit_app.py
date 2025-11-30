"""
Plant Disease Recognition System - Streamlit Application
A professional ML-powered plant disease detection system.

Run with: streamlit run app/streamlit_app.py
"""

import os
import sys
import json
from pathlib import Path

import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models.transfer_learning import create_transfer_model
from models.baseline_cnn import create_baseline_model

# Import Gemini AI utils
try:
    from gemini_utils import (
        is_gemini_available,
        explain_disease,
        ask_plant_question,
        get_plant_explainer,
        DISEASE_INFO
    )
    GEMINI_AVAILABLE = is_gemini_available()
except ImportError:
    GEMINI_AVAILABLE = False
    DISEASE_INFO = {}

    # Fallback functions if gemini_utils not available
    def explain_disease(*args, **kwargs):
        return {"error": "Gemini not available", "explanation": None}

    def ask_plant_question(*args, **kwargs):
        return None

# Page configuration
st.set_page_config(
    page_title="Plant Disease Recognition | AI-Powered Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS styling
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global Styles */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header Styles */
    .main-header {
        background: linear-gradient(135deg, #1a5f2a 0%, #2d8a3e 50%, #45a049 100%);
        padding: 2rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
    }

    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: white;
        margin: 0;
        text-align: center;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }

    .main-subtitle {
        font-size: 1.1rem;
        color: rgba(255,255,255,0.9);
        text-align: center;
        margin-top: 0.5rem;
        font-weight: 300;
    }

    /* Card Styles */
    .card {
        background: white;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
        border: 1px solid #e8e8e8;
        margin-bottom: 1rem;
    }

    .card-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1a5f2a;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e8f5e9;
    }

    /* Result Card */
    .result-card {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        border-left: 5px solid #2d8a3e;
        box-shadow: 0 4px 15px rgba(45, 138, 62, 0.15);
    }

    .result-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1a5f2a;
        margin: 0;
    }

    .result-confidence {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }

    .confidence-high { color: #2d8a3e; }
    .confidence-medium { color: #f57c00; }
    .confidence-low { color: #d32f2f; }

    /* Upload Area */
    .upload-container {
        border: 2px dashed #c8e6c9;
        border-radius: 16px;
        padding: 3rem 2rem;
        text-align: center;
        background: #fafffe;
        transition: all 0.3s ease;
    }

    .upload-container:hover {
        border-color: #2d8a3e;
        background: #f1f8f2;
    }

    .upload-icon {
        font-size: 3rem;
        margin-bottom: 1rem;
    }

    .upload-text {
        color: #666;
        font-size: 1rem;
    }

    /* Team Section */
    .team-section {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 16px;
        padding: 1.5rem;
        margin-top: 1rem;
    }

    .team-header {
        font-size: 1rem;
        font-weight: 600;
        color: #1a5f2a;
        margin-bottom: 1rem;
        text-align: center;
    }

    .team-leader {
        background: linear-gradient(135deg, #1a5f2a 0%, #2d8a3e 100%);
        color: white;
        padding: 1rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 0.75rem;
    }

    .team-leader-name {
        font-size: 1.1rem;
        font-weight: 600;
        margin: 0;
    }

    .team-leader-role {
        font-size: 0.8rem;
        opacity: 0.9;
        margin: 0;
    }

    .team-member {
        background: white;
        padding: 0.75rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        border-left: 3px solid #2d8a3e;
    }

    .team-member-name {
        font-size: 0.9rem;
        font-weight: 500;
        color: #333;
        margin: 0;
    }

    .team-member-role {
        font-size: 0.75rem;
        color: #666;
        margin: 0;
    }

    /* Stats Grid */
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 0.75rem;
        margin-top: 1rem;
    }

    .stat-item {
        background: white;
        padding: 1rem;
        border-radius: 12px;
        text-align: center;
        border: 1px solid #e8e8e8;
    }

    .stat-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1a5f2a;
    }

    .stat-label {
        font-size: 0.75rem;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Info Badge */
    .info-badge {
        display: inline-block;
        background: #e3f2fd;
        color: #1565c0;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
    }

    .warning-badge {
        display: inline-block;
        background: #fff3e0;
        color: #e65100;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
    }

    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        color: #666;
        border-top: 1px solid #e8e8e8;
        margin-top: 2rem;
    }

    .footer-logo {
        font-size: 1.5rem;
        margin-bottom: 0.5rem;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Custom button */
    .stButton > button {
        background: linear-gradient(135deg, #1a5f2a 0%, #2d8a3e 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 30px;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(45, 138, 62, 0.3);
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(45, 138, 62, 0.4);
    }

    /* Prediction bars */
    .prediction-item {
        display: flex;
        align-items: center;
        padding: 0.75rem;
        background: #fafafa;
        border-radius: 8px;
        margin-bottom: 0.5rem;
    }

    .prediction-rank {
        width: 24px;
        height: 24px;
        background: #e8f5e9;
        color: #1a5f2a;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.75rem;
    }

    .prediction-name {
        flex: 1;
        font-size: 0.9rem;
        color: #333;
    }

    .prediction-score {
        font-weight: 600;
        color: #1a5f2a;
    }

    /* AI Explanation Section */
    .ai-section {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px;
        padding: 1.25rem;
        margin-top: 1rem;
        color: white;
    }

    .ai-header {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.75rem;
        font-size: 0.9rem;
        opacity: 0.9;
    }

    .ai-explanation {
        background: rgba(255,255,255,0.12);
        border-radius: 10px;
        padding: 1rem;
        font-size: 0.85rem;
        line-height: 1.5;
    }

    .ai-explanation strong {
        color: #ffd700;
        display: block;
        margin-top: 0.5rem;
    }

    .ai-explanation strong:first-child {
        margin-top: 0;
    }

    /* Chat Section */
    .chat-container {
        background: #f8f9fa;
        border-radius: 16px;
        padding: 1.5rem;
        margin-top: 1.5rem;
    }

    .chat-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1a5f2a;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .chat-message {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.75rem;
        border-left: 3px solid #667eea;
    }

    .chat-response {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.75rem;
        border-left: 3px solid #2d8a3e;
    }

    /* Disease Info Card */
    .disease-info-card {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        margin-top: 1rem;
        border: 1px solid #e8e8e8;
    }

    .disease-info-item {
        display: flex;
        justify-content: space-between;
        padding: 0.5rem 0;
        border-bottom: 1px solid #f0f0f0;
    }

    .disease-info-item:last-child {
        border-bottom: none;
    }

    .disease-info-label {
        color: #666;
        font-size: 0.85rem;
    }

    .disease-info-value {
        font-weight: 600;
        color: #1a5f2a;
        font-size: 0.85rem;
    }

    .severity-high { color: #d32f2f !important; }
    .severity-medium { color: #f57c00 !important; }
    .severity-low { color: #2d8a3e !important; }
</style>
""", unsafe_allow_html=True)

# Constants
PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "saved"
CONFIG_PATH = PROJECT_ROOT / "configs" / "class_names.json"


@st.cache_resource
def load_class_names():
    """Load class names from config."""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, 'r') as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data.get('classes', []), data.get('display_names', {})
            return data, {}
    return [f"Class_{i}" for i in range(15)], {}


@st.cache_resource
def load_model(model_path, model_type, num_classes=15):
    """Load and cache the model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    try:
        if model_type in ['baseline', 'improved']:
            model = create_baseline_model(
                num_classes=num_classes,
                model_type=model_type
            )
        else:
            model = create_transfer_model(
                model_name=model_type,
                num_classes=num_classes,
                pretrained=False
            )

        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)

        model = model.to(device)
        model.eval()
        return model, device, True
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, device, False


def get_transform():
    """Get image transformation pipeline."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def predict(model, image, device, class_names, display_names):
    """Make prediction on image."""
    transform = get_transform()

    image = image.convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)

    probs = probabilities.cpu().numpy()[0]
    indices = np.argsort(probs)[::-1]

    predictions = []
    for idx in indices[:10]:
        class_name = class_names[idx]
        friendly_name = display_names.get(class_name, class_name) if display_names else class_name
        predictions.append({
            'class': friendly_name,
            'raw_class': class_name,
            'confidence': float(probs[idx]),
            'class_id': int(idx)
        })

    return predictions


def get_available_models():
    """Get list of available trained models."""
    models = []
    if MODELS_DIR.exists():
        for f in MODELS_DIR.glob("*.pth"):
            models.append(f.name)
    return models


def create_gauge_chart(confidence):
    """Create a professional gauge chart."""
    if confidence >= 0.7:
        color = "#2d8a3e"
    elif confidence >= 0.4:
        color = "#f57c00"
    else:
        color = "#d32f2f"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        number={'suffix': '%', 'font': {'size': 36, 'color': color, 'family': 'Inter'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#e0e0e0"},
            'bar': {'color': color, 'thickness': 0.75},
            'bgcolor': "white",
            'borderwidth': 0,
            'steps': [
                {'range': [0, 40], 'color': '#ffebee'},
                {'range': [40, 70], 'color': '#fff3e0'},
                {'range': [70, 100], 'color': '#e8f5e9'}
            ],
        }
    ))

    fig.update_layout(
        height=200,
        margin=dict(l=20, r=20, t=30, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'family': 'Inter'}
    )

    return fig


def create_predictions_chart(predictions):
    """Create horizontal bar chart for predictions."""
    df = pd.DataFrame(predictions[:5])

    colors = ['#1a5f2a' if i == 0 else '#81c784' for i in range(len(df))]

    fig = go.Figure(go.Bar(
        x=df['confidence'],
        y=df['class'],
        orientation='h',
        marker=dict(
            color=colors,
            line=dict(width=0)
        ),
        text=[f"{c*100:.1f}%" for c in df['confidence']],
        textposition='inside',
        textfont=dict(color='white', size=12, family='Inter'),
    ))

    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=10, b=10),
        xaxis=dict(
            range=[0, 1],
            tickformat='.0%',
            showgrid=True,
            gridcolor='#f0f0f0'
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(size=11)
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'family': 'Inter'}
    )

    return fig


def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1 class="main-title">🌿 Plant Disease Recognition</h1>
        <p class="main-subtitle">AI-Powered Detection System for Agricultural Health Monitoring</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        # Team Section
        st.markdown("""
        <div class="team-section">
            <div class="team-header">👥 PROJECT TEAM</div>
            <div class="team-leader">
                <p class="team-leader-name">Lim Petnikola</p>
                <p class="team-leader-role">Team Leader</p>
            </div>
            <div class="team-member">
                <p class="team-member-name">Virakyuth SRUN</p>
                <p class="team-member-role">Model Training & Development</p>
            </div>
            <div class="team-member">
                <p class="team-member-name">Raksmeidaravid SOKHONN</p>
                <p class="team-member-role">Dataset Collection & Preprocessing</p>
            </div>
            <div class="team-member">
                <p class="team-member-name">Sovichey Rim</p>
                <p class="team-member-role">Documentation & Research</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # Model Settings
        st.markdown("### ⚙️ Model Settings")

        available_models = get_available_models()

        if available_models:
            selected_model = st.selectbox(
                "Select Trained Model",
                available_models,
                help="Choose a trained model for prediction"
            )
            model_path = str(MODELS_DIR / selected_model)

            if 'resnet' in selected_model.lower():
                model_type = 'resnet50'
            elif 'mobilenet' in selected_model.lower():
                model_type = 'mobilenet_v2'
            elif 'efficientnet' in selected_model.lower():
                model_type = 'efficientnet_b0'
            elif 'improved' in selected_model.lower():
                model_type = 'improved'
            else:
                model_type = 'baseline'
        else:
            st.markdown('<span class="warning-badge">⚠️ No trained models</span>', unsafe_allow_html=True)
            st.info("Train a model first:\n```\npython src/train.py --model resnet50\n```")
            model_path = None
            model_type = 'resnet50'

        demo_mode = st.checkbox(
            "🧪 Demo Mode",
            value=not available_models,
            help="Use random weights for demonstration"
        )

        st.markdown("---")

        # Gemini AI Settings
        st.markdown("### 🤖 AI Assistant")

        if GEMINI_AVAILABLE:
            enable_ai = st.checkbox(
                "Enable Gemini AI",
                value=True,
                help="Get AI-powered explanations and recommendations"
            )
            st.markdown('<span class="info-badge">✅ Gemini Ready</span>', unsafe_allow_html=True)
        else:
            enable_ai = False
            st.markdown('<span class="warning-badge">⚠️ Gemini not installed</span>', unsafe_allow_html=True)
            st.caption("Install: `pip install google-generativeai`")

        st.markdown("---")

        # System Stats
        st.markdown("### 📊 System Info")

        device_name = "GPU 🚀" if torch.cuda.is_available() else "CPU 💻"
        class_names, _ = load_class_names()

        st.markdown(f"""
        <div class="stats-grid">
            <div class="stat-item">
                <div class="stat-value">{device_name}</div>
                <div class="stat-label">Device</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">{len(class_names)}</div>
                <div class="stat-label">Classes</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # About
        with st.expander("ℹ️ About This Project"):
            st.markdown("""
            **ITM-390: Machine Learning Final Project**

            This system uses deep learning to identify plant diseases from leaf images.

            **Supported Plants:**
            - 🫑 Bell Pepper
            - 🥔 Potato
            - 🍅 Tomato

            **Technology Stack:**
            - PyTorch & Transfer Learning
            - Streamlit Web Interface
            - PlantVillage Dataset
            """)

    # Initialize session state for sample image
    if 'selected_sample' not in st.session_state:
        st.session_state.selected_sample = None

    # Sample images paths
    SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
    sample_images = [
        ("🍅 Healthy", SAMPLES_DIR / "tomato_healthy.JPG"),
        ("🍅 Late Blight", SAMPLES_DIR / "tomato_late_blight.JPG"),
        ("🍅 Bacterial", SAMPLES_DIR / "tomato_bacterial_spot.JPG"),
        ("🫑 Healthy", SAMPLES_DIR / "pepper_healthy.JPG"),
        ("🫑 Bacterial", SAMPLES_DIR / "pepper_bacterial_spot.JPG"),
        ("🥔 Early Blight", SAMPLES_DIR / "potato_early_blight.JPG"),
    ]

    # Main Content
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("""
        <div class="card">
            <div class="card-header">📤 Upload Image</div>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Choose a plant leaf image",
            type=['jpg', 'jpeg', 'png', 'webp'],
            help="Upload a clear image of a plant leaf",
            label_visibility="collapsed"
        )

        # Sample Images Section
        st.markdown("""
        <div style="margin-top: 1.5rem; margin-bottom: 0.5rem;">
            <p style="font-weight: 600; color: #1a5f2a; margin-bottom: 0.75rem;">
                📷 Or try with sample images:
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Sample image buttons - Row 1
        sample_cols1 = st.columns(3)
        for idx in range(3):
            name, path = sample_images[idx]
            with sample_cols1[idx]:
                if path.exists():
                    thumb = Image.open(path)
                    thumb.thumbnail((80, 80))
                    st.image(thumb, use_container_width=True)
                    if st.button(name, key=f"sample_{idx}", use_container_width=True):
                        st.session_state.selected_sample = str(path)
                        st.rerun()

        # Sample image buttons - Row 2
        sample_cols2 = st.columns(3)
        for idx in range(3, 6):
            name, path = sample_images[idx]
            with sample_cols2[idx - 3]:
                if path.exists():
                    thumb = Image.open(path)
                    thumb.thumbnail((80, 80))
                    st.image(thumb, use_container_width=True)
                    if st.button(name, key=f"sample_{idx}", use_container_width=True):
                        st.session_state.selected_sample = str(path)
                        st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)

        # Determine which image to show
        current_image = None
        image_source = None

        if uploaded_file is not None:
            current_image = Image.open(uploaded_file)
            image_source = "uploaded"
            st.session_state.selected_sample = None  # Clear sample when file uploaded
        elif st.session_state.selected_sample and Path(st.session_state.selected_sample).exists():
            current_image = Image.open(st.session_state.selected_sample)
            image_source = "sample"

        if current_image is None:
            st.markdown("""
            <div class="upload-container">
                <div class="upload-icon">🌱</div>
                <p class="upload-text">Drag and drop or click to upload a plant leaf image</p>
                <p style="color: #999; font-size: 0.85rem; margin-top: 0.5rem;">
                    Supported formats: JPG, PNG, WEBP
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            source_label = "📤 Uploaded Image" if image_source == "uploaded" else "📷 Sample Image"
            st.image(current_image, caption=source_label, use_container_width=True)

            st.markdown(f"""
            <div style="background: #f8f9fa; padding: 0.75rem; border-radius: 8px; margin-top: 0.5rem;">
                <small style="color: #666;">
                    📐 Size: {current_image.size[0]} × {current_image.size[1]}px |
                    🎨 Mode: {current_image.mode}
                </small>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
            <div class="card-header">🔬 Analysis Results</div>
        </div>
        """, unsafe_allow_html=True)

        if current_image is not None:
            class_names, display_names = load_class_names()

            if demo_mode:
                st.markdown('<span class="warning-badge">⚠️ Demo Mode - Results are random</span>', unsafe_allow_html=True)

            with st.spinner("🔄 Analyzing image..."):
                model, device, loaded = load_model(
                    model_path if not demo_mode and model_path else "nonexistent",
                    model_type,
                    len(class_names)
                )

                if model is not None:
                    predictions = predict(model, current_image, device, class_names, display_names)

                    top_pred = predictions[0]
                    confidence = top_pred['confidence']

                    if confidence >= 0.7:
                        conf_class = "confidence-high"
                        status_emoji = "✅"
                        status_text = "High Confidence"
                    elif confidence >= 0.4:
                        conf_class = "confidence-medium"
                        status_emoji = "⚠️"
                        status_text = "Medium Confidence"
                    else:
                        conf_class = "confidence-low"
                        status_emoji = "❓"
                        status_text = "Low Confidence"

                    st.markdown(f"""
                    <div class="result-card">
                        <p style="font-size: 0.9rem; color: #666; margin: 0;">{status_emoji} {status_text}</p>
                        <h2 class="result-title">{top_pred['class']}</h2>
                        <p class="result-confidence {conf_class}">{confidence*100:.1f}%</p>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)

                    # Gauge Chart
                    st.plotly_chart(create_gauge_chart(confidence))

                    # Top 5 Predictions
                    st.markdown("#### 📊 Top Predictions")
                    st.plotly_chart(create_predictions_chart(predictions))

                    # Detailed Results
                    with st.expander("📋 View All Predictions"):
                        for i, pred in enumerate(predictions[:10]):
                            st.markdown(f"""
                            <div class="prediction-item">
                                <span class="prediction-rank">{i+1}</span>
                                <span class="prediction-name">{pred['class']}</span>
                                <span class="prediction-score">{pred['confidence']*100:.2f}%</span>
                            </div>
                            """, unsafe_allow_html=True)

                    # Store prediction in session state for chat context
                    st.session_state.last_prediction = top_pred['raw_class']

                    # Disease Info Card (from local database)
                    if top_pred['raw_class'] in DISEASE_INFO:
                        info = DISEASE_INFO[top_pred['raw_class']]
                        severity = info.get('severity', 'Unknown')
                        severity_class = 'severity-high' if 'High' in severity else 'severity-medium' if 'Moderate' in severity else 'severity-low'

                        st.markdown(f"""
                        <div class="disease-info-card">
                            <div class="disease-info-item">
                                <span class="disease-info-label">Plant</span>
                                <span class="disease-info-value">{info.get('plant', 'Unknown')}</span>
                            </div>
                            <div class="disease-info-item">
                                <span class="disease-info-label">Condition</span>
                                <span class="disease-info-value">{info.get('name', 'Unknown')}</span>
                            </div>
                            <div class="disease-info-item">
                                <span class="disease-info-label">Pathogen</span>
                                <span class="disease-info-value">{info.get('pathogen', 'N/A') or 'N/A'}</span>
                            </div>
                            <div class="disease-info-item">
                                <span class="disease-info-label">Severity</span>
                                <span class="disease-info-value {severity_class}">{severity}</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    # AI Explanation Section
                    if GEMINI_AVAILABLE and enable_ai:
                        st.markdown("<br>", unsafe_allow_html=True)

                        with st.expander("🤖 AI Analysis & Recommendations", expanded=True):
                            with st.spinner("🧠 Generating AI explanation..."):
                                ai_result = explain_disease(
                                    disease_class=top_pred['raw_class'],
                                    confidence=confidence,
                                    top_predictions=predictions[:5]
                                )

                            if ai_result.get("success"):
                                st.markdown(f"""
                                <div class="ai-section">
                                    <div class="ai-header">
                                        <span class="ai-header-icon">🤖</span>
                                        <span class="ai-header-text">Gemini AI Analysis</span>
                                    </div>
                                    <div class="ai-explanation">
                                        {ai_result['explanation'].replace(chr(10), '<br>')}
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                st.warning(f"AI explanation unavailable: {ai_result.get('error', 'Unknown error')}")

                else:
                    st.error("❌ Failed to load model. Please check the model file.")
        else:
            st.markdown("""
            <div style="text-align: center; padding: 3rem; color: #999;">
                <p style="font-size: 3rem; margin: 0;">🔬</p>
                <p>Upload an image or click a sample to see analysis results</p>
            </div>
            """, unsafe_allow_html=True)

    # AI Chatbot Section
    if GEMINI_AVAILABLE and enable_ai:
        st.markdown("---")
        st.markdown("""
        <div class="chat-container">
            <div class="chat-header">
                <span>💬</span>
                <span>Ask the Plant Doctor (Powered by Gemini AI)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Initialize chat history
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []

        # Chat input
        chat_col1, chat_col2 = st.columns([4, 1])

        with chat_col1:
            user_question = st.text_input(
                "Ask about plant diseases, treatments, or prevention...",
                placeholder="e.g., How do I treat late blight? What causes bacterial spot?",
                label_visibility="collapsed",
                key="chat_input"
            )

        with chat_col2:
            ask_button = st.button("Ask 🌿", use_container_width=True)

        # Example questions
        st.markdown("**Quick questions:**")
        example_cols = st.columns(3)

        example_questions = [
            "How to prevent late blight?",
            "What causes bacterial spot?",
            "Best organic treatments?"
        ]

        for i, eq in enumerate(example_questions):
            with example_cols[i]:
                if st.button(eq, key=f"example_{i}", use_container_width=True):
                    user_question = eq
                    ask_button = True

        # Process question
        if ask_button and user_question:
            # Get context from last prediction if available
            disease_context = st.session_state.get('last_prediction', None)

            with st.spinner("🤔 Thinking..."):
                answer = ask_plant_question(user_question, disease_context)

            if answer:
                # Add to chat history
                st.session_state.chat_history.append({
                    'question': user_question,
                    'answer': answer
                })

        # Display chat history (last 3)
        if st.session_state.chat_history:
            st.markdown("<br>", unsafe_allow_html=True)
            for chat in st.session_state.chat_history[-3:]:
                st.markdown(f"""
                <div class="chat-message">
                    <strong>You:</strong> {chat['question']}
                </div>
                <div class="chat-response">
                    <strong>🌿 Plant Doctor:</strong> {chat['answer']}
                </div>
                """, unsafe_allow_html=True)

            # Clear chat button
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.rerun()

    # Footer
    st.markdown("""
    <div class="footer">
        <div class="footer-logo">🌿</div>
        <p style="margin: 0; font-weight: 600; color: #1a5f2a;">Plant Disease Recognition System</p>
        <p style="margin: 0.25rem 0; font-size: 0.9rem;">ITM-390: Machine Learning Final Project</p>
        <p style="margin: 0.75rem 0 0 0; font-size: 0.9rem;">
            <span style="color: #666;">Instructor:</span>
            <span style="
                background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                font-weight: 700;
                font-size: 1.1rem;
            ">✨ Kuntha Pin ✨</span>
        </p>
        <p style="margin: 0.5rem 0 0 0; font-size: 0.8rem; color: #999;">
            Powered by PyTorch, Streamlit & Gemini AI
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
