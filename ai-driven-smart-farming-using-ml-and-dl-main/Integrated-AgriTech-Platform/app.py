import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import cv2
from statsmodels.tsa.statespace.sarimax import SARIMAX
import matplotlib.pyplot as plt
import feedparser
import requests
from bs4 import BeautifulSoup
import random
import time
import warnings
warnings.filterwarnings('ignore')

# =========================
# PAGE CONFIGURATION
# =========================

st.set_page_config(
    page_title="AgriTech Intelligence Platform",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# CUSTOM CSS STYLING
# =========================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #e8f5e9 100%);
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        background-color: rgba(255, 255, 255, 0.8);
        backdrop-filter: blur(10px);
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 60px;
        background-color: transparent;
        border-radius: 10px;
        padding: 0 24px;
        font-size: 16px;
        font-weight: 500;
        color: #2e7d32;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(46, 125, 50, 0.1);
        transform: translateY(-2px);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #66bb6a 0%, #43a047 100%);
        color: white !important;
        box-shadow: 0 4px 12px rgba(46, 125, 50, 0.3);
    }
    
    .card {
        background: white;
        padding: 30px;
        border-radius: 15px;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.08);
        margin: 20px 0;
        transition: all 0.3s ease;
        border: 1px solid rgba(46, 125, 50, 0.1);
    }
    
    .card:hover {
        box-shadow: 0 12px 24px rgba(0, 0, 0, 0.12);
        transform: translateY(-4px);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        padding: 24px;
        border-radius: 12px;
        border-left: 4px solid #66bb6a;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.06);
        margin: 10px 0;
    }
    
    .news-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        border-left: 4px solid #2e7d32;
        box-shadow: 0 4px 8px rgba(0,0,0,0.05);
        margin-bottom: 20px;
        transition: transform 0.2s;
    }
    
    .news-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.1);
    }
    
    .chat-message {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: row;
        align-items: flex-start;
    }
    
    .chat-message.user {
        background-color: #e8f5e9;
        border-left: 5px solid #43a047;
    }
    
    .chat-message.bot {
        background-color: #ffffff;
        border-left: 5px solid #2e7d32;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #66bb6a 0%, #43a047 100%);
        color: white;
        border: none;
        padding: 12px 32px;
        font-size: 16px;
        font-weight: 600;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(46, 125, 50, 0.3);
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton>button:hover {
        box-shadow: 0 6px 16px rgba(46, 125, 50, 0.4);
        transform: translateY(-2px);
    }
    
    .success-box {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        padding: 20px;
        border-radius: 12px;
        border-left: 4px solid #4caf50;
        margin: 20px 0;
        font-size: 18px;
        font-weight: 600;
        color: #1b5e20;
    }
    
    h1 {
        background: linear-gradient(135deg, #2e7d32 0%, #66bb6a 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 700;
        font-size: 3em;
        margin-bottom: 10px;
    }
    
    h2 {
        color: #2e7d32;
        font-weight: 600;
        margin-top: 20px;
    }
    
    h3 {
        color: #43a047;
        font-weight: 500;
    }
    
    .stNumberInput>div>div>input, .stSelectbox>div>div>select {
        border-radius: 8px;
        border: 2px solid #e0e0e0;
        transition: all 0.3s ease;
    }
    
    .stNumberInput>div>div>input:focus, .stSelectbox>div>div>select:focus {
        border-color: #66bb6a;
        box-shadow: 0 0 0 3px rgba(102, 187, 106, 0.1);
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #ffffff 0%, #f1f8e9 100%);
    }
</style>
""", unsafe_allow_html=True)

# =========================
# MODEL ARCHITECTURES
# =========================

class CNNClassifier(nn.Module):
    def __init__(self, num_classes=16):
        super(CNNClassifier, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm2d(32), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm2d(64), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm2d(128), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm2d(256), nn.MaxPool2d(2),
        )
        self.fc_layers = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# =========================
# UTILITIES
# =========================

def get_transform():
    return transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def compute_grad_cam(model, pil_image, target_class, device):
    transform = get_transform()
    input_tensor = transform(pil_image).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)

    target_conv = None
    for module in reversed(list(model.conv_layers)):
        if isinstance(module, nn.Conv2d):
            target_conv = module
            break
    if target_conv is None:
        return None

    activations = None
    gradients = None

    def forward_hook(module, inp, out):
        nonlocal activations
        activations = out

    def backward_hook(module, grad_in, grad_out):
        nonlocal gradients
        gradients = grad_out[0]

    fh = target_conv.register_forward_hook(forward_hook)
    bh = target_conv.register_backward_hook(backward_hook)

    outputs = model(input_tensor)
    model.zero_grad()
    score = outputs[0, int(target_class)]
    score.backward(retain_graph=False)

    pooled = torch.mean(gradients, dim=[0,2,3])
    act = activations.detach().cpu()
    pooled_cpu = pooled.detach().cpu().numpy()
    act_np = act.numpy()[0]
    
    for i in range(act_np.shape[0]):
        act_np[i] *= pooled_cpu[i]

    heatmap = np.mean(act_np, axis=0)
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() != 0:
        heatmap = heatmap / heatmap.max()

    heatmap_resized = cv2.resize(heatmap, (128, 128))
    fh.remove(); bh.remove()
    return heatmap_resized

def overlay_on_image(pil_img, heatmap):
    img = pil_img.resize((128, 128))
    img_np = np.array(img)
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_np, 0.6, heatmap_color_rgb, 0.4, 0)
    return overlay

# =========================
# NEWS UTILITIES
# =========================

@st.cache_data(ttl=3600) # Cache for 1 hour
def fetch_agri_news():
    news_items = []
    # RSS Feeds from reputable sources
    feeds = [
        "https://www.sciencedaily.com/rss/plants_animals/agriculture_and_food.xml",
        "https://phys.org/rss-feed/biology-news/agriculture-sciences/"
    ]
    
    for url in feeds:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:5]: # Get top 5 from each
                # Clean summary if it contains HTML
                summary = BeautifulSoup(entry.summary, "html.parser").get_text()
                news_items.append({
                    'title': entry.title,
                    'link': entry.link,
                    'published': entry.published if 'published' in entry else 'Just now',
                    'summary': summary[:200] + "..." if len(summary) > 200 else summary,
                    'source': feed.feed.title
                })
        except Exception as e:
            continue
            
    random.shuffle(news_items)
    return news_items

# =========================
# CHATBOT UTILITIES
# =========================

def get_bot_response(user_input):
    user_input = user_input.lower()
    
    # Knowledge Base
    responses = {
        "hello": "Hello! I'm your AgriTech Assistant. How can I help you today? I can answer questions about crops, fertilizers, or how to use this platform.",
        "hi": "Hi there! Ready to help you with your farming queries.",
        "crop": "To get a crop recommendation, go to the 'Crop Recommendation' tab. You'll need to enter your soil's N, P, K values and climate details.",
        "fertilizer": "For fertilizer advice, check the 'Fertilizer Advisory' tab. It helps you choose the right nutrients for your soil type.",
        "price": "You can forecast future commodity prices in the 'Price Forecasting' tab. We support over 20 commodities!",
        "disease": "If your plant looks sick, use the 'Disease Detection' tab. Upload a photo of the leaf, and I'll tell you what's wrong.",
        "rice": "Rice generally needs high temperature, high humidity, and substantial rainfall. Check the Price Forecasting tab to see rice price trends!",
        "wheat": "Wheat grows best in cool, moist weather followed by dry, warm weather. It's a major commodity in our price forecasting system.",
        "help": "I can help you navigate the app. Try asking about 'crop recommendation', 'disease detection', or 'prices'.",
        "thank": "You're welcome! Happy farming! 🌾",
        "bye": "Goodbye! Have a productive day in the field! 👋"
    }
    
    # Simple keyword matching
    for key in responses:
        if key in user_input:
            return responses[key]
            
    return "I'm not sure about that. I can help you with Crop Recommendations, Fertilizer advice, Disease Detection, and Price Forecasting. Try asking about those!"

# =========================
# LOAD MODELS & DATA
# =========================

@st.cache_resource
def load_crop_model():
    path = os.path.join(os.path.dirname(__file__), "models", "crop_model.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return None

@st.cache_resource
def load_fertilizer_model():
    path = os.path.join(os.path.dirname(__file__), "models", "fertilizer_model.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return None

@st.cache_resource
def load_disease_model():
    path = os.path.join(os.path.dirname(__file__), "models", "plant_disease_model.pth")
    class_path = os.path.join(os.path.dirname(__file__), "models", "class_order.txt")
    
    if not os.path.exists(path):
        return None, None
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load classes
    class_names = None
    if os.path.exists(class_path):
        with open(class_path, "r", encoding="utf8") as f:
            text = f.read().strip()
            if text:
                class_names = [c.strip() for c in text.split(",") if c.strip()]
    
    # Load model
    try:
        ckpt = torch.load(path, map_location=device)
        # Infer num classes
        num_classes = 16 # Default
        if class_names:
            num_classes = len(class_names)
            
        model = CNNClassifier(num_classes=num_classes).to(device)
        model.load_state_dict(ckpt)
        model.eval()
        return model, class_names
    except Exception as e:
        print(f"Error loading disease model: {e}")
        return None, None

@st.cache_data
def load_price_data():
    path = os.path.join(os.path.dirname(__file__), "data", "datamain.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        df.set_index('Commodities', inplace=True)
        df = df.T
        df.index = pd.date_range(start='2014-01', periods=len(df), freq='ME')
        df = df.ffill()
        return df
    return None

@st.cache_data
def get_fertilizer_options():
    path = os.path.join(os.path.dirname(__file__), "data", "Fertilizer Prediction.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        df = df.rename(columns={'Temparature': 'Temperature', 'Humidity ': 'Humidity'})
        soil_types = sorted(df['Soil Type'].dropna().unique())
        crop_types = sorted(df['Crop Type'].dropna().unique())
        return soil_types, crop_types
    return [], []

# =========================
# HEADER
# =========================

st.markdown("<h1 style='text-align: center;'>🌾 AgriTech Intelligence Platform</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 1.2em; color: #666; margin-bottom: 30px;'>Empowering Farmers with AI-Driven Insights for Smart Agriculture</p>", unsafe_allow_html=True)

# =========================
# SIDEBAR
# =========================

with st.sidebar:
    st.markdown("## 📊 Platform Features")
    st.markdown("""
    <div class='metric-card'>
        <h4>🌱 Crop Recommendation</h4>
        <p>AI-powered crop suggestions based on soil and climate</p>
    </div>
    
    <div class='metric-card'>
        <h4>🧪 Fertilizer Advisory</h4>
        <p>Optimize fertilizer usage for better yields</p>
    </div>
    
    <div class='metric-card'>
        <h4>🌿 Disease Detection</h4>
        <p>Identify plant diseases from leaf images</p>
    </div>
    
    <div class='metric-card'>
        <h4>📈 Price Forecasting</h4>
        <p>Predict commodity prices with advanced analytics</p>
    </div>
    
    <div class='metric-card'>
        <h4>📰 Agri News & Chat</h4>
        <p>Stay updated and get instant answers</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 🔬 Technology Stack")
    st.markdown("- Machine Learning (Random Forest)")
    st.markdown("- Deep Learning (CNN & Grad-CAM)")
    st.markdown("- Time Series Analysis (SARIMAX)")
    st.markdown("- NLP (Rule-based Chatbot)")

# =========================
# MAIN TABS
# =========================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🌱 Crop Recommendation", 
    "🧪 Fertilizer Advisory", 
    "🌿 Disease Detection", 
    "📈 Price Forecasting",
    "📰 Agri News",
    "🤖 Agri Chatbot"
])

# =========================
# TAB 1: CROP RECOMMENDATION
# =========================

with tab1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("## 🌱 Smart Crop Recommendation System")
    st.markdown("Get AI-powered crop recommendations based on your soil and environmental conditions")
    
    crop_model = load_crop_model()
    
    if crop_model is None:
        st.warning("⚠️ Crop recommendation model not found. Please ensure models are properly loaded.")
    else:
        st.markdown("### 📋 Enter Your Field Parameters")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### 🌍 Soil Nutrients")
            N = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=90.0, step=1.0)
            P = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=42.0, step=1.0)
            K = st.number_input("Potassium (K)", min_value=0.0, max_value=200.0, value=43.0, step=1.0)
        
        with col2:
            st.markdown("#### ⛅ Climate Conditions")
            temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0, step=0.5)
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=80.0, step=1.0)
            rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=200.0, step=1.0)
        
        with col3:
            st.markdown("#### 🧬 Soil Properties")
            ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
            st.markdown("<br><br>", unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        if st.button("🔍 Get Crop Recommendation", type="primary", key="crop_btn"):
            crop_features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
            sample = pd.DataFrame([{
                'N': N, 'P': P, 'K': K,
                'temperature': temperature,
                'humidity': humidity,
                'ph': ph,
                'rainfall': rainfall
            }], columns=crop_features)
            
            pred = crop_model.predict(sample)[0]
            st.markdown(f"""
            <div class='success-box'>
                ✅ <strong>Recommended Crop:</strong> {pred.upper()}
            </div>
            """, unsafe_allow_html=True)
            
            st.balloons()
    
    st.markdown("</div>", unsafe_allow_html=True)

# =========================
# TAB 2: FERTILIZER RECOMMENDATION
# =========================

with tab2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("## 🧪 Intelligent Fertilizer Advisory System")
    st.markdown("Optimize your fertilizer application for maximum crop yield and sustainability")
    
    fert_model = load_fertilizer_model()
    soil_options, crop_options = get_fertilizer_options()
    
    if fert_model is None:
        st.warning("⚠️ Fertilizer recommendation model not found. Please ensure models are properly loaded.")
    else:
        st.markdown("### 📋 Enter Field & Crop Information")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### ⛅ Environmental Factors")
            Temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=28.0, step=0.5, key="fert_temp")
            Humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=55.0, step=1.0, key="fert_hum")
            Moisture = st.number_input("Soil Moisture (%)", min_value=0.0, max_value=100.0, value=40.0, step=1.0)
        
        with col2:
            st.markdown("#### 🌍 Current Nutrient Levels")
            Nitrogen = st.number_input("Nitrogen", min_value=0.0, max_value=200.0, value=30.0, step=1.0, key="fert_n")
            Potassium = st.number_input("Potassium", min_value=0.0, max_value=200.0, value=5.0, step=1.0, key="fert_k")
            Phosphorous = st.number_input("Phosphorous", min_value=0.0, max_value=200.0, value=10.0, step=1.0)
        
        with col3:
            st.markdown("#### 🌾 Soil & Crop Selection")
            if soil_options and crop_options:
                Soil_Type = st.selectbox("Soil Type", options=soil_options)
                Crop_Type = st.selectbox("Crop Type", options=crop_options)
            else:
                st.warning("Using manual input mode")
                Soil_Type = st.text_input("Soil Type (manual input)")
                Crop_Type = st.text_input("Crop Type (manual input)")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        if st.button("🧪 Get Fertilizer Recommendation", type="primary", key="fert_btn"):
            fert_num_feats = ['Temperature', 'Humidity', 'Moisture', 'Nitrogen', 'Potassium', 'Phosphorous']
            fert_cat_feats = ['Soil Type', 'Crop Type']
            
            sample = pd.DataFrame([{
                'Temperature': Temperature,
                'Humidity': Humidity,
                'Moisture': Moisture,
                'Nitrogen': Nitrogen,
                'Potassium': Potassium,
                'Phosphorous': Phosphorous,
                'Soil Type': Soil_Type,
                'Crop Type': Crop_Type
            }], columns=fert_num_feats + fert_cat_feats)
            
            pred = fert_model.predict(sample)[0]
            st.markdown(f"""
            <div class='success-box'>
                ✅ <strong>Recommended Fertilizer:</strong> {pred.upper()}
            </div>
            """, unsafe_allow_html=True)
            
            st.balloons()
    
    st.markdown("</div>", unsafe_allow_html=True)

# =========================
# TAB 3: DISEASE DETECTION
# =========================

with tab3:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("## 🌿 Plant Disease Detection System")
    st.markdown("Upload a leaf image to detect diseases using advanced Deep Learning")
    
    disease_model, class_names = load_disease_model()
    
    if disease_model is None:
        st.warning("⚠️ Disease detection model not found. Please ensure 'plant_disease_model.pth' is in the models folder.")
    else:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### 📸 Upload Image")
            uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])
            
            if uploaded_file is None:
                st.info("Please upload an image to get started")
            else:
                image = Image.open(uploaded_file).convert("RGB")
                st.image(image, caption="Uploaded Image", use_column_width=True)
                
                if st.button("🔍 Analyze Leaf", type="primary"):
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    transform = get_transform()
                    x = transform(image).unsqueeze(0).to(device)
                    
                    with torch.no_grad():
                        logits = disease_model(x)
                        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                    
                    topk = np.argsort(probs)[::-1][:3]
                    top_idx = int(topk[0])
                    
                    # Get prediction label
                    if class_names and top_idx < len(class_names):
                        pred_label = class_names[top_idx]
                        top_preds = [(class_names[i], probs[i]) for i in topk]
                    else:
                        pred_label = f"Class {top_idx}"
                        top_preds = [(f"Class {i}", probs[i]) for i in topk]
                    
                    # Display results in col2
                    with col2:
                        st.markdown("### 🔬 Analysis Results")
                        
                        st.markdown(f"""
                        <div class='success-box'>
                            ✅ <strong>Detected:</strong> {pred_label}
                            <br>
                            <small>Confidence: {probs[top_idx]*100:.2f}%</small>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.markdown("#### 📊 Top Predictions")
                        for label, prob in top_preds:
                            st.progress(float(prob))
                            st.caption(f"{label}: {prob*100:.2f}%")
                        
                        # Grad-CAM
                        try:
                            heatmap = compute_grad_cam(disease_model, image, top_idx, device)
                            if heatmap is not None:
                                overlay = overlay_on_image(image, heatmap)
                                
                                st.markdown("#### 🧠 AI Attention Map (Grad-CAM)")
                                st.image(overlay, caption="Red areas show where the AI looked to make the decision", use_column_width=True)
                        except Exception as e:
                            st.warning(f"Could not generate visualization: {e}")
    
    st.markdown("</div>", unsafe_allow_html=True)

# =========================
# TAB 4: PRICE FORECASTING
# =========================

with tab4:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("## 📈 Commodity Price Forecasting System")
    st.markdown("Advanced time-series analysis to predict future agricultural commodity prices")
    
    price_df = load_price_data()
    
    if price_df is None:
        st.warning("⚠️ Price data not found. Please ensure data files are properly loaded.")
    else:
        commodities = price_df.columns.tolist()
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            selected_commodity = st.selectbox(
                "🌾 Select Commodity",
                commodities,
                help="Choose a commodity to forecast its price"
            )
        
        with col2:
            forecast_years = st.slider("Forecast Duration (years)", 1, 10, 5)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        if st.button("📊 Generate Price Forecast", type="primary", key="price_btn"):
            with st.spinner("🔄 Running SARIMAX analysis..."):
                data = price_df[selected_commodity]
                
                # Train SARIMAX model
                model = SARIMAX(data, order=(1, 1, 1), seasonal_order=(1, 1, 0, 12))
                sarimax_model = model.fit(disp=False)
                
                # Forecast
                forecast = sarimax_model.get_forecast(steps=12 * forecast_years)
                forecasted_values = forecast.predicted_mean
                
                forecast_dates = pd.date_range(start='2025-01', periods=12 * forecast_years, freq='ME')
                forecast_df = pd.DataFrame({
                    'Year': forecast_dates,
                    f'{selected_commodity}_Price_Forecast': forecasted_values
                })
                
                # Calculate metrics
                train_rmse = np.sqrt(((data - sarimax_model.fittedvalues) ** 2).mean())
                
                # Display results
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <h4>📊 Model Accuracy</h4>
                        <h2 style='color: #43a047;'>RMSE: {train_rmse:.2f}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    avg_forecast = forecasted_values.mean()
                    st.markdown(f"""
                    <div class='metric-card'>
                        <h4>💰 Average Forecasted Price</h4>
                        <h2 style='color: #43a047;'>₹{avg_forecast:.2f}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Plot
                st.markdown("### 📈 Price Trend Analysis")
                fig, ax = plt.subplots(figsize=(14, 6))
                
                ax.plot(data.index, data.values, label=f'Historical {selected_commodity} Prices',
                       color='#2e7d32', linewidth=2.5, marker='o', markersize=4)
                ax.plot(forecast_dates, forecasted_values, label=f'Forecasted {selected_commodity} Prices',
                       color='#ff6f00', linewidth=2.5, linestyle='--', marker='s', markersize=4)
                
                ax.fill_between(forecast_dates, forecasted_values.min(), forecasted_values,
                               alpha=0.2, color='#ff6f00')
                
                ax.set_title(f'{selected_commodity} Price Forecast ({forecast_years} Years)',
                           fontsize=18, fontweight='bold', color='#2e7d32', pad=20)
                ax.set_xlabel('Year', fontsize=14, fontweight='bold')
                ax.set_ylabel('Price (₹)', fontsize=14, fontweight='bold')
                ax.legend(fontsize=12, frameon=True, shadow=True)
                ax.grid(True, alpha=0.3, linestyle='--')
                ax.set_facecolor('#f8f9fa')
                fig.patch.set_facecolor('white')
                
                st.pyplot(fig)
                
                # Forecast table
                st.markdown("### 📋 Detailed Forecast Data")
                st.dataframe(
                    forecast_df.style.format({f'{selected_commodity}_Price_Forecast': '₹{:.2f}'})
                    .background_gradient(cmap='Greens', subset=[f'{selected_commodity}_Price_Forecast']),
                    use_container_width=True
                )
                
                st.success(f"✅ Successfully generated {forecast_years}-year price forecast for {selected_commodity}!")
    
    st.markdown("</div>", unsafe_allow_html=True)

# =========================
# TAB 5: AGRI NEWS
# =========================

with tab5:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("## 📰 Global Agriculture News")
    st.markdown("Stay updated with the latest trends, research, and news in agriculture")
    
    if st.button("🔄 Refresh News"):
        st.cache_data.clear()
        
    with st.spinner("Fetching latest news..."):
        news_items = fetch_agri_news()
        
        if not news_items:
            st.warning("Could not fetch news at the moment. Please check your internet connection.")
        else:
            for item in news_items:
                st.markdown(f"""
                <div class='news-card'>
                    <h3><a href='{item['link']}' target='_blank' style='text-decoration: none; color: #2e7d32;'>{item['title']}</a></h3>
                    <p style='color: #666; font-size: 0.9em;'>📅 {item['published']} | 🏛️ {item['source']}</p>
                    <p>{item['summary']}</p>
                    <a href='{item['link']}' target='_blank' style='color: #43a047; font-weight: 600;'>Read full story →</a>
                </div>
                """, unsafe_allow_html=True)
                
    st.markdown("</div>", unsafe_allow_html=True)

# =========================
# TAB 6: AGRI CHATBOT
# =========================

with tab6:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("## 🤖 AgriTech Assistant")
    st.markdown("Ask questions about crops, fertilizers, or how to use this platform")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! I'm your AgriTech Assistant. Ask me anything about crops, fertilizers, or how to use this app! 🌱"}
        ]

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.chat_input("Ask me something..."):
        # Display user message in chat message container
        st.chat_message("user").markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Get bot response
        response = get_bot_response(prompt)
        
        # Display assistant response in chat message container
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            # Simulate typing
            for chunk in response.split():
                full_response += chunk + " "
                time.sleep(0.05)
                message_placeholder.markdown(full_response + "▌")
            message_placeholder.markdown(full_response)
            
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": full_response})
        
    st.markdown("</div>", unsafe_allow_html=True)

# =========================
# FOOTER
# =========================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p style='font-size: 14px;'>🌾 <strong>AgriTech Intelligence Platform</strong> | Powered by Advanced AI & Machine Learning</p>
    <p style='font-size: 12px;'>© 2024 | Empowering Farmers with Data-Driven Insights</p>
</div>
""", unsafe_allow_html=True)
