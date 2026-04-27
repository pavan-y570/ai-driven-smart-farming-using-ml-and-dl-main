import streamlit as st
import pandas as pd
import joblib
import os

# =========================
# LOAD MODELS
# =========================

@st.cache_resource
def load_crop_model(path="C:\\Users\\shart\\Downloads\\cobust\\AI-FARMING by pavan\\crop_model.pkl"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Train and save the crop model first.")
    return joblib.load(path)


@st.cache_resource
def load_fertilizer_model(path="C:\\Users\\shart\\Downloads\\cobust\\AI-FARMING by pavan\\fertilizer_model.pkl"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Train and save the fertilizer model first.")
    return joblib.load(path)


@st.cache_data
def get_fertilizer_options(csv_path="Fertilizer Prediction.csv"):
    """
    Load soil type and crop type options from the CSV
    so the dropdowns exactly match the training data.
    """
    if not os.path.exists(csv_path):
        return [], []

    df = pd.read_csv(csv_path)
    # fix column names if needed
    df = df.rename(columns={
        'Temparature': 'Temperature',
        'Humidity ': 'Humidity'
    })

    soil_types = sorted(df['Soil Type'].dropna().unique())
    crop_types = sorted(df['Crop Type'].dropna().unique())
    return soil_types, crop_types


# =========================
# STREAMLIT UI
# =========================

st.set_page_config(
    page_title="AI Smart Farming Assistant",
    page_icon="🌾",
    layout="centered"
)

st.title("🌾 AI Smart Farming Assistant")
st.write("Get **crop** and **fertilizer** recommendations based on your field conditions.")

# Try to load models
try:
    crop_model = load_crop_model()
except Exception as e:
    crop_model = None
    st.error(f"Crop model not loaded: {e}")

try:
    fert_model = load_fertilizer_model()
except Exception as e:
    fert_model = None
    st.error(f"Fertilizer model not loaded: {e}")

soil_options, crop_options = get_fertilizer_options()

tab1, tab2 = st.tabs(["🌱 Crop Recommendation", "🧪 Fertilizer Recommendation"])

# =========================
# TAB 1: CROP RECOMMENDATION
# =========================
with tab1:
    st.subheader("Crop Recommendation")

    if crop_model is None:
        st.warning("Train and save `crop_model.pkl` first to use this section.")
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            N = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=90.0, step=1.0)
            P = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=42.0, step=1.0)
            K = st.number_input("Potassium (K)", min_value=0.0, max_value=200.0, value=43.0, step=1.0)
        with col2:
            temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0, step=0.5)
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=80.0, step=1.0)
        with col3:
            ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
            rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=200.0, step=1.0)

        if st.button("🔍 Recommend Crop", type="primary"):
            # Make a DataFrame with correct columns
            crop_features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
            sample = pd.DataFrame([{
                'N': N,
                'P': P,
                'K': K,
                'temperature': temperature,
                'humidity': humidity,
                'ph': ph,
                'rainfall': rainfall
            }], columns=crop_features)

            pred = crop_model.predict(sample)[0]
            st.success(f"✅ Recommended Crop: **{pred}**")


# =========================
# TAB 2: FERTILIZER RECOMMENDATION
# =========================
with tab2:
    st.subheader("Fertilizer Recommendation")

    if fert_model is None:
        st.warning("Train and save `fertilizer_model.pkl` first to use this section.")
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            Temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=28.0, step=0.5)
            Humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=55.0, step=1.0)
        with col2:
            Moisture = st.number_input("Soil Moisture (%)", min_value=0.0, max_value=100.0, value=40.0, step=1.0)
            Nitrogen = st.number_input("Nitrogen", min_value=0.0, max_value=200.0, value=30.0, step=1.0)
        with col3:
            Potassium = st.number_input("Potassium", min_value=0.0, max_value=200.0, value=5.0, step=1.0)
            Phosphorous = st.number_input("Phosphorous", min_value=0.0, max_value=200.0, value=10.0, step=1.0)

        st.markdown("### Soil & Crop Type")

        if not soil_options or not crop_options:
            st.warning("Could not load soil/crop types from `Fertilizer Prediction.csv`. "
                       "Make sure the file is in the same folder.")
            Soil_Type = st.text_input("Soil Type (manual input)")
            Crop_Type = st.text_input("Crop Type (manual input)")
        else:
            Soil_Type = st.selectbox("Soil Type", options=soil_options)
            Crop_Type = st.selectbox("Crop Type", options=crop_options)

        if st.button("🧪 Recommend Fertilizer", type="primary"):
            fert_num_feats = ['Temperature', 'Humidity', 'Moisture',
                              'Nitrogen', 'Potassium', 'Phosphorous']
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
            st.success(f"✅ Recommended Fertilizer: **{pred}**")
