# 🌾 AgriTech Intelligence Platform

A comprehensive, AI-powered agricultural platform that combines multiple intelligent systems to empower farmers with data-driven insights.

## 🌟 Features

### 1. 🌱 Smart Crop Recommendation System
- **AI-Powered Recommendations**: Uses Random Forest machine learning model
- **Input Parameters**: 
  - Soil nutrients (N, P, K)
  - Climate conditions (Temperature, Humidity, Rainfall)
  - Soil properties (pH)
- **Output**: Optimal crop recommendation based on your field conditions

### 2. 🧪 Intelligent Fertilizer Advisory System
- **Precision Agriculture**: Optimize fertilizer usage for maximum yield
- **Input Parameters**:
  - Environmental factors (Temperature, Humidity, Moisture)
  - Current nutrient levels (N, P, K)
  - Soil type and crop type
- **Output**: Best fertilizer recommendation for your specific conditions

### 3. 📈 Commodity Price Forecasting System
- **Advanced Analytics**: SARIMAX time-series forecasting
- **Features**:
  - Predict prices for 22+ agricultural commodities
  - Customizable forecast duration (1-10 years)
  - Visual trend analysis with historical data
  - Detailed forecast tables and accuracy metrics
- **Output**: Future price predictions with confidence metrics

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Installation

1. **Clone or navigate to the project directory**:
   ```bash
   cd Integrated-AgriTech-Platform
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify folder structure**:
   ```
   Integrated-AgriTech-Platform/
   ├── app.py
   ├── requirements.txt
   ├── README.md
   ├── models/
   │   ├── crop_model.pkl
   │   └── fertilizer_model.pkl
   └── data/
       ├── datamain.csv
       └── Fertilizer Prediction.csv
   ```

### Running the Application

Run the Streamlit application:

```bash
streamlit run app.py
```

Or using Python module:

```bash
python -m streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## 💡 How to Use

### Crop Recommendation
1. Navigate to the "🌱 Crop Recommendation" tab
2. Enter your soil nutrient values (N, P, K)
3. Input climate conditions (temperature, humidity, rainfall)
4. Provide soil pH value
5. Click "Get Crop Recommendation"
6. View the recommended crop for your conditions

### Fertilizer Advisory
1. Go to the "🧪 Fertilizer Advisory" tab
2. Enter environmental factors
3. Input current nutrient levels
4. Select soil type and crop type from dropdowns
5. Click "Get Fertilizer Recommendation"
6. Get your optimized fertilizer suggestion

### Price Forecasting
1. Switch to the "📈 Price Forecasting" tab
2. Select a commodity from the dropdown
3. Choose forecast duration (years)
4. Click "Generate Price Forecast"
5. View interactive charts and detailed predictions

## 🔬 Technology Stack

- **Frontend**: Streamlit with custom CSS
- **Machine Learning**: 
  - Random Forest Classifier (Crop & Fertilizer)
  - SARIMAX (Price Forecasting)
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib
- **Model Persistence**: Joblib

## 📊 Model Information

### Crop Recommendation Model
- **Algorithm**: Random Forest Classifier
- **Features**: 7 (N, P, K, temperature, humidity, pH, rainfall)
- **Preprocessing**: StandardScaler for normalization

### Fertilizer Recommendation Model
- **Algorithm**: Random Forest Classifier
- **Features**: 8 (6 numerical + 2 categorical)
- **Preprocessing**: StandardScaler + OneHotEncoder

### Price Forecasting Model
- **Algorithm**: SARIMAX
- **Configuration**: Order (1,1,1), Seasonal order (1,1,0,12)
- **Data**: Monthly commodity prices from 2014-2024

## 🎨 UI/UX Features

- **Modern Design**: Gradient backgrounds, glassmorphism effects
- **Responsive Layout**: Optimized for all screen sizes
- **Interactive Elements**: Hover effects, smooth transitions
- **Professional Typography**: Google Fonts (Inter)
- **Color Scheme**: Nature-inspired green palette
- **Visual Feedback**: Success animations, loading spinners

## 📁 Project Structure

```
Integrated-AgriTech-Platform/
│
├── app.py                          # Main application file
├── requirements.txt                # Python dependencies
├── README.md                       # This file
│
├── models/                         # Trained ML models
│   ├── crop_model.pkl             # Crop recommendation model
│   └── fertilizer_model.pkl       # Fertilizer recommendation model
│
└── data/                          # Data files
    ├── datamain.csv               # Price historical data
    └── Fertilizer Prediction.csv  # Fertilizer training data
```

## 🔧 Configuration

All models and data paths are configured to work relative to the application directory. No additional configuration needed.

## 📈 Future Enhancements

- [ ] Weather API integration
- [ ] Soil moisture sensor integration
- [ ] Multi-language support
- [ ] Mobile application
- [ ] Historical data analytics dashboard
- [ ] Export reports as PDF
- [ ] User authentication and profiles

## 🐛 Troubleshooting

### Models Not Loading
- Ensure all `.pkl` files are in the `models/` directory
- Check file permissions

### Data Files Missing
- Verify CSV files are in the `data/` directory
- Check file names match exactly

### Import Errors
- Run `pip install -r requirements.txt` again
- Ensure Python version is 3.10+

## 📝 License

This project combines multiple agricultural AI systems into a unified platform for educational and agricultural purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues.

## 📧 Support

For questions or issues, please open an issue in the repository.

---

**Made with ❤️ for Farmers | Powered by AI & Data Science**
