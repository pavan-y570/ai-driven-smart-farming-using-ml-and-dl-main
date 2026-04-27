import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, mean_squared_error, mean_absolute_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from train_model import CNNClassifier  # Import the model architecture

# Set style
plt.style.use('ggplot')

def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Saved confusion matrix to {filename}")

def plot_learning_curve(estimator, X, y, title, filename):
    try:
        train_sizes, train_scores, test_scores = learning_curve(
            estimator, X, y, cv=5, n_jobs=-1, 
            train_sizes=np.linspace(0.1, 1.0, 5)
        )
        train_scores_mean = np.mean(train_scores, axis=1)
        train_scores_std = np.std(train_scores, axis=1)
        test_scores_mean = np.mean(test_scores, axis=1)
        test_scores_std = np.std(test_scores, axis=1)

        plt.figure(figsize=(10, 6))
        plt.title(title)
        plt.xlabel("Training examples")
        plt.ylabel("Score")
        plt.grid()
        plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                         train_scores_mean + train_scores_std, alpha=0.1, color="r")
        plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                         test_scores_mean + test_scores_std, alpha=0.1, color="g")
        plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training score")
        plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Cross-validation score")
        plt.legend(loc="best")
        plt.savefig(filename)
        plt.close()
        print(f"Saved learning curve to {filename}")
    except Exception as e:
        print(f"Could not generate learning curve: {e}")

def evaluate_crop_model():
    print("\n" + "="*50)
    print("EVALUATING CROP RECOMMENDATION MODEL")
    print("="*50)
    
    # Load Data
    # Adjust path to where we found it: ../AI-FARMING by pavan/Crop_recommendation.csv
    data_path = os.path.join("..", "AI-FARMING by pavan", "Crop_recommendation.csv")
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        return

    df = pd.read_csv(data_path)
    X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
    y = df['label']
    
    # Load Model
    model_path = os.path.join("models", "crop_model.pkl")
    if not os.path.exists(model_path):
        print("Error: Model not found")
        return
        
    model = joblib.load(model_path)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Plots
    plot_confusion_matrix(y_test, y_pred, "Crop Model Confusion Matrix", "crop_confusion_matrix.png")
    
    # Learning Curve
    print("Generating learning curve...")
    plot_learning_curve(model, X, y, "Crop Model Learning Curve", "crop_learning_curve.png")

def evaluate_fertilizer_model():
    print("\n" + "="*50)
    print("EVALUATING FERTILIZER ADVISORY MODEL")
    print("="*50)
    
    data_path = os.path.join("data", "Fertilizer Prediction.csv")
    if not os.path.exists(data_path):
        print("Error: Dataset not found")
        return
        
    df = pd.read_csv(data_path)
    # Fix column names
    df = df.rename(columns={'Temparature': 'Temperature', 'Humidity ': 'Humidity'})
    
    X = df[['Temperature', 'Humidity', 'Moisture', 'Nitrogen', 'Potassium', 'Phosphorous', 'Soil Type', 'Crop Type']]
    y = df['Fertilizer Name']
    
    model_path = os.path.join("models", "fertilizer_model.pkl")
    if not os.path.exists(model_path):
        print("Error: Model not found")
        return
        
    model = joblib.load(model_path)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    plot_confusion_matrix(y_test, y_pred, "Fertilizer Model Confusion Matrix", "fertilizer_confusion_matrix.png")
    
    print("Generating learning curve...")
    plot_learning_curve(model, X, y, "Fertilizer Model Learning Curve", "fertilizer_learning_curve.png")

def evaluate_price_model():
    print("\n" + "="*50)
    print("EVALUATING PRICE FORECASTING MODEL (SARIMAX)")
    print("="*50)
    
    data_path = os.path.join("data", "datamain.csv")
    if not os.path.exists(data_path):
        print("Error: Dataset not found")
        return
        
    df = pd.read_csv(data_path)
    df.set_index('Commodities', inplace=True)
    df = df.T
    df.index = pd.date_range(start='2014-01', periods=len(df), freq='ME')
    df = df.ffill()
    
    # Evaluate on one commodity as example
    commodity = df.columns[0]
    print(f"Evaluating on commodity: {commodity}")
    
    data = df[commodity].astype(float)
    
    # Split Train/Test
    train_size = int(len(data) * 0.8)
    train, test = data[:train_size], data[train_size:]
    
    # Train
    try:
        model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 0, 12))
        model_fit = model.fit(disp=False)
        
        # Forecast
        predictions = model_fit.forecast(steps=len(test))
        predictions = pd.Series(predictions, index=test.index)
        
        # Metrics
        mse = mean_squared_error(test, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(test, predictions)
        mape = np.mean(np.abs((test - predictions) / test)) * 100
        
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"MAPE: {mape:.4f}%")
        
        # Plots
        plt.figure(figsize=(12, 6))
        plt.plot(train.index, train, label='Train')
        plt.plot(test.index, test, label='Test')
        plt.plot(predictions.index, predictions, label='Forecast', linestyle='--')
        plt.title(f"{commodity} Price Forecast Evaluation")
        plt.legend()
        plt.savefig("price_forecast_eval.png")
        plt.close()
        print("Saved forecast plot to price_forecast_eval.png")
        
        # Residuals
        residuals = test - predictions
        plt.figure(figsize=(10, 4))
        plt.plot(residuals)
        plt.title("Residuals")
        plt.savefig("price_residuals.png")
        plt.close()
        
        # ACF/PACF
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        plot_acf(residuals, ax=ax1)
        plot_pacf(residuals, ax=ax2)
        plt.tight_layout()
        plt.savefig("price_acf_pacf.png")
        plt.close()
        print("Saved ACF/PACF plots")
    except Exception as e:
        print(f"Error evaluating price model: {e}")

def evaluate_disease_model():
    print("\n" + "="*50)
    print("EVALUATING PLANT DISEASE DETECTION MODEL")
    print("="*50)

    data_dir = r"c:\Users\shart\Downloads\cobust\PlantDiseaseApp\PlantDiseaseApp\dataset_split\test"
    model_path = os.path.join("models", "plant_disease_model.pth")
    
    if not os.path.exists(data_dir):
        print(f"Error: Dataset not found at {data_dir}")
        return
        
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data transforms (same as training)
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load dataset
    try:
        dataset = ImageFolder(root=data_dir, transform=transform)
        # Use a subset for faster evaluation if needed, or full dataset
        # For now, let's use the full dataset but with a larger batch size
        test_loader = DataLoader(dataset, batch_size=64, shuffle=False)
        print(f"Loaded {len(dataset)} images for evaluation.")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # Load model
    try:
        num_classes = len(dataset.classes)
        model = CNNClassifier(num_classes=num_classes).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    y_true = []
    y_pred = []

    print("Running inference...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    # Metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted')
    rec = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')

    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1 Score: {f1:.4f}")

    # Confusion Matrix
    plot_confusion_matrix(y_true, y_pred, "Disease Model Confusion Matrix", "disease_confusion_matrix.png")
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=dataset.classes))

if __name__ == "__main__":
    evaluate_crop_model()
    evaluate_fertilizer_model()
    evaluate_price_model()
    evaluate_disease_model()
    print("\nEvaluation Complete. Check generated PNG files for plots.")
