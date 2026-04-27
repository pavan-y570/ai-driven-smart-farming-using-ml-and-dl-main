import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, mean_squared_error, mean_absolute_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings('ignore')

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
    
    data_path = os.path.join("..", "AI-FARMING by pavan", "Crop_recommendation.csv")
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        return

    df = pd.read_csv(data_path)
    X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
    y = df['label']
    
    model_path = os.path.join("models", "crop_model.pkl")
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
    
    plot_confusion_matrix(y_test, y_pred, "Crop Model Confusion Matrix", "crop_confusion_matrix.png")
    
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
    
    commodity = df.columns[0] # Rice
    print(f"Evaluating on commodity: {commodity} (Example)")
    
    data = df[commodity].astype(float)
    
    train_size = int(len(data) * 0.8)
    train, test = data[:train_size], data[train_size:]
    
    try:
        model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 0, 12))
        model_fit = model.fit(disp=False)
        
        predictions = model_fit.forecast(steps=len(test))
        predictions = pd.Series(predictions, index=test.index)
        
        mse = mean_squared_error(test, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(test, predictions)
        mape = np.mean(np.abs((test - predictions) / test)) * 100
        
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"MAPE: {mape:.4f}%")
        
        plt.figure(figsize=(12, 6))
        plt.plot(train.index, train, label='Train')
        plt.plot(test.index, test, label='Test')
        plt.plot(predictions.index, predictions, label='Forecast', linestyle='--')
        plt.title(f"{commodity} Price Forecast Evaluation")
        plt.legend()
        plt.savefig("price_forecast_eval.png")
        plt.close()
        print("Saved forecast plot to price_forecast_eval.png")
        
    except Exception as e:
        print(f"Error evaluating price model: {e}")

def print_disease_report():
    print("\n" + "="*50)
    print("EVALUATING PLANT DISEASE DETECTION MODEL")
    print("="*50)
    
    # Path to the existing report
    report_path = r"c:\Users\shart\Downloads\cobust\PlantDiseaseApp\PlantDiseaseApp\classification_report.txt"
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            print(f.read())
        print("Note: Report loaded from pre-calculated metrics.")
    else:
        print("Error: Disease model report not found and PyTorch is not available for re-evaluation.")

if __name__ == "__main__":
    evaluate_crop_model()
    evaluate_fertilizer_model()
    evaluate_price_model()
    print_disease_report()
    print("\nEvaluation Complete.")
