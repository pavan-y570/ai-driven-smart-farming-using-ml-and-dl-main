"""
Train two separate ML models:
1. Crop recommendation model  -> Crop_recommendation.csv
2. Fertilizer recommendation  -> Fertilizer Prediction.csv

Requirements:
    pip install pandas scikit-learn joblib
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


# =========================
# 1. CROP RECOMMENDATION
# =========================

def train_crop_model(csv_path="Crop_recommendation.csv", model_path="crop_model.pkl"):
    # Load data
    df = pd.read_csv(csv_path)

    # Features and target
    feature_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    target_col = 'label'

    X = df[feature_cols]
    y = df[target_col]

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Preprocessing: scale numeric features
    numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, feature_cols),
        ]
    )

    # Model: RandomForest
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    # Pipeline = preprocessing + model
    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    # Train
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("=== Crop Recommendation Model ===")
    print(f"Accuracy: {acc:.4f}")
    print("Classification report:")
    print(classification_report(y_test, y_pred))

    # Save model
    joblib.dump(clf, model_path)
    print(f"Saved crop model to: {model_path}")

    return clf, feature_cols


def recommend_crop(model, feature_cols, N, P, K, temperature, humidity, ph, rainfall):
    """Simple helper function to recommend crop for one input."""
    sample = pd.DataFrame([{
        'N': N,
        'P': P,
        'K': K,
        'temperature': temperature,
        'humidity': humidity,
        'ph': ph,
        'rainfall': rainfall
    }], columns=feature_cols)

    prediction = model.predict(sample)[0]
    return prediction


# =========================
# 2. FERTILIZER RECOMMENDATION
# =========================

def train_fertilizer_model(csv_path="Fertilizer Prediction.csv",
                           model_path="fertilizer_model.pkl"):
    # Load data
    df = pd.read_csv(csv_path)

    # Fix column names (your file has small issues: "Temparature", "Humidity ")
    df = df.rename(columns={
        'Temparature': 'Temperature',
        'Humidity ': 'Humidity'
    })

    # Features and target
    feature_cols_num = ['Temperature', 'Humidity', 'Moisture',
                        'Nitrogen', 'Potassium', 'Phosphorous']
    feature_cols_cat = ['Soil Type', 'Crop Type']
    target_col = 'Fertilizer Name'

    X = df[feature_cols_num + feature_cols_cat]
    y = df[target_col]

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Preprocessing
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, feature_cols_num),
            ("cat", categorical_transformer, feature_cols_cat),
        ]
    )

    # Model: RandomForest
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    # Pipeline
    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    # Train
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("\n=== Fertilizer Recommendation Model ===")
    print(f"Accuracy: {acc:.4f}")
    print("Classification report:")
    print(classification_report(y_test, y_pred))

    # Save model
    joblib.dump(clf, model_path)
    print(f"Saved fertilizer model to: {model_path}")

    return clf, feature_cols_num, feature_cols_cat


def recommend_fertilizer(model,
                         feature_cols_num,
                         feature_cols_cat,
                         Temperature, Humidity, Moisture,
                         Nitrogen, Potassium, Phosphorous,
                         Soil_Type, Crop_Type):
    """Helper function to recommend fertilizer for one input."""
    sample = pd.DataFrame([{
        'Temperature': Temperature,
        'Humidity': Humidity,
        'Moisture': Moisture,
        'Nitrogen': Nitrogen,
        'Potassium': Potassium,
        'Phosphorous': Phosphorous,
        'Soil Type': Soil_Type,
        'Crop Type': Crop_Type
    }], columns=feature_cols_num + feature_cols_cat)

    prediction = model.predict(sample)[0]
    return prediction


# =========================
# MAIN (TRAIN BOTH MODELS)
# =========================

if __name__ == "__main__":
    # 1. Train crop model
    crop_model, crop_features = train_crop_model(
        csv_path="C:\\Users\\shart\\Downloads\\cobust\\AI-FARMING by pavan\\Crop_recommendation.csv",
        model_path="C:\\Users\\shart\\Downloads\\cobust\\AI-FARMING by pavan\\crop_model.pkl"
    )

    # Example crop recommendation
    example_crop = recommend_crop(
        crop_model, crop_features,
        N=90, P=42, K=43,
        temperature=21.0,
        humidity=80.0,
        ph=6.5,
        rainfall=200.0
    )
    print(f"\nExample crop recommendation: {example_crop}")

    # 2. Train fertilizer model
    fert_model, fert_num_feats, fert_cat_feats = train_fertilizer_model(
        csv_path="C:\\Users\\shart\\Downloads\\cobust\\AI-FARMING by pavan\\Fertilizer Prediction.csv",
        model_path="C:\\Users\\shart\\Downloads\\cobust\\AI-FARMING by pavan\\fertilizer_model.pkl"
    )

    # Example fertilizer recommendation
    example_fert = recommend_fertilizer(
        fert_model,
        fert_num_feats,
        fert_cat_feats,
        Temperature=28,
        Humidity=55,
        Moisture=40,
        Nitrogen=30,
        Potassium=5,
        Phosphorous=10,
        Soil_Type="Loamy",
        Crop_Type="Maize"
    )
    print(f"\nExample fertilizer recommendation: {example_fert}")
