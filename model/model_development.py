import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib

def main():
    print("Loading Breast Cancer Wisconsin dataset...")
    data = load_breast_cancer()
    
    # Create DataFrame for easier handling
    df = pd.DataFrame(data.data, columns=data.feature_names)
    
    # Rename columns to match requested format (e.g. 'mean radius' -> 'radius_mean')
    # The dataset has 'mean radius', 'mean texture', etc.
    feature_mapping = {
        'mean radius': 'radius_mean',
        'mean texture': 'texture_mean',
        'mean perimeter': 'perimeter_mean',
        'mean area': 'area_mean',
        'mean smoothness': 'smoothness_mean',
        'mean compactness': 'compactness_mean',
        'mean concavity': 'concavity_mean',
        'mean concave points': 'concave points_mean', # not requested but for completeness
        'mean symmetry': 'symmetry_mean'
    }
    df.rename(columns=feature_mapping, inplace=True)

    df['diagnosis'] = data.target
    
    # Sklearn dataset: 0 = Malignant, 1 = Benign
    # We will stick to this encoding but map it for display later.
    print(f"Target classes: {data.target_names}") # ['malignant' 'benign']
    
    # Select specific features as per instructions
    # Available: radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean, etc.
    selected_features = [
        'radius_mean', 
        'texture_mean', 
        'perimeter_mean', 
        'area_mean', 
        'smoothness_mean'
    ]
    
    print(f"Selected features: {selected_features}")
    
    X = df[selected_features]
    y = df['diagnosis']
    
    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Model Pipeline: Scaling -> Logistic Regression
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(random_state=42))
    ])
    
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    # Evaluation
    print("Evaluating model...")
    y_pred = pipeline.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=0) # Focus on Malignant (0) or average? Let's print report.
    rec = recall_score(y_test, y_pred, pos_label=0)
    f1 = f1_score(y_test, y_pred, pos_label=0)
    
    print(f"\nAccuracy: {acc:.4f}")
    print(f"Precision (Malignant): {prec:.4f}")
    print(f"Recall (Malignant): {rec:.4f}")
    print(f"F1 Score (Malignant): {f1:.4f}")
    
    print("\nFull Classification Report:")
    print(classification_report(y_test, y_pred, target_names=data.target_names))
    
    # Save Model
    # Save to the 'model' directory
    import os
    os.makedirs('model', exist_ok=True)
    model_filename = 'model/breast_cancer_model.pkl'
    joblib.dump(pipeline, model_filename)
    print(f"\nModel saved to {model_filename}")
    
    # Verification
    print("Verifying reload...")
    loaded_model = joblib.load(model_filename)
    sample_pred = loaded_model.predict(X_test.iloc[:5])
    print(f"Prediction on 5 test samples: {sample_pred}")
    print("Verification complete.")

if __name__ == "__main__":
    main()
