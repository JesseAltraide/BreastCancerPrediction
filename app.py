from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load Model
# Model is located in /model/breast_cancer_model.pkl
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'breast_cancer_model.pkl')

try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    else:
        model = None
        print(f"Warning: Model not found at {MODEL_PATH}. Run model/model_development.py first.")
except Exception as e:
    model = None
    print(f"Error loading model: {e}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('index.html', error="Model is not available. Please train the model first.")

    try:
        # Input features must match the order used during training:
        # radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean
        features = [
            float(request.form['radius_mean']),
            float(request.form['texture_mean']),
            float(request.form['perimeter_mean']),
            float(request.form['area_mean']),
            float(request.form['smoothness_mean'])
        ]
        
        # Reshape for prediction (single sample)
        final_features = [np.array(features)]
        
        # Make prediction
        prediction = model.predict(final_features)
        output = prediction[0]
        
        # 0 = Malignant, 1 = Benign (based on sklearn dataset default)
        # Note: In our training script we should have verified this. 
        # Usually sklearn load_breast_cancer target 0 is Malignant, 1 is Benign.
        # Let's assume this mapping and check if we need to invert.
        # Actually, let's look at the target names: ['malignant', 'benign'] -> 0, 1.
        
        result = "Benign" if output == 1 else "Malignant"
        css_class = "benign" if output == 1 else "malignant"

        return render_template('index.html', prediction_text=f'{result}', prediction_class=css_class, scroll_to_result=True)

    except Exception as e:
        return render_template('index.html', error=f"Error occurred: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
