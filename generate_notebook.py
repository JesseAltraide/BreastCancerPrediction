import json

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Breast Cancer Prediction Model Development\n",
    "\n",
    "This notebook demonstrates the process of building a machine learning model to predict breast cancer diagnosis (Benign vs Malignant).\n",
    "\n",
    "## 1. Import Libraries"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "from sklearn.datasets import load_breast_cancer\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.pipeline import Pipeline\n",
    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report\n",
    "import joblib"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Load and Explore Data"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"Loading Breast Cancer Wisconsin dataset...\")\n",
    "data = load_breast_cancer()\n",
    "\n",
    "# Create DataFrame for easier handling\n",
    "df = pd.DataFrame(data.data, columns=data.feature_names)\n",
    "\n",
    "# Rename columns to match requested format\n",
    "feature_mapping = {\n",
    "    'mean radius': 'radius_mean',\n",
    "    'mean texture': 'texture_mean',\n",
    "    'mean perimeter': 'perimeter_mean',\n",
    "    'mean area': 'area_mean',\n",
    "    'mean smoothness': 'smoothness_mean',\n",
    "    'mean compactness': 'compactness_mean',\n",
    "    'mean concavity': 'concavity_mean',\n",
    "    'mean symmetry': 'symmetry_mean'\n",
    "}\n",
    "df.rename(columns=feature_mapping, inplace=True)\n",
    "\n",
    "df['diagnosis'] = data.target\n",
    "\n",
    "# Sklearn dataset: 0 = Malignant, 1 = Benign\n",
    "print(f\"Target classes: {data.target_names}\")\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Feature Selection\n",
    "We select 5 specific features as per the project requirements."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "selected_features = [\n",
    "    'radius_mean', \n",
    "    'texture_mean', \n",
    "    'perimeter_mean', \n",
    "    'area_mean', \n",
    "    'smoothness_mean'\n",
    "]\n",
    "\n",
    "print(f\"Selected features: {selected_features}\")\n",
    "\n",
    "X = df[selected_features]\n",
    "y = df['diagnosis']"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Model Training\n",
    "Using Logistic Regression with Standard Scaling."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Split the dataset\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
    "\n",
    "# Model Pipeline: Scaling -> Logistic Regression\n",
    "pipeline = Pipeline([\n",
    "    ('scaler', StandardScaler()),\n",
    "    ('model', LogisticRegression(random_state=42))\n",
    "])\n",
    "\n",
    "print(\"Training model...\")\n",
    "pipeline.fit(X_train, y_train)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Evaluation"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"Evaluating model...\")\n",
    "y_pred = pipeline.predict(X_test)\n",
    "\n",
    "acc = accuracy_score(y_test, y_pred)\n",
    "prec = precision_score(y_test, y_pred, pos_label=0) # Malignant\n",
    "rec = recall_score(y_test, y_pred, pos_label=0)\n",
    "f1 = f1_score(y_test, y_pred, pos_label=0)\n",
    "\n",
    "print(f\"Accuracy: {acc:.4f}\")\n",
    "print(f\"Precision (Malignant): {prec:.4f}\")\n",
    "print(f\"Recall (Malignant): {rec:.4f}\")\n",
    "print(f\"F1 Score (Malignant): {f1:.4f}\")\n",
    "\n",
    "print(\"\\nFull Classification Report:\")\n",
    "print(classification_report(y_test, y_pred, target_names=data.target_names))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Save Model"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "model_filename = 'breast_cancer_model.pkl'\n",
    "joblib.dump(pipeline, model_filename)\n",
    "print(f\"Model saved to {model_filename}\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open('model/model_building.ipynb', 'w') as f:
    json.dump(notebook_content, f, indent=4)
print("Created model/model_building.ipynb")
