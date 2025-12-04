# Diabetes Prediction App

This project uses machine learning to predict the likelihood of diabetes based on medical and demographic data.

## Dataset
The project uses the `diabetes_prediction_dataset.csv`, which includes features like:
*   Gender, Age, BMI
*   Hypertension, Heart Disease
*   Smoking History
*   HbA1c Level, Blood Glucose Level

## Project Structure

*   `train_diabetes_model.py`: Preprocesses data, trains models (Logistic Regression, Random Forest, etc.), and saves the best one.
*   `predict_diabetes.py`: Interactive script to make predictions using the trained model.
*   `diabetes_model.pkl`: Saved model artifacts (created after training).

## Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

## How to Use

### 1. Train the Model

Run the training script first. This may take a minute as the dataset is large (~100k rows).

```bash
python train_diabetes_model.py
```

This will:
*   Clean duplicates.
*   Encode categorical features (`gender`, `smoking_history`).
*   Train and evaluate multiple models.
*   Save the best model to `diabetes_model.pkl`.

### 2. Make Predictions

Run the prediction script to test specific cases:

```bash
python predict_diabetes.py
```

Follow the prompts to enter patient details.

**Example Input:**
*   **Gender**: Female
*   **Age**: 45
*   **Hypertension**: 0
*   **Heart Disease**: 0
*   **Smoking History**: never
*   **BMI**: 27.5
*   **HbA1c Level**: 5.5
*   **Blood Glucose Level**: 120

**Output:**
```text
>>> RESULT: NO DIABETES (Probability: 0.02) <<<
```
