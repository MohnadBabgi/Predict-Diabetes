import joblib
import numpy as np
import sys

def load_model():
    try:
        artifacts = joblib.load('diabetes_model.pkl')
        return artifacts
    except FileNotFoundError:
        print("Error: 'diabetes_model.pkl' not found. Please run 'train_diabetes_model.py' first.")
        sys.exit(1)

def get_valid_input(prompt, type_func, valid_options=None):
    while True:
        user_input = input(prompt)
        if user_input.lower() == 'exit':
            sys.exit(0)
        
        try:
            value = type_func(user_input)
            if valid_options and value not in valid_options:
                print(f"Invalid input. Options: {valid_options}")
                continue
            return value
        except ValueError:
            print(f"Invalid input. Please enter a valid {type_func.__name__}.")

def predict_custom_input():
    artifacts = load_model()
    model = artifacts['model']
    scaler = artifacts['scaler']
    encoders = artifacts['encoders']
    model_name = artifacts['model_name']
    
    print("\n" + "="*40)
    print(f"   DIABETES PREDICTOR (Model: {model_name})")
    print("="*40)
    print("Enter the patient details below.")
    print("Type 'exit' to quit.")
    
    # Get classes for display
    gender_classes = list(encoders['gender'].classes_)
    smoking_classes = list(encoders['smoking_history'].classes_)
    
    while True:
        try:
            print("\n--- New Prediction ---")
            
            # 1. Gender
            print(f"Gender options: {gender_classes}")
            gender_input = input("Enter Gender: ")
            if gender_input.lower() == 'exit': break
            if gender_input not in gender_classes:
                print(f"Invalid gender. Please choose from {gender_classes}")
                continue
            gender_encoded = encoders['gender'].transform([gender_input])[0]
            
            # 2. Age
            age = get_valid_input("Enter Age (e.g., 45): ", float)
            
            # 3. Hypertension
            hypertension = get_valid_input("Has Hypertension? (0 for No, 1 for Yes): ", int, [0, 1])
            
            # 4. Heart Disease
            heart_disease = get_valid_input("Has Heart Disease? (0 for No, 1 for Yes): ", int, [0, 1])
            
            # 5. Smoking History
            print(f"Smoking History options: {smoking_classes}")
            smoking_input = input("Enter Smoking History: ")
            if smoking_input.lower() == 'exit': break
            if smoking_input not in smoking_classes:
                print(f"Invalid option. Please choose from {smoking_classes}")
                continue
            smoking_encoded = encoders['smoking_history'].transform([smoking_input])[0]
            
            # 6. BMI
            bmi = get_valid_input("Enter BMI (e.g., 27.3): ", float)
            
            # 7. HbA1c Level
            hba1c = get_valid_input("Enter HbA1c Level (e.g., 5.5): ", float)
            
            # 8. Blood Glucose Level
            glucose = get_valid_input("Enter Blood Glucose Level (e.g., 100): ", float)
            
            # Prepare Input
            # Feature order: gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level
            input_data = np.array([[gender_encoded, age, hypertension, heart_disease, smoking_encoded, bmi, hba1c, glucose]])
            
            # Scale
            input_scaled = scaler.transform(input_data)
            
            # Predict
            prediction = model.predict(input_scaled)[0]
            prob = model.predict_proba(input_scaled)[0][1] if hasattr(model, "predict_proba") else 0.0
            
            result = "DIABETES DETECTED" if prediction == 1 else "NO DIABETES"
            print(f"\n>>> RESULT: {result} (Probability: {prob:.2f}) <<<")
            
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    predict_custom_input()
