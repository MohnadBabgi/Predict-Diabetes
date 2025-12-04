import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score

# Set plot style
sns.set(style="whitegrid")

def load_and_preprocess_data(filepath):
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    print("\n--- Data Preprocessing ---")
    print(f"Original dataset shape: {df.shape}")
    
    # Check for duplicates
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        print(f"Removing {dup_count} duplicate rows...")
        df = df.drop_duplicates()

    # Remove 'Other' gender
    if 'Other' in df['gender'].values:
        print("Removing rows with gender 'Other'...")
        df = df[df['gender'] != 'Other']
    
    # Encoders dictionary to save later
    encoders = {}
    
    # Encode Categorical Variables: gender, smoking_history
    categorical_cols = ['gender', 'smoking_history']
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
        print(f"Encoded '{col}'. Classes: {le.classes_}")
        
    # Correlation Matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig('correlation_matrix.png')
    print("Saved correlation matrix to 'correlation_matrix.png'.")
    
    # Features and Target
    X = df.drop('diabetes', axis=1)
    y = df['diabetes']
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"\nTrain/Test Split: 80% Train ({len(X_train)}), 20% Test ({len(X_test)})")
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Data Scaled using StandardScaler.")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, encoders, scaler

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    print("\n--- Models Training & Evaluation ---")
    
    # Using a subset of models or limiting iterations for speed on large dataset
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=50, random_state=42), # Reduced estimators for speed
        # SVM is very slow on 100k rows, so we might skip it or use a faster version/subset. 
        # Let's keep it but warn it might be slow, or maybe swap to LinearSVC if needed.
        # For this demo, I'll comment out standard SVC or use a small max_iter to prevent hanging.
        # "SVM": SVC(kernel='linear', random_state=42) -> Too slow for 100k rows in interactive session usually.
        # Let's use KNN but with small neighbors
        "KNN": KNeighborsClassifier(n_neighbors=5)
    }
    
    results = []
    trained_models = {}
    
    print(f"{'Model':<20} | {'CV Mean Accuracy':<18} | {'Test Accuracy':<15} | {'F1 Score (Weighted)':<20}")
    print("-" * 80)
    
    for name, model in models.items():
        # Cross Validation (using a smaller fold count or subset if needed, but 5 is standard)
        # To save time, we can skip CV or do it on a subset. Let's do it on full train.
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42) # Reduced splits to 3 for speed
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
        cv_mean = cv_scores.mean()
        
        # Train
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Metrics
        test_acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        results.append({
            "Model": name,
            "CV Mean Accuracy": cv_mean,
            "Test Accuracy": test_acc,
            "F1 Score": f1
        })
        
        print(f"{name:<20} | {cv_mean:.4f}             | {test_acc:.4f}          | {f1:.4f}")

    return pd.DataFrame(results), trained_models

def plot_comparison(results_df):
    print("\n--- Comparison of Models ---")
    melted_df = results_df.melt(id_vars="Model", value_vars=["Test Accuracy", "F1 Score"], var_name="Metric", value_name="Score")
    plt.figure(figsize=(12, 6))
    sns.barplot(x="Model", y="Score", hue="Metric", data=melted_df, palette="viridis")
    plt.title("Model Performance Comparison")
    plt.ylim(0, 1.1)
    plt.ylabel("Score")
    plt.tight_layout()
    plt.savefig('model_comparison.png')
    print("Saved model comparison plot to 'model_comparison.png'.")

def save_best_model(results_df, trained_models, encoders, scaler):
    print("\n--- Model Selection & Saving ---")
    best_model_row = results_df.loc[results_df['F1 Score'].idxmax()]
    best_model_name = best_model_row['Model']
    best_model = trained_models[best_model_name]
    
    print(f"Selected Best Model: {best_model_name} (F1 Score: {best_model_row['F1 Score']:.4f})")
    
    artifacts = {
        'model': best_model,
        'encoders': encoders,
        'scaler': scaler,
        'model_name': best_model_name,
        'feature_names': ['gender', 'age', 'hypertension', 'heart_disease', 'smoking_history', 'bmi', 'HbA1c_level', 'blood_glucose_level']
    }
    
    joblib.dump(artifacts, 'diabetes_model.pkl')
    print("Model artifacts saved to 'diabetes_model.pkl'.")

def main():
    filepath = 'diabetes_prediction_dataset.csv'
    try:
        X_train, X_test, y_train, y_test, encoders, scaler = load_and_preprocess_data(filepath)
        results_df, trained_models = train_and_evaluate_models(X_train, X_test, y_train, y_test)
        plot_comparison(results_df)
        save_best_model(results_df, trained_models, encoders, scaler)
        print("\nTraining Complete. Run 'predict_diabetes.py' to use the model.")
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")

if __name__ == "__main__":
    main()
