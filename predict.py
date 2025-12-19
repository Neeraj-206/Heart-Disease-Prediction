"""
Heart Disease Prediction Script
This script allows you to make predictions on new patient data.
"""

import pandas as pd
import numpy as np
import pickle
import sys

def load_model_and_scaler():
    """Load the trained model and scaler."""
    try:
        with open('heart_disease_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run 'train_model.py' first to train and save the model.")
        sys.exit(1)

def predict_single_patient(model, scaler, patient_data):
    """
    Predict heart disease for a single patient.
    
    Parameters:
    -----------
    patient_data : dict
        Dictionary containing patient features:
        - age: int
        - sex: int (0: Female, 1: Male)
        - chest pain type: int (0-3)
        - resting bp s: int (resting blood pressure systolic)
        - cholesterol: int
        - fasting blood sugar: int (0: <=120mg/dl, 1: >120mg/dl)
        - resting ecg: int (0-2)
        - max heart rate: int
        - exercise angina: int (0: No, 1: Yes)
        - oldpeak: float
        - ST slope: int (0-2)
    """
    # Define feature order (must match training data)
    feature_order = [
        'age', 'sex', 'chest pain type', 'resting bp s', 'cholesterol',
        'fasting blood sugar', 'resting ecg', 'max heart rate',
        'exercise angina', 'oldpeak', 'ST slope'
    ]
    
    # Create DataFrame from patient data
    patient_df = pd.DataFrame([patient_data])
    
    # Ensure all features are present
    for feature in feature_order:
        if feature not in patient_df.columns:
            raise ValueError(f"Missing feature: {feature}")
    
    # Reorder columns to match training data
    patient_df = patient_df[feature_order]
    
    # Scale the features
    patient_scaled = scaler.transform(patient_df)
    
    # Make prediction
    prediction = model.predict(patient_scaled)[0]
    probability = model.predict_proba(patient_scaled)[0]
    
    return prediction, probability

def interactive_prediction():
    """Interactive function to get patient data and make predictions."""
    print("=" * 80)
    print("HEART DISEASE PREDICTION")
    print("=" * 80)
    print("\nPlease enter the following patient information:\n")
    
    try:
        age = int(input("Age: "))
        sex = int(input("Sex (0: Female, 1: Male): "))
        chest_pain = int(input("Chest Pain Type (0-3): "))
        resting_bp = int(input("Resting Blood Pressure (systolic): "))
        cholesterol = int(input("Cholesterol: "))
        fasting_bs = int(input("Fasting Blood Sugar (0: <=120mg/dl, 1: >120mg/dl): "))
        resting_ecg = int(input("Resting ECG (0-2): "))
        max_hr = int(input("Max Heart Rate: "))
        exercise_angina = int(input("Exercise Angina (0: No, 1: Yes): "))
        oldpeak = float(input("Oldpeak: "))
        st_slope = int(input("ST Slope (0-2): "))
        
        patient_data = {
            'age': age,
            'sex': sex,
            'chest pain type': chest_pain,
            'resting bp s': resting_bp,
            'cholesterol': cholesterol,
            'fasting blood sugar': fasting_bs,
            'resting ecg': resting_ecg,
            'max heart rate': max_hr,
            'exercise angina': exercise_angina,
            'oldpeak': oldpeak,
            'ST slope': st_slope
        }
        
        return patient_data
        
    except ValueError as e:
        print(f"Error: Invalid input. {e}")
        return None

def predict_from_csv(csv_path):
    """Make predictions for multiple patients from a CSV file."""
    try:
        df = pd.read_csv(csv_path)
        
        # Load model and scaler
        model, scaler = load_model_and_scaler()
        
        # Ensure all required columns are present
        required_columns = [
            'age', 'sex', 'chest pain type', 'resting bp s', 'cholesterol',
            'fasting blood sugar', 'resting ecg', 'max heart rate',
            'exercise angina', 'oldpeak', 'ST slope'
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing columns in CSV: {missing_columns}")
        
        # Scale features
        X = df[required_columns]
        X_scaled = scaler.transform(X)
        
        # Make predictions
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)[:, 1]
        
        # Add predictions to DataFrame
        df['prediction'] = predictions
        df['probability'] = probabilities
        df['heart_disease'] = df['prediction'].map({0: 'No', 1: 'Yes'})
        
        return df
        
    except Exception as e:
        print(f"Error processing CSV: {e}")
        return None

def main():
    """Main function."""
    # Load model and scaler
    model, scaler = load_model_and_scaler()
    print("Model and scaler loaded successfully!\n")
    
    # Check if CSV file is provided as command line argument
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
        print(f"Processing CSV file: {csv_path}\n")
        results = predict_from_csv(csv_path)
        
        if results is not None:
            output_path = csv_path.replace('.csv', '_predictions.csv')
            results.to_csv(output_path, index=False)
            print(f"\nPredictions saved to: {output_path}")
            print("\nFirst few predictions:")
            print(results[['age', 'sex', 'prediction', 'probability', 'heart_disease']].head(10))
    else:
        # Interactive mode
        patient_data = interactive_prediction()
        
        if patient_data:
            try:
                prediction, probability = predict_single_patient(model, scaler, patient_data)
                
                print("\n" + "=" * 80)
                print("PREDICTION RESULT")
                print("=" * 80)
                print(f"\nHeart Disease Prediction: {'YES' if prediction == 1 else 'NO'}")
                print(f"Probability of Heart Disease: {probability[1]:.2%}")
                print(f"Probability of No Heart Disease: {probability[0]:.2%}")
                print("=" * 80)
                
                if prediction == 1:
                    print("\n⚠️  WARNING: The model predicts a high risk of heart disease.")
                    print("Please consult with a healthcare professional for further evaluation.")
                else:
                    print("\n✓ The model predicts low risk of heart disease.")
                    print("However, please maintain regular health checkups.")
                    
            except Exception as e:
                print(f"Error making prediction: {e}")

if __name__ == "__main__":
    main()

