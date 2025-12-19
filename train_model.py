"""
Heart Disease Prediction Model Training
This script trains multiple machine learning models and selects the best one.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Load preprocessed training and test data."""
    print("Loading preprocessed data...")
    X_train = pd.read_csv('X_train.csv')
    X_test = pd.read_csv('X_test.csv')
    y_train = pd.read_csv('y_train.csv').values.ravel()
    y_test = pd.read_csv('y_test.csv').values.ravel()
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    return X_train, X_test, y_train, y_test

def train_models(X_train, X_test, y_train, y_test):
    """Train multiple models and evaluate their performance."""
    print("\n" + "=" * 80)
    print("TRAINING MULTIPLE MODELS")
    print("=" * 80)
    
    # Define models to train
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'Support Vector Machine': SVC(probability=True, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Naive Bayes': GaussianNB(),
        'Decision Tree': DecisionTreeClassifier(random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n{'='*80}")
        print(f"Training {name}...")
        print(f"{'='*80}")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
        
        # Store results
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc
        }
        
        # Print results
        print(f"\n{name} Results:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        if roc_auc:
            print(f"  ROC-AUC:   {roc_auc:.4f}")
        
        # Classification report
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['No Heart Disease', 'Heart Disease']))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\nConfusion Matrix:")
        print(f"                Predicted")
        print(f"              No HD  HD")
        print(f"Actual No HD   {cm[0][0]:4d}  {cm[0][1]:4d}")
        print(f"       HD      {cm[1][0]:4d}  {cm[1][1]:4d}")
    
    return results

def select_best_model(results):
    """Select the best model based on F1-score."""
    print("\n" + "=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)
    
    # Create comparison DataFrame
    comparison = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [r['accuracy'] for r in results.values()],
        'Precision': [r['precision'] for r in results.values()],
        'Recall': [r['recall'] for r in results.values()],
        'F1-Score': [r['f1_score'] for r in results.values()],
        'ROC-AUC': [r['roc_auc'] if r['roc_auc'] else 0 for r in results.values()]
    })
    
    # Sort by F1-Score
    comparison = comparison.sort_values('F1-Score', ascending=False)
    
    print("\nModel Performance Comparison (sorted by F1-Score):")
    print(comparison.to_string(index=False))
    
    # Select best model
    best_model_name = comparison.iloc[0]['Model']
    best_model = results[best_model_name]['model']
    
    print(f"\n{'='*80}")
    print(f"BEST MODEL: {best_model_name}")
    print(f"{'='*80}")
    print(f"F1-Score: {results[best_model_name]['f1_score']:.4f}")
    print(f"Accuracy: {results[best_model_name]['accuracy']:.4f}")
    
    return best_model, best_model_name, comparison

def save_model(model, scaler, model_name):
    """Save the trained model and scaler."""
    print(f"\nSaving {model_name} model...")
    
    # Save model
    with open('heart_disease_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("Model saved: heart_disease_model.pkl")
    
    # Save scaler
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("Scaler available: scaler.pkl")
    
    return model, scaler

def main():
    """Main function to train models."""
    # Load data
    X_train, X_test, y_train, y_test = load_data()
    
    # Train models
    results = train_models(X_train, X_test, y_train, y_test)
    
    # Select best model
    best_model, best_model_name, comparison = select_best_model(results)
    
    # Save best model
    save_model(best_model, None, best_model_name)
    
    # Save comparison results
    comparison.to_csv('model_comparison.csv', index=False)
    print("\nModel comparison saved: model_comparison.csv")
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETED!")
    print("=" * 80)
    print(f"Best model ({best_model_name}) saved as 'heart_disease_model.pkl'")
    print("You can now use 'predict.py' to make predictions on new data.")
    print("=" * 80)

if __name__ == "__main__":
    main()

