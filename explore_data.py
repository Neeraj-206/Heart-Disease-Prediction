"""
Heart Disease Dataset Exploration and Preprocessing
This script explores the dataset and prepares it for model training.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

def load_and_explore_data(file_path):
    """Load and perform initial exploration of the dataset."""
    print("=" * 60)
    print("HEART DISEASE DATASET EXPLORATION")
    print("=" * 60)
    
    # Load dataset
    df = pd.read_csv(file_path)
    
    print(f"\nDataset Shape: {df.shape}")
    print(f"Number of samples: {df.shape[0]}")
    print(f"Number of features: {df.shape[1] - 1}")  # Excluding target
    
    # Display first few rows
    print("\n" + "=" * 60)
    print("First 5 rows:")
    print("=" * 60)
    print(df.head())
    
    # Dataset info
    print("\n" + "=" * 60)
    print("Dataset Information:")
    print("=" * 60)
    print(df.info())
    
    # Statistical summary
    print("\n" + "=" * 60)
    print("Statistical Summary:")
    print("=" * 60)
    print(df.describe())
    
    # Check for missing values
    print("\n" + "=" * 60)
    print("Missing Values:")
    print("=" * 60)
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("No missing values found!")
    else:
        print(missing[missing > 0])
    
    # Target distribution
    print("\n" + "=" * 60)
    print("Target Distribution:")
    print("=" * 60)
    target_counts = df['target'].value_counts()
    print(target_counts)
    print(f"\nPercentage:")
    print(df['target'].value_counts(normalize=True) * 100)
    
    return df

def visualize_data(df):
    """Create visualizations for the dataset."""
    print("\n" + "=" * 60)
    print("Generating Visualizations...")
    print("=" * 60)
    
    # Target distribution
    plt.figure(figsize=(8, 6))
    df['target'].value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
    plt.title('Target Distribution (0: No Heart Disease, 1: Heart Disease)')
    plt.xlabel('Target')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig('target_distribution.png', dpi=300, bbox_inches='tight')
    print("Saved: target_distribution.png")
    plt.close()
    
    # Correlation matrix
    plt.figure(figsize=(14, 10))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
    print("Saved: correlation_matrix.png")
    plt.close()
    
    # Age distribution by target
    plt.figure(figsize=(10, 6))
    df[df['target'] == 0]['age'].hist(alpha=0.5, label='No Heart Disease', bins=20, color='skyblue')
    df[df['target'] == 1]['age'].hist(alpha=0.5, label='Heart Disease', bins=20, color='salmon')
    plt.xlabel('Age')
    plt.ylabel('Frequency')
    plt.title('Age Distribution by Heart Disease Status')
    plt.legend()
    plt.tight_layout()
    plt.savefig('age_distribution.png', dpi=300, bbox_inches='tight')
    print("Saved: age_distribution.png")
    plt.close()
    
    # Sex distribution by target
    plt.figure(figsize=(8, 6))
    pd.crosstab(df['sex'], df['target']).plot(kind='bar', color=['skyblue', 'salmon'])
    plt.title('Heart Disease by Sex (0: Female, 1: Male)')
    plt.xlabel('Sex')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    plt.legend(['No Heart Disease', 'Heart Disease'])
    plt.tight_layout()
    plt.savefig('sex_distribution.png', dpi=300, bbox_inches='tight')
    print("Saved: sex_distribution.png")
    plt.close()

def prepare_data(df, test_size=0.2, random_state=42):
    """Prepare data for model training."""
    print("\n" + "=" * 60)
    print("Preparing Data for Model Training...")
    print("=" * 60)
    
    # Separate features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame to preserve column names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    print("Data preprocessing completed!")
    print("Features scaled using StandardScaler")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def main():
    """Main function to run data exploration."""
    # Load and explore data
    df = load_and_explore_data('Heart Disease/dataset.csv')
    
    # Visualize data
    visualize_data(df)
    
    # Prepare data for training
    X_train, X_test, y_train, y_test, scaler = prepare_data(df)
    
    # Save preprocessed data
    X_train.to_csv('X_train.csv', index=False)
    X_test.to_csv('X_test.csv', index=False)
    y_train.to_csv('y_train.csv', index=False)
    y_test.to_csv('y_test.csv', index=False)
    
    print("\n" + "=" * 60)
    print("Preprocessed data saved:")
    print("  - X_train.csv")
    print("  - X_test.csv")
    print("  - y_train.csv")
    print("  - y_test.csv")
    print("=" * 60)
    
    # Save scaler info (we'll use pickle in training script)
    import pickle
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("Scaler saved: scaler.pkl")
    
    return df, X_train, X_test, y_train, y_test, scaler

if __name__ == "__main__":
    df, X_train, X_test, y_train, y_test, scaler = main()

