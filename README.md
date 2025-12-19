# Heart Disease Prediction Project

A machine learning project that predicts the presence of heart disease in patients based on various clinical features.

## Project Overview

This project uses machine learning algorithms to predict heart disease based on patient data including age, sex, chest pain type, blood pressure, cholesterol levels, and other clinical indicators.

## Dataset

The dataset contains the following features:
- **age**: Age of the patient
- **sex**: Sex (0: Female, 1: Male)
- **chest pain type**: Type of chest pain (0-3)
- **resting bp s**: Resting blood pressure (systolic)
- **cholesterol**: Cholesterol level
- **fasting blood sugar**: Fasting blood sugar (0: <=120mg/dl, 1: >120mg/dl)
- **resting ecg**: Resting electrocardiographic results (0-2)
- **max heart rate**: Maximum heart rate achieved
- **exercise angina**: Exercise induced angina (0: No, 1: Yes)
- **oldpeak**: ST depression induced by exercise relative to rest
- **ST slope**: Slope of the peak exercise ST segment (0-2)
- **target**: Heart disease presence (0: No, 1: Yes)

## Installation

1. Clone or download this repository
2. Install required packages:

```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Explore and Preprocess Data

Run the data exploration script to analyze the dataset and prepare it for training:

```bash
python explore_data.py
```

This will:
- Load and explore the dataset
- Generate visualizations (saved as PNG files)
- Preprocess and split the data into training and test sets
- Save preprocessed data files

### Step 2: Train Models

Train multiple machine learning models and select the best one:

```bash
python train_model.py
```

This will:
- Train 7 different models (Logistic Regression, Random Forest, Gradient Boosting, SVM, KNN, Naive Bayes, Decision Tree)
- Evaluate each model's performance
- Select the best model based on F1-score
- Save the best model as `heart_disease_model.pkl`
- Generate a model comparison report

### Step 3: Make Predictions

#### Interactive Mode

Make predictions for a single patient interactively:

```bash
python predict.py
```

You will be prompted to enter patient information, and the model will provide a prediction.

#### Batch Prediction from CSV

Make predictions for multiple patients from a CSV file:

```bash
python predict.py data.csv
```

The CSV file should contain all the required features (without the target column). Predictions will be saved to a new file with `_predictions.csv` suffix.

## Project Structure

```
heart_disease/
├── Heart Disease/
│   ├── dataset.csv          # Original dataset
│   └── Detect Heart Disease.pdf
├── explore_data.py          # Data exploration and preprocessing
├── train_model.py           # Model training script
├── predict.py               # Prediction script
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Generated Files

After running the scripts, the following files will be generated:

- `X_train.csv`, `X_test.csv` - Preprocessed training and test features
- `y_train.csv`, `y_test.csv` - Training and test targets
- `scaler.pkl` - Feature scaler for preprocessing
- `heart_disease_model.pkl` - Trained model
- `model_comparison.csv` - Model performance comparison
- `target_distribution.png` - Target variable distribution
- `correlation_matrix.png` - Feature correlation heatmap
- `age_distribution.png` - Age distribution by heart disease status
- `sex_distribution.png` - Heart disease distribution by sex

## Model Performance

The project trains and compares multiple models:
- Logistic Regression
- Random Forest
- Gradient Boosting
- Support Vector Machine
- K-Nearest Neighbors
- Naive Bayes
- Decision Tree

The best model is selected based on F1-score, which balances precision and recall.

## Important Notes

⚠️ **Medical Disclaimer**: This project is for educational purposes only. The predictions made by this model should NOT be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare professionals for medical decisions.

## Future Improvements

- Add more advanced models (XGBoost, LightGBM, Neural Networks)
- Implement feature engineering techniques
- Create a web interface for easier predictions
- Add model explainability (SHAP values, feature importance)
- Implement cross-validation for more robust evaluation
- Add hyperparameter tuning

## License

This project is for educational purposes.

## Author

Created as a machine learning project for heart disease prediction.

