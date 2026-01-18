# House Price Prediction ML Pipeline

> **Senior Data Science & Machine Learning Engineering Project**

A complete end-to-end machine learning system for predicting house prices using the California Housing dataset. This project demonstrates industry best practices in data science, covering data exploration, preprocessing, feature engineering, model building, evaluation, hyperparameter tuning, and deployment.

---

## 📊 Dataset Overview

**Dataset**: California Housing Dataset (built into scikit-learn)

- **Samples**: 20,640 housing blocks
- **Features**: 8 numerical features
- **Target**: Median house value (in $100,000s)

### Features Description

| Feature      | Description                              | Type          |
| ------------ | ---------------------------------------- | ------------- |
| `MedInc`     | Median income in block group             | Numerical     |
| `HouseAge`   | Median house age in block group          | Numerical     |
| `AveRooms`   | Average number of rooms per household    | Numerical     |
| `AveBedrms`  | Average number of bedrooms per household | Numerical     |
| `Population` | Block group population                   | Numerical     |
| `AveOccup`   | Average number of household members      | Numerical     |
| `Latitude`   | Block group latitude                     | Numerical     |
| `Longitude`  | Block group longitude                    | Numerical     |
| **Target**   | **Median house value**                   | **Numerical** |

---

## 🚀 Quick Start

### Installation

```bash
# Navigate to project directory
cd House-prediction-model

# Install dependencies
pip install -r requirements.txt
```

### Training the Models

```bash
# Run the complete training pipeline
python src/train.py
```

This will:

- Load and preprocess the California Housing dataset
- Train 6 regression models
- Evaluate and compare all models
- Save the best model to `model/` directory

### Making Predictions

```python
from src.predict import load_model, predict_house_price

# Load the trained model
model, scaler, metadata = load_model('model/best_model.pkl')

# Make a prediction
features = {
    'MedInc': 3.5,
    'HouseAge': 15.0,
    'AveRooms': 5.5,
    'AveBedrms': 1.2,
    'Population': 1200,
    'AveOccup': 3.0,
    'Latitude': 34.5,
    'Longitude': -118.0
}

predicted_price = predict_house_price(model, scaler, features)
print(f"Predicted House Price: ${predicted_price:,.2f}")
```

### Web Interface

```bash
# Launch the Streamlit web app
streamlit run app.py
```

Access the app at `http://localhost:8501`

---

## 🤖 Models Implemented

| Model                 | Description           | Key Characteristics                               |
| --------------------- | --------------------- | ------------------------------------------------- |
| **Linear Regression** | Baseline linear model | Fast, interpretable, assumes linear relationships |
| **Ridge Regression**  | L2 regularization     | Handles multicollinearity, prevents overfitting   |
| **Lasso Regression**  | L1 regularization     | Feature selection, sparse models                  |
| **Decision Tree**     | Non-linear tree-based | Captures non-linearity, prone to overfitting      |
| **Random Forest**     | Ensemble of trees     | Reduces overfitting, feature importance           |
| **XGBoost**           | Gradient boosting     | High performance, built-in regularization         |

---

## 📈 Model Performance

_Performance metrics will be updated after training_

| Model             | R² Score | RMSE | MAE | MSE |
| ----------------- | -------- | ---- | --- | --- |
| Linear Regression | -        | -    | -   | -   |
| Ridge Regression  | -        | -    | -   | -   |
| Lasso Regression  | -        | -    | -   | -   |
| Decision Tree     | -        | -    | -   | -   |
| Random Forest     | -        | -    | -   | -   |
| XGBoost           | -        | -    | -   | -   |

**Best Model**: TBD after training

---

## 📁 Project Structure

```
house-price-prediction/
│
├── data/                          # Data storage
│   ├── raw/                       # Raw datasets
│   └── processed/                 # Processed datasets
│
├── notebooks/                     # Jupyter notebooks
│   ├── 01_eda.ipynb              # Exploratory Data Analysis
│   └── 02_hyperparameter_tuning.ipynb
│
├── src/                           # Source code modules
│   ├── preprocess.py             # Data preprocessing
│   ├── feature_engineering.py    # Feature creation & selection
│   ├── train.py                  # Model training
│   ├── evaluate.py               # Model evaluation
│   └── predict.py                # Prediction & model loading
│
├── model/                         # Saved trained models
│   └── best_model.pkl            # Best performing model
│
├── app.py                         # Streamlit web application
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## 🔍 Project Workflow

### 1. **Exploratory Data Analysis (EDA)**

- Statistical summary and distribution analysis
- Missing value and outlier detection
- Correlation analysis with heatmaps
- Geographic visualization

### 2. **Data Preprocessing**

- Handle missing values (median imputation)
- Outlier detection and handling (IQR method)
- Feature scaling (StandardScaler)
- Train-test split (80-20)

### 3. **Feature Engineering**

- Create domain-specific features:
  - `rooms_per_household`
  - `bedrooms_per_room`
  - `population_per_household`
- Remove highly correlated features (threshold: 0.8)
- Feature importance analysis

### 4. **Model Training & Comparison**

- Train 6 different regression models
- Compare using multiple metrics (R², RMSE, MAE, MSE)
- Select best performing model

### 5. **Hyperparameter Tuning**

- GridSearchCV with 5-fold cross-validation
- Optimize best model parameters
- Measure performance improvement

### 6. **Evaluation & Testing**

- Test on unseen data
- Actual vs Predicted visualizations
- Residual analysis
- Error distribution

### 7. **Deployment**

- Save model with joblib
- Create prediction API
- Build Streamlit web interface

---

## 📊 Evaluation Metrics

- **R² Score**: Proportion of variance explained (higher is better)
- **RMSE**: Root Mean Squared Error in dollars (lower is better)
- **MAE**: Mean Absolute Error in dollars (lower is better)
- **MSE**: Mean Squared Error in squared dollars (lower is better)

---

## 🛠️ Technologies Used

- **Python 3.8+**
- **Data Processing**: NumPy, Pandas
- **Machine Learning**: Scikit-learn, XGBoost
- **Visualization**: Matplotlib, Seaborn
- **Web Framework**: Streamlit
- **Model Persistence**: Joblib

---

## 📚 Jupyter Notebooks

Explore the interactive analysis notebooks:

1. **`01_eda.ipynb`**: Comprehensive exploratory data analysis with visualizations
2. **`02_hyperparameter_tuning.ipynb`**: Hyperparameter optimization process

---

## 🎯 Key Features

✅ Complete end-to-end ML pipeline  
✅ Multiple model comparison  
✅ Hyperparameter tuning  
✅ Feature engineering  
✅ Model persistence  
✅ Web-based prediction interface  
✅ Comprehensive evaluation metrics  
✅ Production-ready code structure

---

## 👨‍💻 Author

Senior Data Scientist & ML Engineer

**Project Date**: January 2026
