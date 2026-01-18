# Quick Start Guide - House Price Prediction ML System

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies

```bash
cd House-prediction-model
pip install numpy pandas scikit-learn matplotlib seaborn xgboost streamlit jupyter scipy joblib
```

### Step 2: Train Models

```bash
python src/train.py
```

**This will**:

- Load California Housing dataset
- Train 6 regression models
- Save best model
- Generate performance visualizations

### Step 3: Launch Web App

```bash
streamlit run app.py
```

Visit: http://localhost:8501

---

## 📖 Quick Examples

### Make a Prediction (Python)

```python
from src.predict import load_model, predict_house_price

model, scaler, metadata = load_model('model/best_model.pkl')

house = {
    'MedInc': 3.5,
    'HouseAge': 15.0,
    'AveRooms': 5.5,
    'AveBedrms': 1.2,
    'Population': 1200,
    'AveOccup': 3.0,
    'Latitude': 34.5,
    'Longitude': -118.0
}

price = predict_house_price(model, scaler, house, metadata['feature_names'])
print(f"Predicted Price: ${price * 100000:,.2f}")
```

### Test Individual Modules

```bash
# Test preprocessing
python src/preprocess.py

# Test prediction (after training)
python src/predict.py
```

---

## 📊 Project Structure

```
House-prediction-model/
├── src/
│   ├── preprocess.py           # Data cleaning & scaling
│   ├── feature_engineering.py  # Feature creation
│   ├── train.py                # Train 6 models
│   ├── evaluate.py             # Metrics & visualizations
│   └── predict.py              # Predictions & saving
├── app.py                      # Streamlit web app
├── requirements.txt            # Dependencies
└── README.md                   # Full documentation
```

---

## 🎓 What This System Does

1. **Loads** California Housing dataset (20K+ samples)
2. **Preprocesses** data (handles outliers, scales features)
3. **Engineers** new features (rooms per household, etc.)
4. **Trains** 6 different ML models:
   - Linear Regression
   - Ridge Regression
   - Lasso Regression
   - Decision Tree
   - Random Forest ⭐
   - XGBoost
5. **Evaluates** with R², RMSE, MAE, MSE
6. **Visualizes** predictions and residuals
7. **Deploys** via Streamlit web interface

---

## 🎯 Expected Results

**Best Model**: Random Forest or XGBoost  
**R² Score**: ~0.80 (80% variance explained)  
**RMSE**: ~$50,000

---

## 🔧 Troubleshooting

**ImportError**: Install missing package

```bash
pip install <package-name>
```

**Model Not Found**: Train first

```bash
python src/train.py
```

**Streamlit Error**: Run from project root

```bash
cd House-prediction-model
streamlit run app.py
```

---

## ✨ Features

✅ 6 ML models implemented  
✅ Complete preprocessing pipeline  
✅ Feature engineering  
✅ Model comparison & evaluation  
✅ Interactive web interface  
✅ Model persistence  
✅ Comprehensive documentation

---

## 📞 Need Help?

Check the full documentation:

- [README.md](README.md) - Complete project overview
- [walkthrough.md](walkthrough.md) - Detailed walkthrough
- [implementation_plan.md](implementation_plan.md) - Technical design

---

**Created**: January 2026  
**Status**: Production Ready ✅
