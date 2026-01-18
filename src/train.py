"""
Model Training Module for House Price Prediction

This module handles training of multiple regression models:
- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings('ignore')


def train_linear_regression(X_train, y_train):
    """
    Train Linear Regression model
    
    Model Assumptions:
    - Linear relationship between features and target
    - Independence of errors
    - Homoscedasticity (constant variance of errors)
    - Normal distribution of errors
    
    Args:
        X_train: Training features
        y_train: Training target
    
    Returns:
        Trained Linear Regression model
    """
    print("\n" + "="*60)
    print("Training Linear Regression")
    print("="*60)
    print("Assumptions:")
    print("  - Linear relationship between features and target")
    print("  - No multicollinearity")
    print("  - Homoscedasticity")
    print("Characteristics:")
    print("  - Fast training and prediction")
    print("  - Interpretable coefficients")
    print("  - Good baseline model")
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    print("✓ Training completed!")
    
    return model


def train_ridge(X_train, y_train, alpha=1.0):
    """
    Train Ridge Regression (L2 regularization)
    
    Model Characteristics:
    - Adds L2 penalty term: α * Σ(coefficients²)
    - Shrinks coefficients but doesn't zero them out
    - Handles multicollinearity well
    - Prevents overfitting
    
    Args:
        X_train: Training features
        y_train: Training target
        alpha: Regularization strength (default=1.0)
    
    Returns:
        Trained Ridge model
    """
    print("\n" + "="*60)
    print(f"Training Ridge Regression (alpha={alpha})")
    print("="*60)
    print("Regularization: L2 (squared coefficients)")
    print("Characteristics:")
    print("  - Handles multicollinearity")
    print("  - Prevents overfitting")
    print("  - Shrinks coefficients towards zero")
    print("  - All features retained")
    
    model = Ridge(alpha=alpha, random_state=42)
    model.fit(X_train, y_train)
    
    print("✓ Training completed!")
    
    return model


def train_lasso(X_train, y_train, alpha=1.0):
    """
    Train Lasso Regression (L1 regularization)
    
    Model Characteristics:
    - Adds L1 penalty term: α * Σ|coefficients|
    - Can shrink coefficients to exactly zero
    - Performs automatic feature selection
    - Creates sparse models
    
    Args:
        X_train: Training features
        y_train: Training target
        alpha: Regularization strength (default=1.0)
    
    Returns:
        Trained Lasso model
    """
    print("\n" + "="*60)
    print(f"Training Lasso Regression (alpha={alpha})")
    print("="*60)
    print("Regularization: L1 (absolute coefficients)")
    print("Characteristics:")
    print("  - Automatic feature selection")
    print("  - Can zero out coefficients")
    print("  - Creates sparse models")
    print("  - Good when many features are irrelevant")
    
    model = Lasso(alpha=alpha, random_state=42, max_iter=10000)
    model.fit(X_train, y_train)
    
    # Count non-zero coefficients
    if hasattr(X_train, 'shape'):
        n_features_used = np.sum(model.coef_ != 0)
        print(f"  Features selected: {n_features_used}/{X_train.shape[1]}")
    
    print("✓ Training completed!")
    
    return model


def train_decision_tree(X_train, y_train, max_depth=None, min_samples_split=2):
    """
    Train Decision Tree Regressor
    
    Model Characteristics:
    - No assumptions about data distribution
    - Captures non-linear relationships
    - Interpretable (can visualize tree)
    - Prone to overfitting without pruning
    
    Args:
        X_train: Training features
        y_train: Training target
        max_depth: Maximum depth of tree (None = unlimited)
        min_samples_split: Minimum samples required to split
    
    Returns:
        Trained Decision Tree model
    """
    print("\n" + "="*60)
    print(f"Training Decision Tree Regressor")
    print("="*60)
    print("Characteristics:")
    print("  - No assumptions about data distribution")
    print("  - Captures non-linear relationships")
    print("  - Easy to interpret and visualize")
    print("  - Can overfit without proper pruning")
    print(f"Parameters:")
    print(f"  - max_depth: {max_depth}")
    print(f"  - min_samples_split: {min_samples_split}")
    
    model = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    if max_depth is None:
        print(f"  Actual tree depth: {model.get_depth()}")
    
    print("✓ Training completed!")
    
    return model


def train_random_forest(X_train, y_train, n_estimators=100, max_depth=None, 
                       min_samples_split=2):
    """
    Train Random Forest Regressor
    
    Model Characteristics:
    - Ensemble of decision trees (bagging)
    - Reduces overfitting through averaging
    - Handles non-linearity well
    - Provides feature importance
    - Robust to outliers
    
    Args:
        X_train: Training features
        y_train: Training target
        n_estimators: Number of trees in the forest
        max_depth: Maximum depth of each tree
        min_samples_split: Minimum samples required to split
    
    Returns:
        Trained Random Forest model
    """
    print("\n" + "="*60)
    print(f"Training Random Forest Regressor")
    print("="*60)
    print("Characteristics:")
    print("  - Ensemble of decision trees")
    print("  - Reduces overfitting via bagging")
    print("  - Handles non-linearity excellently")
    print("  - Provides feature importance")
    print("  - Generally high performance")
    print(f"Parameters:")
    print(f"  - n_estimators: {n_estimators}")
    print(f"  - max_depth: {max_depth}")
    print(f"  - min_samples_split: {min_samples_split}")
    
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    print("✓ Training completed!")
    
    return model


def train_xgboost(X_train, y_train, n_estimators=100, max_depth=6, 
                 learning_rate=0.1, subsample=0.8):
    """
    Train XGBoost Regressor
    
    Model Characteristics:
    - Gradient boosting framework
    - Sequentially builds trees to correct errors
    - High performance on structured data
    - Built-in regularization (L1 and L2)
    - Handles missing values automatically
    - Parallel processing
    
    Args:
        X_train: Training features
        y_train: Training target
        n_estimators: Number of boosting rounds
        max_depth: Maximum tree depth
        learning_rate: Step size shrinkage
        subsample: Subsample ratio of training instances
    
    Returns:
        Trained XGBoost model
    """
    print("\n" + "="*60)
    print(f"Training XGBoost Regressor")
    print("="*60)
    print("Characteristics:")
    print("  - Gradient boosting (sequential learning)")
    print("  - State-of-the-art performance")
    print("  - Built-in regularization")
    print("  - Handles missing values")
    print("  - Fast parallel training")
    print(f"Parameters:")
    print(f"  - n_estimators: {n_estimators}")
    print(f"  - max_depth: {max_depth}")
    print(f"  - learning_rate: {learning_rate}")
    print(f"  - subsample: {subsample}")
    
    model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    model.fit(X_train, y_train)
    
    print("✓ Training completed!")
    
    return model


def train_all_models(X_train, y_train):
    """
    Train all regression models
    
    Args:
        X_train: Training features
        y_train: Training target
    
    Returns:
        dict: Dictionary of {model_name: trained_model}
    """
    print("\n" + "#"*60)
    print("TRAINING ALL MODELS")
    print("#"*60)
    
    models = {}
    
    # 1. Linear Regression
    models['Linear Regression'] = train_linear_regression(X_train, y_train)
    
    # 2. Ridge Regression
    models['Ridge Regression'] = train_ridge(X_train, y_train, alpha=1.0)
    
    # 3. Lasso Regression
    models['Lasso Regression'] = train_lasso(X_train, y_train, alpha=0.1)
    
    # 4. Decision Tree
    models['Decision Tree'] = train_decision_tree(X_train, y_train, max_depth=10)
    
    # 5. Random Forest
    models['Random Forest'] = train_random_forest(X_train, y_train, n_estimators=100)
    
    # 6. XGBoost
    models['XGBoost'] = train_xgboost(X_train, y_train, n_estimators=100)
    
    print("\n" + "#"*60)
    print(f"ALL {len(models)} MODELS TRAINED SUCCESSFULLY!")
    print("#"*60 + "\n")
    
    return models


# Main training pipeline
if __name__ == "__main__":
    from preprocess import load_data, preprocess_pipeline
    from evaluate import compare_models, evaluate_and_visualize
    import joblib
    import os
    
    print("\n" + "="*60)
    print("HOUSE PRICE PREDICTION - COMPLETE TRAINING PIPELINE")
    print("="*60)
    
    # Load and preprocess data
    df = load_data()
    X_train, X_test, y_train, y_test, scaler, features = preprocess_pipeline(df)
    
    # Train all models
    models = train_all_models(X_train, y_train)
    
    # Compare all models
    comparison_df = compare_models(models, X_test, y_test, save_plot=True)
    
    # Get best model
    best_model_name = comparison_df.iloc[0]['Model']
    best_model = models[best_model_name]
    
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_model_name}")
    print(f"  R² Score: {comparison_df.iloc[0]['R² Score']:.4f}")
    print(f"  RMSE: ${comparison_df.iloc[0]['RMSE']*100000:.2f}")
    print(f"{'='*60}\n")
    
    # Detailed evaluation of best model
    evaluate_and_visualize(best_model, X_test, y_test, best_model_name)
    
    # Save best model
    os.makedirs('model', exist_ok=True)
    model_data = {
        'model': best_model,
        'scaler': scaler,
        'feature_names': features,
        'model_name': best_model_name,
        'metrics': {
            'r2_score': comparison_df.iloc[0]['R² Score'],
            'rmse': comparison_df.iloc[0]['RMSE'],
            'mae': comparison_df.iloc[0]['MAE']
        }
    }
    
    joblib.dump(model_data, 'model/best_model.pkl')
    print(f"\n✓ Best model saved to 'model/best_model.pkl'")
    
    print("\n" + "="*60)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
