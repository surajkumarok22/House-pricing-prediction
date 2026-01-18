"""
Prediction Module for House Price Prediction

This module handles:
- Saving trained models
- Loading saved models
- Making predictions on new data
"""

import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def save_model(model, scaler, feature_names, model_name='Best Model', 
               metrics=None, filepath='model/best_model.pkl'):
    """
    Save trained model with metadata
    
    Args:
        model: Trained model object
        scaler: Fitted scaler object
        feature_names (list): List of feature names
        model_name (str): Name of the model
        metrics (dict): Performance metrics
        filepath (str): Path to save the model
    
    Returns:
        str: Filepath where model was saved
    """
    print(f"\nSaving model to '{filepath}'...")
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Create model package
    model_package = {
        'model': model,
        'scaler': scaler,
        'feature_names': feature_names,
        'model_name': model_name,
        'saved_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'metrics': metrics or {},
        'n_features': len(feature_names)
    }
    
    # Save using joblib
    joblib.dump(model_package, filepath)
    
    print(f"✓ Model saved successfully!")
    print(f"  Model: {model_name}")
    print(f"  Features: {len(feature_names)}")
    if metrics:
        print(f"  R² Score: {metrics.get('r2_score', 'N/A')}")
        print(f"  RMSE: {metrics.get('rmse', 'N/A')}")
    
    return filepath


def load_model(filepath='model/best_model.pkl'):
    """
    Load saved model with metadata
    
    Args:
        filepath (str): Path to the saved model
    
    Returns:
        tuple: (model, scaler, metadata_dict)
    """
    print(f"\nLoading model from '{filepath}'...")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")
    
    # Load model package
    model_package = joblib.load(filepath)
    
    model = model_package.get('model')
    scaler = model_package.get('scaler')
    metadata = {
        'model_name': model_package.get('model_name', 'Unknown'),
        'feature_names': model_package.get('feature_names', []),
        'saved_date': model_package.get('saved_date', 'Unknown'),
        'metrics': model_package.get('metrics', {}),
        'n_features': model_package.get('n_features', 0)
    }
    
    print(f"✓ Model loaded successfully!")
    print(f"  Model: {metadata['model_name']}")
    print(f"  Features: {metadata['n_features']}")
    print(f"  Saved: {metadata['saved_date']}")
    
    return model, scaler, metadata


def predict_house_price(model, scaler, input_features, feature_names=None):
    """
    Predict house price for given features
    
    Args:
        model: Trained model
        scaler: Fitted scaler
        input_features (dict or array): Feature values
        feature_names (list): List of feature names (required if input is dict)
    
    Returns:
        float: Predicted house price (in $100,000s)
    """
    # Convert dict to array if necessary
    if isinstance(input_features, dict):
        if feature_names is None:
            raise ValueError("feature_names required when input is dictionary")
        
        # Create array in correct order
        input_array = np.array([[input_features.get(feat, 0) for feat in feature_names]])
    else:
        input_array = np.array(input_features).reshape(1, -1)
    
    # Scale features
    input_scaled = scaler.transform(input_array)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    
    return prediction


def predict_batch(model, scaler, input_df):
    """
    Make predictions for multiple houses
    
    Args:
        model: Trained model
        scaler: Fitted scaler
        input_df (pd.DataFrame): DataFrame with features
    
    Returns:
        pd.DataFrame: DataFrame with predictions
    """
    print(f"\nMaking predictions for {len(input_df)} houses...")
    
    # Scale features
    input_scaled = scaler.transform(input_df)
    
    # Make predictions
    predictions = model.predict(input_scaled)
    
    # Create result DataFrame
    result_df = input_df.copy()
    result_df['Predicted_Price'] = predictions
    
    print(f"✓ Predictions completed!")
    
    return result_df


def predict_with_confidence(model, X, scaler=None, n_iterations=100):
    """
    Make predictions with confidence intervals (for ensemble models)
    
    Args:
        model: Trained ensemble model (RandomForest, XGBoost)
        X: Input features
        scaler: Fitted scaler (optional)
        n_iterations: Number of bootstrap iterations
    
    Returns:
        tuple: (mean_prediction, lower_bound, upper_bound)
    """
    if scaler is not None:
        X = scaler.transform(X)
    
    # For tree-based ensembles, we can get predictions from individual trees
    if hasattr(model, 'estimators_'):
        # Random Forest
        predictions = np.array([tree.predict(X) for tree in model.estimators_])
        mean_pred = predictions.mean(axis=0)
        std_pred = predictions.std(axis=0)
        
        # 95% confidence interval
        lower = mean_pred - 1.96 * std_pred
        upper = mean_pred + 1.96 * std_pred
        
        return mean_pred, lower, upper
    else:
        # For non-ensemble models, just return the prediction
        pred = model.predict(X)
        return pred, pred, pred


# Example usage and testing
if __name__ == "__main__":
    print("\n" + "="*60)
    print("PREDICTION MODULE - EXAMPLE USAGE")
    print("="*60)
    
    # Example: Load model and make a prediction
    try:
        model, scaler, metadata = load_model('model/best_model.pkl')
        
        # Example house features
        sample_house = {
            'MedInc': 3.5,
            'HouseAge': 15.0,
            'AveRooms': 5.5,
            'AveBedrms': 1.2,
            'Population': 1200,
            'AveOccup': 3.0,
            'Latitude': 34.5,
            'Longitude': -118.0
        }
        
        print("\n" + "="*60)
        print("MAKING PREDICTION FOR SAMPLE HOUSE")
        print("="*60)
        print("Input Features:")
        for key, value in sample_house.items():
            print(f"  {key}: {value}")
        
        predicted_price = predict_house_price(
            model, scaler, sample_house, metadata['feature_names']
        )
        
        print(f"\n{'='*60}")
        print(f"PREDICTION RESULT")
        print(f"{'='*60}")
        print(f"Predicted House Price: ${predicted_price * 100000:,.2f}")
        print(f"  (or ${predicted_price:.2f} in $100,000s)")
        print(f"{'='*60}\n")
        
    except FileNotFoundError:
        print("\n⚠ Model not found. Please train the model first by running:")
        print("  python src/train.py")
    
    print("\n✓ Prediction module ready to use!")
