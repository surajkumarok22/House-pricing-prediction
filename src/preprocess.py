"""
Data Preprocessing Module for House Price Prediction

This module handles all data preprocessing tasks including:
- Loading data
- Handling missing values
- Outlier detection and treatment
- Duplicate removal
- Feature encoding
- Feature scaling
- Train-test splitting
"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


def load_data():
    """
    Load the California Housing dataset
    
    Returns:
        pd.DataFrame: DataFrame containing features and target
    """
    print("Loading California Housing dataset...")
    
    # Load dataset
    housing = fetch_california_housing(as_frame=True)
    
    # Combine features and target
    df = housing.frame
    
    print(f"✓ Data loaded successfully!")
    print(f"  Shape: {df.shape}")
    print(f"  Features: {df.shape[1] - 1}")
    print(f"  Samples: {df.shape[0]}")
    
    return df


def handle_missing_values(df, strategy='median'):
    """
    Handle missing values in the dataset
    
    Args:
        df (pd.DataFrame): Input DataFrame
        strategy (str): Strategy for imputation - 'mean', 'median', 'mode', 'drop'
    
    Returns:
        pd.DataFrame: DataFrame with missing values handled
    """
    print(f"\nHandling missing values with strategy: {strategy}")
    
    # Check for missing values
    missing_counts = df.isnull().sum()
    total_missing = missing_counts.sum()
    
    if total_missing == 0:
        print("✓ No missing values found!")
        return df
    
    print(f"  Missing values found: {total_missing}")
    print(f"  Columns with missing values:\n{missing_counts[missing_counts > 0]}")
    
    if strategy == 'drop':
        df_clean = df.dropna()
        print(f"✓ Dropped rows with missing values. New shape: {df_clean.shape}")
    else:
        # Separate numerical and categorical columns
        num_cols = df.select_dtypes(include=[np.number]).columns
        cat_cols = df.select_dtypes(exclude=[np.number]).columns
        
        df_clean = df.copy()
        
        # Handle numerical columns
        if len(num_cols) > 0:
            if strategy == 'mean':
                imputer = SimpleImputer(strategy='mean')
            elif strategy == 'median':
                imputer = SimpleImputer(strategy='median')
            else:
                imputer = SimpleImputer(strategy='median')
            
            df_clean[num_cols] = imputer.fit_transform(df[num_cols])
        
        # Handle categorical columns with mode
        if len(cat_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            df_clean[cat_cols] = imputer.fit_transform(df[cat_cols])
        
        print(f"✓ Missing values imputed successfully!")
    
    return df_clean


def handle_outliers(df, columns=None, method='iqr', threshold=1.5):
    """
    Detect and handle outliers in the dataset
    
    Args:
        df (pd.DataFrame): Input DataFrame
        columns (list): Columns to check for outliers (None = all numerical columns)
        method (str): Method for outlier detection - 'iqr', 'zscore', 'cap'
        threshold (float): Threshold value (1.5 for IQR, 3 for z-score)
    
    Returns:
        pd.DataFrame: DataFrame with outliers handled
    """
    print(f"\nHandling outliers using {method.upper()} method...")
    
    df_clean = df.copy()
    
    # Select numerical columns
    if columns is None:
        # Exclude target variable if it exists
        columns = df.select_dtypes(include=[np.number]).columns
        if 'MedHouseVal' in columns:
            columns = columns.drop('MedHouseVal')
    
    outliers_count = 0
    
    for col in columns:
        if method == 'iqr':
            # IQR method
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            # Count outliers
            outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            outliers_count += outliers
            
            # Cap outliers
            df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
            
        elif method == 'zscore':
            # Z-score method
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            outliers = (z_scores > threshold).sum()
            outliers_count += outliers
            
            # Remove outliers
            df_clean = df_clean[z_scores <= threshold]
        
        elif method == 'cap':
            # Percentile capping
            lower_percentile = df[col].quantile(0.01)
            upper_percentile = df[col].quantile(0.99)
            
            outliers = ((df[col] < lower_percentile) | (df[col] > upper_percentile)).sum()
            outliers_count += outliers
            
            df_clean[col] = df_clean[col].clip(lower=lower_percentile, upper=upper_percentile)
    
    print(f"✓ Outliers handled: {outliers_count} data points")
    print(f"  Final shape: {df_clean.shape}")
    
    return df_clean


def remove_duplicates(df):
    """
    Identify and remove duplicate rows
    
    Args:
        df (pd.DataFrame): Input DataFrame
    
    Returns:
        tuple: (cleaned DataFrame, count of removed duplicates)
    """
    print("\nChecking for duplicate rows...")
    
    initial_count = len(df)
    df_clean = df.drop_duplicates()
    final_count = len(df_clean)
    
    duplicates_removed = initial_count - final_count
    
    if duplicates_removed == 0:
        print("✓ No duplicate rows found!")
    else:
        print(f"✓ Removed {duplicates_removed} duplicate rows")
        print(f"  New shape: {df_clean.shape}")
    
    return df_clean, duplicates_removed


def encode_categorical(df, categorical_cols, method='onehot'):
    """
    Encode categorical features
    
    Args:
        df (pd.DataFrame): Input DataFrame
        categorical_cols (list): List of categorical column names
        method (str): Encoding method - 'onehot' or 'label'
    
    Returns:
        tuple: (encoded DataFrame, encoder object)
    """
    if len(categorical_cols) == 0:
        print("\n✓ No categorical features to encode")
        return df, None
    
    print(f"\nEncoding categorical features using {method} encoding...")
    
    df_encoded = df.copy()
    
    if method == 'onehot':
        # One-hot encoding
        df_encoded = pd.get_dummies(df_encoded, columns=categorical_cols, drop_first=True)
        print(f"✓ One-hot encoding completed")
        print(f"  New shape: {df_encoded.shape}")
        encoder = 'onehot'
        
    elif method == 'label':
        # Label encoding
        encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        
        print(f"✓ Label encoding completed for {len(categorical_cols)} columns")
        encoder = encoders
    
    return df_encoded, encoder


def scale_features(X_train, X_test, method='standard'):
    """
    Scale features using StandardScaler or MinMaxScaler
    
    Args:
        X_train (pd.DataFrame or np.array): Training features
        X_test (pd.DataFrame or np.array): Testing features
        method (str): Scaling method - 'standard' or 'minmax'
    
    Returns:
        tuple: (scaled X_train, scaled X_test, scaler object)
    """
    print(f"\nScaling features using {method.capitalize()}Scaler...")
    
    if method == 'standard':
        scaler = StandardScaler()
        print("  Using StandardScaler (zero mean, unit variance)")
    elif method == 'minmax':
        scaler = MinMaxScaler()
        print("  Using MinMaxScaler (range [0, 1])")
    else:
        raise ValueError("Method must be 'standard' or 'minmax'")
    
    # Fit on training data and transform both
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame if input was DataFrame
    if isinstance(X_train, pd.DataFrame):
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    
    print(f"✓ Features scaled successfully!")
    
    return X_train_scaled, X_test_scaled, scaler


def preprocess_pipeline(df, test_size=0.2, random_state=42, outlier_method='iqr', 
                        scale_method='standard', verbose=True):
    """
    Complete preprocessing pipeline
    
    Args:
        df (pd.DataFrame): Input DataFrame
        test_size (float): Proportion of test set
        random_state (int): Random state for reproducibility
        outlier_method (str): Method for outlier handling
        scale_method (str): Method for feature scaling
        verbose (bool): Print progress messages
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler, feature_names)
    """
    print("\n" + "="*60)
    print("STARTING PREPROCESSING PIPELINE")
    print("="*60)
    
    # Step 1: Handle missing values
    df_clean = handle_missing_values(df, strategy='median')
    
    # Step 2: Remove duplicates
    df_clean, _ = remove_duplicates(df_clean)
    
    # Step 3: Handle outliers
    df_clean = handle_outliers(df_clean, method=outlier_method, threshold=1.5)
    
    # Step 4: Separate features and target
    X = df_clean.drop('MedHouseVal', axis=1)
    y = df_clean['MedHouseVal']
    
    feature_names = X.columns.tolist()
    
    print(f"\n{'='*60}")
    print("TRAIN-TEST SPLIT")
    print(f"{'='*60}")
    
    # Step 5: Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"Training set size: {len(X_train)} ({(1-test_size)*100:.0f}%)")
    print(f"Test set size: {len(X_test)} ({test_size*100:.0f}%)")
    
    # Step 6: Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_test, method=scale_method
    )
    
    print(f"\n{'='*60}")
    print("PREPROCESSING COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print(f"Final training features shape: {X_train_scaled.shape}")
    print(f"Final test features shape: {X_test_scaled.shape}")
    print(f"Number of features: {len(feature_names)}")
    print(f"{'='*60}\n")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


# Example usage and testing
if __name__ == "__main__":
    # Load data
    df = load_data()
    
    # Run preprocessing pipeline
    X_train, X_test, y_train, y_test, scaler, features = preprocess_pipeline(df)
    
    print("\n✓ Preprocessing module working correctly!")
    print(f"  Ready for model training with {len(features)} features")
