"""
Feature Engineering Module for House Price Prediction

This module handles feature engineering tasks including:
- Creating new features
- Correlation analysis
- Removing highly correlated features
- Feature importance analysis
- Feature selection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
import warnings
warnings.filterwarnings('ignore')


def create_new_features(df):
    """
    Create domain-specific engineered features
    
    Args:
        df (pd.DataFrame): Input DataFrame
    
    Returns:
        pd.DataFrame: DataFrame with new features added
    """
    print("\nCreating new engineered features...")
    
    df_new = df.copy()
    
    # Create new features
    df_new['rooms_per_household'] = df['AveRooms'] * df['AveOccup']
    df_new['bedrooms_per_room'] = df['AveBedrms'] / df['AveRooms']
    df_new['population_per_household'] = df['Population'] / df['AveOccup']
    
    print(f"✓ Created 3 new features:")
    print(f"  - rooms_per_household")
    print(f"  - bedrooms_per_room")
    print(f"  - population_per_household")
    print(f"  New shape: {df_new.shape}")
    
    return df_new


def correlation_analysis(df, target_col='MedHouseVal', threshold=0.8, plot=True):
    """
    Analyze feature correlations
    
    Args:
        df (pd.DataFrame): Input DataFrame
        target_col (str): Target column name
        threshold (float): Correlation threshold for identifying high correlation
        plot (bool): Whether to plot correlation heatmap
    
    Returns:
        pd.DataFrame: Correlation matrix
    """
    print(f"\nPerforming correlation analysis (threshold: {threshold})...")
    
    # Calculate correlation matrix
    corr_matrix = df.corr()
    
    # Find highly correlated feature pairs
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > threshold:
                high_corr_pairs.append({
                    'Feature1': corr_matrix.columns[i],
                    'Feature2': corr_matrix.columns[j],
                    'Correlation': corr_matrix.iloc[i, j]
                })
    
    if high_corr_pairs:
        print(f"\n✓ Found {len(high_corr_pairs)} highly correlated feature pairs:")
        for pair in high_corr_pairs:
            print(f"  {pair['Feature1']} <-> {pair['Feature2']}: {pair['Correlation']:.3f}")
    else:
        print(f"✓ No feature pairs with correlation > {threshold}")
    
    # Correlation with target
    if target_col in df.columns:
        target_corr = corr_matrix[target_col].sort_values(ascending=False)
        print(f"\nTop 5 features correlated with {target_col}:")
        for feat, corr in target_corr.head(6).items():
            if feat != target_col:
                print(f"  {feat}: {corr:.3f}")
    
    # Plot heatmap
    if plot:
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                    center=0, square=True, linewidths=1)
        plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        print("\n✓ Correlation heatmap saved as 'correlation_heatmap.png'")
        plt.close()
    
    return corr_matrix


def remove_correlated_features(df, target_col='MedHouseVal', threshold=0.8):
    """
    Remove one feature from each highly correlated pair
    
    Args:
        df (pd.DataFrame): Input DataFrame
        target_col (str): Target column name (to preserve)
        threshold (float): Correlation threshold
    
    Returns:
        pd.DataFrame: DataFrame with correlated features removed
    """
    print(f"\nRemoving highly correlated features (threshold: {threshold})...")
    
    # Calculate correlation matrix
    df_features = df.drop(target_col, axis=1) if target_col in df.columns else df
    corr_matrix = df_features.corr().abs()
    
    # Find features to remove
    to_remove = set()
    
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if corr_matrix.iloc[i, j] > threshold:
                # Remove the feature with lower correlation to target
                feat1 = corr_matrix.columns[i]
                feat2 = corr_matrix.columns[j]
                
                if target_col in df.columns:
                    corr1 = abs(df[feat1].corr(df[target_col]))
                    corr2 = abs(df[feat2].corr(df[target_col]))
                    
                    if corr1 < corr2:
                        to_remove.add(feat1)
                    else:
                        to_remove.add(feat2)
                else:
                    to_remove.add(feat2)
    
    if to_remove:
        print(f"✓ Removing {len(to_remove)} correlated features:")
        for feat in to_remove:
            print(f"  - {feat}")
        
        df_reduced = df.drop(columns=list(to_remove))
        print(f"  New shape: {df_reduced.shape}")
    else:
        print(f"✓ No features to remove")
        df_reduced = df.copy()
    
    return df_reduced


def feature_importance_analysis(X, y, model_type='random_forest', n_estimators=100, plot=True):
    """
    Analyze feature importance using tree-based models
    
    Args:
        X (pd.DataFrame): Feature matrix
        y (pd.Series): Target variable
        model_type (str): Model to use for importance ('random_forest')
        n_estimators (int): Number of trees
        plot (bool): Whether to plot feature importance
    
    Returns:
        pd.DataFrame: Feature importance scores
    """
    print(f"\nAnalyzing feature importance using {model_type}...")
    
    if model_type == 'random_forest':
        model = RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1)
        model.fit(X, y)
        importances = model.feature_importances_
    else:
        raise ValueError("Only 'random_forest' is currently supported")
    
    # Create importance DataFrame
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print(f"\n✓ Top 10 most important features:")
    for idx, row in feature_importance.head(10).iterrows():
        print(f"  {row['Feature']}: {row['Importance']:.4f}")
    
    # Plot feature importance
    if plot:
        plt.figure(figsize=(10, 8))
        sns.barplot(data=feature_importance.head(15), x='Importance', y='Feature', palette='viridis')
        plt.title('Top 15 Feature Importances', fontsize=16, fontweight='bold')
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("\n✓ Feature importance plot saved as 'feature_importance.png'")
        plt.close()
    
    return feature_importance


def select_features(X, y, k=10, method='f_regression'):
    """
    Select top k features using statistical tests
    
    Args:
        X (pd.DataFrame): Feature matrix
        y (pd.Series): Target variable
        k (int): Number of top features to select
        method (str): Selection method
    
    Returns:
        tuple: (selected features list, selector object)
    """
    print(f"\nSelecting top {k} features using {method}...")
    
    # Apply feature selection
    selector = SelectKBest(score_func=f_regression, k=min(k, X.shape[1]))
    selector.fit(X, y)
    
    # Get selected feature names
    selected_features = X.columns[selector.get_support()].tolist()
    
    # Get scores
    scores = pd.DataFrame({
        'Feature': X.columns,
        'Score': selector.scores_
    }).sort_values('Score', ascending=False)
    
    print(f"✓ Selected {len(selected_features)} features:")
    for feat in selected_features:
        score = scores[scores['Feature'] == feat]['Score'].values[0]
        print(f"  {feat}: {score:.2f}")
    
    return selected_features, selector


def feature_engineering_pipeline(df, target_col='MedHouseVal', 
                                 create_features=True, 
                                 remove_correlated=True, 
                                 correlation_threshold=0.8):
    """
    Complete feature engineering pipeline
    
    Args:
        df (pd.DataFrame): Input DataFrame
        target_col (str): Target column name
        create_features (bool): Whether to create new features
        remove_correlated (bool): Whether to remove highly correlated features
        correlation_threshold (float): Correlation threshold
    
    Returns:
        pd.DataFrame: Engineered DataFrame
    """
    print("\n" + "="*60)
    print("STARTING FEATURE ENGINEERING PIPELINE")
    print("="*60)
    
    df_engineered = df.copy()
    
    # Create new features
    if create_features:
        df_engineered = create_new_features(df_engineered)
    
    # Correlation analysis
    correlation_analysis(df_engineered, target_col=target_col, 
                        threshold=correlation_threshold, plot=True)
    
    # Remove correlated features
    if remove_correlated:
        df_engineered = remove_correlated_features(df_engineered, target_col=target_col, 
                                                   threshold=correlation_threshold)
    
    # Feature importance analysis
    if target_col in df_engineered.columns:
        X = df_engineered.drop(target_col, axis=1)
        y = df_engineered[target_col]
        feature_importance_analysis(X, y, plot=True)
    
    print(f"\n{'='*60}")
    print("FEATURE ENGINEERING COMPLETED!")
    print(f"{'='*60}")
    print(f"Final shape: {df_engineered.shape}")
    print(f"Total features: {df_engineered.shape[1] - 1}")
    print(f"{'='*60}\n")
    
    return df_engineered


# Example usage and testing
if __name__ == "__main__":
    from preprocess import load_data
    
    # Load data
    df = load_data()
    
    # Run feature engineering pipeline
    df_engineered = feature_engineering_pipeline(df)
    
    print("\n✓ Feature engineering module working correctly!")
