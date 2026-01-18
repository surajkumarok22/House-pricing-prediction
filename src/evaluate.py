"""
Model Evaluation Module for House Price Prediction

This module handles model evaluation tasks including:
- Calculating performance metrics (R², MAE, MSE, RMSE)
- Model comparison
- Visualization of predictions and residuals
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


def calculate_metrics(y_true, y_pred):
    """
    Calculate all regression evaluation metrics
    
    Args:
        y_true (array-like): True target values
        y_pred (array-like): Predicted target values
    
    Returns:
        dict: Dictionary containing all metrics
    """
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    
    metrics = {
        'R² Score': r2,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse
    }
    
    return metrics


def evaluate_model(model, X_test, y_test, model_name='Model'):
    """
    Evaluate a single model and print metrics
    
    Args:
        model: Trained model object
        X_test (array-like): Test features
        y_test (array-like): Test target values
        model_name (str): Name of the model for display
    
    Returns:
        dict: Dictionary containing all metrics
    """
    print(f"\nEvaluating {model_name}...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred)
    
    # Print metrics
    print(f"  R² Score: {metrics['R² Score']:.4f}")
    print(f"  MAE:      ${metrics['MAE']*100000:.2f}")
    print(f"  MSE:      {metrics['MSE']:.4f}")
    print(f"  RMSE:     ${metrics['RMSE']*100000:.2f}")
    
    return metrics


def compare_models(models_dict, X_test, y_test, save_plot=True):
    """
    Compare multiple models and visualize results
    
    Args:
        models_dict (dict): Dictionary of {model_name: model_object}
        X_test (array-like): Test features
        y_test (array-like): Test target values
        save_plot (bool): Whether to save comparison plot
    
    Returns:
        pd.DataFrame: Comparison DataFrame sorted by R²
    """
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    results = []
    
    for model_name, model in models_dict.items():
        metrics = evaluate_model(model, X_test, y_test, model_name)
        metrics['Model'] = model_name
        results.append(metrics)
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df[['Model', 'R² Score', 'MAE', 'RMSE', 'MSE']]
    comparison_df = comparison_df.sort_values('R² Score', ascending=False).reset_index(drop=True)
    
    print(f"\n{'='*60}")
    print("FINAL COMPARISON (sorted by R² Score)")
    print(f"{'='*60}")
    print(comparison_df.to_string(index=False))
    print(f"{'='*60}\n")
    
    # Plot comparison
    if save_plot:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=0.995)
        
        # R² Score
        ax1 = axes[0, 0]
        sns.barplot(data=comparison_df, x='R² Score', y='Model', palette='viridis', ax=ax1)
        ax1.set_title('R² Score (Higher is Better)', fontweight='bold')
        ax1.set_xlim(0, 1)
        
        # MAE
        ax2 = axes[0, 1]
        sns.barplot(data=comparison_df, x='MAE', y='Model', palette='plasma', ax=ax2)
        ax2.set_title('Mean Absolute Error (Lower is Better)', fontweight='bold')
        ax2.set_xlabel('MAE (in $100,000s)')
        
        # RMSE
        ax3 = axes[1, 0]
        sns.barplot(data=comparison_df, x='RMSE', y='Model', palette='coolwarm', ax=ax3)
        ax3.set_title('Root Mean Squared Error (Lower is Better)', fontweight='bold')
        ax3.set_xlabel('RMSE (in $100,000s)')
        
        # MSE
        ax4 = axes[1, 1]
        sns.barplot(data=comparison_df, x='MSE', y='Model', palette='magma', ax=ax4)
        ax4.set_title('Mean Squared Error (Lower is Better)', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Model comparison plot saved as 'model_comparison.png'\n")
        plt.close()
    
    return comparison_df


def plot_predictions(y_true, y_pred, model_name='Model', save_plot=True):
    """
    Plot actual vs predicted values
    
    Args:
        y_true (array-like): True target values
        y_pred (array-like): Predicted target values
        model_name (str): Name of the model
        save_plot (bool): Whether to save the plot
    """
    # Calculate R²
    r2 = r2_score(y_true, y_pred)
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Scatter plot
    plt.scatter(y_true, y_pred, alpha=0.5, s=30, edgecolors='k', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    # Labels and title
    plt.xlabel('Actual House Price (in $100,000s)', fontsize=12, fontweight='bold')
    plt.ylabel('Predicted House Price (in $100,000s)', fontsize=12, fontweight='bold')
    plt.title(f'{model_name}: Actual vs Predicted House Prices\nR² = {r2:.4f}', 
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Add text box with metrics
    textstr = f'R² = {r2:.4f}\nRMSE = ${np.sqrt(mean_squared_error(y_true, y_pred))*100000:.2f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=11,
             verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    if save_plot:
        filename = f'{model_name.lower().replace(" ", "_")}_predictions.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Prediction plot saved as '{filename}'")
    
    plt.close()


def plot_residuals(y_true, y_pred, model_name='Model', save_plot=True):
    """
    Plot residual distribution and analysis
    
    Args:
        y_true (array-like): True target values
        y_pred (array-like): Predicted target values
        model_name (str): Name of the model
        save_plot (bool): Whether to save the plot
    """
    # Calculate residuals
    residuals = y_true - y_pred
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'{model_name}: Residual Analysis', fontsize=16, fontweight='bold')
    
    # 1. Residuals vs Predicted
    ax1 = axes[0, 0]
    ax1.scatter(y_pred, residuals, alpha=0.5, s=30, edgecolors='k', linewidth=0.5)
    ax1.axhline(y=0, color='r', linestyle='--', lw=2)
    ax1.set_xlabel('Predicted Values', fontweight='bold')
    ax1.set_ylabel('Residuals', fontweight='bold')
    ax1.set_title('Residuals vs Predicted Values', fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. Histogram of residuals
    ax2 = axes[0, 1]
    ax2.hist(residuals, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
    ax2.set_xlabel('Residuals', fontweight='bold')
    ax2.set_ylabel('Frequency', fontweight='bold')
    ax2.set_title('Distribution of Residuals', fontweight='bold')
    ax2.axvline(x=0, color='r', linestyle='--', lw=2)
    ax2.grid(True, alpha=0.3)
    
    # 3. Q-Q plot
    ax3 = axes[1, 0]
    stats.probplot(residuals, dist="norm", plot=ax3)
    ax3.set_title('Q-Q Plot (Normal Distribution)', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. Absolute residuals vs Predicted
    ax4 = axes[1, 1]
    ax4.scatter(y_pred, np.abs(residuals), alpha=0.5, s=30, edgecolors='k', linewidth=0.5)
    ax4.set_xlabel('Predicted Values', fontweight='bold')
    ax4.set_ylabel('Absolute Residuals', fontweight='bold')
    ax4.set_title('Absolute Residuals vs Predicted Values', fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_plot:
        filename = f'{model_name.lower().replace(" ", "_")}_residuals.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Residual plot saved as '{filename}'")
    
    plt.close()


def evaluate_and_visualize(model, X_test, y_test, model_name='Model'):
    """
    Complete evaluation with all visualizations
    
    Args:
        model: Trained model object
        X_test (array-like): Test features
        y_test (array-like): Test target values
        model_name (str): Name of the model
    
    Returns:
        dict: Dictionary containing all metrics
    """
    print(f"\n{'='*60}")
    print(f"COMPLETE EVALUATION: {model_name}")
    print(f"{'='*60}")
    
    # Evaluate model
    metrics = evaluate_model(model, X_test, y_test, model_name)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Plot predictions
    plot_predictions(y_test, y_pred, model_name, save_plot=True)
    
    # Plot residuals
    plot_residuals(y_test, y_pred, model_name, save_plot=True)
    
    print(f"\n{'='*60}")
    print("EVALUATION COMPLETED!")
    print(f"{'='*60}\n")
    
    return metrics


# Example usage
if __name__ == "__main__":
    print("Model Evaluation Module - Ready to use!")
    print("Import this module to evaluate your trained models.")
