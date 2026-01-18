"""
Streamlit Web Application for House Price Prediction

This app provides an interactive interface for:
- Predicting house prices
- Viewing model performance
- Exploring the dataset
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from pathlib import Path
import sys

# Add src directory to path
sys.path.append(str(Path(__file__).parent / 'src'))

try:
    from src.predict import load_model, predict_house_price
    from src.preprocess import load_data
except:
    st.error("⚠ Please run the training script first: `python src/train.py`")


# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)


# Title and description
st.markdown('<div class="main-header">🏠 House Price Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Machine Learning-based Real Estate Valuation</div>', unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["🏡 Predict Price", "📊 Model Performance", "🔍 Data Explorer", "ℹ️ About"])


# ========== PAGE 1: PREDICTION ========== #
if page == "🏡 Predict Price":
    st.header("🏡 House Price Prediction")
    st.write("Enter the house features below to get a price prediction.")
    
    # Check if model exists
    model_path = 'model/best_model.pkl'
    
    if os.path.exists(model_path):
        try:
            # Load model
            model, scaler, metadata = load_model(model_path)
            
            st.success(f"✓ Model Loaded: **{metadata['model_name']}**")
            
            # Create input form
            st.subheader("House Features")
            
            col1, col2 = st.columns(2)
            
            with col1:
                med_inc = st.slider("Median Income (in $10,000s)", 0.5, 15.0, 3.5, 0.1,
                                   help="Median income in the block group")
                house_age = st.slider("House Age (years)", 1.0, 52.0, 20.0, 1.0,
                                     help="Median age of houses in the block")
                ave_rooms = st.slider("Average Rooms per Household", 1.0, 15.0, 5.5, 0.1,
                                     help="Average number of rooms per household")
                ave_bedrms = st.slider("Average Bedrooms per Household", 0.5, 5.0, 1.2, 0.1,
                                      help="Average number of bedrooms per household")
            
            with col2:
                population = st.slider("Population", 3, 35682, 1200, 50,
                                      help="Population in the block group")
                ave_occup = st.slider("Average Occupancy", 0.5, 15.0, 3.0, 0.1,
                                     help="Average number of household members")
                latitude = st.slider("Latitude", 32.5, 42.0, 34.5, 0.1,
                                    help="Latitude coordinate")
                longitude = st.slider("Longitude", -124.5, -114.0, -118.0, 0.1,
                                     help="Longitude coordinate")
            
            # Create input dictionary
            input_features = {
                'MedInc': med_inc,
                'HouseAge': house_age,
                'AveRooms': ave_rooms,
                'AveBedrms': ave_bedrms,
                'Population': population,
                'AveOccup': ave_occup,
                'Latitude': latitude,
                'Longitude': longitude
            }
            
            # Predict button
            if st.button("🔮 Predict House Price", type="primary"):
                try:
                    # Make prediction
                    predicted_price = predict_house_price(
                        model, scaler, input_features, metadata['feature_names']
                    )
                    
                    # Display result
                    st.markdown("---")
                    st.subheader("Prediction Result")
                    
                    # Display in large font
                    st.markdown(f"""
                        <div style='text-align: center; padding: 2rem; background-color: #e8f4f8; border-radius: 10px;'>
                            <h1 style='color: #1f77b4; font-size: 3rem;'>
                                ${predicted_price * 100000:,.0f}
                            </h1>
                            <p style='font-size: 1.2rem; color: #555;'>
                                Estimated House Price
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Show input features used
                    with st.expander("📋 View Input Features"):
                        feature_df = pd.DataFrame([input_features]).T
                        feature_df.columns = ['Value']
                        st.dataframe(feature_df, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")
        
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            st.info("Please train the model first by running: `python src/train.py`")
    
    else:
        st.warning("⚠ Model not found!")
        st.info("Please train the model first by running:")
        st.code("python src/train.py", language="bash")


# ========== PAGE 2: MODEL PERFORMANCE ========== #
elif page == "📊 Model Performance":
    st.header("📊 Model Performance")
    
    model_path = 'model/best_model.pkl'
    
    if os.path.exists(model_path):
        try:
            model, scaler, metadata = load_model(model_path)
            
            st.success(f"✓ Loaded Model: **{metadata['model_name']}**")
            
            # Display metrics
            st.subheader("Performance Metrics")
            
            metrics = metadata.get('metrics', {})
            if metrics:
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    r2 = metrics.get('r2_score', 0)
                    st.metric("R² Score", f"{r2:.4f}", help="Proportion of variance explained")
                
                with col2:
                    rmse = metrics.get('rmse', 0)
                    st.metric("RMSE", f"${rmse*100000:,.0f}", help="Root Mean Squared Error")
                
                with col3:
                    mae = metrics.get('mae', 0)
                    st.metric("MAE", f"${mae*100000:,.0f}", help="Mean Absolute Error")
            else:
                st.info("No performance metrics available")
            
            # Display saved date
            st.markdown("---")
            st.write(f"**Model Saved:** {metadata.get('saved_date', 'Unknown')}")
            st.write(f"**Number of Features:** {metadata.get('n_features', 0)}")
            
            # Display feature names
            with st.expander("📊 View Feature Names"):
                features = metadata.get('feature_names', [])
                st.write(", ".join(features))
            
            # Show visualizations if they exist
            st.markdown("---")
            st.subheader("Model Visualizations")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if os.path.exists('model_comparison.png'):
                    st.image('model_comparison.png', caption='Model Comparison', use_column_width=True)
                else:
                    st.info("Model comparison plot not found")
            
            with col2:
                pred_file = f"{metadata['model_name'].lower().replace(' ', '_')}_predictions.png"
                if os.path.exists(pred_file):
                    st.image(pred_file, caption='Actual vs Predicted', use_column_width=True)
                else:
                    st.info("Prediction plot not found")
            
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
    else:
        st.warning("⚠ Model not found!")
        st.info("Please train the model first by running: `python src/train.py`")


# ========== PAGE 3: DATA EXPLORER ========== #
elif page == "🔍 Data Explorer":
    st.header("🔍 Dataset Explorer")
    
    try:
        df = load_data()
        
        st.success(f"✓ Dataset Loaded: {df.shape[0]} samples, {df.shape[1]} features")
        
        # Display dataset info
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Samples", f"{len(df):,}")
        with col2:
            st.metric("Features", df.shape[1] - 1)
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())
        
        # Show sample data
        st.subheader("Sample Data")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Statistical summary
        st.subheader("Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)
        
        # Feature distributions
        st.subheader("Feature Distributions")
        
        feature = st.selectbox("Select a feature to visualize:", df.columns)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(df[feature], bins=50, edgecolor='black', alpha=0.7)
            ax.set_xlabel(feature, fontweight='bold')
            ax.set_ylabel('Frequency', fontweight='bold')
            ax.set_title(f'Distribution of {feature}', fontweight='bold')
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.boxplot(df[feature])
            ax.set_ylabel(feature, fontweight='bold')
            ax.set_title(f'Box Plot of {feature}', fontweight='bold')
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
        
        # Correlation heatmap
        if st.checkbox("Show Correlation Heatmap"):
            st.subheader("Correlation Heatmap")
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm', 
                       center=0, square=True, linewidths=1, ax=ax)
            ax.set_title('Feature Correlation Heatmap', fontweight='bold', fontsize=14)
            st.pyplot(fig)
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")


# ========== PAGE 4: ABOUT ========== #
elif page == "ℹ️ About":
    st.header("ℹ️ About This Project")
    
    st.markdown("""
    ### House Price Prediction ML System
    
    This is a comprehensive machine learning system for predicting house prices based on various features
    from the **California Housing Dataset**.
    
    #### 📊 Dataset
    - **Source:** California Housing Dataset (UCI Machine Learning Repository)
    - **Samples:** 20,640 housing blocks
    - **Features:** 8 numerical features
    - **Target:** Median house value (in $100,000s)
    
    #### 🤖 Models Implemented
    1. **Linear Regression** - Fast baseline model
    2. **Ridge Regression** - L2 regularization
    3. **Lasso Regression** - L1 regularization with feature selection
    4. **Decision Tree** - Non-linear relationships
    5. **Random Forest** - Ensemble method with high performance
    6. **XGBoost** - State-of-the-art gradient boosting
    
    #### 🛠️ Tech Stack
    - **ML:** Scikit-learn, XGBoost
    - **Data:** Pandas, NumPy
    - **Visualization:** Matplotlib, Seaborn
    - **Deployment:** Streamlit
    
    #### 📈 Project Features
    ✅ Complete preprocessing pipeline  
    ✅ Feature engineering  
    ✅ Multiple model comparison  
    ✅ Hyperparameter tuning  
    ✅ Model persistence  
    ✅ Interactive web interface  
    
    ####👨‍💻 Author
    Senior Data Scientist & ML Engineer
    
    #### 📅 Project Date
    January 2026
    
    ---
    
    ### How to Use
    
    1. **Train the Model** (if not already trained):
       ```bash
       python src/train.py
       ```
    
    2. **Launch the Web App**:
       ```bash
       streamlit run app.py
       ```
    
    3. **Make Predictions**: Navigate to the "Predict Price" tab and enter house features!
    
    ---
    
    ### Feature Descriptions
    
    | Feature | Description |
    |---------|-------------|
    | **MedInc** | Median income in block group (in $10,000s) |
    | **HouseAge** | Median age of houses in block |
    | **AveRooms** | Average number of rooms per household |
    | **AveBedrms** | Average number of bedrooms per household |
    | **Population** | Block group population |
    | **AveOccup** | Average household occupancy |
    | **Latitude** | Latitude coordinate |
    | **Longitude** | Longitude coordinate |
    
    """)


# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #888; padding: 1rem;'>
        Built with ❤️ using Streamlit | House Price Prediction ML System
    </div>
""", unsafe_allow_html=True)
