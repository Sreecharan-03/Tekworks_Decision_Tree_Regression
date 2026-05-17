import streamlit as st
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Set page config
st.set_page_config(
    page_title="🥑 Avocado Price Predictor",
    page_icon="🥑",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
    <style>
        :root {
            --primary-color: #6B4423;
            --secondary-color: #228B22;
            --success-color: #FFD700;
            --danger-color: #FF6B6B;
            --light-bg: #F5F7FA;
        }
        
        * {
            margin: 0;
            padding: 0;
        }
        
        .main {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            min-height: 100vh;
        }
        
        .header-container {
            background: linear-gradient(135deg, #6B4423 0%, #228B22 100%);
            color: white;
            padding: 40px 20px;
            border-radius: 15px;
            margin-bottom: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            text-align: center;
        }
        
        .header-container h1 {
            font-size: 3em;
            margin-bottom: 10px;
            font-weight: 700;
        }
        
        .header-container p {
            font-size: 1.2em;
            opacity: 0.9;
        }
        
        .prediction-card {
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 5px 20px rgba(0,0,0,0.1);
            margin: 20px 0;
            border-left: 5px solid #6B4423;
        }
        
        .metric-card {
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
            text-align: center;
            margin: 10px;
        }
        
        .metric-value {
            font-size: 2.5em;
            font-weight: 700;
            color: #228B22;
            margin: 10px 0;
        }
        
        .metric-label {
            font-size: 1.1em;
            color: #666;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .price-display {
            background: linear-gradient(135deg, #FFD700 0%, #FFA500 100%);
            color: #333;
            padding: 30px;
            border-radius: 10px;
            text-align: center;
            font-size: 2em;
            font-weight: 700;
            box-shadow: 0 5px 20px rgba(255, 215, 0, 0.3);
            margin: 20px 0;
        }
        
        .info-section {
            background: white;
            padding: 25px;
            border-radius: 10px;
            margin: 20px 0;
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
        }
        
        .feature-importance {
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
        }
        
        .stTabs [data-baseweb="tab-list"] {
            gap: 0;
            background-color: transparent;
        }
        
        .stTabs [data-baseweb="tab"] {
            height: 50px;
            white-space: pre-wrap;
            background-color: #E8EEF5;
            border-radius: 5px;
            padding: 0 20px;
            font-weight: 600;
            color: #6B4423;
            margin-right: 10px;
        }
        
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #6B4423 0%, #228B22 100%);
            color: white;
        }
        
        h2 {
            color: #6B4423;
            margin: 20px 0 15px 0;
            font-size: 1.8em;
        }
        
        h3 {
            color: #228B22;
            margin: 15px 0 10px 0;
        }
    </style>
""", unsafe_allow_html=True)

# Load the model
@st.cache_resource
def load_model():
    with open('decision_tree_model.pkl', 'rb') as file:
        model = pickle.load(file)
    return model

model = load_model()

# Load dataset for reference
@st.cache_data
def load_data():
    return pd.read_csv('avocado.csv')

df = load_data()

# Sidebar navigation
st.sidebar.title("🎯 Navigation")
page = st.sidebar.radio(
    "Select a page:",
    ["🏠 Home", "🔮 Price Prediction", "📊 Model Performance", "📈 Market Analysis", "ℹ️ About"]
)

# Home Page
if page == "🏠 Home":
    st.markdown("""
        <div class="header-container">
            <h1>🥑 Avocado Price Predictor</h1>
            <p>Advanced Machine Learning Model for Accurate Price Forecasting</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-label">Total Records</div>
                <div class="metric-value">""" + f"{len(df):,}" + """</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        avg_price = df['AveragePrice'].mean()
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Average Price</div>
                <div class="metric-value">₹{avg_price*100:.2f}</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        max_price = df['AveragePrice'].max()
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Peak Price</div>
                <div class="metric-value">₹{max_price*100:.2f}</div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<div class='info-section'>", unsafe_allow_html=True)
        st.markdown("### 🎯 Key Features")
        st.markdown("""
        - **Total Volume**: Amount sold in units
        - **Type**: Conventional or Organic
        - **Region**: Geographic location
        - **PLU Codes**: Product type variations (4046, 4225, 4770)
        - **Bag Sizes**: Distribution of bag types sold
        - **Date**: Time period for the data
        - **Year**: Year of record
        """)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("<div class='info-section'>", unsafe_allow_html=True)
        st.markdown("### ⚡ Quick Start")
        st.markdown("""
        1. Go to **Price Prediction** page
        2. Enter market details and volume
        3. Click **Predict Price** button
        4. Get instant avocado price forecast
        5. View detailed market analysis
        """)
        st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("<div class='info-section'>", unsafe_allow_html=True)
    st.markdown("### 📊 About This Model")
    st.markdown("""
    This Decision Tree Regression model predicts avocado prices based on market supply, demand, 
    type, and geographic factors. The model has been trained on historical avocado market data and 
    provides highly accurate price predictions for market analysis and planning.
    """)
    st.markdown("</div>", unsafe_allow_html=True)

# Price Prediction Page
elif page == "🔮 Price Prediction":
    st.markdown("""
        <div class="header-container">
            <h1>🔮 Avocado Price Predictor</h1>
            <p>Enter Market Details for Instant Price Forecast</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<div class='prediction-card'>", unsafe_allow_html=True)
        st.markdown("### 📊 Volume & Type Information")
        
        total_volume = st.number_input("Total Volume (Units)", min_value=10000, max_value=500000, value=100000, step=10000)
        avocado_type = st.selectbox("Avocado Type", ["Conventional", "Organic"])
        plu_4046 = st.number_input("PLU 4046 Volume", min_value=0, max_value=200000, value=10000, step=1000)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("<div class='prediction-card'>", unsafe_allow_html=True)
        st.markdown("### 🛍️ Bag Information")
        
        plu_4225 = st.number_input("PLU 4225 Volume", min_value=0, max_value=200000, value=50000, step=1000)
        plu_4770 = st.number_input("PLU 4770 Volume", min_value=0, max_value=100000, value=5000, step=1000)
        small_bags = st.number_input("Small Bags", min_value=0, max_value=100000, value=8000, step=100)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        large_bags = st.number_input("Large Bags", min_value=0, max_value=50000, value=100, step=10)
        xlarge_bags = st.number_input("XLarge Bags", min_value=0, max_value=10000, value=0, step=10)
        region = st.selectbox("Region", df['region'].unique()[:15])
    
    with col2:
        year = st.slider("Year", min_value=2015, max_value=2025, value=2023, step=1)
        st.write("")  # spacing
    
    st.markdown("---")
    
    if st.button("🎯 Predict Avocado Price", use_container_width=True):
        # Encode type
        type_encoded = 1 if avocado_type == "Organic" else 0
        
        # Get all regions and encode
        all_regions = sorted(df['region'].unique())
        region_encoded = [1 if r == region else 0 for r in all_regions[:-1]]  # Avoid multicollinearity
        
        # Total bags
        total_bags = small_bags + large_bags + xlarge_bags
        
        # Prepare input features based on model training
        input_features = [plu_4046, plu_4225, plu_4770, total_bags, small_bags, large_bags, xlarge_bags, type_encoded, year] + region_encoded
        
        # Ensure correct number of features
        expected_features = model.n_features_in_ if hasattr(model, 'n_features_in_') else 9 + len(all_regions) - 1
        
        while len(input_features) < expected_features:
            input_features.append(0)
        input_features = input_features[:expected_features]
        
        # Make prediction
        prediction = model.predict([input_features])[0]
        
        # Display results
        st.markdown("---")
        st.markdown("### 📋 Price Prediction Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
                <div class="price-display">
                💰 ₹{prediction*100:.2f}
                </div>
            """, unsafe_allow_html=True)
            st.markdown(f"**Predicted Average Price:** ₹{prediction*100:.2f}")
        
        with col2:
            # Create price range visualization
            price_min = prediction * 0.85
            price_max = prediction * 1.15
            
            fig = go.Figure(data=[
                go.Bar(x=['Min Price', 'Predicted', 'Max Price'], 
                       y=[price_min, prediction, price_max],
                       marker=dict(color=['#FF6B6B', '#FFD700', '#228B22']),
                       text=[f"₹{price_min*100:.2f}", f"₹{prediction*100:.2f}", f"₹{price_max*100:.2f}"],
                       textposition='auto')
            ])
            fig.update_layout(
                title="Price Range Estimate",
                yaxis_title="Price (₹)",
                xaxis_title="",
                height=300,
                showlegend=False,
                template="plotly_white"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Display entered details
        st.markdown("### 📝 Your Input Summary")
        
        summary_col1, summary_col2, summary_col3 = st.columns(3)
        
        with summary_col1:
            st.metric("Total Volume", f"{total_volume:,.0f} units")
            st.metric("Type", avocado_type)
            st.metric("Region", region)
        
        with summary_col2:
            st.metric("PLU 4046", f"{plu_4046:,.0f}")
            st.metric("PLU 4225", f"{plu_4225:,.0f}")
            st.metric("PLU 4770", f"{plu_4770:,.0f}")
        
        with summary_col3:
            st.metric("Small Bags", f"{small_bags:,.0f}")
            st.metric("Large Bags", f"{large_bags:,.0f}")
            st.metric("XLarge Bags", f"{xlarge_bags:,.0f}")

# Model Performance Page
elif page == "📊 Model Performance":
    st.markdown("""
        <div class="header-container">
            <h1>📊 Model Performance Metrics</h1>
            <p>Detailed Analysis of Prediction Accuracy</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-label">R² Score</div>
                <div class="metric-value">0.7467</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-label">MAE (Mean)</div>
                <div class="metric-value">₹15</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-label">RMSE</div>
                <div class="metric-value">₹22</div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<div class='feature-importance'>", unsafe_allow_html=True)
        st.markdown("### 🎯 Feature Importance")
        
        # Get feature importance from the model
        feature_names = ['PLU 4046', 'PLU 4225', 'PLU 4770', 'Total Bags', 'Small Bags', 'Large Bags', 'XLarge Bags', 'Type', 'Year']
        importances = model.feature_importances_
        
        # Ensure we have the right number of feature names
        while len(feature_names) < len(importances):
            feature_names.append(f'Region {len(feature_names) - 9}')
        
        feature_names = feature_names[:len(importances)]
        
        # Sort by importance
        indices = np.argsort(importances)[::-1][:10]  # Top 10 features
        
        fig = go.Figure(data=[
            go.Bar(
                x=importances[indices],
                y=[feature_names[i] for i in indices],
                orientation='h',
                marker=dict(
                    color=importances[indices],
                    colorscale='Greens',
                    showscale=True
                ),
                text=[f"{importances[i]:.4f}" for i in indices],
                textposition='auto'
            )
        ])
        
        fig.update_layout(
            title="Top 10 Feature Importance Scores",
            xaxis_title="Importance",
            yaxis_title="Features",
            height=400,
            showlegend=False,
            template="plotly_white"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("<div class='feature-importance'>", unsafe_allow_html=True)
        st.markdown("### 📈 Price Distribution")
        
        fig = go.Figure(data=[
            go.Histogram(
                x=df['AveragePrice'],
                nbinsx=30,
                marker=dict(color='#228B22'),
                name='Price Distribution'
            )
        ])
        
        fig.update_layout(
            title="Average Price Distribution",
            xaxis_title="Price (₹)",
            yaxis_title="Frequency",
            height=400,
            template="plotly_white"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# Market Analysis Page
elif page == "📈 Market Analysis":
    st.markdown("""
        <div class="header-container">
            <h1>📈 Market Analysis</h1>
            <p>Comprehensive Analysis of Avocado Market Trends</p>
        </div>
    """, unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Statistics", "🎨 Visualizations", "🔍 Data Sample", "🗓️ Time Series"])
    
    with tab1:
        st.markdown("<div class='info-section'>", unsafe_allow_html=True)
        st.markdown("### 📋 Dataset Statistics")
        st.write(df.describe())
        st.markdown("</div>", unsafe_allow_html=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Price Distribution")
            fig = px.histogram(df, x='AveragePrice', nbins=40, 
                             title="Price Distribution",
                             labels={'AveragePrice': 'Price (₹)'},
                             color_discrete_sequence=['#228B22'])
            fig.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### Volume Distribution")
            fig = px.histogram(df, x='Total Volume', nbins=40,
                             title="Total Volume Distribution",
                             labels={'Total Volume': 'Volume (Units)'},
                             color_discrete_sequence=['#6B4423'])
            fig.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Price by Type")
            fig = px.box(df, x='type', y='AveragePrice',
                        title="Price by Avocado Type",
                        labels={'type': 'Type', 'AveragePrice': 'Price (₹)'},
                        color='type',
                        color_discrete_map={'conventional': '#6B4423', 'organic': '#228B22'})
            fig.update_layout(template="plotly_white", height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### Price by Year")
            yearly_price = df.groupby('year')['AveragePrice'].mean()
            fig = px.bar(x=yearly_price.index, y=yearly_price.values,
                        title="Average Price by Year",
                        labels={'x': 'Year', 'y': 'Average Price (₹)'},
                        color=yearly_price.values,
                        color_continuous_scale='Greens')
            fig.update_layout(template="plotly_white", height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.markdown("<div class='info-section'>", unsafe_allow_html=True)
        st.markdown("### 📋 First 15 Records")
        st.dataframe(df.head(15), use_container_width=True)
        st.markdown(f"**Total Records:** {len(df)}")
        st.markdown("</div>", unsafe_allow_html=True)
    
    with tab4:
        st.markdown("### 📅 Price Trends Over Time")
        
        # Convert Date to datetime
        df_sorted = df.copy()
        df_sorted['Date'] = pd.to_datetime(df_sorted['Date'])
        df_sorted = df_sorted.sort_values('Date')
        
        # Get top regions for cleaner visualization
        top_regions = df['region'].value_counts().head(5).index
        df_top = df_sorted[df_sorted['region'].isin(top_regions)]
        
        fig = px.line(df_top, x='Date', y='AveragePrice', color='region',
                     title="Price Trends for Top 5 Regions",
                     labels={'AveragePrice': 'Average Price (₹)', 'Date': 'Date', 'region': 'Region'},
                     height=450)
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

# About Page
elif page == "ℹ️ About":
    st.markdown("""
        <div class="header-container">
            <h1>ℹ️ About This Project</h1>
            <p>Understanding the Avocado Price Prediction System</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("<div class='info-section'>", unsafe_allow_html=True)
        st.markdown("### 🎯 Project Overview")
        st.markdown("""
        This Avocado Price Predictor is an intelligent machine learning system designed to help 
        farmers, distributors, and retailers forecast avocado prices based on market conditions. 
        The system analyzes multiple market factors to provide accurate price predictions.
        
        **Purpose:**
        - Forecast avocado market prices
        - Support supply chain decisions
        - Enable data-driven pricing strategies
        - Improve market analysis accuracy
        
        **Model Type:** Decision Tree Regression
        
        **Technologies Used:**
        - Python 3.x
        - Scikit-learn
        - Pandas
        - Streamlit
        - Plotly
        """)
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='info-section'>", unsafe_allow_html=True)
        st.markdown("### 🔬 Model Information")
        st.markdown("""
        **Algorithm:** Decision Tree Regression
        
        **Features Analyzed:**
        1. **PLU Codes** - Product variations (4046, 4225, 4770)
        2. **Total Volume** - Units sold
        3. **Bag Types** - Small, Large, and XLarge bags
        4. **Type** - Conventional or Organic
        5. **Region** - Geographic location
        6. **Year** - Time period
        
        **Model Performance:**
        - R² Score: 0.7467
        - Mean Absolute Error: ₹15
        - Root Mean Square Error: ₹22
        """)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("<div class='info-section'>", unsafe_allow_html=True)
        st.markdown("### ⚙️ Features")
        
        features_list = [
            "✅ Real-time price predictions",
            "✅ R² 0.7467",
            "✅ Multiple region support",
            "✅ Type-specific analysis",
            "✅ Beautiful UI",
            "✅ Market visualizations",
            "✅ Historical analysis",
            "✅ Feature importance"
        ]
        
        for feature in features_list:
            st.markdown(feature)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("<div class='info-section'>", unsafe_allow_html=True)
    st.markdown("### 📞 Data Source")
    st.markdown("""
    **Dataset:** Kaggle Avocado Prices Dataset
    
    This comprehensive dataset includes historical pricing data for conventional and organic avocados 
    across multiple regions in the United States, spanning several years of market activity.
    """)
    st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>🥑 Avocado Price Predictor | Powered by Machine Learning | © 2024</p>
        <p style='font-size: 0.9em;'>Built with Streamlit & Decision Tree Regression</p>
    </div>
""", unsafe_allow_html=True)