# 🥑 Avocado Price Predictor

A beautiful, professional machine learning web application for predicting avocado prices using a Decision Tree Regression model.

## 🎨 Features

### Homepage
- Overview of market statistics
- Average and peak pricing information
- Quick start guide
- Key project information

### Price Prediction Page
- Interactive form for market conditions
- Real-time price prediction with range estimates
- Instant price forecast
- Detailed input analysis
- Visual price range gauge

### Model Performance Dashboard
- Model accuracy metrics (R² 0.7467)
- Mean Absolute Error and RMSE
- Feature importance visualization
- Price distribution charts
- Interactive performance analytics

### Market Analysis
- Comprehensive dataset statistics
- Price and volume distributions
- Price analysis by avocado type
- Yearly price trends
- Regional price comparisons
- Time series trends visualization

### About Section
- Project overview and purpose
- Model specifications
- Technology stack
- Feature descriptions
- Data source information

## 📋 Project Structure

```
decision tree regression/
├── app.py                          # Main Streamlit application
├── decision_tree_model.pkl         # Trained regression model
├── avocado.csv                     # Training dataset
├── main.ipynb                      # Model development notebook
├── requirements.txt                # Project dependencies
└── README.md                       # This file
```

## 🚀 Getting Started

### Prerequisites
- Python 3.7 or higher
- pip (Python package manager)

### Installation

1. **Navigate to the project directory:**
```bash
cd "c:\Users\Sree Charan\OneDrive\Desktop\Jupyter\decision tree regression"
```

2. **Install required packages:**
```bash
pip install -r requirements.txt
```

### Running the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## 📊 Model Information

### Algorithm
- **Type:** Decision Tree Regression
- **R² Score:** 0.7467
- **MAE:** ₹15
- **RMSE:** ₹22

### Features Used
1. **PLU Codes** - Product variations (4046, 4225, 4770)
2. **Total Volume** - Units sold
3. **Bag Types** - Small, Large, XLarge quantities
4. **Type** - Conventional or Organic
5. **Region** - Geographic location
6. **Year** - Time period

### Target Variable
- **Average Price** - Price per unit in dollars

## 🎯 How to Make a Prediction

1. Go to the **Price Prediction** page
2. Enter market information:
   - Total volume
   - PLU code volumes
   - Bag distribution
   - Avocado type
   - Region
   - Year
3. Click the **Predict Avocado Price** button
4. View the instant price forecast
5. Analyze the price range estimate

## 🎨 UI/UX Features

- **Modern Design:** Brown and green theme (avocado inspired)
- **Responsive Layout:** Works on desktop and tablet
- **Interactive Charts:** Plotly visualizations with hover details
- **Real-time Predictions:** Instant price forecasts
- **Dark Mode Compatible:** Streamlit native dark mode support
- **Mobile Friendly:** Responsive design for all screen sizes

## 📈 Data Insights

The application provides comprehensive market analysis including:
- Price distribution across regions
- Volume trends by product type
- Yearly price movements
- Top region performance
- Conventional vs. Organic pricing comparison
- Historical market patterns

## 🔒 Disclaimer

This system is designed as a **price forecasting tool** for market analysis and decision support. 
Actual market prices may vary based on many factors not captured in this model.

## 🛠️ Dependencies

All dependencies are listed in `requirements.txt`:
- **streamlit** - Web application framework
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning library
- **matplotlib** - Data visualization
- **seaborn** - Statistical data visualization
- **plotly** - Interactive visualization library

## 📝 Model Training

For details on model development and training, see `main.ipynb`

## 🤝 Support

For issues or questions regarding the application, contact your system administrator.

## 📄 License

This project is for educational and business use purposes.

---

**Built with ❤️ using Streamlit and Machine Learning**

*Avocado Price Predictor | © 2024 | Powered by Decision Tree Regression*
