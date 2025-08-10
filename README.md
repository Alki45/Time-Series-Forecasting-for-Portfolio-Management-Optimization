# Time-Series-Forecasting-for-Portfolio-Management-Optimization



## Overview
This project is part of the **10 Academy AI Mastery - Week 11 Challenge**.  
We aim to use time series forecasting models to analyze and predict financial trends for **Guide Me in Finance (GMF) Investments**.  
Our focus assets are:
- **TSLA** – High-growth, high-volatility stock
- **BND** – Stable bond ETF
- **SPY** – Broad U.S. market ETF

## Business Goal
Enhance portfolio management through predictive modeling and optimize asset allocation by:
- Forecasting future stock prices and volatility
- Applying Modern Portfolio Theory (MPT) for optimal portfolio selection
- Simulating performance via backtesting

## Tasks Implemented
### **Task 1 – Data Preprocessing & EDA**
- Data fetching via `yfinance`
- Cleaning missing values
- Feature engineering (daily returns, rolling volatility)
- Exploratory Data Analysis with visualizations
- Stationarity testing with Augmented Dickey-Fuller

### **Task 2 – Time Series Forecasting**
- **ARIMA/SARIMA** model for classical forecasting
- **LSTM** deep learning model for sequential prediction
- Chronological train-test split
- Model comparison using MAE, RMSE, MAPE

## Technologies
- Python 3.x
- yfinance
- pandas, numpy
- matplotlib, seaborn, plotly
- statsmodels, pmdarima
- tensorflow / keras
- scikit-learn

## File Structure
