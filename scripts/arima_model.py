import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt

def arima_forecast(series, order=(5,1,0), train_ratio=0.8):
    size = int(len(series) * train_ratio)
    train, test = series[:size], series[size:]

    model = ARIMA(train, order=order)
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=len(test))

    mae = mean_absolute_error(test, forecast)
    rmse = np.sqrt(mean_squared_error(test, forecast))

    plt.figure(figsize=(10,4))
    plt.plot(test.index, test, label="Actual")
    plt.plot(test.index, forecast, label="Forecast")
    plt.title("ARIMA Forecast vs Actual")
    plt.legend()
    plt.show()

    return {"forecast": forecast, "test": test, "MAE": mae, "RMSE": rmse}

if __name__ == "__main__":
    df = pd.read_csv("../data/TSLA.csv", parse_dates=["Date"], index_col="Date")
    arima_forecast(df["Adj Close"])
