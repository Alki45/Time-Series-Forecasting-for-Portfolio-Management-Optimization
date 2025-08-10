import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

def prepare_lstm_data(series, look_back=60):
    X, y = [], []
    for i in range(len(series)-look_back):
        X.append(series[i:i+look_back])
        y.append(series[i+look_back])
    return np.array(X), np.array(y)

def lstm_forecast(series, epochs=5, batch_size=32):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.values.reshape(-1,1))

    X, y = prepare_lstm_data(scaled)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(50, return_sequences=True, input_shape=(X.shape[1],1)),
        tf.keras.layers.LSTM(50),
        tf.keras.layers.Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)

    preds = model.predict(X)
    rmse = np.sqrt(mean_squared_error(y, preds))

    plt.figure(figsize=(10,4))
    plt.plot(y, label="Actual")
    plt.plot(preds, label="Predicted")
    plt.title("LSTM Forecast")
    plt.legend()
    plt.show()

    return {"model": model, "rmse": rmse}

if __name__ == "__main__":
    import pandas as pd
    df = pd.read_csv("../data/TSLA.csv", parse_dates=["Date"], index_col="Date")["Adj Close"]
    lstm_forecast(df)
