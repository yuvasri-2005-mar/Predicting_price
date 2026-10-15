
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


def predict_stock(stock, years=5):

    # 1. Download stock data
    data = yf.download(
        stock,
        period=f"{years}y",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError(
            "Stock data unavailable. Check your internet connection."
        )

    close = data["Close"]

    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    prices = close.to_numpy().reshape(-1, 1)
    dates = data.index

    window = 60

    if len(prices) < 200:
        raise ValueError(
            "Not enough historical data to train the model."
        )

    # 2. Chronological train/test split
    split = int(len(prices) * 0.80)

    scaler = MinMaxScaler()
    scaler.fit(prices[:split])

    scaled = scaler.transform(prices)

    # 3. Create sequences of 60 previous trading days
    X, y = [], []

    for i in range(window, len(scaled)):
        X.append(scaled[i - window:i, 0])
        y.append(scaled[i, 0])

    X = np.array(X).reshape(-1, window, 1)
    y = np.array(y)

    train_end = split - window

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_test = X[train_end:]
    y_test = y[train_end:]

    # 4. Build the LSTM network
    model = Sequential([
        Input(shape=(window, 1)),
        LSTM(50, return_sequences=True),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(25, activation="relu"),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mean_squared_error"
    )

    # 5. Train the model
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=32,
        validation_split=0.1,
        shuffle=False,
        callbacks=[early_stop],
        verbose=0
    )

    # 6. Predict the test period
    predicted_scaled = model.predict(X_test, verbose=0)

    predicted = scaler.inverse_transform(predicted_scaled)
    actual = scaler.inverse_transform(y_test.reshape(-1, 1))

    # 7. Calculate evaluation metrics
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    # 8. Estimate the next trading day's price
    last_window = scaled[-window:].reshape(1, window, 1)

    next_scaled = model.predict(last_window, verbose=0)

    next_price = float(
        scaler.inverse_transform(next_scaled)[0, 0]
    )

    # 9. Prepare chart data
    test_dates = dates[split:]

    chart_data = {
        "dates": [
            d.strftime("%Y-%m-%d")
            for d in test_dates
        ],
        "actual": actual.flatten().round(2).tolist(),
        "predicted": predicted.flatten().round(2).tolist(),
    }

    return {
        "stock": stock,
        "latest_price": round(float(prices[-1, 0]), 2),
        "next_price": round(next_price, 2),
        "mae": round(float(mae), 2),
        "rmse": round(float(rmse), 2),
        "chart_data": chart_data,
    }
