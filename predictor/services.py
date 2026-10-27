
import numpy as np
import pandas as pd
import yfinance as yf
import tensorflow as tf

from datetime import datetime


# ==========================================
# 1. CUSTOM MIN MAX SCALER USING NUMPY
# ==========================================

class NumpyMinMaxScaler:

    def fit(self, data):
        self.minimum = np.min(data, axis=0)
        self.maximum = np.max(data, axis=0)

        self.range = self.maximum - self.minimum

        # Avoid division by zero
        self.range = np.where(self.range == 0, 1, self.range)

        return self

    def transform(self, data):
        return (data - self.minimum) / self.range

    def fit_transform(self, data):
        self.fit(data)
        return self.transform(data)

    def inverse_transform(self, data):
        return (data * self.range) + self.minimum


# ==========================================
# 2. CREATE LSTM MODEL
# ==========================================

def create_lstm_model():

    model = tf.keras.Sequential([

        tf.keras.layers.Input(shape=(60, 1)),

        tf.keras.layers.LSTM(
            50,
            return_sequences=True
        ),

        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.LSTM(
            50,
            return_sequences=False
        ),

        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(
            25,
            activation="relu"
        ),

        tf.keras.layers.Dense(1)

    ])

    model.compile(
        optimizer="adam",
        loss="mean_squared_error"
    )

    return model


# ==========================================
# 3. CREATE TIME SERIES SEQUENCES
# ==========================================

def create_sequences(data, lookback=60):

    X = []
    y = []

    for i in range(lookback, len(data)):

        X.append(data[i - lookback:i, 0])
        y.append(data[i, 0])

    X = np.array(X)
    y = np.array(y)

    X = X.reshape(
        X.shape[0],
        X.shape[1],
        1
    )

    return X, y


# ==========================================
# 4. STOCK PRICE PREDICTION
# ==========================================

def predict_stock(stock, years=5):

    lookback = 60

    # --------------------------------------
    # Download historical stock data
    # --------------------------------------

    data = yf.download(
        stock,
        period=f"{years}y",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError(
            "No stock data found. Check the stock symbol."
        )

    # Handle possible MultiIndex columns from yfinance
    if isinstance(data.columns, pd.MultiIndex):

        close_data = data["Close"]

        if isinstance(close_data, pd.DataFrame):
            close_data = close_data.iloc[:, 0]

    else:
        close_data = data["Close"]

    close_data = close_data.dropna()

    prices = close_data.to_numpy(dtype=np.float64).reshape(-1, 1)

    dates = close_data.index

    if len(prices) <= lookback + 20:
        raise ValueError(
            "Not enough historical data to train the LSTM model."
        )

    # --------------------------------------
    # Chronological train-test split
    # --------------------------------------

    split_index = int(len(prices) * 0.80)

    train_data = prices[:split_index]

    if len(train_data) <= lookback:
        raise ValueError(
            "Not enough training data."
        )

    # --------------------------------------
    # Scale data using training data only
    # --------------------------------------

    scaler = NumpyMinMaxScaler()

    train_scaled = scaler.fit_transform(train_data)

    all_scaled = scaler.transform(prices)

    # --------------------------------------
    # Create training sequences
    # --------------------------------------

    X_train, y_train = create_sequences(
        train_scaled,
        lookback
    )

    # --------------------------------------
    # Create testing sequences
    # Include previous 60 days for test input
    # --------------------------------------

    test_data = all_scaled[split_index - lookback:]

    X_test, y_test = create_sequences(
        test_data,
        lookback
    )

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError(
            "Unable to create training or testing sequences."
        )

    # --------------------------------------
    # Build LSTM model
    # --------------------------------------

    model = create_lstm_model()

    # --------------------------------------
    # Early stopping
    # --------------------------------------

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    # --------------------------------------
    # Train model
    # --------------------------------------

    model.fit(
        X_train,
        y_train,
        epochs=30,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stopping],
        shuffle=False,
        verbose=0
    )

    # --------------------------------------
    # Predict test data
    # --------------------------------------

    test_predictions = model.predict(
        X_test,
        verbose=0
    )

    # Convert predictions to original prices
    predicted_prices = scaler.inverse_transform(
        test_predictions
    )

    actual_prices = scaler.inverse_transform(
        y_test.reshape(-1, 1)
    )

    # --------------------------------------
    # Calculate MAE and RMSE
    # --------------------------------------

    mae = np.mean(
        np.abs(actual_prices - predicted_prices)
    )

    rmse = np.sqrt(
        np.mean(
            (actual_prices - predicted_prices) ** 2
        )
    )

    # --------------------------------------
    # Predict next trading observation
    # --------------------------------------

    last_60_days = all_scaled[-lookback:]

    next_input = last_60_days.reshape(
        1,
        lookback,
        1
    )

    next_scaled_prediction = model.predict(
        next_input,
        verbose=0
    )

    next_prediction = scaler.inverse_transform(
        next_scaled_prediction
    )[0][0]

    # --------------------------------------
    # Current stock price
    # --------------------------------------

    current_price = float(prices[-1][0])

    # --------------------------------------
    # Prepare chart data
    # --------------------------------------

    test_dates = dates[split_index:]

    chart_dates = [
        date.strftime("%Y-%m-%d")
        for date in test_dates
    ]

    actual_chart = [
        round(float(value), 2)
        for value in actual_prices.flatten()
    ]

    predicted_chart = [
        round(float(value), 2)
        for value in predicted_prices.flatten()
    ]

    # --------------------------------------
    # Return results to Django view
    # --------------------------------------

    return {

        "stock": stock.upper(),

        "current_price": round(current_price, 2),

        "predicted_price": round(
            float(next_prediction), 2
        ),

        "mae": round(float(mae), 4),

        "rmse": round(float(rmse), 4),

        "dates": chart_dates,

        "actual_prices": actual_chart,

        "predicted_prices": predicted_chart,

        "chart_dates": chart_dates,

        "chart_actual": actual_chart,

        "chart_predicted": predicted_chart,

        "years": years,

        "total_records": len(prices)

    }
