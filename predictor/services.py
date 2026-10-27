
import os
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from django.conf import settings

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = settings.BASE_DIR

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "tesla_resale_sample.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "ml_models")

MODEL_PATH = os.path.join(
    MODEL_DIR, "tesla_resale_lstm.keras"
)

FEATURE_SCALER_PATH = os.path.join(
    MODEL_DIR, "feature_scaler.json"
)

TARGET_SCALER_PATH = os.path.join(
    MODEL_DIR, "target_scaler.json"
)

METRICS_PATH = os.path.join(
    MODEL_DIR, "evaluation_metrics.json"
)

PLOT_DIR = os.path.join(
    BASE_DIR, "static", "plots"
)

LOOKBACK = 12

FEATURES = [
    "manufacture_year",
    "odometer_km",
    "battery_health_pct",
    "condition_score",
    "previous_owners",
    "model_3",
    "model_s",
    "model_x",
    "model_y",
]

TARGET = "price_inr"

MODEL_NAMES = ["Model 3", "Model S", "Model X", "Model Y"]


# --------------------------------------------------
# CUSTOM MIN-MAX SCALER
# Does not require scikit-learn
# --------------------------------------------------

class NumpyMinMaxScaler:

    def __init__(self):
        self.minimum = None
        self.maximum = None

    def fit(self, data):
        data = np.asarray(data, dtype=float)

        self.minimum = np.min(data, axis=0)
        self.maximum = np.max(data, axis=0)

        return self

    def transform(self, data):
        data = np.asarray(data, dtype=float)

        difference = self.maximum - self.minimum
        difference = np.where(difference == 0, 1, difference)

        return (data - self.minimum) / difference

    def inverse_transform(self, data):
        data = np.asarray(data, dtype=float)

        difference = self.maximum - self.minimum

        return data * difference + self.minimum

    def save(self, path):
        scaler_data = {
            "minimum": self.minimum.tolist(),
            "maximum": self.maximum.tolist(),
        }

        with open(path, "w") as file:
            json.dump(scaler_data, file, indent=4)

    def load(self, path):
        with open(path, "r") as file:
            scaler_data = json.load(file)

        self.minimum = np.array(
            scaler_data["minimum"], dtype=float
        )

        self.maximum = np.array(
            scaler_data["maximum"], dtype=float
        )

        return self


# --------------------------------------------------
# PREPARE DATASET
# --------------------------------------------------

def prepare_dataset():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "listing_date",
        "model",
        "manufacture_year",
        "odometer_km",
        "battery_health_pct",
        "condition_score",
        "previous_owners",
        "price_inr",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    df["listing_date"] = pd.to_datetime(
        df["listing_date"], errors="coerce"
    )

    numeric_columns = [
        "manufacture_year",
        "odometer_km",
        "battery_health_pct",
        "condition_score",
        "previous_owners",
        "price_inr",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df["model"] = df["model"].astype(str).str.strip()

    df = df.dropna(
        subset=required_columns
    )

    df = df[
        df["model"].isin(MODEL_NAMES)
    ].copy()

    if len(df) <= LOOKBACK:
        raise ValueError(
            "Not enough valid records in the dataset."
        )

    df = df.sort_values("listing_date").reset_index(drop=True)

    # One-hot encoding of Tesla models
    df["model_3"] = (
        df["model"] == "Model 3"
    ).astype(int)

    df["model_s"] = (
        df["model"] == "Model S"
    ).astype(int)

    df["model_x"] = (
        df["model"] == "Model X"
    ).astype(int)

    df["model_y"] = (
        df["model"] == "Model Y"
    ).astype(int)

    return df


# --------------------------------------------------
# CREATE LSTM SEQUENCES
# --------------------------------------------------



def create_sequences(df):

    X = []
    y = []
    groups = []

    for model_name in MODEL_NAMES:

        model_df = df[
            df["model"] == model_name
        ].sort_values("listing_date")

        feature_values = model_df[FEATURES].values
        target_values = model_df[TARGET].values

        for i in range(LOOKBACK - 1, len(model_df)):

            # Include the target vehicle in the sequence
            X.append(
                feature_values[i - LOOKBACK + 1:i + 1]
            )

            # Predict the price of the last vehicle
            y.append(target_values[i])

            groups.append(model_name)

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float).reshape(-1, 1)
    groups = np.array(groups)

    if len(X) < 10:
        raise ValueError(
            "Not enough sequences to train the model."
        )

    return X, y, groups


# --------------------------------------------------
# CREATE PRICE CATEGORY CONFUSION MATRIX
# --------------------------------------------------

def create_confusion_matrix(actual, predicted, boundaries):

    actual_categories = np.digitize(
        actual.flatten(), boundaries
    )

    predicted_categories = np.digitize(
        predicted.flatten(), boundaries
    )

    matrix = np.zeros((3, 3), dtype=int)

    for actual_value, predicted_value in zip(
        actual_categories, predicted_categories
    ):

        matrix[actual_value, predicted_value] += 1

    return matrix


# --------------------------------------------------
# CREATE VISUALIZATION GRAPHS
# --------------------------------------------------

def save_evaluation_plots(
    actual,
    predicted,
    history,
    confusion_matrix
):

    os.makedirs(PLOT_DIR, exist_ok=True)

    # 1. Actual vs Predicted
    plt.figure(figsize=(8, 5))

    plt.scatter(
        actual, predicted, alpha=0.7
    )

    minimum = min(
        np.min(actual), np.min(predicted)
    )

    maximum = max(
        np.max(actual), np.max(predicted)
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.xlabel("Actual Price (INR)")
    plt.ylabel("Predicted Price (INR)")
    plt.title("Actual vs Predicted Tesla Resale Price")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR, "actual_vs_predicted.png"
        )
    )

    plt.close()

    # 2. Error Distribution
    errors = actual.flatten() - predicted.flatten()

    plt.figure(figsize=(8, 5))

    plt.hist(errors, bins=20)

    plt.xlabel("Prediction Error (INR)")
    plt.ylabel("Frequency")
    plt.title("Prediction Error Distribution")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR, "error_distribution.png"
        )
    )

    plt.close()

    # 3. Training Loss
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    if "val_loss" in history.history:
        plt.plot(
            history.history["val_loss"],
            label="Validation Loss"
        )

    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title("LSTM Training and Validation Loss")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR, "training_loss.png"
        )
    )

    plt.close()

    # 4. Confusion Matrix
    plt.figure(figsize=(6, 5))

    plt.imshow(confusion_matrix)

    plt.colorbar()

    plt.xticks(
        [0, 1, 2],
        ["Low", "Medium", "High"]
    )

    plt.yticks(
        [0, 1, 2],
        ["Low", "Medium", "High"]
    )

    plt.xlabel("Predicted Category")
    plt.ylabel("Actual Category")
    plt.title("Price Category Confusion Matrix")

    for i in range(3):
        for j in range(3):

            plt.text(
                j, i,
                str(confusion_matrix[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR, "confusion_matrix.png"
        )
    )

    plt.close()


# --------------------------------------------------
# TRAIN LSTM MODEL AND EVALUATE
# --------------------------------------------------


def train_lstm_model():

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    print("Loading Tesla dataset...")

    df = prepare_dataset()

    X, y, groups = create_sequences(df)

    # Split each Tesla model separately
    train_indices = []
    test_indices = []

    for model_name in MODEL_NAMES:

        indices = np.where(groups == model_name)[0]

        split_index = int(len(indices) * 0.8)

        if split_index <= 1 or split_index >= len(indices):
            raise ValueError(
                f"Not enough records for {model_name}"
            )

        train_indices.extend(indices[:split_index])
        test_indices.extend(indices[split_index:])

    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    # Shuffle training data before validation split
    rng = np.random.default_rng(42)

    permutation = rng.permutation(len(X_train))

    X_train = X_train[permutation]
    y_train = y_train[permutation]

    # Feature scaling
    feature_scaler = NumpyMinMaxScaler()

    feature_scaler.fit(
        X_train.reshape(-1, len(FEATURES))
    )

    X_train_scaled = feature_scaler.transform(
        X_train.reshape(-1, len(FEATURES))
    ).reshape(X_train.shape)

    X_test_scaled = feature_scaler.transform(
        X_test.reshape(-1, len(FEATURES))
    ).reshape(X_test.shape)

    # Target scaling
    target_scaler = NumpyMinMaxScaler()

    target_scaler.fit(y_train)

    y_train_scaled = target_scaler.transform(y_train)

    # LSTM architecture
    model = Sequential([
        Input(shape=(LOOKBACK, len(FEATURES))),

        LSTM(64, return_sequences=True),
        Dropout(0.2),

        LSTM(32),
        Dropout(0.2),

        Dense(16, activation="relu"),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mae"]
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    print("Training LSTM model...")

    history = model.fit(
        X_train_scaled,
        y_train_scaled,
        epochs=100,
        batch_size=16,
        validation_split=0.2,
        callbacks=[early_stopping],
        verbose=1,
        shuffle=True
    )

    # Test prediction
    predictions_scaled = model.predict(
        X_test_scaled,
        verbose=0
    )

    predictions = target_scaler.inverse_transform(
        predictions_scaled
    ).flatten()

    actual = y_test.flatten()

    # MAE
    mae = float(
        np.mean(np.abs(actual - predictions))
    )

    # RMSE
    rmse = float(
        np.sqrt(np.mean((actual - predictions) ** 2))
    )

    # Accuracy within 10%
    percentage_errors = (
        np.abs(actual - predictions)
        / np.maximum(np.abs(actual), 1)
    ) * 100

    tolerance_accuracy = float(
        np.mean(percentage_errors <= 10) * 100
    )

    # Confusion matrix: Low, Medium, High
    boundaries = np.quantile(
        actual, [1 / 3, 2 / 3]
    )

    confusion_matrix = create_confusion_matrix(
        actual,
        predictions,
        boundaries
    )

    category_accuracy = float(
        np.trace(confusion_matrix)
        / max(np.sum(confusion_matrix), 1)
        * 100
    )

    # Save trained model
    model.save(MODEL_PATH)

    feature_scaler.save(FEATURE_SCALER_PATH)
    target_scaler.save(TARGET_SCALER_PATH)

    # Generate visualizations
    save_evaluation_plots(
        actual,
        predictions,
        history,
        confusion_matrix
    )

    # Save metrics
    metrics = {
        "mae": mae,
        "rmse": rmse,
        "tolerance_accuracy": tolerance_accuracy,
        "category_accuracy": category_accuracy,
        "confusion_matrix": confusion_matrix.tolist(),
        "epochs": len(history.history["loss"]),
        "test_samples": len(actual),
    }

    with open(METRICS_PATH, "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nLSTM Training Completed")
    print("-----------------------")
    print(f"MAE: ₹{mae:,.2f}")
    print(f"RMSE: ₹{rmse:,.2f}")
    print(f"Accuracy within 10%: {tolerance_accuracy:.2f}%")
    print(f"Category Accuracy: {category_accuracy:.2f}%")
    print("Confusion Matrix:")
    print(confusion_matrix)

    return metrics


# --------------------------------------------------
# PREDICT TESLA RESALE PRICE
# --------------------------------------------------

def predict_resale_price(vehicle):

    required_files = [
        MODEL_PATH,
        FEATURE_SCALER_PATH,
        TARGET_SCALER_PATH,
    ]

    for path in required_files:

        if not os.path.exists(path):
            raise FileNotFoundError(
                "Model files are missing. "
                "Run python train_model.py first."
            )

    # Read historical dataset
    df = prepare_dataset()

    selected_model = vehicle["model"]

    model_df = df[
        df["model"] == selected_model
    ].sort_values("listing_date")

    if len(model_df) < LOOKBACK - 1:
        raise ValueError(
            "Not enough historical records for this Tesla model."
        )

    # Prepare user input
    model_3 = int(selected_model == "Model 3")
    model_s = int(selected_model == "Model S")
    model_x = int(selected_model == "Model X")
    model_y = int(selected_model == "Model Y")

    user_row = {
        "manufacture_year": float(
            vehicle["manufacture_year"]
        ),
        "odometer_km": float(
            vehicle["odometer_km"]
        ),
        "battery_health_pct": float(
            vehicle["battery_health_pct"]
        ),
        "condition_score": float(
            vehicle["condition_score"]
        ),
        "previous_owners": float(
            vehicle["previous_owners"]
        ),
        "model_3": model_3,
        "model_s": model_s,
        "model_x": model_x,
        "model_y": model_y,
    }

    # Last 11 historical records + new vehicle
    historical_rows = model_df[FEATURES].tail(
        LOOKBACK - 1
    ).values

    input_row = np.array(
        [user_row[column] for column in FEATURES],
        dtype=float
    )

    sequence = np.vstack([
        historical_rows,
        input_row
    ])

    sequence = sequence.reshape(
        1, LOOKBACK, len(FEATURES)
    )

    # Load scalers
    feature_scaler = NumpyMinMaxScaler().load(
        FEATURE_SCALER_PATH
    )

    target_scaler = NumpyMinMaxScaler().load(
        TARGET_SCALER_PATH
    )

    # Scale input
    scaled_sequence = feature_scaler.transform(
        sequence.reshape(-1, len(FEATURES))
    ).reshape(sequence.shape)

    # Load trained model
    model = load_model(MODEL_PATH)

    # Predict
    prediction_scaled = model.predict(
        scaled_sequence, verbose=0
    )

    predicted_price = target_scaler.inverse_transform(
        prediction_scaled
    )[0][0]

    # Ensure non-negative output
    predicted_price = max(0, float(predicted_price))

    return round(predicted_price, 2)
