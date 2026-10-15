from pathlib import Path

content = r"""# Stock Price Prediction Web Application Using LSTM and Django

A machine-learning web application that uses an LSTM (Long Short-Term Memory) neural network to learn from historical stock closing prices and estimate the next trading-day closing price. Django powers the web application, while Chart.js displays actual and predicted prices.

> **Disclaimer:** This project is for educational purposes only. Predictions are estimates, not financial advice or guarantees of future market performance.

## Features

- Select a supported stock from a dropdown.
- Choose a historical data period (1, 2, or 5 years).
- Retrieve historical market data using `yfinance`.
- Normalize closing prices with `MinMaxScaler`.
- Create 60-trading-day input sequences for the LSTM model.
- Train an LSTM model using TensorFlow/Keras.
- Estimate the next observation's closing price.
- Evaluate predictions with Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).
- Visualize actual and predicted test-period prices with Chart.js.
- Extendable with user authentication and prediction history.

## Technology Stack

- **Language:** Python
- **Web framework:** Django
- **Deep learning:** TensorFlow / Keras
- **Market data:** yfinance
- **Data processing:** Pandas, NumPy
- **Preprocessing and metrics:** scikit-learn
- **Frontend:** HTML, Bootstrap 5, JavaScript
- **Charts:** Chart.js
- **Database:** SQLite (Django default; prediction history requires an additional model and save operation)

## Project Structure

```text
stock_project/
├── manage.py
├── stock_project/
│   ├── __init__.py
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
└── predictor/
    ├── migrations/
    ├── templates/
    │   └── predictor/
    │       ├── home.html
    │       └── result.html
    ├── __init__.py
    ├── admin.py
    ├── apps.py
    ├── forms.py
    ├── models.py
    ├── services.py
    ├── tests.py
    ├── urls.py
    └── views.py
```

## Requirements

- Python version compatible with the installed Django and TensorFlow releases.
- Internet connection to retrieve market data and load CDN-hosted frontend libraries.
- Sufficient RAM and CPU resources to train the model.
- A supported stock ticker with enough historical data.

TensorFlow installation support varies by Python version and operating system. If installation fails, use a Python version supported by the TensorFlow release you intend to install.

## Installation and Setup

### 1. Create and enter the project

```bash
django-admin startproject stock_project
cd stock_project
python manage.py startapp predictor
```

### 2. Install dependencies

```bash
python -m pip install django tensorflow yfinance pandas numpy scikit-learn
```

The frontend uses Bootstrap and Chart.js through CDN links in the templates, so those libraries do not need to be installed with pip.

### 3. Register the app

Add `"predictor"` to `INSTALLED_APPS` in `stock_project/settings.py`.

```python
INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "predictor",
]
```

### 4. Configure project URLs

In `stock_project/urls.py`:

```python
from django.contrib import admin
from django.urls import path, include

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("predictor.urls")),
]
```

Create `predictor/urls.py`:

```python
from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("predict/", views.predict, name="predict"),
]
```

### 5. Add the application files

Create and populate the following files using the project implementation:

- `predictor/forms.py` — stock and historical-period form.
- `predictor/services.py` — download data, preprocess, train the LSTM, evaluate, and forecast.
- `predictor/views.py` — validate the form and render the home/results pages.
- `predictor/templates/predictor/home.html` — stock selection page.
- `predictor/templates/predictor/result.html` — results dashboard and Chart.js graph.

Keep Django's default template configuration so templates inside the app's `templates` folder can be discovered.

### 6. Apply database migrations and start the server

```bash
python manage.py migrate
python manage.py runserver
```

Open <http://127.0.0.1:8000/> in your browser.

## How to Use

1. Open the web application.
2. Select a stock, such as TCS, Infosys, Reliance, Apple, or Microsoft.
3. Select the historical data period.
4. Click **Train Model & Predict**.
5. Wait while historical data is retrieved and the model is trained.
6. Review the latest available closing price, estimated next price, MAE, RMSE, and actual-versus-predicted chart.

Stock ticker examples used in the form:

| Company | Ticker |
|---|---|
| Tata Consultancy Services | `TCS.NS` |
| Infosys | `INFY.NS` |
| Reliance Industries | `RELIANCE.NS` |
| HDFC Bank | `HDFCBANK.NS` |
| Apple | `AAPL` |
| Microsoft | `MSFT` |

Data availability and ticker support depend on the provider and may change.

## Machine Learning Workflow

1. **Data collection:** Download daily historical prices using `yfinance`.
2. **Feature selection:** Use the adjusted closing-price series returned by the configured download.
3. **Chronological split:** Allocate the earliest 80% of observations to training and the remaining 20% to testing.
4. **Normalization:** Fit `MinMaxScaler` on the training period and transform the series.
5. **Sequence creation:** Use the previous 60 trading-day values to predict the next value.
6. **Model training:** Train a stacked LSTM model with dropout and a dense output layer.
7. **Evaluation:** Compare test predictions with actual prices using MAE and RMSE.
8. **Forecast:** Use the latest 60 available observations to estimate the next daily observation.
9. **Visualization:** Send chart data to the Django template and render it with Chart.js.

### Model Architecture

- Input shape: `(60, 1)`
- LSTM layer: 50 units, returns sequences
- Dropout: 20%
- LSTM layer: 50 units
- Dropout: 20%
- Dense layer: 25 units with ReLU activation
- Output layer: 1 unit

The model uses the Adam optimizer and mean squared error loss. Early stopping can stop training when validation loss no longer improves.

## Evaluation Metrics

- **MAE (Mean Absolute Error):** Average absolute difference between actual and predicted prices.
- **RMSE (Root Mean Squared Error):** Square root of the average squared prediction error; larger errors have more influence.

These metrics measure forecast error, not investment profitability. Compare the LSTM with a simple baseline (for example, predicting the next close as the latest observed close) before claiming that it improves forecasting.

## Important Implementation Notes

- The current prototype trains a model during each prediction request. This may be slow and resource-intensive. For deployment, train models in a background task, save versioned model artifacts, and cache market data/results where appropriate.
- The displayed next-day estimate is not guaranteed to be accurate.
- A daily observation corresponds to a trading session, not necessarily the next calendar day.
- The basic implementation does not automatically save prediction history to SQLite. Add a Django model and save operation if that feature is required.
- The sample model uses only closing prices. Additional features such as OHLCV values or technical indicators require corresponding preprocessing and careful validation.
- Use chronological validation/backtesting and avoid fitting preprocessing steps on future test data.
- Handle provider failures, missing data, rate limits, and invalid tickers in production.
- For a public deployment, configure `DEBUG=False`, set a secure `SECRET_KEY`, configure `ALLOWED_HOSTS`, use HTTPS, and follow Django's deployment checklist.

## Troubleshooting

### No stock data downloaded

- Check your internet connection.
- Verify the ticker symbol.
- Try a different supported ticker.
- Confirm that the provider has enough history for the selected period.

### TensorFlow installation fails

- Check the Python version and operating-system compatibility for the TensorFlow release.
- Create a virtual environment and install a supported version of Python/TensorFlow.

### Prediction takes too long

- The prototype trains the model for every request.
- Reduce the training workload during development or implement model caching and background training.

### Template not found

- Confirm the path is exactly `predictor/templates/predictor/home.html` or `result.html`.
- Confirm `"predictor"` is in `INSTALLED_APPS`.
- Confirm Django's `APP_DIRS` template setting is enabled.

## Future Enhancements

- User registration, login, and logout.
- Save and display prediction history.
- Train and cache models separately from web requests.
- Add technical indicators and additional market features.
- Compare LSTM with GRU and baseline models.
- Add chronological backtesting and forecast error charts.
- Add downloadable prediction reports.
- Deploy the application to a suitable hosting service.

## License

Choose and add a license before distributing this project publicly.

## Disclaimer

This software is an educational demonstration of time-series forecasting. It does not provide financial, investment, or trading advice. Historical data and model outputs can be incomplete or inaccurate, and future market prices are uncertain.
"""