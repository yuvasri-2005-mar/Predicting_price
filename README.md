# Tesla Car Resale Price Prediction Using LSTM

## 1. Project Overview

The Tesla Car Resale Price Prediction System is a machine learning web application developed using Python, Django, and Long Short-Term Memory (LSTM) Neural Networks.

The application estimates the resale price of Tesla vehicles based on vehicle specifications and historical comparable listings.

The predicted resale price is displayed in Indian Rupees (INR).

The project also includes model evaluation metrics and graphical visualizations to understand prediction performance.

## 2. Project Objectives

- Develop a Django-based Tesla resale price prediction application.
- Implement an LSTM Neural Network.
- Process vehicle datasets using Pandas and NumPy.
- Predict estimated resale prices in INR.
- Evaluate model performance using MAE and RMSE.
- Calculate tolerance-based prediction accuracy.
- Generate a price-category confusion matrix.
- Visualize actual versus predicted prices.
- Display model training and prediction error graphs.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Django | Web application framework |
| TensorFlow / Keras | LSTM model development |
| NumPy | Numerical calculations |
| Pandas | Dataset processing |
| Matplotlib | Data visualization |
| HTML | Web page structure |
| CSS | Web page styling |
| Bootstrap 5 | Responsive user interface |
| SQLite | Django default database |

## 4. Project Structure

```text
stock_project/
│
├── dataset/
│   └── tesla_resale_sample.csv
│
├── ml_models/
│   ├── tesla_resale_lstm.keras
│   ├── feature_scaler.json
│   └── target_scaler.json
│
├── static/
│   └── plots/
│       ├── actual_vs_predicted.png
│       ├── error_distribution.png
│       ├── training_loss.png
│       └── confusion_matrix.png
│
├── predictor/
│   ├── migrations/
│   ├── templates/
│   │   └── predictor/
│   │       ├── base.html
│   │       ├── home.html
│   │       ├── result.html
│   │       └── evaluation.html
│   │
│   ├── __init__.py
│   ├── admin.py
│   ├── apps.py
│   ├── forms.py
│   ├── models.py
│   ├── services.py
│   ├── tests.py
│   ├── urls.py
│   └── views.py
│
├── stock_project/
│   ├── __init__.py
│   ├── asgi.py
│   ├── settings.py
│   ├── urls.py
│   ├── wsgi.py
│
├── db.sqlite3
├── manage.py
├── train_model.py
├── requirements.txt
└── README.md
```

Generated model and visualization files appear after successful model training.

## 5. Dataset Description

Dataset file: `tesla_resale_sample.csv`

### Dataset attributes

| Column | Description |
|---|---|
| vehicle_id | Unique vehicle identifier |
| listing_date | Vehicle listing date |
| model | Tesla model |
| manufacture_year | Manufacturing year |
| odometer_km | Distance travelled |
| battery_health_pct | Battery health percentage |
| condition_score | Vehicle condition score |
| previous_owners | Number of previous owners |
| price_inr | Resale price in INR |

### Tesla models included

- Model 3
- Model S
- Model X
- Model Y

**Dataset limitation:** The supplied sample dataset contains synthetic records created for educational purposes. It does not represent verified resale transactions.

## 6. Installation Requirements

Install Python and the required dependencies.

Run:

```bash
python -m pip install -r requirements.txt
```

The project requires:

- Django
- NumPy
- Pandas
- TensorFlow
- Matplotlib

TensorFlow compatibility depends on the installed Python version and operating system.

## 7. How to Run the Project

### Step 1: Open the project

Open the existing `stock_project` folder in Visual Studio Code.

### Step 2: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 3: Prepare the dataset

Place the dataset in:

```text
dataset/tesla_resale_sample.csv
```

### Step 4: Train the LSTM model

```bash
python train_model.py
```

The training process generates:

- `tesla_resale_lstm.keras`
- `feature_scaler.json`
- `target_scaler.json`

It also generates evaluation graphs inside `static/plots/`.

### Step 5: Check Django configuration

```bash
python manage.py check
```

### Step 6: Apply migrations

```bash
python manage.py migrate
```

### Step 7: Start the development server

```bash
python manage.py runserver
```

### Step 8: Open the application

Prediction page:

```text
http://127.0.0.1:8000/
```

Evaluation page:

```text
http://127.0.0.1:8000/evaluation/
```

## 8. Working Process

1. User opens the Tesla resale prediction application.
2. User selects a Tesla model.
3. User enters manufacturing year.
4. User enters odometer reading.
5. User enters battery health percentage.
6. User selects vehicle condition.
7. User enters previous owner count.
8. Django validates the submitted information.
9. The application prepares numerical input features.
10. The trained LSTM model processes the input sequence.
11. The model predicts the estimated resale price.
12. The predicted price is displayed in INR.

## 9. LSTM Neural Network Architecture

The project uses the following architecture:

```text
Input Layer (12 Time Steps, 9 Features)
             |
             v
       LSTM (64 Units)
             |
             v
        Dropout (0.2)
             |
             v
       LSTM (32 Units)
             |
             v
        Dropout (0.2)
             |
             v
       Dense (16 Units)
             |
             v
        Output (1 Unit)
             |
             v
    Predicted Resale Price
```

### Model configuration

| Parameter | Value |
|---|---|
| Algorithm | LSTM Neural Network |
| Optimizer | Adam |
| Loss Function | Mean Squared Error |
|