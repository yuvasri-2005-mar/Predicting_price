
import os
import django

os.environ.setdefault(
    "DJANGO_SETTINGS_MODULE",
    "stock_project.settings"
)

django.setup()

from predictor.services import train_lstm_model

results = train_lstm_model()

print("\n====================================")
print(" TESLA LSTM MODEL EVALUATION")
print("====================================")

print(f"MAE: ₹{results['mae']:,.2f}")

print(f"RMSE: ₹{results['rmse']:,.2f}")

print(
    f"Accuracy within 10%: "
    f"{results['tolerance_accuracy']:.2f}%"
)

print(
    f"Price category accuracy: "
    f"{results['category_accuracy']:.2f}%"
)

print(f"Training epochs: {results['epochs']}")

print("\nConfusion Matrix")
print("Rows = Actual, Columns = Predicted")
print("Categories: Low, Medium, High")

for row in results["confusion_matrix"]:
    print(row)

print("\nVisualizations saved in static/plots/")

print("====================================")
