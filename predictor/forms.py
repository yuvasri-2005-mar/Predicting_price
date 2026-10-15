
from django import forms


class StockPredictionForm(forms.Form):

    STOCK_CHOICES = [
        ("TCS.NS", "TCS"),
        ("INFY.NS", "Infosys"),
        ("RELIANCE.NS", "Reliance Industries"),
        ("HDFCBANK.NS", "HDFC Bank"),
        ("AAPL", "Apple"),
        ("MSFT", "Microsoft"),
    ]

    stock = forms.ChoiceField(
        choices=STOCK_CHOICES,
        label="Select Stock"
    )

    years = forms.ChoiceField(
        choices=[
            (1, "1 Year"),
            (2, "2 Years"),
            (5, "5 Years"),
        ],
        initial=5,
        label="Historical Data"
    )
