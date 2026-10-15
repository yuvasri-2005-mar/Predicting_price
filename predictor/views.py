
from django.shortcuts import render

from .forms import StockPredictionForm
from .services import predict_stock


def home(request):
    form = StockPredictionForm()
    return render(
        request,
        "predictor/home.html",
        {"form": form}
    )


def predict(request):
    if request.method != "POST":
        return render(
            request,
            "predictor/home.html",
            {"form": StockPredictionForm()}
        )

    form = StockPredictionForm(request.POST)

    if not form.is_valid():
        return render(
            request,
            "predictor/home.html",
            {"form": form}
        )

    stock = form.cleaned_data["stock"]
    years = int(form.cleaned_data["years"])

    try:
        result = predict_stock(stock, years)

        return render(
            request,
            "predictor/result.html",
            result
        )

    except Exception as error:
        return render(
            request,
            "predictor/home.html",
            {
                "form": form,
                "error": str(error)
            }
        )
