
import os
import json

from django.shortcuts import render
from django.conf import settings

from .forms import TeslaPredictionForm
from .services import predict_resale_price


# --------------------------------------------------
# HOME AND PREDICTION VIEW
# --------------------------------------------------

def home(request):

    if request.method == "POST":

        form = TeslaPredictionForm(request.POST)

        if form.is_valid():

            vehicle = form.cleaned_data

            try:

                # Get predicted Tesla resale price
                predicted_price = predict_resale_price(
                    vehicle
                )

                # Load model evaluation metrics
                metrics_path = os.path.join(
                    settings.BASE_DIR,
                    "ml_models",
                    "evaluation_metrics.json"
                )

                metrics = {}

                if os.path.exists(metrics_path):

                    with open(
                        metrics_path, "r"
                    ) as file:

                        metrics = json.load(file)

                context = {
                    "form": form,
                    "price": predicted_price,
                    "vehicle": vehicle,
                    "metrics": metrics,
                }

                return render(
                    request,
                    "predictor/result.html",
                    context
                )

            except (
                FileNotFoundError,
                ValueError,
                KeyError
            ) as error:

                return render(
                    request,
                    "predictor/home.html",
                    {
                        "form": form,
                        "error": str(error),
                    }
                )

    else:

        form = TeslaPredictionForm()

    return render(
        request,
        "predictor/home.html",
        {
            "form": form,
        }
    )


# --------------------------------------------------
# EVALUATION VIEW (OPTIONAL)
# --------------------------------------------------

def evaluation(request):

    metrics_path = os.path.join(
        settings.BASE_DIR,
        "ml_models",
        "evaluation_metrics.json"
    )

    metrics = {}

    if os.path.exists(metrics_path):

        with open(
            metrics_path, "r"
        ) as file:

            metrics = json.load(file)

    return render(
        request,
        "predictor/evaluation.html",
        {
            "metrics": metrics,
        }
    )
