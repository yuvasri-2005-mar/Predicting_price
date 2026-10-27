from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),

    path(
        "evaluation/",
        views.evaluation,
        name="evaluation"
    ),
]