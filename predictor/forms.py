
from django import forms
from datetime import date


class TeslaPredictionForm(forms.Form):

    # Tesla vehicle models
    MODEL_CHOICES = [
        ('Model 3', 'Tesla Model 3'),
        ('Model S', 'Tesla Model S'),
        ('Model X', 'Tesla Model X'),
        ('Model Y', 'Tesla Model Y'),
    ]

    # Vehicle condition options
    CONDITION_CHOICES = [
        (2, 'Poor'),
        (4, 'Average'),
        (6, 'Good'),
        (8, 'Very Good'),
        (10, 'Excellent'),
    ]

    model = forms.ChoiceField(
        choices=MODEL_CHOICES,
        label="Tesla Model",
        widget=forms.Select(attrs={
            'class': 'form-select'
        })
    )

    manufacture_year = forms.IntegerField(
        min_value=2010,
        max_value=date.today().year,
        label="Manufacturing Year",
        widget=forms.NumberInput(attrs={
            'class': 'form-control',
            'placeholder': 'Enter manufacturing year'
        })
    )

    odometer_km = forms.IntegerField(
        min_value=0,
        label="Odometer (KM)",
        widget=forms.NumberInput(attrs={
            'class': 'form-control',
            'placeholder': 'Enter kilometres travelled'
        })
    )

    battery_health_pct = forms.FloatField(
        min_value=0,
        max_value=100,
        label="Battery Health (%)",
        widget=forms.NumberInput(attrs={
            'class': 'form-control',
            'placeholder': 'Enter battery health percentage',
            'step': '0.1'
        })
    )

    condition_score = forms.ChoiceField(
        choices=CONDITION_CHOICES,
        label="Vehicle Condition",
        widget=forms.Select(attrs={
            'class': 'form-select'
        })
    )

    previous_owners = forms.IntegerField(
        min_value=0,
        max_value=10,
        label="Previous Owners",
        widget=forms.NumberInput(attrs={
            'class': 'form-control',
            'placeholder': 'Enter number of previous owners'
        })
    )
