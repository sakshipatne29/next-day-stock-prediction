import pandas as pd
from src.models import get_models


def train_models(X_train, y_train):
    models = get_models()
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
    return fitted
