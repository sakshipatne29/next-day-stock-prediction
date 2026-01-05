import argparse
import pandas as pd
import numpy as np


def predict_next_day(models, meta_model, X_today, price_today):
    base_preds = []
    for model in models.values():
        base_preds.append(model.predict(X_today)[0])

    base_preds = np.array(base_preds).reshape(1, -1)
    r_hat = meta_model.predict(base_preds)[0]
    p_hat = price_today * (1 + r_hat)

    return r_hat, p_hat
