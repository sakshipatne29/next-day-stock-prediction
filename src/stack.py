import numpy as np
from sklearn.linear_model import LinearRegression

def train_meta_model(base_preds, y_true):
    meta = LinearRegression()
    meta.fit(base_preds, y_true)
    return meta
