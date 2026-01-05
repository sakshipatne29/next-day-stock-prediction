import pandas as pd
import numpy as np


def compute_returns(df):
    df = df.copy()
    df["ret"] = df["Adj Close"].pct_change()
    return df



def add_lag_features(df, col="ret", lags=5):
    for lag in range(1, lags + 1):
        df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def add_rolling_features(df):
    df["ret_mean_5"] = df["ret"].rolling(5).mean()
    df["ret_std_5"] = df["ret"].rolling(5).std()
    df["ret_mean_20"] = df["ret"].rolling(20).mean()
    df["ret_std_20"] = df["ret"].rolling(20).std()
    return df


def build_features(df):
    df = compute_returns(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = df.dropna()
    return df
