import pandas as pd


def load_sector_returns(sector_df):
    sector_df = sector_df.copy()
    sector_df["ret_sec"] = sector_df["Adj Close"].pct_change()
    return sector_df[["Date", "ret_sec"]]
