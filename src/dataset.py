"""Loading the test period and the two baselines.

The test-period design matrices are shipped with the package
(data/processed/features/test_features_T*.parquet) so that a model can be run
in a second without decoding any GRIB file.  If a window is missing, the
pipeline is called and the features are extracted from the raw data.
"""
import numpy as np
import pandas as pd

from . import config as C


def load_test_features(window, verbose=True):
    path = C.FEATURES / f"test_features_T{window}.parquet"
    if not path.exists():
        full = C.FEATURES / f"daily_features_T{window}.parquet"
        if not full.exists():
            from . import pipeline
            if verbose:
                print(f"  T={window} features not found - rebuilding from the raw GRIB files ...")
            pipeline.build_all()
        df = pd.read_parquet(full)
        df["date"] = pd.to_datetime(df["date"])
        df = df[df.split == "test"].drop(columns=["split"])
        df.to_parquet(path, index=False)
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def load_reference():
    df = pd.read_csv(C.REFERENCE / "test_reference.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def load_lags():
    path = C.REFERENCE / "test_reference_lags.csv"
    if not path.exists():                      # fall back to an in-sample shift
        df = load_reference()
        out = pd.DataFrame({"date": df["date"]})
        for c in C.TARGETS_LIST:
            out[f"{c}_lag1"] = df[c].shift(1)
        return out
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def load_climate_curve():
    df = pd.read_csv(C.REFERENCE / "climate_curve.csv")
    return df.set_index("doy")


def baseline_predictions(dates, kind):
    """kind = 'climate' or 'persistence'; returns {target: array}."""
    ref = load_reference()
    out = {}
    if kind == "climate":
        curve = load_climate_curve()
        doy = pd.DatetimeIndex(dates).dayofyear
        for c in C.TARGETS_LIST:
            out[c] = curve[c].reindex(doy).values
    else:
        lags = load_lags().set_index("date")
        idx = pd.DatetimeIndex(dates)
        for c in C.TARGETS_LIST:
            col = f"{c}_lag1"
            out[c] = lags[col].reindex(idx).values
    return out
