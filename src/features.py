import numpy as np
import pandas as pd

TARGETS = ["input_pressure", "output_pressure"]
LAGS = [1, 2, 3, 24]
ROLLS = [3, 6, 12]
EXOG = ["Tnv"]


def build_features(hourly):
    parts = []
    for station, g in hourly.groupby("station"):
        g = g.sort_values("dt").copy()

        for tgt in TARGETS:
            for lag in LAGS:
                g[f"{tgt}_lag{lag}"] = g[tgt].shift(lag)
            for win in ROLLS:
                g[f"{tgt}_roll{win}"] = g[tgt].shift(1).rolling(win, min_periods=1).mean()

        g["hour"] = g["dt"].dt.hour
        g["dow"] = g["dt"].dt.dayofweek
        g["month"] = g["dt"].dt.month
        g["is_weekend"] = (g["dow"] >= 5).astype(int)
        parts.append(g)

    tab = pd.concat(parts, ignore_index=True)

    feat_cols = ["hour", "dow", "month", "is_weekend", "station"]
    for tgt in TARGETS:
        feat_cols += [f"{tgt}_lag{l}" for l in LAGS]
        feat_cols += [f"{tgt}_roll{w}" for w in ROLLS]
    feat_cols += [c for c in EXOG if c in tab.columns]

    tab = tab.dropna(subset=TARGETS + feat_cols).reset_index(drop=True)
    return tab, feat_cols


def make_feature_row(hist, target_dt, station):
    """One feature vector for a single (station, target_dt) using history."""
    row = {
        "dt": target_dt,
        "station": station,
        "hour": target_dt.hour,
        "dow": target_dt.dayofweek,
        "month": target_dt.month,
        "is_weekend": int(target_dt.dayofweek >= 5),
    }
    for tgt in TARGETS:
        vals = hist[tgt].dropna().astype(float).values
        for lag in LAGS:
            if len(vals) >= lag:
                row[f"{tgt}_lag{lag}"] = float(vals[-lag])
            elif len(vals) >= 1:
                row[f"{tgt}_lag{lag}"] = float(vals[-1])
            else:
                row[f"{tgt}_lag{lag}"] = 0.0
        for win in ROLLS:
            row[f"{tgt}_roll{win}"] = float(np.mean(vals[-win:])) if len(vals) else 0.0

    tnv_vals = hist["Tnv"].dropna().astype(float).values
    row["Tnv"] = float(tnv_vals[-1]) if len(tnv_vals) else 0.0
    return row