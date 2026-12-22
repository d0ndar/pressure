import glob
import numpy as np
import pandas as pd


def _clean_outliers(series, window=12, n_std=3.0):
    """Replace outliers (>n_std std from rolling mean) with rolling median.
    window=12 corresponds to ~24h on 2h data."""
    s = series.astype(float)
    mean = s.rolling(window, min_periods=3, center=True).mean()
    std = s.rolling(window, min_periods=3, center=True).std()
    med = s.rolling(window, min_periods=3, center=True).median()
    mask = (std > 0) & ((s - mean).abs() > n_std * std)
    out = s.copy()
    out[mask] = med[mask]
    return out


def load_station(path):
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df["dt"] = pd.to_datetime(df["DateTime"], errors="coerce")
    df = df.dropna(subset=["dt"]).copy()

    for src, dst in [("P_in", "input_pressure"), ("P_out", "output_pressure"), ("Tnv", "Tnv")]:
        df[dst] = pd.to_numeric(df[src].astype(str).str.replace(",", ".", regex=False), errors="coerce")

    for col in ("input_pressure", "output_pressure"):
        df[col] = _clean_outliers(df[col].reset_index(drop=True)).values

    df["station"] = df["ObjectID"].astype(int).astype(str)
    return df[["dt", "station", "input_pressure", "output_pressure", "Tnv"]]


def load_all(glob_pattern):
    files = sorted(glob.glob(glob_pattern))
    if not files:
        raise FileNotFoundError(f"Не найдено CSV: {glob_pattern}")
    dfs = []
    for f in files:
        d = load_station(f)
        print(f"  {f}: {len(d)} rows, station={d['station'].iloc[0]}")
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df = df.drop_duplicates(["station", "dt"], keep="last")
    return df.sort_values(["station", "dt"]).reset_index(drop=True)


def hourly_resample(df):
    """2h → 1h via ffill. Mark original measurement times."""
    parts = []
    for station, g in df.groupby("station"):
        g = g.set_index("dt").sort_index()
        idx = pd.date_range(g.index.min(), g.index.max(), freq="h")

        real_in = g["input_pressure"].notna().reindex(idx).fillna(False).astype(int)
        real_out = g["output_pressure"].notna().reindex(idx).fillna(False).astype(int)

        g = g.reindex(idx)
        g["input_pressure"] = g["input_pressure"].ffill()
        g["output_pressure"] = g["output_pressure"].ffill()
        g["Tnv"] = g["Tnv"].ffill()
        g["is_real_input"] = real_in.values
        g["is_real_output"] = real_out.values
        g["station"] = station

        g = g.reset_index().rename(columns={"index": "dt"})
        parts.append(g)

    return pd.concat(parts, ignore_index=True).sort_values(["station", "dt"]).reset_index(drop=True)