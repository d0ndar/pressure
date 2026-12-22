import json
import os
import argparse
import time

import pandas as pd
import yaml
import lightgbm as lgb

from src.features import make_feature_row, TARGETS


def forecast_station(station, hist, models, meta, start, horizon):
    """
    Direct multi-horizon forecast.
    Features computed from history before `start` (frozen);
    no recursive chaining between horizons.
    """
    results = []
    h = hist.copy()

    for i in range(horizon):
        target_dt = start + pd.Timedelta(hours=i)
        row = make_feature_row(h, target_dt, station)

        X = pd.DataFrame([row])
        X["station"] = pd.Categorical(X["station"], categories=meta["cats"])
        X = X[meta["feat_cols"]]

        pin = float(models["input_pressure"].predict(X)[0])
        pout = float(models["output_pressure"].predict(X)[0])

        results.append({
            "datetime": target_dt,
            "station_id": station,
            "input_pressure": pin,
            "output_pressure": pout,
        })

    return pd.DataFrame(results)


def main():
    t_start = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--forecast-start", default=None,
                    help='ISO datetime, e.g. "2024-01-01 00:00"')
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--history", default=None)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    art = cfg["artifacts_dir"]
    meta = json.load(open(os.path.join(art, "metadata.json"), encoding="utf-8"))
    hist_path = args.history or os.path.join(art, "history.csv")
    hist = pd.read_csv(hist_path, parse_dates=["dt"], dtype={"station": str})

    models = {
        t: lgb.Booster(model_file=os.path.join(art, f"{t}.txt"))
        for t in TARGETS
    }

    start = pd.Timestamp(args.forecast_start) if args.forecast_start \
        else hist["dt"].max() + pd.Timedelta(hours=1)
    horizon = args.horizon or meta["horizon"]
    out_path = args.output or cfg["forecast_output"]

    print(f"Forecast start: {start}, horizon: {horizon}h")

    all_results = []
    for station in sorted(hist["station"].unique()):
        h = hist[(hist["station"] == station) & (hist["dt"] < start)].sort_values("dt")
        if h.empty:
            print(f"  [skip] {station}: нет истории до {start}")
            continue
        res = forecast_station(station, h, models, meta, start, horizon)
        all_results.append(res)
        print(f"  {station}: {len(res)} часов")

    out = pd.concat(all_results, ignore_index=True).sort_values(["station_id", "datetime"])
    out.to_csv(out_path, index=False)

    print(f"\nOK: {out_path}")
    print(f"    rows={len(out)}, stations={out['station_id'].nunique()}, horizon={horizon}h")
    print(out.head(10).to_string(index=False))
    elapsed = time.perf_counter() - t_start
    print(f"\nInference time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()