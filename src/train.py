import json
import os
import random
import argparse

import numpy as np
import pandas as pd
import yaml
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

from src.data import load_all, hourly_resample
from src.features import build_features, TARGETS


def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > 1e-6
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def make_X(df, feat_cols, cats):
    X = df[feat_cols].copy()
    X["station"] = pd.Categorical(X["station"].astype(str), categories=cats)
    return X


def random_search(train, val, feat_cols, target, cats, n_iter=4, seed=42):
    rng = random.Random(seed)
    grid = {
        "learning_rate": [0.03, 0.05, 0.1],
        "num_leaves": [31, 63, 127],
        "max_depth": [-1, 6, 10],
        "n_estimators": [300, 600, 900],
    }
    Xtr = make_X(train, feat_cols, cats)
    ytr = train[target].astype(float).values
    Xva = make_X(val, feat_cols, cats)
    yva = val[target].astype(float).values

    best = None
    for i in range(n_iter):
        params = {k: rng.choice(v) for k, v in grid.items()}
        model = lgb.LGBMRegressor(
            **params,
            random_state=seed + i,
            n_jobs=-1,
            verbosity=-1,
            min_child_samples=50,
            reg_alpha=0.1,
            reg_lambda=0.1,
            colsample_bytree=0.9,
            subsample=0.9,
            subsample_freq=1,
        )
        model.fit(
            Xtr, ytr,
            eval_set=[(Xva, yva)],
            eval_metric="mae",
            categorical_feature=["station"],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        pred = model.predict(Xva)
        mae = float(mean_absolute_error(yva, pred))
        mp = mape(yva, pred)
        print(f"    iter {i}: {params}  val_mae={mae:.4f}  val_mape={mp:.2f}%  best_iter={model.best_iteration_}")
        if best is None or mae < best[0]:
            best = (mae, mp, model, params)

    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    art = cfg["artifacts_dir"]
    os.makedirs(art, exist_ok=True)

    print("Загрузка станций...")
    df = load_all(cfg["raw_stations_glob"])
    print(f"  Всего: {len(df)} строк; диапазон: {df['dt'].min()} -> {df['dt'].max()}")

    print("Ресемплинг в почасовую сетку...")
    hourly = hourly_resample(df)
    print(f"  {len(hourly)} строк, {hourly['station'].nunique()} станций")

    print("Построение признаков...")
    tab, feat_cols = build_features(hourly)
    print(f"  Признаков: {len(feat_cols)}: {feat_cols}")

    times = np.sort(tab["dt"].unique())
    n = len(times)
    tr_end = int(n * cfg["train_frac"])
    va_end = int(n * (cfg["train_frac"] + cfg["val_frac"]))

    train = tab[tab["dt"] <= times[tr_end - 1]].reset_index(drop=True)
    val = tab[(tab["dt"] > times[tr_end - 1]) & (tab["dt"] <= times[va_end - 1])].reset_index(drop=True)
    test = tab[tab["dt"] > times[va_end - 1]].reset_index(drop=True)

    print(f"  Train: {len(train)}  ({train['dt'].min()} -> {train['dt'].max()})")
    print(f"  Val:   {len(val)}  ({val['dt'].min()} -> {val['dt'].max()})")
    print(f"  Test:  {len(test)}  ({test['dt'].min()} -> {test['dt'].max()})")

    cats = sorted(tab["station"].unique().tolist())
    metrics = {}

    for target in TARGETS:
        print(f"\n=== {target} ===")
        best_mae, best_mape, model, best_params = random_search(
            train, val, feat_cols, target, cats,
            n_iter=cfg["n_iter_search"], seed=cfg["random_state"],
        )
        print(f"  Best: {best_params}  val_mae={best_mae:.4f}  val_mape={best_mape:.2f}%")

        model.booster_.save_model(os.path.join(art, f"{target}.txt"))

        # train metrics
        Xtr = make_X(train, feat_cols, cats)
        pred_tr = model.predict(Xtr)
        y_tr = train[target].astype(float).values

        # val metrics (recompute from best model for consistency)
        Xva = make_X(val, feat_cols, cats)
        pred_va = model.predict(Xva)
        y_va = val[target].astype(float).values

        # test metrics
        Xte = make_X(test, feat_cols, cats)
        pred = model.predict(Xte)
        y = test[target].astype(float).values

        real_col = {"input_pressure": "is_real_input", "output_pressure": "is_real_output"}[target]
        real_mask = test[real_col].values == 1

        metrics[target] = {
            "best_params": best_params,
            "best_iteration": int(model.best_iteration_ or 0),

            "train_mae_hourly": float(mean_absolute_error(y_tr, pred_tr)),
            "train_mape_hourly": mape(y_tr, pred_tr),

            "val_mae": float(mean_absolute_error(y_va, pred_va)),
            "val_mape": mape(y_va, pred_va),

            "test_mae_hourly": float(mean_absolute_error(y, pred)),
            "test_mape_hourly": mape(y, pred),
            "test_mae_real2h": float(mean_absolute_error(y[real_mask], pred[real_mask])) if real_mask.any() else None,
            "test_mape_real2h": mape(y[real_mask], pred[real_mask]) if real_mask.any() else None,
        }
        print(
            f"  Train: MAE={metrics[target]['train_mae_hourly']:.4f}  "
            f"MAPE={metrics[target]['train_mape_hourly']:.2f}%"
        )
        print(
            f"  Val:   MAE={metrics[target]['val_mae']:.4f}  "
            f"MAPE={metrics[target]['val_mape']:.2f}%"
        )
        print(
            f"  Test:  MAE={metrics[target]['test_mae_hourly']:.4f}  "
            f"MAPE={metrics[target]['test_mape_hourly']:.2f}%  "
            f"MAE_2h={metrics[target]['test_mae_real2h']}  "
            f"MAPE_2h={metrics[target]['test_mape_real2h']}"
        )

    meta = {
        "feat_cols": feat_cols,
        "cats": cats,
        "targets": TARGETS,
        "horizon": cfg["horizon"],
    }
    json.dump(meta, open(os.path.join(art, "metadata.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump(metrics, open(os.path.join(art, "metrics.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    hourly.to_csv(os.path.join(art, "history.csv"), index=False)

    print(f"\nOK. Артефакты: {art}/")
    print(f"    {art}/input_pressure.txt")
    print(f"    {art}/output_pressure.txt")
    print(f"    {art}/metadata.json")
    print(f"    {art}/metrics.json")
    print(f"    {art}/history.csv")


if __name__ == "__main__":
    main()