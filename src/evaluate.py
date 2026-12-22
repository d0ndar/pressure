import json
import argparse
import os
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    m = json.load(open(os.path.join(cfg["artifacts_dir"], "metrics.json"), encoding="utf-8"))

    print(f"{'target':20} {'MAE h':>8} {'MAPE h':>8} {'MAE 2h':>8} {'MAPE 2h':>8}")
    for t in ("input_pressure", "output_pressure"):
        r = m[t]
        print(f"{t:20} {r['test_mae_hourly']:8.4f} {r['test_mape_hourly']:7.2f}% "
              f"{(r['test_mae_real2h'] or 0):8.4f} {(r['test_mape_real2h'] or 0):7.2f}%")
    print("\nThresholds: MAE<=0.5, MAPE<=5%")


if __name__ == "__main__":
    main()