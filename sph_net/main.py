"""SPH-Net runner.

Examples
--------
  # run on all 1-minute datasets with paper defaults (100 epochs)
  python main.py

  # quick smoke test on one file
  python main.py --datasets ADAENT --epochs 3 --no-plots

  # run every CSV including the huge 1-second files
  python main.py --include-1second
"""
import argparse
import os
import sys

import pandas as pd

from config import Config
from data import discover_csvs, load_dataframe, make_loaders, prepare_dataset
from evaluate import classification_metrics, regression_metrics
from train import infer, train_one
from visualize import correlation_heatmap, moving_averages, pred_vs_actual

DEFAULT_DATASETS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SPH-Net stock price prediction")
    p.add_argument("--datasets-dir", default=DEFAULT_DATASETS_DIR)
    p.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Substring filters to select specific CSVs (e.g. ADAENT SUZENE).",
    )
    p.add_argument("--include-1second", action="store_true", help="Also use 1-second CSVs.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--window", type=int, default=None)
    p.add_argument("--n-patches", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--device", default=None, choices=["cuda", "cpu"])
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config()
    for attr, val in [
        ("epochs", args.epochs),
        ("window", args.window),
        ("n_patches", args.n_patches),
        ("n_heads", args.n_heads),
        ("batch_size", args.batch_size),
        ("lr", args.lr),
        ("device", args.device),
    ]:
        if val is not None:
            setattr(cfg, attr, val)
    return cfg


def select_paths(args: argparse.Namespace) -> list:
    paths = discover_csvs(args.datasets_dir, only_1minute=not args.include_1second)
    if args.datasets:
        wanted = [d.lower() for d in args.datasets]
        paths = [p for p in paths if any(w in os.path.basename(p).lower() for w in wanted)]
    return paths


def main() -> int:
    args = parse_args()
    cfg = build_config(args)
    os.makedirs(args.out_dir, exist_ok=True)

    paths = select_paths(args)
    if not paths:
        print(f"No CSVs found in {args.datasets_dir} matching the filters.")
        return 1

    print(f"Config: window={cfg.window} patches={cfg.n_patches} heads={cfg.n_heads} "
          f"epochs={cfg.epochs} batch={cfg.batch_size} lr={cfg.lr}")
    print(f"Datasets ({len(paths)}):")
    for p in paths:
        print(f"  - {os.path.basename(p)}")
    print()

    rows = []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        short = name.split("_")[0] + "_" + ("1s" if "1s" in name.lower() or "1second" in name.lower() else "1m")
        print(f"=== {short} ({name}) ===")

        prepared = prepare_dataset(path, cfg)
        print(f"  train samples: {len(prepared.train_ds):,} | "
              f"test samples: {len(prepared.test_ds):,}")

        model, device = train_one(cfg, prepared)
        _, test_loader = make_loaders(prepared, cfg)
        res = infer(model, test_loader, prepared, device, cfg)

        reg = regression_metrics(res.y_true, res.y_pred)
        clf = classification_metrics(res.y_true, res.y_pred, res.prev_close)

        print(f"  [regression]     MSE={reg.mse:.4f}  R2={reg.r2:.4f}")
        print(f"  [classification] Precision={clf.precision*100:.2f}%  "
              f"Accuracy={clf.accuracy*100:.2f}%  Recall={clf.recall*100:.2f}%")

        if not args.no_plots:
            df = load_dataframe(path, cfg)
            correlation_heatmap(df, cfg, short, args.out_dir)
            pred_vs_actual(res.y_true, res.y_pred, short, args.out_dir)
            moving_averages(res.y_true, res.y_pred, short, args.out_dir)
            print(f"  plots -> {args.out_dir}")

        rows.append({
            "dataset": short,
            "MSE": round(reg.mse, 4),
            "R2": round(reg.r2, 4),
            "Precision%": round(clf.precision * 100, 2),
            "Accuracy%": round(clf.accuracy * 100, 2),
            "Recall%": round(clf.recall * 100, 2),
        })
        print()

    summary = pd.DataFrame(rows)
    print("===== SUMMARY =====")
    print(summary.to_string(index=False))
    summary_path = os.path.join(args.out_dir, "results_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved summary -> {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
