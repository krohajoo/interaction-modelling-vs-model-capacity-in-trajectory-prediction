from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from constants import DATASET_ORDER, METRICS, METRIC_CANDIDATES


def read_last_metric_values(metrics_file):
    try:
        df = pd.read_csv(metrics_file)
    except Exception as e:
        print(f"[WARN] Could not read {metrics_file}: {e}")
        return {metric: None for metric in METRICS}

    values = {}

    for metric, candidates in METRIC_CANDIDATES.items():
        col = next((c for c in candidates if c in df.columns), None)

        if col is None:
            values[metric] = None
            continue

        series = df[col].dropna()
        values[metric] = series.iloc[-1] if len(series) else None

    return values


def summarize_metric(values):
    values = [v for v in values if v is not None]

    if not values:
        return np.nan, np.nan, "-"

    mean = np.mean(values)
    std = np.std(values)

    return mean, std, f"{mean:.3f} ± {std:.3f}"


def collect_results(root, version=None):
    rows = []

    for model_dir in sorted(root.iterdir()):
        if not model_dir.is_dir():
            continue

        for dataset_dir in sorted(model_dir.iterdir()):
            if not dataset_dir.is_dir():
                continue

            metric_values = {metric: [] for metric in METRICS}

            for seed_dir in sorted(dataset_dir.glob("seed*")):
                if version is None:
                    version_dirs = sorted(seed_dir.glob("version_*"))
                else:
                    version_dirs = [seed_dir / f"version_{version}"]

                for version_dir in version_dirs:
                    metrics_file = version_dir / "metrics.csv"

                    if not metrics_file.exists():
                        print(f"[WARN] Missing {metrics_file}")
                        continue

                    values = read_last_metric_values(metrics_file)

                    for metric, value in values.items():
                        if value is not None:
                            metric_values[metric].append(value)

            row = {
                "model": model_dir.name,
                "dataset": dataset_dir.name,
            }

            found_any = False

            for metric in METRICS:
                mean, std, formatted = summarize_metric(metric_values[metric])

                row[f"{metric}_mean"] = mean
                row[f"{metric}_std"] = std
                row[f"{metric}_str"] = formatted

                if metric_values[metric]:
                    found_any = True

            if found_any:
                rows.append(row)

    return pd.DataFrame(rows)


def add_model_averages(result_df):
    avg_rows = []

    for model, group in result_df.groupby("model"):
        row = {
            "model": model,
            "dataset": "Average",
        }

        for metric in METRICS:
            values = group[f"{metric}_mean"].dropna()

            if len(values):
                mean = values.mean()
                std = values.std()
                row[f"{metric}_mean"] = mean
                row[f"{metric}_std"] = std
                row[f"{metric}_str"] = f"{mean:.3f} ± {std:.3f}"
            else:
                row[f"{metric}_mean"] = np.nan
                row[f"{metric}_std"] = np.nan
                row[f"{metric}_str"] = "-"

        avg_rows.append(row)

    return pd.concat([result_df, pd.DataFrame(avg_rows)], ignore_index=True)


def sort_results(result_df):
    result_df["dataset_order"] = result_df["dataset"].map(DATASET_ORDER).fillna(999)
    result_df = result_df.sort_values(["model", "dataset_order"])
    return result_df.drop(columns="dataset_order")


def summarize_results(root, out_path, version=None):
    root = Path(root)
    out_path = Path(out_path)

    result_df = collect_results(root, version=version)

    if result_df.empty:
        print("No results found.")
        return result_df

    result_df = add_model_averages(result_df)
    result_df = sort_results(result_df)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(out_path, index=False)

    print(f"Saved results to {out_path}")

    print(result_df[[
        "model", "dataset",
        "ade_str", "fde_str", "nl_ade_str"
    ]].to_string(index=False))

    return result_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="logs")
    parser.add_argument("--out", default="results/summary.csv")
    parser.add_argument("--version", type=int, default=None)
    args = parser.parse_args()

    summarize_results(args.root, args.out, version=args.version)


if __name__ == "__main__":
    main()