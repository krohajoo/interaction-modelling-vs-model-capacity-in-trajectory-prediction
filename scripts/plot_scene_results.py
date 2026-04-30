from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt

from constants import COLOR_MAP, SCENE_ORDER, SCENE_TITLES
from utils import set_paper_style, apply_axis_style


def load_plot_data(summary_path, sizes_path):
    summary_df = pd.read_csv(summary_path)
    sizes_df = pd.read_csv(sizes_path)

    plot_df = summary_df[summary_df["dataset"].isin(SCENE_ORDER)].copy()

    parsed = plot_df["model"].str.extract(r"^(?P<arch>.+)_(?P<hidden_size>\d+)$")
    plot_df["arch"] = parsed["arch"]
    plot_df["hidden_size"] = pd.to_numeric(parsed["hidden_size"], errors="coerce")

    sizes_df = sizes_df.rename(columns={"model": "arch"})

    plot_df = plot_df.merge(
        sizes_df[["level", "arch", "hidden_size", "params"]],
        on=["arch", "hidden_size"],
        how="left",
    )

    return plot_df.dropna(subset=["params", "ade_mean"])


def plot_scenes(plot_df, out_path):
    fig, axes = plt.subplots(1, len(SCENE_ORDER), figsize=(20, 4), sharey=True)

    for ax, scene in zip(axes, SCENE_ORDER):
        scene_df = plot_df[plot_df["dataset"] == scene].copy()

        for arch, group in scene_df.groupby("arch"):
            group = group.sort_values("params")

            ax.errorbar(
                group["params"],
                group["ade_mean"],
                yerr=group["ade_std"],
                marker="o",
                linestyle="-",
                capsize=4,
                label=arch,
                color=COLOR_MAP.get(arch),
            )

        ax.set_xscale("log")
        ax.set_title(SCENE_TITLES[scene])
        ax.set_xlabel("#Params")
        ax.grid(True, which="both", alpha=0.3)

    axes[0].set_ylabel("ADE")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.1),
        frameon=False,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/summary.csv")
    parser.add_argument("--sizes", default="results/sizes.csv")
    parser.add_argument("--out", default="images/ade_per_scene.png")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = load_plot_data(args.summary, args.sizes)

    set_paper_style()
    apply_axis_style(plt.gca())

    plot_scenes(plot_df, out_path)

    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()