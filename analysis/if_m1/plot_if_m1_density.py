"""
if-m1 の結合 CSV から指定条件の FSC-A vs SSC-A 密度プロット (2D ヒストグラム) を生成するスクリプト。

Usage:
    ./venv/bin/python analysis/if_m1/plot_if_m1_density.py --condition 2000
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# プロジェクトルートを path に追加
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from analysis.if_m1.plot_if_m1_histograms import (
    GROUP_ORDER,
    configure_japanese_font,
    format_condition,
    order_values,
)
from config import RESULTS_DIR, apply_publication_style

DEFAULT_CSV_PATH = os.path.join(RESULTS_DIR, "if-m1", "csv", "if_m1_combined.csv")
DEFAULT_OUTPUT_DIR = os.path.join(RESULTS_DIR, "if-m1", "density")


def compute_shared_vmax(df_cond: pd.DataFrame, groups: list, bins: int, xmax: float, ymax: float) -> float:
    """比較する全グループで共通の密度カラースケール上限 (vmax) を算出する。"""
    vmax = 1.0
    for group in groups:
        sub = df_cond[df_cond["group"] == group]
        if sub.empty:
            continue
        counts, _, _ = np.histogram2d(
            sub["FSC - Area"].values,
            sub["SSC - Area"].values,
            bins=bins,
            range=[[0, xmax], [0, ymax]],
        )
        if counts.size > 0:
            vmax = max(vmax, float(counts.max()))
    return vmax


def _style_density_axes(ax, title: str, xmax: float, ymax: float, n_events: int, show_ylabel: bool):
    """密度プロット共通の軸・タイトル・注記スタイルを適用する。"""
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("FSC-A (Linear)", fontsize=11)
    if show_ylabel:
        ax.set_ylabel("SSC-A (Linear)", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9.5)
    ax.text(
        0.96,
        0.95,
        f"n={n_events:,}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.88),
    )


def plot_density(
    csv_path: str,
    output_dir: str,
    condition: str,
    bins: int,
    xmax: float,
    ymax: float,
):
    """指定条件の FSC-A vs SSC-A 密度プロット (並列比較図および各群単体図) を出力する。"""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"結合 CSV が見つかりません: {csv_path}")

    df = pd.read_csv(
        csv_path,
        dtype={"well": str, "group": str, "condition": str, "sample_name": str},
    )
    for col in ("FSC - Area", "SSC - Area"):
        if col not in df.columns:
            raise KeyError(f"必須カラム '{col}' が CSV に存在しません。")

    df_cond = df[df["condition"].astype(str) == str(condition)].copy()
    if df_cond.empty:
        raise ValueError(f"条件 '{condition}' に該当するデータがありません。")

    groups = order_values(df_cond["group"].unique().tolist(), GROUP_ORDER)
    vmax = compute_shared_vmax(df_cond, groups, bins=bins, xmax=xmax, ymax=ymax)
    cond_label = format_condition(condition)

    os.makedirs(output_dir, exist_ok=True)
    apply_publication_style()
    configure_japanese_font()

    # 1. 各群単体密度プロット
    for group in groups:
        sub = df_cond[df_cond["group"] == group]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=180)
        h = ax.hist2d(
            sub["FSC - Area"].values,
            sub["SSC - Area"].values,
            bins=bins,
            cmap="jet",
            range=[[0, xmax], [0, ymax]],
            cmin=1,
            vmin=1,
            vmax=vmax,
        )
        fig.colorbar(h[3], ax=ax, label="Event Count")
        _style_density_axes(ax, f"{group} {cond_label}", xmax, ymax, len(sub), show_ylabel=True)

        plt.tight_layout()
        single_path = os.path.join(output_dir, f"density_fsc_ssc_{group}_{condition}.png")
        fig.savefig(single_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved single density plot: {single_path}")

    # 2. 並列比較密度プロット (1×N)
    n_cols = len(groups)
    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=(5.6 * n_cols + 0.9, 5.2),
        dpi=180,
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    last_mappable = None
    for idx, group in enumerate(groups):
        ax = axes[0, idx]
        sub = df_cond[df_cond["group"] == group]
        h = ax.hist2d(
            sub["FSC - Area"].values,
            sub["SSC - Area"].values,
            bins=bins,
            cmap="jet",
            range=[[0, xmax], [0, ymax]],
            cmin=1,
            vmin=1,
            vmax=vmax,
        )
        last_mappable = h[3]
        _style_density_axes(ax, f"{group} {cond_label}", xmax, ymax, len(sub), show_ylabel=(idx == 0))

    if last_mappable is not None:
        fig.colorbar(last_mappable, ax=axes.ravel().tolist(), label="Event Count", shrink=0.92, pad=0.02)

    grid_path = os.path.join(output_dir, f"density_fsc_ssc_{condition}.png")
    fig.savefig(grid_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved comparison density plot: {grid_path}")


def main():
    parser = argparse.ArgumentParser(description="if-m1 FSC-A vs SSC-A 密度プロット生成")
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV_PATH, help="入力結合 CSV のパス")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="出力ディレクトリ")
    parser.add_argument("--condition", type=str, default="2000", help="対象条件 (例: 2000, CTRL)")
    parser.add_argument("--bins", type=int, default=150, help="2D ヒストグラムのビン数")
    parser.add_argument("--xmax", type=float, default=1.0e6, help="FSC-A 上限")
    parser.add_argument("--ymax", type=float, default=1.0e6, help="SSC-A 上限")
    args = parser.parse_args()

    plot_density(
        csv_path=args.csv,
        output_dir=args.output_dir,
        condition=args.condition,
        bins=args.bins,
        xmax=args.xmax,
        ymax=args.ymax,
    )


if __name__ == "__main__":
    main()
