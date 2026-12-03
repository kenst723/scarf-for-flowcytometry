"""
未刺激・染色サンプル（同条件の M0）の上位パーセンタイル（例: 95%）にゲートを引き、
シンプルな % Positive オーバーレイヒストグラムを生成するスクリプト。

Usage:
    ./venv/bin/python analysis/if_m1/plot_if_m1_m0_gate.py --min-fsc 200000 --min-ssc 200000 --suffix gated
    ./venv/bin/python analysis/if_m1/plot_if_m1_m0_gate.py --suffix all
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
    GROUP_COLORS,
    apply_scatter_filters,
    configure_japanese_font,
    format_condition,
)
from config import COFACTOR, RESULTS_DIR, apply_publication_style

DEFAULT_CSV_PATH = os.path.join(RESULTS_DIR, "if-m1", "csv", "if_m1_combined.csv")
DEFAULT_OUTPUT_DIR = os.path.join(RESULTS_DIR, "if-m1", "pos_neg_m0_gate")


def plot_m0_gate_histogram(
    csv_path: str,
    output_dir: str,
    condition: str,
    column: str,
    percentile: float,
    min_fsc: float,
    min_ssc: float,
    cofactor: float,
    bins: int,
    suffix: str,
) -> str:
    """同条件 M0 の指定パーセンタイルを閾値としたシンプルな 2 群オーバーレイ図を出力する。"""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"結合 CSV が見つかりません: {csv_path}")

    df = pd.read_csv(
        csv_path,
        dtype={"well": str, "group": str, "condition": str, "sample_name": str},
    )
    if column not in df.columns:
        raise KeyError(f"指定カラム '{column}' が CSV に存在しません。")

    df = apply_scatter_filters(df, min_fsc=min_fsc, min_ssc=min_ssc)
    df["condition"] = df["condition"].astype(str)

    sub_m0 = df[(df["group"] == "M0") & (df["condition"] == str(condition))].copy()
    sub_m1 = df[(df["group"] == "M1") & (df["condition"] == str(condition))].copy()
    for name, sub in ((f"M0 {condition}", sub_m0), (f"M1 {condition}", sub_m1)):
        if sub.empty:
            raise ValueError(f"対象データ '{name}' が見つかりません。")

    m0_trans = np.arcsinh(sub_m0[column].values / cofactor)
    m1_trans = np.arcsinh(sub_m1[column].values / cofactor)

    threshold = float(np.percentile(m0_trans, percentile))
    pct_m0 = float(100.0 * np.mean(m0_trans > threshold))
    pct_m1 = float(100.0 * np.mean(m1_trans > threshold))

    all_vals = np.concatenate([m0_trans, m1_trans])
    xmin, xmax = float(all_vals.min()), float(all_vals.max())
    margin = (xmax - xmin) * 0.03 if xmax > xmin else 1.0
    xlim = (xmin - margin, xmax + margin)
    bin_edges = np.linspace(xlim[0], xlim[1], bins + 1)

    max_count = max(
        int(np.histogram(m0_trans, bins=bin_edges)[0].max()),
        int(np.histogram(m1_trans, bins=bin_edges)[0].max()),
    )
    y_upper = max(10, int(np.ceil(max_count * 1.22)))

    os.makedirs(output_dir, exist_ok=True)
    apply_publication_style()
    configure_japanese_font()

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)

    for vals, color, label in (
        (m0_trans, GROUP_COLORS["M0"], f"M0 ({pct_m0:.1f}%)"),
        (m1_trans, GROUP_COLORS["M1"], f"M1 ({pct_m1:.1f}%)"),
    ):
        ax.hist(vals, bins=bin_edges, histtype="stepfilled", alpha=0.22, color=color)
        ax.hist(vals, bins=bin_edges, histtype="step", linewidth=1.8, color=color, label=label)

    ax.axvline(threshold, color="#222222", linestyle="--", linewidth=1.4)

    ax.set_xlim(xlim)
    ax.set_ylim(0, y_upper)
    ax.set_xlabel(f"{column} (ArcSinh, cofactor={cofactor:g})", fontsize=11.5)
    ax.set_ylabel("Event Count", fontsize=11.5)
    ax.set_title(format_condition(condition), fontsize=13, fontweight="bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=10)

    x_offset = (xlim[1] - xlim[0]) * 0.015
    xaxis_trans = ax.get_xaxis_transform()
    ax.text(
        threshold - x_offset,
        0.95,
        "Negative",
        transform=xaxis_trans,
        ha="right",
        va="top",
        fontsize=10.5,
        color="#444444",
    )
    ax.text(
        threshold + x_offset,
        0.95,
        "Positive",
        transform=xaxis_trans,
        ha="left",
        va="top",
        fontsize=10.5,
        color="#222222",
    )

    ax.legend(fontsize=10, loc="upper left", frameon=False)
    plt.tight_layout()

    suffix_part = f"_{suffix}" if suffix else ""
    out_path = os.path.join(
        output_dir,
        f"m0_gate_{condition}_p{int(percentile)}{suffix_part}.png",
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(
        f"Saved: {out_path} | Threshold(M0 p{percentile:g})={threshold:.2f} | "
        f"M0={pct_m0:.1f}%, M1={pct_m1:.1f}%"
    )
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="同条件 M0 上端基準のシンプル % Positive ヒストグラム"
    )
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV_PATH, help="入力結合 CSV のパス")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="出力ディレクトリ")
    parser.add_argument("--condition", type=str, default="2000", help="対象条件 (例: 2000)")
    parser.add_argument("--column", type=str, default="PE - Area", help="対象カラム名")
    parser.add_argument("--percentile", type=float, default=95.0, help="M0 閾値パーセンタイル")
    parser.add_argument("--min-fsc", type=float, default=None, help="FSC - Area 下限閾値")
    parser.add_argument("--min-ssc", type=float, default=None, help="SSC - Area 下限閾値")
    parser.add_argument("--cofactor", type=float, default=COFACTOR, help="ArcSinh cofactor")
    parser.add_argument("--bins", type=int, default=256, help="ヒストグラムのビン数")
    parser.add_argument("--suffix", type=str, default="", help="出力ファイル名末尾の識別子")
    args = parser.parse_args()

    plot_m0_gate_histogram(
        csv_path=args.csv,
        output_dir=args.output_dir,
        condition=args.condition,
        column=args.column,
        percentile=args.percentile,
        min_fsc=args.min_fsc,
        min_ssc=args.min_ssc,
        cofactor=args.cofactor,
        bins=args.bins,
        suffix=args.suffix,
    )


if __name__ == "__main__":
    main()
