"""
if-m1 の指定条件について、CTRL 群のパーセンタイル (例: M1 CTRL 95%) を基準に
Negative / Positive 領域および陽性率 (%) を描画したオーバーレイヒストグラムを生成するスクリプト。

Usage:
    ./venv/bin/python analysis/if_m1/plot_if_m1_pos_neg.py --min-fsc 200000 --min-ssc 200000 --suffix gated
    ./venv/bin/python analysis/if_m1/plot_if_m1_pos_neg.py --suffix all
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

from analysis.if_m1.plot_if_m1_gating_compare import sanitize_col_name
from analysis.if_m1.plot_if_m1_histograms import (
    GROUP_COLORS,
    apply_scatter_filters,
    configure_japanese_font,
    format_condition,
)
from config import COFACTOR, RESULTS_DIR, apply_publication_style

DEFAULT_CSV_PATH = os.path.join(RESULTS_DIR, "if-m1", "csv", "if_m1_combined.csv")
DEFAULT_OUTPUT_DIR = os.path.join(RESULTS_DIR, "if-m1", "pos_neg")


def plot_pos_neg_overlay(
    csv_path: str,
    output_dir: str,
    condition: str,
    column: str,
    ctrl_group: str,
    percentile: float,
    min_fsc: float,
    min_ssc: float,
    cofactor: float,
    bins: int,
    suffix: str,
) -> str:
    """CTRL 基準の Negative / Positive 領域付きオーバーレイヒストグラムを出力する。"""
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

    sub_ctrl = df[(df["group"] == ctrl_group) & (df["condition"] == "CTRL")].copy()
    sub_m1 = df[(df["group"] == "M1") & (df["condition"] == str(condition))].copy()
    sub_m0 = df[(df["group"] == "M0") & (df["condition"] == str(condition))].copy()
    for name, sub in ((f"{ctrl_group} CTRL", sub_ctrl), (f"M1 {condition}", sub_m1), (f"M0 {condition}", sub_m0)):
        if sub.empty:
            raise ValueError(f"対象データ '{name}' が見つかりません。")

    ctrl_trans = np.arcsinh(sub_ctrl[column].values / cofactor)
    m1_trans = np.arcsinh(sub_m1[column].values / cofactor)
    m0_trans = np.arcsinh(sub_m0[column].values / cofactor)

    threshold = float(np.percentile(ctrl_trans, percentile))
    pct_ctrl = float(100.0 * np.mean(ctrl_trans > threshold))
    pct_m1 = float(100.0 * np.mean(m1_trans > threshold))
    pct_m0 = float(100.0 * np.mean(m0_trans > threshold))

    all_vals = np.concatenate([ctrl_trans, m1_trans, m0_trans])
    xmin, xmax = float(all_vals.min()), float(all_vals.max())
    margin = (xmax - xmin) * 0.03 if xmax > xmin else 1.0
    xlim = (xmin - margin, xmax + margin)
    bin_edges = np.linspace(xlim[0], xlim[1], bins + 1)

    max_count = max(
        int(np.histogram(ctrl_trans, bins=bin_edges)[0].max()),
        int(np.histogram(m1_trans, bins=bin_edges)[0].max()),
        int(np.histogram(m0_trans, bins=bin_edges)[0].max()),
    )
    y_upper = max(10, int(np.ceil(max_count * 1.25)))

    os.makedirs(output_dir, exist_ok=True)
    apply_publication_style()
    configure_japanese_font()

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=200)

    # Positive 領域の背景シェードと閾値線
    ax.axvspan(threshold, xlim[1], color="#FFE8CC", alpha=0.35, zorder=0)
    ax.axvline(threshold, color="#222222", linestyle="--", linewidth=1.6, zorder=4)

    # 3 分布の重ね描き (M1 CTRL, M1, M0)
    traces = [
        (ctrl_trans, "#888888", 0.12, "--", 1.3, f"{ctrl_group} CTRL (Pos: {pct_ctrl:.1f}%)", 1),
        (m0_trans, GROUP_COLORS["M0"], 0.22, "-", 1.8, f"M0 (Pos: {pct_m0:.1f}%)", 2),
        (m1_trans, GROUP_COLORS["M1"], 0.22, "-", 1.8, f"M1 (Pos: {pct_m1:.1f}%)", 3),
    ]
    for vals, color, alpha, ls, lw, label, z in traces:
        ax.hist(vals, bins=bin_edges, histtype="stepfilled", alpha=alpha, color=color, zorder=z)
        ax.hist(
            vals,
            bins=bin_edges,
            histtype="step",
            linestyle=ls,
            linewidth=lw,
            color=color,
            label=label,
            zorder=z + 0.5,
        )

    ax.set_xlim(xlim)
    ax.set_ylim(0, y_upper)
    ax.set_xlabel(f"{column} (ArcSinh, cofactor={cofactor:g})", fontsize=12)
    ax.set_ylabel("Event Count", fontsize=12)

    cond_label = format_condition(condition)
    if min_fsc is not None or min_ssc is not None:
        title = f"{cond_label} (FSC/SSC > 0.2×$10^6$)"
    else:
        title = cond_label
    ax.set_title(title, fontsize=13, fontweight="bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=10)

    # Negative / Positive 領域ラベル (閾値線の左右上部に配置)
    x_offset = (xlim[1] - xlim[0]) * 0.015
    xaxis_trans = ax.get_xaxis_transform()
    ax.text(
        threshold - x_offset,
        0.95,
        "← Negative",
        transform=xaxis_trans,
        ha="right",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color="#555555",
    )
    ax.text(
        threshold + x_offset,
        0.95,
        "Positive →",
        transform=xaxis_trans,
        ha="left",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color="#B45309",
    )
    ax.text(
        0.985,
        0.86,
        f"Threshold: {ctrl_group} CTRL {percentile:g}%\n(ArcSinh={threshold:.2f})",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )

    ax.legend(fontsize=9.5, loc="upper left")
    plt.tight_layout()

    col_safe = sanitize_col_name(column)
    suffix_part = f"_{suffix}" if suffix else ""
    out_path = os.path.join(output_dir, f"pos_neg_{condition}_{col_safe}{suffix_part}.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(
        f"Saved: {out_path} | Threshold({ctrl_group} CTRL {percentile:g}%)={threshold:.2f} | "
        f"Pos%: CTRL={pct_ctrl:.1f}%, M1={pct_m1:.1f}%, M0={pct_m0:.1f}%"
    )
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="if-m1 CTRL 基準 Positive / Negative 領域付きオーバーレイヒストグラム"
    )
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV_PATH, help="入力結合 CSV のパス")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="出力ディレクトリ")
    parser.add_argument("--condition", type=str, default="2000", help="対象条件 (例: 2000)")
    parser.add_argument("--column", type=str, default="PE - Area", help="対象カラム名")
    parser.add_argument("--ctrl-group", type=str, default="M1", help="基準とする CTRL グループ (M1 or M0)")
    parser.add_argument("--percentile", type=float, default=95.0, help="CTRL 閾値パーセンタイル")
    parser.add_argument("--min-fsc", type=float, default=None, help="FSC - Area 下限閾値")
    parser.add_argument("--min-ssc", type=float, default=None, help="SSC - Area 下限閾値")
    parser.add_argument("--cofactor", type=float, default=COFACTOR, help="ArcSinh cofactor")
    parser.add_argument("--bins", type=int, default=256, help="ヒストグラムのビン数")
    parser.add_argument("--suffix", type=str, default="", help="出力ファイル名末尾の識別子")
    args = parser.parse_args()

    plot_pos_neg_overlay(
        csv_path=args.csv,
        output_dir=args.output_dir,
        condition=args.condition,
        column=args.column,
        ctrl_group=args.ctrl_group,
        percentile=args.percentile,
        min_fsc=args.min_fsc,
        min_ssc=args.min_ssc,
        cofactor=args.cofactor,
        bins=args.bins,
        suffix=args.suffix,
    )


if __name__ == "__main__":
    main()
