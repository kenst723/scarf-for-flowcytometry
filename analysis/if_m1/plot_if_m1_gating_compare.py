"""
if-m1 の指定条件について、ゲート前（全イベント）とゲート後（FSC-A/SSC-A 下限フィルタ）を
2×2 グリッドで比較するヒストグラム生成スクリプト。

Usage:
    ./venv/bin/python analysis/if_m1/plot_if_m1_gating_compare.py --column "PE - Area"
"""

import argparse
import os
import re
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
    configure_japanese_font,
    format_condition,
)
from config import COFACTOR, RESULTS_DIR, apply_publication_style

DEFAULT_CSV_PATH = os.path.join(RESULTS_DIR, "if-m1", "csv", "if_m1_combined.csv")
DEFAULT_OUTPUT_DIR = os.path.join(RESULTS_DIR, "if-m1", "gating_compare")


def sanitize_col_name(col: str) -> str:
    """ファイル名用にカラム名を安全な文字列へ変換する。"""
    return re.sub(r"[^A-Za-z0-9]+", "_", col).strip("_")


def _draw_overlay_panel(ax, traces: list, bin_edges: np.ndarray, title: str, xlim: tuple):
    """1 つのサブプロットに複数のヒストグラムトレースを重ね描きする。"""
    for trans_vals, color, alpha, label in traces:
        ax.hist(trans_vals, bins=bin_edges, histtype="stepfilled", alpha=alpha, color=color)
        ax.hist(trans_vals, bins=bin_edges, histtype="step", linewidth=1.8, color=color, label=label)

    ax.set_xlim(xlim)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9.5)
    ax.legend(fontsize=8.5, loc="upper left")


def plot_gating_comparison(
    csv_path: str,
    output_dir: str,
    condition: str,
    column: str,
    min_fsc: float,
    min_ssc: float,
    cofactor: float,
    bins: int,
) -> str:
    """ゲート前 vs ゲート後を 2×2 パネルで比較するヒストグラムを出力する。"""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"結合 CSV が見つかりません: {csv_path}")

    df = pd.read_csv(
        csv_path,
        dtype={"well": str, "group": str, "condition": str, "sample_name": str},
    )
    for required in (column, "FSC - Area", "SSC - Area"):
        if required not in df.columns:
            raise KeyError(f"必須カラム '{required}' が CSV に存在しません。")

    df_cond = df[df["condition"].astype(str) == str(condition)].copy()
    if df_cond.empty:
        raise ValueError(f"条件 '{condition}' のデータが見つかりません。")

    df_cond["_trans"] = np.arcsinh(df_cond[column].values / cofactor)
    gate_mask = (df_cond["FSC - Area"] > min_fsc) & (df_cond["SSC - Area"] > min_ssc)

    # 共通の X 軸範囲とビン境界
    vals_all = df_cond["_trans"].values
    xmin, xmax = float(vals_all.min()), float(vals_all.max())
    margin = (xmax - xmin) * 0.03 if xmax > xmin else 1.0
    xlim = (xmin - margin, xmax + margin)
    bin_edges = np.linspace(xlim[0], xlim[1], bins + 1)

    subsets = {}
    for group in ("M1", "M0"):
        sub_pre = df_cond[df_cond["group"] == group]
        sub_post = df_cond[(df_cond["group"] == group) & gate_mask]
        if sub_pre.empty or sub_post.empty:
            raise ValueError(f"{group} {condition} のゲート前後データが不足しています。")
        subsets[(group, "pre")] = sub_pre
        subsets[(group, "post")] = sub_post

    # 共通 Y 上限
    max_count = 0
    for sub in subsets.values():
        counts, _ = np.histogram(sub["_trans"].values, bins=bin_edges)
        max_count = max(max_count, int(counts.max()))
    y_upper = max(10, int(np.ceil(max_count * 1.15)))

    os.makedirs(output_dir, exist_ok=True)
    apply_publication_style()
    configure_japanese_font()

    cond_label = format_condition(condition)
    fig, axes = plt.subplots(
        2, 2, figsize=(12.2, 8.8), dpi=180, sharex=True, sharey=True
    )

    def _entry(group: str, stage: str, color: str, alpha: float, prefix: str):
        sub = subsets[(group, stage)]
        med = float(np.median(sub[column].values))
        return (
            sub["_trans"].values,
            color,
            alpha,
            f"{prefix} (n={len(sub):,}, Med={med:,.0f})",
        )

    # 上段左: M1 ゲート前 vs ゲート後
    _draw_overlay_panel(
        axes[0, 0],
        [
            _entry("M1", "pre", "#888888", 0.25, "ゲート前"),
            _entry("M1", "post", GROUP_COLORS["M1"], 0.30, "ゲート後"),
        ],
        bin_edges,
        f"M1 {cond_label} (ゲート前 vs ゲート後)",
        xlim,
    )

    # 上段右: M0 ゲート前 vs ゲート後
    _draw_overlay_panel(
        axes[0, 1],
        [
            _entry("M0", "pre", "#888888", 0.25, "ゲート前"),
            _entry("M0", "post", GROUP_COLORS["M0"], 0.30, "ゲート後"),
        ],
        bin_edges,
        f"M0 {cond_label} (ゲート前 vs ゲート後)",
        xlim,
    )

    # 下段左: M1 vs M0 (ゲート前)
    _draw_overlay_panel(
        axes[1, 0],
        [
            _entry("M1", "pre", GROUP_COLORS["M1"], 0.22, "M1"),
            _entry("M0", "pre", GROUP_COLORS["M0"], 0.22, "M0"),
        ],
        bin_edges,
        f"M1 vs M0 {cond_label} (ゲート前)",
        xlim,
    )

    # 下段右: M1 vs M0 (ゲート後)
    _draw_overlay_panel(
        axes[1, 1],
        [
            _entry("M1", "post", GROUP_COLORS["M1"], 0.24, "M1"),
            _entry("M0", "post", GROUP_COLORS["M0"], 0.24, "M0"),
        ],
        bin_edges,
        f"M1 vs M0 {cond_label} (ゲート後)",
        xlim,
    )

    for r in range(2):
        axes[r, 0].set_ylabel("Event Count", fontsize=11)
        axes[r, 0].set_ylim(0, y_upper)
    for c in range(2):
        axes[1, c].set_xlabel(f"{column} (ArcSinh, cofactor={cofactor:g})", fontsize=11)

    plt.tight_layout()
    col_safe = sanitize_col_name(column)
    out_path = os.path.join(output_dir, f"compare_gating_{condition}_{col_safe}.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison plot: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="if-m1 指定条件のゲート前 vs ゲート後 2×2 比較ヒストグラム"
    )
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV_PATH, help="入力結合 CSV のパス")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="出力ディレクトリ")
    parser.add_argument("--condition", type=str, default="2000", help="対象条件 (例: 2000)")
    parser.add_argument("--column", type=str, default="PE - Area", help="対象カラム名")
    parser.add_argument("--min-fsc", type=float, default=200000.0, help="FSC - Area 下限")
    parser.add_argument("--min-ssc", type=float, default=200000.0, help="SSC - Area 下限")
    parser.add_argument("--cofactor", type=float, default=COFACTOR, help="ArcSinh cofactor")
    parser.add_argument("--bins", type=int, default=256, help="ヒストグラムのビン数")
    args = parser.parse_args()

    plot_gating_comparison(
        csv_path=args.csv,
        output_dir=args.output_dir,
        condition=args.condition,
        column=args.column,
        min_fsc=args.min_fsc,
        min_ssc=args.min_ssc,
        cofactor=args.cofactor,
        bins=args.bins,
    )


if __name__ == "__main__":
    main()
