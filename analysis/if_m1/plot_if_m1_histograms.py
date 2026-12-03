"""
if-m1 の結合 CSV からウェルごとの蛍光強度ヒストグラムおよび一覧・オーバーレイ図を生成するスクリプト。

ゲーティングなし（全イベント）を対象に ArcSinh 変換 (cofactor=150) を行い、
全ウェルで X 軸・ビン幅を統一したヒストグラムと統計サマリー CSV を出力する。

Usage:
    ./venv/bin/python analysis/if_m1/plot_if_m1_histograms.py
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

from config import COFACTOR, RESULTS_DIR, apply_publication_style

DEFAULT_CSV_PATH = os.path.join(RESULTS_DIR, "if-m1", "csv", "if_m1_combined.csv")
DEFAULT_OUTPUT_DIR = os.path.join(RESULTS_DIR, "if-m1", "histograms")

GROUP_ORDER = ["M1", "M0"]
CONDITION_ORDER = ["CTRL", "500", "1000", "2000"]

GROUP_COLORS = {
    "M1": "#D95F5F",
    "M0": "#4C78A8",
}

CONDITION_COLORS = {
    "CTRL": "#7F7F7F",
    "500": "#D62728",
    "1000": "#1F77B4",
    "2000": "#2CA02C",
}


def order_values(present, preferred_order):
    """既知の表示順を優先しつつ、未知の値も末尾に安定ソートで追加する。"""
    ordered = [v for v in preferred_order if v in present]
    remaining = sorted(v for v in present if v not in ordered)
    return ordered + remaining


def format_condition(cond: str) -> str:
    """数値のみの希釈倍率を 'xx倍希釈' 形式に整形する。"""
    s = str(cond)
    return f"{s}倍希釈" if s.isdigit() else s


def configure_japanese_font():
    """apply_publication_style() 後に日本語表示可能なフォントを設定する。"""
    from matplotlib import font_manager

    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                font_manager.fontManager.addfont(path)
            except Exception:
                pass

    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK JP",
        "Droid Sans Fallback",
        "Arial",
        "DejaVu Sans",
        "sans-serif",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def compute_shared_bins_and_ylim(df: pd.DataFrame, col_trans: str, bins: int):
    """全ウェル共通の X 軸範囲、ビン境界、および最大カウント Y 上限を計算する。"""
    vals_all = df[col_trans].values
    xmin, xmax = float(np.min(vals_all)), float(np.max(vals_all))
    margin = (xmax - xmin) * 0.03 if xmax > xmin else 1.0
    x_low, x_high = xmin - margin, xmax + margin
    bin_edges = np.linspace(x_low, x_high, bins + 1)

    max_count = 0
    for _, sub in df.groupby("sample_name", sort=False):
        counts, _ = np.histogram(sub[col_trans].values, bins=bin_edges)
        max_count = max(max_count, int(counts.max()))

    y_upper = max(10, int(np.ceil(max_count * 1.12)))
    return (x_low, x_high), bin_edges, y_upper


def plot_individual_well_histograms(
    df: pd.DataFrame,
    column: str,
    col_trans: str,
    cofactor: float,
    xlim: tuple,
    bin_edges: np.ndarray,
    wells_out_dir: str,
):
    """各ウェルの単体ヒストグラム PNG を出力する。"""
    os.makedirs(wells_out_dir, exist_ok=True)
    saved_paths = []

    for sample_name, sub in df.groupby("sample_name", sort=False):
        well = sub["well"].iloc[0]
        group = sub["group"].iloc[0]
        condition = str(sub["condition"].iloc[0])
        color = GROUP_COLORS.get(group, "#5B8BD4")

        raw_vals = sub[column].values
        trans_vals = sub[col_trans].values
        med_raw = float(np.median(raw_vals))
        med_trans = float(np.median(trans_vals))

        fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
        ax.hist(trans_vals, bins=bin_edges, color=color, edgecolor="none", alpha=0.85)
        ax.axvline(med_trans, color="#222222", linestyle="--", linewidth=1.4, label=f"Median: {med_trans:.2f}")

        ax.set_xlim(xlim)
        ax.set_xlabel(f"{column} (ArcSinh, cofactor={cofactor:g})", fontsize=12)
        ax.set_ylabel("Event Count", fontsize=12)
        ax.set_title(f"{group} {format_condition(condition)} ({column})", fontsize=13, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=10)

        stats_text = (
            f"n = {len(raw_vals):,}\n"
            f"Median (raw) = {med_raw:,.1f}\n"
            f"Median (ArcSinh) = {med_trans:.2f}"
        )
        ax.text(
            0.97,
            0.95,
            stats_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.88),
        )

        plt.tight_layout()
        out_path = os.path.join(wells_out_dir, f"hist_{sample_name}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)
        print(f"  Saved well histogram: {out_path}")

    return saved_paths


def plot_all_wells_grid(
    df: pd.DataFrame,
    column: str,
    col_trans: str,
    cofactor: float,
    xlim: tuple,
    bin_edges: np.ndarray,
    y_upper: int,
    groups: list,
    conditions: list,
    output_path: str,
):
    """全ウェル一覧 (グループ × 条件の 2×4 グリッド) ヒストグラムを出力する。"""
    n_rows = len(groups)
    n_cols = len(conditions)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.2 * n_cols, 3.8 * n_rows),
        dpi=180,
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for r_idx, group in enumerate(groups):
        color = GROUP_COLORS.get(group, "#5B8BD4")
        for c_idx, cond in enumerate(conditions):
            ax = axes[r_idx, c_idx]
            sub = df[(df["group"] == group) & (df["condition"].astype(str) == str(cond))]

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if sub.empty:
                ax.set_title(f"{group} {format_condition(cond)} (No Data)", fontsize=11)
                ax.axis("off")
                continue

            raw_vals = sub[column].values
            trans_vals = sub[col_trans].values
            med_trans = float(np.median(trans_vals))

            ax.hist(trans_vals, bins=bin_edges, color=color, edgecolor="none", alpha=0.85)
            ax.axvline(med_trans, color="#222222", linestyle="--", linewidth=1.2)
            ax.set_xlim(xlim)
            ax.set_ylim(0, y_upper)
            ax.set_title(f"{group} {format_condition(cond)}", fontsize=11, fontweight="bold")
            ax.tick_params(labelsize=9)

            ax.text(
                0.96,
                0.93,
                f"n={len(raw_vals):,}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                color="#333333",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.85),
            )

            if r_idx == n_rows - 1:
                ax.set_xlabel(f"{column}\n(ArcSinh, cofactor={cofactor:g})", fontsize=10)
            if c_idx == 0:
                ax.set_ylabel("Event Count", fontsize=10)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved grid histogram: {output_path}")


def plot_group_overlays(
    df: pd.DataFrame,
    column: str,
    col_trans: str,
    cofactor: float,
    xlim: tuple,
    bin_edges: np.ndarray,
    groups: list,
    conditions: list,
    output_dir: str,
):
    """グループ (M1 / M0) ごとに条件別ヒストグラムを重ね描きして出力する。"""
    for group in groups:
        sub_grp = df[df["group"] == group]
        if sub_grp.empty:
            continue

        fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
        for cond in conditions:
            sub = sub_grp[sub_grp["condition"].astype(str) == str(cond)]
            if sub.empty:
                continue
            color = CONDITION_COLORS.get(str(cond), None)
            med_raw = float(np.median(sub[column].values))
            trans_vals = sub[col_trans].values

            label = f"{format_condition(cond)} (Med={med_raw:,.0f})"
            ax.hist(trans_vals, bins=bin_edges, histtype="stepfilled", alpha=0.20, color=color)
            ax.hist(trans_vals, bins=bin_edges, histtype="step", linewidth=1.8, color=color, label=label)

        ax.set_xlim(xlim)
        ax.set_xlabel(f"{column} (ArcSinh, cofactor={cofactor:g})", fontsize=12)
        ax.set_ylabel("Event Count", fontsize=12)
        ax.set_title(f"{group} Overlay Histogram by Condition ({column})", fontsize=13, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=10)
        ax.legend(fontsize=9.5, loc="upper right")

        plt.tight_layout()
        out_path = os.path.join(output_dir, f"hist_overlay_{group}.png")
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved group overlay: {out_path}")


def plot_condition_comparison_overlay(
    df: pd.DataFrame,
    column: str,
    col_trans: str,
    cofactor: float,
    xlim: tuple,
    bin_edges: np.ndarray,
    groups: list,
    conditions: list,
    output_path: str,
):
    """条件ごとに M1 と M0 を重ね描きした 1×4 比較プロットを出力する。"""
    n_cols = len(conditions)
    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=(4.3 * n_cols, 4.0),
        dpi=180,
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for c_idx, cond in enumerate(conditions):
        ax = axes[0, c_idx]
        sub_cond = df[df["condition"].astype(str) == str(cond)]

        for group in groups:
            sub = sub_cond[sub_cond["group"] == group]
            if sub.empty:
                continue
            color = GROUP_COLORS.get(group, None)
            trans_vals = sub[col_trans].values

            label = f"{group}"
            ax.hist(trans_vals, bins=bin_edges, histtype="stepfilled", alpha=0.22, color=color)
            ax.hist(trans_vals, bins=bin_edges, histtype="step", linewidth=1.8, color=color, label=label)

        ax.set_xlim(xlim)
        ax.set_title(format_condition(cond), fontsize=11.5, fontweight="bold")
        ax.set_xlabel(f"{column}\n(ArcSinh, cofactor={cofactor:g})", fontsize=10)
        if c_idx == 0:
            ax.set_ylabel("Event Count", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved condition comparison overlay: {output_path}")


def build_summary_table(df: pd.DataFrame, column: str, col_trans: str) -> pd.DataFrame:
    """ウェルごとの基本統計量サマリー DataFrame を作成する。"""
    rows = []
    for sample_name, sub in df.groupby("sample_name", sort=False):
        raw_vals = sub[column].values
        trans_vals = sub[col_trans].values
        rows.append(
            {
                "well": sub["well"].iloc[0],
                "group": sub["group"].iloc[0],
                "condition": str(sub["condition"].iloc[0]),
                "sample_name": sample_name,
                "n_events": len(sub),
                "raw_median": float(np.median(raw_vals)),
                "raw_mean": float(np.mean(raw_vals)),
                "raw_std": float(np.std(raw_vals)),
                "raw_p5": float(np.percentile(raw_vals, 5)),
                "raw_p95": float(np.percentile(raw_vals, 95)),
                "arcsinh_median": float(np.median(trans_vals)),
                "arcsinh_mean": float(np.mean(trans_vals)),
                "arcsinh_std": float(np.std(trans_vals)),
            }
        )
    return pd.DataFrame(rows)


def apply_scatter_filters(df: pd.DataFrame, min_fsc: float = None, min_ssc: float = None) -> pd.DataFrame:
    """FSC-A / SSC-A の下限フィルタを適用し、ウェル別の残存イベント数を出力する。"""
    thresholds = [("FSC - Area", min_fsc), ("SSC - Area", min_ssc)]
    active = [(col, th) for col, th in thresholds if th is not None]
    if not active:
        return df

    total_counts = df.groupby("sample_name", sort=False).size()
    mask = pd.Series(True, index=df.index)
    for col, th in active:
        if col not in df.columns:
            raise KeyError(f"フィルタ対象カラム '{col}' が CSV に存在しません。")
        mask &= df[col] > th

    filtered = df[mask].copy()
    if filtered.empty:
        raise ValueError(f"フィルタ条件 {active} により全イベントが除外されました。")

    kept_counts = filtered.groupby("sample_name", sort=False).size()
    print("Applied scatter filter:", ", ".join(f"{col} > {th:g}" for col, th in active))
    for sample_name, tot in total_counts.items():
        kept = int(kept_counts.get(sample_name, 0))
        print(f"  {sample_name}: {kept:,} / {tot:,} ({100.0 * kept / tot:.1f}%)")
    return filtered


def run_histograms(
    csv_path: str,
    output_dir: str,
    column: str,
    cofactor: float,
    bins: int,
    min_fsc: float = None,
    min_ssc: float = None,
):
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"結合 CSV が見つかりません: {csv_path}")

    df = pd.read_csv(
        csv_path,
        dtype={"well": str, "group": str, "condition": str, "sample_name": str},
    )
    if column not in df.columns:
        raise KeyError(f"指定カラム '{column}' が CSV に存在しません。利用可能: {list(df.columns)}")

    df = apply_scatter_filters(df, min_fsc=min_fsc, min_ssc=min_ssc)

    df["condition"] = df["condition"].astype(str)
    col_trans = "_transformed_val"
    df[col_trans] = np.arcsinh(df[column].values / cofactor)

    groups = order_values(df["group"].unique().tolist(), GROUP_ORDER)
    conditions = order_values(df["condition"].unique().tolist(), CONDITION_ORDER)

    # 全ウェルがグループ・条件順で安定して処理されるようソートキーを付与
    group_rank = {g: i for i, g in enumerate(groups)}
    cond_rank = {c: i for i, c in enumerate(conditions)}
    df["_sort_g"] = df["group"].map(group_rank)
    df["_sort_c"] = df["condition"].map(cond_rank)
    df = df.sort_values(["_sort_g", "_sort_c", "well", "event_id"], kind="mergesort").reset_index(drop=True)

    xlim, bin_edges, y_upper = compute_shared_bins_and_ylim(df, col_trans, bins=bins)

    os.makedirs(output_dir, exist_ok=True)
    wells_out_dir = os.path.join(output_dir, "wells")
    apply_publication_style()
    configure_japanese_font()

    print("=" * 60)
    print(f"Generating histograms for '{column}' (ArcSinh cofactor={cofactor:g}, bins={bins})")
    print(f"Shared X-axis range (ArcSinh): [{xlim[0]:.3f}, {xlim[1]:.3f}]")
    print("=" * 60)

    plot_individual_well_histograms(df, column, col_trans, cofactor, xlim, bin_edges, wells_out_dir)

    grid_path = os.path.join(output_dir, "hist_all_wells_grid.png")
    plot_all_wells_grid(df, column, col_trans, cofactor, xlim, bin_edges, y_upper, groups, conditions, grid_path)

    plot_group_overlays(df, column, col_trans, cofactor, xlim, bin_edges, groups, conditions, output_dir)

    cond_cmp_path = os.path.join(output_dir, "hist_overlay_by_condition.png")
    plot_condition_comparison_overlay(
        df, column, col_trans, cofactor, xlim, bin_edges, groups, conditions, cond_cmp_path
    )

    summary_df = build_summary_table(df, column, col_trans)
    summary_path = os.path.join(output_dir, "if_m1_histogram_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"  Saved summary CSV: {summary_path}")
    print("\nSummary:")
    print(summary_df[["well", "group", "condition", "n_events", "raw_median", "arcsinh_median"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(
        description="if-m1 結合 CSV からウェル別・一覧・オーバーレイヒストグラムを生成"
    )
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV_PATH, help="入力結合 CSV のパス")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="出力ディレクトリ")
    parser.add_argument("--column", type=str, default="PE - Area", help="ヒストグラム対象カラム名")
    parser.add_argument("--cofactor", type=float, default=COFACTOR, help="ArcSinh cofactor")
    parser.add_argument("--bins", type=int, default=256, help="ヒストグラムのビン数")
    parser.add_argument("--min-fsc", type=float, default=None, help="FSC - Area の下限閾値 (これ以下を除外)")
    parser.add_argument("--min-ssc", type=float, default=None, help="SSC - Area の下限閾値 (これ以下を除外)")
    args = parser.parse_args()

    run_histograms(
        csv_path=args.csv,
        output_dir=args.output_dir,
        column=args.column,
        cofactor=args.cofactor,
        bins=args.bins,
        min_fsc=args.min_fsc,
        min_ssc=args.min_ssc,
    )


if __name__ == "__main__":
    main()
