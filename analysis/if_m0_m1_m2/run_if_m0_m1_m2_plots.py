"""
J774A.1_IF_M0_M1_M2 (gated & after_unmixing) の結合 CSV から以下を生成するスクリプト:
1. histograms/
   - M1@PE-Cy7 vs 基準 M0@PE-Cy7 (A02 M0_CD86 の p95 / p99 を陽性境界とするシンプル比較図)
   - M2@AF488 vs 基準 M0@AF488 (A03 M0_CD206 の p95 / p99 を陽性境界とするシンプル比較図)
2. scatter_by_phenotype/
   - 共染色 (A04 M0_co, B04 M1_co, C04 M2_co) の PE-Cy7 vs AF488 2D 散布図 (ゲート線なし)

Usage:
    ./venv/bin/python analysis/if_m0_m1_m2/run_if_m0_m1_m2_plots.py
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

# プロジェクトルートを path に追加
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from config import COFACTOR, RESULTS_DIR, apply_publication_style

DEFAULT_CSV_PATH = os.path.join(
    RESULTS_DIR,
    "J774A.1_IF_M0_M1_M2",
    "csv",
    "after_unmixing_gated",
    "combined_after_unmixing_gated.csv",
)
DEFAULT_OUTPUT_DIR = os.path.join(RESULTS_DIR, "J774A.1_IF_M0_M1_M2", "gated_after_unmixing")

COL_CD86 = "PE-Cy7 - Area"
COL_CD206 = "Alexa Fluor 488 - Area"

GROUP_ORDER = ["M0", "M1", "M2"]
GROUP_COLORS = {
    "M0": "#4C78A8",
    "M1": "#D95F5F",
    "M2": "#54A24B",
}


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


def load_and_filter_csv(
    csv_path: str,
    cofactor: float,
    min_fsc: float,
    min_ssc: float,
) -> pd.DataFrame:
    """CSV を読み込み、FSC-A / SSC-A 下限フィルタと ArcSinh 変換列を適用する。"""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"結合 CSV が見つかりません: {csv_path}")

    df = pd.read_csv(
        csv_path,
        dtype={"well": str, "group": str, "condition": str, "sample_name": str},
    )
    for col in (COL_CD86, COL_CD206, "FSC - Area", "SSC - Area"):
        if col not in df.columns:
            raise KeyError(f"必須カラム '{col}' が CSV に存在しません。")

    mask = pd.Series(True, index=df.index)
    if min_fsc is not None:
        mask &= df["FSC - Area"] > min_fsc
    if min_ssc is not None:
        mask &= df["SSC - Area"] > min_ssc
    filtered = df[mask].copy()
    if filtered.empty:
        raise ValueError("散乱光フィルタ後に残存イベントがありません。")

    filtered["condition"] = filtered["condition"].astype(str)
    filtered["_cd86_trans"] = np.arcsinh(filtered[COL_CD86].values / cofactor)
    filtered["_cd206_trans"] = np.arcsinh(filtered[COL_CD206].values / cofactor)
    return filtered


def _compute_quantile_limits(arrays: list, q_low: float, q_high: float, margin_frac: float) -> tuple:
    """複数配列のパーセンタイル範囲に余白を加えた (low, high) を返す。"""
    vals = np.concatenate(arrays)
    lo, hi = np.percentile(vals, [q_low, q_high])
    span = float(hi - lo) if hi > lo else 1.0
    return (float(lo - span * margin_frac), float(hi + span * margin_frac))


def _draw_m0_stained_gate_panel(
    ax,
    m0_trans: np.ndarray,
    tg_trans: np.ndarray,
    m0_raw: np.ndarray,
    tg_raw: np.ndarray,
    m0_label: str,
    tg_label: str,
    tg_color: str,
    percentile: float,
    xlim: tuple,
    bin_edges: np.ndarray,
    y_upper: int,
    xlabel: str,
    title: str,
    show_ylabel: bool = True,
):
    """基準 M0 単染色の上位パーセンタイルを閾値としたシンプル比較ヒストグラムを描画する。"""
    thr = float(np.percentile(m0_trans, percentile))
    pct_m0 = float(100.0 * np.mean(m0_trans > thr))
    pct_tg = float(100.0 * np.mean(tg_trans > thr))
    med_m0 = float(np.median(m0_raw))
    med_tg = float(np.median(tg_raw))

    traces = [
        (m0_trans, GROUP_COLORS["M0"], f"{m0_label} (Med={med_m0:,.0f}, Pos={pct_m0:.1f}%)"),
        (tg_trans, tg_color, f"{tg_label} (Med={med_tg:,.0f}, Pos={pct_tg:.1f}%)"),
    ]
    for vals, color, label in traces:
        ax.hist(vals, bins=bin_edges, histtype="stepfilled", alpha=0.22, color=color)
        ax.hist(vals, bins=bin_edges, histtype="step", linewidth=1.8, color=color, label=label)

    ax.axvline(thr, color="#222222", linestyle="--", linewidth=1.5, zorder=5)

    ax.set_xlim(xlim)
    ax.set_ylim(0, y_upper)
    ax.set_xlabel(xlabel, fontsize=11)
    if show_ylabel:
        ax.set_ylabel("Event Count", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9.5)

    x_offset = (xlim[1] - xlim[0]) * 0.015
    xaxis_trans = ax.get_xaxis_transform()
    ax.text(
        thr - x_offset,
        0.95,
        "← Negative",
        transform=xaxis_trans,
        ha="right",
        va="top",
        fontsize=9.5,
        color="#444444",
    )
    ax.text(
        thr + x_offset,
        0.95,
        "Positive →",
        transform=xaxis_trans,
        ha="left",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#222222",
    )

    x_mid = 0.5 * (xlim[0] + xlim[1])
    legend_loc = "upper left" if thr > x_mid else "upper right"
    leg = ax.legend(
        title=f"Gate: {m0_label} p{percentile:g} (Thr={thr:.2f})",
        title_fontsize=8.5,
        fontsize=8.5,
        loc=legend_loc,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.92,
    )
    leg.set_zorder(10)

    return thr, pct_m0, pct_tg


def generate_single_stain_histograms(
    df: pd.DataFrame,
    output_dir: str,
    cofactor: float,
    bins: int,
    percentiles: list,
) -> pd.DataFrame:
    """histograms/ 配下に単染色比較ヒストグラム一式と histogram_summary.csv を生成する。"""
    hist_dir = os.path.join(output_dir, "histograms")
    os.makedirs(hist_dir, exist_ok=True)

    pair_configs = [
        {
            "key": "M1_PE_Cy7",
            "slug": "M0_vs_M1_PE_Cy7",
            "cond": "CD86",
            "target_group": "M1",
            "raw_col": COL_CD86,
            "trans_col": "_cd86_trans",
            "m0_label": "M0 CD86 (PE-Cy7)",
            "tg_label": "M1 CD86 (PE-Cy7)",
            "title": "M1@PE-Cy7 vs M0@PE-Cy7 (CD86)",
            "xlabel": f"{COL_CD86} (ArcSinh, cofactor={cofactor:g})",
        },
        {
            "key": "M2_AF488",
            "slug": "M0_vs_M2_AF488",
            "cond": "CD206",
            "target_group": "M2",
            "raw_col": COL_CD206,
            "trans_col": "_cd206_trans",
            "m0_label": "M0 CD206 (AF488)",
            "tg_label": "M2 CD206 (AF488)",
            "title": "M2@AF488 vs M0@AF488 (CD206)",
            "xlabel": f"{COL_CD206} (ArcSinh, cofactor={cofactor:g})",
        },
    ]

    prepared = {}
    for cfg in pair_configs:
        sub_m0 = df[(df["group"] == "M0") & (df["condition"] == cfg["cond"])]
        sub_tg = df[(df["group"] == cfg["target_group"]) & (df["condition"] == cfg["cond"])]
        if sub_m0.empty or sub_tg.empty:
            raise ValueError(f"必須データ '{cfg['key']}' が見つかりません。")

        m0_t = sub_m0[cfg["trans_col"]].values
        tg_t = sub_tg[cfg["trans_col"]].values
        m0_r = sub_m0[cfg["raw_col"]].values
        tg_r = sub_tg[cfg["raw_col"]].values

        xlim = _compute_quantile_limits([m0_t, tg_t], q_low=0.05, q_high=99.95, margin_frac=0.06)
        bin_edges = np.linspace(xlim[0], xlim[1], bins + 1)
        max_c = max(int(np.histogram(m0_t, bins=bin_edges)[0].max()), int(np.histogram(tg_t, bins=bin_edges)[0].max()))
        y_upper = max(10, int(np.ceil(max_c * 1.26)))

        prepared[cfg["key"]] = {
            "cfg": cfg,
            "sub_m0": sub_m0,
            "sub_tg": sub_tg,
            "m0_t": m0_t,
            "tg_t": tg_t,
            "m0_r": m0_r,
            "tg_r": tg_r,
            "xlim": xlim,
            "bin_edges": bin_edges,
            "y_upper": y_upper,
        }

    # 各パーセンタイルで単体図と 1×2 並列図を出力
    stats_by_pair = {cfg["key"]: {} for cfg in pair_configs}
    for pct in percentiles:
        pct_tag = f"p{int(pct)}"

        # 単体図 2 枚
        for cfg in pair_configs:
            d = prepared[cfg["key"]]
            fig, ax = plt.subplots(figsize=(7.8, 4.9), dpi=200)
            thr, p_m0, p_tg = _draw_m0_stained_gate_panel(
                ax=ax,
                m0_trans=d["m0_t"],
                tg_trans=d["tg_t"],
                m0_raw=d["m0_r"],
                tg_raw=d["tg_r"],
                m0_label=cfg["m0_label"],
                tg_label=cfg["tg_label"],
                tg_color=GROUP_COLORS[cfg["target_group"]],
                percentile=pct,
                xlim=d["xlim"],
                bin_edges=d["bin_edges"],
                y_upper=d["y_upper"],
                xlabel=cfg["xlabel"],
                title=f"{cfg['title']} — Gate {pct_tag}",
                show_ylabel=True,
            )
            stats_by_pair[cfg["key"]][pct] = (thr, p_m0, p_tg)
            plt.tight_layout()
            out_single = os.path.join(hist_dir, f"hist_{cfg['slug']}_{pct_tag}.png")
            fig.savefig(out_single, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved: {out_single} | Thr={thr:.2f} | M0={p_m0:.1f}%, {cfg['target_group']}={p_tg:.1f}%")

        # 1×2 並列比較図
        fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0), dpi=200)
        for idx, cfg in enumerate(pair_configs):
            d = prepared[cfg["key"]]
            _draw_m0_stained_gate_panel(
                ax=axes[idx],
                m0_trans=d["m0_t"],
                tg_trans=d["tg_t"],
                m0_raw=d["m0_r"],
                tg_raw=d["tg_r"],
                m0_label=cfg["m0_label"],
                tg_label=cfg["tg_label"],
                tg_color=GROUP_COLORS[cfg["target_group"]],
                percentile=pct,
                xlim=d["xlim"],
                bin_edges=d["bin_edges"],
                y_upper=d["y_upper"],
                xlabel=cfg["xlabel"],
                title=cfg["title"],
                show_ylabel=(idx == 0),
            )
        fig.suptitle(
            f"Single-Stain Comparison vs M0 Stained Control ({pct_tag}) — Gated & After Unmixing",
            fontsize=13.5,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        out_pair = os.path.join(hist_dir, f"hist_M1_M2_pair_{pct_tag}_1x2.png")
        fig.savefig(out_pair, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out_pair}")

    # サマリー CSV
    rows = []
    for cfg in pair_configs:
        d = prepared[cfg["key"]]
        fmo_sample = d["sub_m0"]["sample_name"].iloc[0]
        thr95, p95_m0, p95_tg = stats_by_pair[cfg["key"]].get(95.0, (float("nan"), float("nan"), float("nan")))
        thr99, p99_m0, p99_tg = stats_by_pair[cfg["key"]].get(99.0, (float("nan"), float("nan"), float("nan")))

        for sub, grp, pos95, pos99 in (
            (d["sub_m0"], "M0", p95_m0, p99_m0),
            (d["sub_tg"], cfg["target_group"], p95_tg, p99_tg),
        ):
            vals_r = sub[cfg["raw_col"]].values
            vals_t = sub[cfg["trans_col"]].values
            rows.append(
                {
                    "comparison": cfg["key"],
                    "marker_column": cfg["raw_col"],
                    "well": sub["well"].iloc[0],
                    "group": grp,
                    "condition": cfg["cond"],
                    "sample_name": sub["sample_name"].iloc[0],
                    "n_events": len(sub),
                    "raw_median": float(np.median(vals_r)),
                    "arcsinh_median": float(np.median(vals_t)),
                    "fmo_control_sample": fmo_sample,
                    "thr_p95_arcsinh": thr95,
                    "pos_pct_p95": pos95,
                    "thr_p99_arcsinh": thr99,
                    "pos_pct_p99": pos99,
                }
            )
    df_summary = pd.DataFrame(rows)
    summary_path = os.path.join(output_dir, "histogram_summary.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"  Saved: {summary_path}")
    return df_summary


def _compute_point_densities(x: np.ndarray, y: np.ndarray, xlim: tuple, ylim: tuple, bins_2d: int = 120) -> tuple:
    """2D ヒストグラムから各点の局所密度を算出し、密度昇順にソートして返す。"""
    counts, x_edges, y_edges = np.histogram2d(x, y, bins=bins_2d, range=[xlim, ylim])
    ix = np.clip(np.searchsorted(x_edges, x, side="right") - 1, 0, bins_2d - 1)
    iy = np.clip(np.searchsorted(y_edges, y, side="right") - 1, 0, bins_2d - 1)
    z = np.maximum(counts[ix, iy], 1.0)
    order = np.argsort(z)
    return x[order], y[order], z[order], float(max(counts.max(), 1.0))


def generate_costain_scatter(
    df: pd.DataFrame,
    output_dir: str,
    cofactor: float,
    seed: int = 42,
) -> pd.DataFrame:
    """scatter_by_phenotype/ 配下に共染色の表現型別 2D 散布図 (ゲート線なし) を生成する。"""
    scatter_dir = os.path.join(output_dir, "scatter_by_phenotype")
    indiv_dir = os.path.join(scatter_dir, "individual")
    os.makedirs(indiv_dir, exist_ok=True)

    df_co = df[df["condition"] == "co"]
    if df_co.empty:
        raise ValueError("共染色 ('co') データが見つかりません。")

    xlim = _compute_quantile_limits([df_co["_cd86_trans"].values], q_low=0.1, q_high=99.9, margin_frac=0.06)
    ylim = _compute_quantile_limits([df_co["_cd206_trans"].values], q_low=0.1, q_high=99.9, margin_frac=0.06)

    shared_vmax = 1.0
    for g in GROUP_ORDER:
        sub_g = df_co[df_co["group"] == g]
        if not sub_g.empty:
            _, _, _, vmax_g = _compute_point_densities(
                sub_g["_cd86_trans"].values, sub_g["_cd206_trans"].values, xlim, ylim, bins_2d=120
            )
            shared_vmax = max(shared_vmax, vmax_g)

    xlabel = f"CD86: {COL_CD86} (ArcSinh, cofactor={cofactor:g})"
    ylabel = f"CD206: {COL_CD206} (ArcSinh, cofactor={cofactor:g})"

    def _draw_panel(ax, sub_g: pd.DataFrame, title: str, show_ylabel: bool):
        x = sub_g["_cd86_trans"].values
        y = sub_g["_cd206_trans"].values
        xs, ys, zs, _ = _compute_point_densities(x, y, xlim, ylim, bins_2d=120)
        sc = ax.scatter(
            xs,
            ys,
            c=zs,
            cmap="jet",
            norm=LogNorm(vmin=1.0, vmax=shared_vmax),
            s=3.0,
            linewidths=0,
            alpha=0.85,
            rasterized=True,
        )
        med_cd86 = float(np.median(sub_g[COL_CD86].values))
        med_af488 = float(np.median(sub_g[COL_CD206].values))
        ax.text(
            0.97,
            0.96,
            f"n={len(sub_g):,}\nCD86 Med={med_cd86:,.0f}\nCD206 Med={med_af488:,.0f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.2,
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.88),
        )
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel(xlabel, fontsize=10.5)
        if show_ylabel:
            ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9.5)
        return sc

    # 1. 1×3 並列比較図
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200, sharex=True, sharey=True, layout="constrained")
    last_sc = None
    for idx, g in enumerate(GROUP_ORDER):
        sub_g = df_co[df_co["group"] == g]
        well = sub_g["well"].iloc[0]
        last_sc = _draw_panel(axes[idx], sub_g, f"{well}: {g} Co-stain", show_ylabel=(idx == 0))
    if last_sc is not None:
        fig.colorbar(last_sc, ax=axes.ravel().tolist(), label="Event Density (count/bin)", shrink=0.9, pad=0.02)
    fig.suptitle(
        "Co-stain by Phenotype (PE-Cy7 vs AF488) — Gated & After Unmixing",
        fontsize=13.5,
        fontweight="bold",
    )
    out_1x3 = os.path.join(scatter_dir, "scatter_by_phenotype_1x3.png")
    fig.savefig(out_1x3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_1x3}")

    # 2. 単体散布図 3 枚
    for g in GROUP_ORDER:
        sub_g = df_co[df_co["group"] == g]
        well = sub_g["well"].iloc[0]
        fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=200, layout="constrained")
        sc = _draw_panel(ax, sub_g, f"{well}: {g} Co-stain (Gated, After Unmixing)", show_ylabel=True)
        fig.colorbar(sc, ax=ax, label="Event Density (count/bin)", shrink=0.92, pad=0.02)
        out_ind = os.path.join(indiv_dir, f"scatter_{g}_co.png")
        fig.savefig(out_ind, dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"  Saved 3 individual scatter plots in: {indiv_dir}")

    # 3. 3群重ね描き散布図
    xs_list, ys_list, cs_list = [], [], []
    medians = {}
    rows = []
    for g in GROUP_ORDER:
        sub_g = df_co[df_co["group"] == g]
        gx = sub_g["_cd86_trans"].values
        gy = sub_g["_cd206_trans"].values
        xs_list.append(gx)
        ys_list.append(gy)
        cs_list.extend([GROUP_COLORS[g]] * len(sub_g))
        medians[g] = (float(np.median(gx)), float(np.median(gy)))
        rows.append(
            {
                "well": sub_g["well"].iloc[0],
                "group": g,
                "condition": "co",
                "sample_name": sub_g["sample_name"].iloc[0],
                "n_events": len(sub_g),
                "pe_cy7_raw_median": float(np.median(sub_g[COL_CD86].values)),
                "pe_cy7_arcsinh_median": medians[g][0],
                "af488_raw_median": float(np.median(sub_g[COL_CD206].values)),
                "af488_arcsinh_median": medians[g][1],
            }
        )

    x_all = np.concatenate(xs_list)
    y_all = np.concatenate(ys_list)
    c_all = np.array(cs_list)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x_all))

    fig, ax = plt.subplots(figsize=(7.8, 6.0), dpi=200)
    ax.scatter(
        x_all[perm],
        y_all[perm],
        c=c_all[perm],
        s=3.5,
        alpha=0.22,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )
    for g in GROUP_ORDER:
        mx, my = medians[g]
        ax.scatter(
            [mx],
            [my],
            color=GROUP_COLORS[g],
            edgecolor="black",
            linewidth=1.3,
            s=80,
            marker="o",
            zorder=6,
            label=f"{g} Co-stain (n={len(df_co[df_co['group'] == g]):,})",
        )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title("Co-stain Overlay (M0 / M1 / M2) — Gated & After Unmixing", fontsize=12.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9.5)
    ax.legend(fontsize=9, loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.92)
    plt.tight_layout()
    out_ov = os.path.join(scatter_dir, "scatter_overlay_M0_M1_M2.png")
    fig.savefig(out_ov, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_ov}")

    df_summary = pd.DataFrame(rows)
    summary_path = os.path.join(output_dir, "costain_scatter_summary.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"  Saved: {summary_path}")
    return df_summary


def main():
    parser = argparse.ArgumentParser(
        description="J774A.1_IF_M0_M1_M2 (gated & after_unmixing) の単染色 M0 基準ヒストグラムと共染色散布図を生成"
    )
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV_PATH, help="入力結合 CSV のパス")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="出力ディレクトリ")
    parser.add_argument("--min-fsc", type=float, default=200000.0, help="FSC - Area 下限閾値")
    parser.add_argument("--min-ssc", type=float, default=200000.0, help="SSC - Area 下限閾値")
    parser.add_argument("--cofactor", type=float, default=COFACTOR, help="ArcSinh cofactor")
    parser.add_argument("--bins", type=int, default=200, help="ヒストグラムのビン数")
    parser.add_argument(
        "--percentiles",
        nargs="+",
        type=float,
        default=[95.0, 99.0],
        help="基準 M0 単染色のパーセンタイル閾値 (デフォルト: 95 99)",
    )
    args = parser.parse_args()

    apply_publication_style()
    configure_japanese_font()
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_and_filter_csv(args.csv, cofactor=args.cofactor, min_fsc=args.min_fsc, min_ssc=args.min_ssc)
    generate_single_stain_histograms(
        df, args.output_dir, cofactor=args.cofactor, bins=args.bins, percentiles=args.percentiles
    )
    generate_costain_scatter(df, args.output_dir, cofactor=args.cofactor)


if __name__ == "__main__":
    main()
