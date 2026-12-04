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
from src.gating import apply_gate_mask, load_gate_json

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
    gate_dict: dict = None,
) -> pd.DataFrame:
    """CSV を読み込み、FSC-A / SSC-A ゲート（閾値または 2D ゲート JSON）と ArcSinh 変換列を適用する。"""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"結合 CSV が見つかりません: {csv_path}")

    df = pd.read_csv(
        csv_path,
        dtype={"well": str, "group": str, "condition": str, "sample_name": str},
    )
    for col in (COL_CD86, COL_CD206, "FSC - Area", "SSC - Area"):
        if col not in df.columns:
            raise KeyError(f"必須カラム '{col}' が CSV に存在しません。")

    if gate_dict is not None:
        mask = apply_gate_mask(df, gate_dict)
    else:
        mask = pd.Series(True, index=df.index)
        if min_fsc is not None:
            mask &= df["FSC - Area"] > min_fsc
        if min_ssc is not None:
            mask &= df["SSC - Area"] > min_ssc
    filtered = df[mask].copy()
    if filtered.empty:
        raise ValueError("散乱光フィルタ後に残存イベントがありません。")

    filtered["condition"] = (
        filtered["condition"]
        .astype(str)
        .str.rstrip(".")
        .replace({"coStained": "co", "costained": "co", "co_stained": "co"})
    )
    filtered["_cd86_trans"] = np.arcsinh(filtered[COL_CD86].values / cofactor)
    filtered["_cd206_trans"] = np.arcsinh(filtered[COL_CD206].values / cofactor)
    return filtered


def _compute_quantile_limits(arrays: list, q_low: float, q_high: float, margin_frac: float) -> tuple:
    """複数配列のパーセンタイル範囲に余白を加えた (low, high) を返す。"""
    vals = np.concatenate(arrays)
    lo, hi = np.percentile(vals, [q_low, q_high])
    span = float(hi - lo) if hi > lo else 1.0
    return (float(lo - span * margin_frac), float(hi + span * margin_frac))


def _draw_gate_histogram_panel(
    ax,
    trace_specs: list,
    ref_trans: np.ndarray,
    ref_label: str,
    percentile: float,
    xlim: tuple,
    bin_edges: np.ndarray,
    y_upper: int,
    xlabel: str,
    title: str,
    show_ylabel: bool = True,
) -> tuple:
    """基準配列の上位パーセンタイルを閾値とした単染色比較ヒストグラムを描画する。"""
    thr = float(np.percentile(ref_trans, percentile))
    pct_results = []

    for vals_t, vals_r, color, name_label in trace_specs:
        pct_pos = float(100.0 * np.mean(vals_t > thr))
        med_raw = float(np.median(vals_r))
        pct_results.append(pct_pos)
        label = f"{name_label} (Med={med_raw:,.0f}, Pos={pct_pos:.1f}%)"
        ax.hist(vals_t, bins=bin_edges, histtype="stepfilled", alpha=0.22, color=color)
        ax.hist(vals_t, bins=bin_edges, histtype="step", linewidth=1.8, color=color, label=label)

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
        title=f"Gate: {ref_label} p{percentile:g} (Thr={thr:.2f})",
        title_fontsize=8.5,
        fontsize=8.3,
        loc=legend_loc,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.92,
    )
    leg.set_zorder(10)

    return thr, pct_results


def _has_all_single_stain_groups(df: pd.DataFrame) -> bool:
    """全表現型 (M0/M1/M2) に CD86 と CD206 の両単染色データが揃っているか判定する。"""
    for cond in ("CD86", "CD206"):
        for g in GROUP_ORDER:
            if df[(df["group"] == g) & (df["condition"] == cond)].empty:
                return False
    return True


def generate_single_stain_histograms(
    df: pd.DataFrame,
    output_dir: str,
    cofactor: float,
    bins: int,
    percentiles: list,
) -> pd.DataFrame:
    """histograms/ 配下に単染色比較ヒストグラム一式 (M0基準 / M1vsM2反対極 / 3群重ね描き) と histogram_summary.csv を生成する。"""
    hist_dir = os.path.join(output_dir, "histograms")
    os.makedirs(hist_dir, exist_ok=True)

    rows = []

    # ------------------------------------------------------------------
    # 1. 従来どおりの M0 単染色基準 2群比較 (M1@PE-Cy7 vs M0, M2@AF488 vs M0)
    # ------------------------------------------------------------------
    m0_pair_configs = [
        {
            "key": "M1_PE_Cy7",
            "slug": "M0_vs_M1_PE_Cy7",
            "cond": "CD86",
            "ref_group": "M0",
            "target_group": "M1",
            "raw_col": COL_CD86,
            "trans_col": "_cd86_trans",
            "ref_label": "M0 CD86 (PE-Cy7)",
            "tg_label": "M1 CD86 (PE-Cy7)",
            "title": "M1@PE-Cy7 vs M0@PE-Cy7 (CD86)",
            "xlabel": f"{COL_CD86} (ArcSinh, cofactor={cofactor:g})",
        },
        {
            "key": "M2_AF488",
            "slug": "M0_vs_M2_AF488",
            "cond": "CD206",
            "ref_group": "M0",
            "target_group": "M2",
            "raw_col": COL_CD206,
            "trans_col": "_cd206_trans",
            "ref_label": "M0 CD206 (AF488)",
            "tg_label": "M2 CD206 (AF488)",
            "title": "M2@AF488 vs M0@AF488 (CD206)",
            "xlabel": f"{COL_CD206} (ArcSinh, cofactor={cofactor:g})",
        },
    ]

    def _run_2group_suite(pair_configs: list, pair_filename_tpl: str, suptitle_tpl: str, y_mult: float):
        prepared = {}
        for cfg in pair_configs:
            sub_ref = df[(df["group"] == cfg["ref_group"]) & (df["condition"] == cfg["cond"])]
            sub_tg = df[(df["group"] == cfg["target_group"]) & (df["condition"] == cfg["cond"])]
            if sub_ref.empty or sub_tg.empty:
                raise ValueError(f"必須データ '{cfg['key']}' が見つかりません。")

            ref_t = sub_ref[cfg["trans_col"]].values
            tg_t = sub_tg[cfg["trans_col"]].values
            ref_r = sub_ref[cfg["raw_col"]].values
            tg_r = sub_tg[cfg["raw_col"]].values

            xlim = _compute_quantile_limits([ref_t, tg_t], q_low=0.05, q_high=99.95, margin_frac=0.06)
            bin_edges = np.linspace(xlim[0], xlim[1], bins + 1)
            max_c = max(int(np.histogram(ref_t, bins=bin_edges)[0].max()), int(np.histogram(tg_t, bins=bin_edges)[0].max()))
            y_upper = max(10, int(np.ceil(max_c * y_mult)))

            prepared[cfg["key"]] = {
                "cfg": cfg,
                "sub_ref": sub_ref,
                "sub_tg": sub_tg,
                "ref_t": ref_t,
                "tg_t": tg_t,
                "ref_r": ref_r,
                "tg_r": tg_r,
                "xlim": xlim,
                "bin_edges": bin_edges,
                "y_upper": y_upper,
            }

        stats_by_pair = {cfg["key"]: {} for cfg in pair_configs}
        for pct in percentiles:
            pct_tag = f"p{int(pct)}"

            for cfg in pair_configs:
                d = prepared[cfg["key"]]
                fig, ax = plt.subplots(figsize=(7.8, 4.9), dpi=200)
                trace_specs = [
                    (d["ref_t"], d["ref_r"], GROUP_COLORS[cfg["ref_group"]], cfg["ref_label"]),
                    (d["tg_t"], d["tg_r"], GROUP_COLORS[cfg["target_group"]], cfg["tg_label"]),
                ]
                thr, [p_ref, p_tg] = _draw_gate_histogram_panel(
                    ax=ax,
                    trace_specs=trace_specs,
                    ref_trans=d["ref_t"],
                    ref_label=cfg["ref_label"],
                    percentile=pct,
                    xlim=d["xlim"],
                    bin_edges=d["bin_edges"],
                    y_upper=d["y_upper"],
                    xlabel=cfg["xlabel"],
                    title=f"{cfg['title']} — Gate {pct_tag}",
                    show_ylabel=True,
                )
                stats_by_pair[cfg["key"]][pct] = (thr, p_ref, p_tg)
                plt.tight_layout()
                out_single = os.path.join(hist_dir, f"hist_{cfg['slug']}_{pct_tag}.png")
                fig.savefig(out_single, dpi=200, bbox_inches="tight")
                plt.close(fig)
                print(
                    f"  Saved: {out_single} | Thr={thr:.2f} | "
                    f"{cfg['ref_group']}={p_ref:.1f}%, {cfg['target_group']}={p_tg:.1f}%"
                )

            fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0), dpi=200)
            for idx, cfg in enumerate(pair_configs):
                d = prepared[cfg["key"]]
                trace_specs = [
                    (d["ref_t"], d["ref_r"], GROUP_COLORS[cfg["ref_group"]], cfg["ref_label"]),
                    (d["tg_t"], d["tg_r"], GROUP_COLORS[cfg["target_group"]], cfg["tg_label"]),
                ]
                _draw_gate_histogram_panel(
                    ax=axes[idx],
                    trace_specs=trace_specs,
                    ref_trans=d["ref_t"],
                    ref_label=cfg["ref_label"],
                    percentile=pct,
                    xlim=d["xlim"],
                    bin_edges=d["bin_edges"],
                    y_upper=d["y_upper"],
                    xlabel=cfg["xlabel"],
                    title=cfg["title"],
                    show_ylabel=(idx == 0),
                )
            fig.suptitle(suptitle_tpl.format(pct_tag=pct_tag), fontsize=13.5, fontweight="bold", y=1.02)
            plt.tight_layout()
            out_pair = os.path.join(hist_dir, pair_filename_tpl.format(pct_tag=pct_tag))
            fig.savefig(out_pair, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved: {out_pair}")

        for cfg in pair_configs:
            d = prepared[cfg["key"]]
            fmo_sample = d["sub_ref"]["sample_name"].iloc[0]
            thr95, p95_ref, p95_tg = stats_by_pair[cfg["key"]].get(95.0, (float("nan"), float("nan"), float("nan")))
            thr99, p99_ref, p99_tg = stats_by_pair[cfg["key"]].get(99.0, (float("nan"), float("nan"), float("nan")))

            for sub, grp, pos95, pos99 in (
                (d["sub_ref"], cfg["ref_group"], p95_ref, p99_ref),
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

    _run_2group_suite(
        m0_pair_configs,
        pair_filename_tpl="hist_M1_M2_pair_{pct_tag}_1x2.png",
        suptitle_tpl="Single-Stain Comparison vs M0 Stained Control ({pct_tag}) — Gated & After Unmixing",
        y_mult=1.26,
    )

    # ------------------------------------------------------------------
    # 2. 全6単染色ウェル (A02/B02/C02, A03/B03/C03) が揃っている場合:
    #    (a) M1 vs M2 反対極直接比較 (p95 / p99)
    #    (b) M0 / M1 / M2 3群重ね描き (p95 / p99)
    # ------------------------------------------------------------------
    if _has_all_single_stain_groups(df):
        opp_pair_configs = [
            {
                "key": "M1_vs_M2_PE_Cy7",
                "slug": "M2ref_vs_M1_PE_Cy7",
                "cond": "CD86",
                "ref_group": "M2",
                "target_group": "M1",
                "raw_col": COL_CD86,
                "trans_col": "_cd86_trans",
                "ref_label": "M2 CD86 (PE-Cy7)",
                "tg_label": "M1 CD86 (PE-Cy7)",
                "title": "M1@PE-Cy7 vs M2@PE-Cy7 (CD86)",
                "xlabel": f"{COL_CD86} (ArcSinh, cofactor={cofactor:g})",
            },
            {
                "key": "M2_vs_M1_AF488",
                "slug": "M1ref_vs_M2_AF488",
                "cond": "CD206",
                "ref_group": "M1",
                "target_group": "M2",
                "raw_col": COL_CD206,
                "trans_col": "_cd206_trans",
                "ref_label": "M1 CD206 (AF488)",
                "tg_label": "M2 CD206 (AF488)",
                "title": "M2@AF488 vs M1@AF488 (CD206)",
                "xlabel": f"{COL_CD206} (ArcSinh, cofactor={cofactor:g})",
            },
        ]
        _run_2group_suite(
            opp_pair_configs,
            pair_filename_tpl="hist_opposite_pole_M1_vs_M2_{pct_tag}_1x2.png",
            suptitle_tpl="Single-Stain Opposite-Pole Comparison (M1 vs M2, {pct_tag}) — Gated & After Unmixing",
            y_mult=1.34,
        )

        # (b) M0 / M1 / M2 3群重ね描き
        overlay_configs = [
            {
                "key": "3groups_PE_Cy7",
                "cond": "CD86",
                "ref_group": "M2",
                "raw_col": COL_CD86,
                "trans_col": "_cd86_trans",
                "ref_label": "M2 CD86",
                "title": "CD86 Single-Stain: M0 vs M1 vs M2 (PE-Cy7)",
                "xlabel": f"{COL_CD86} (ArcSinh, cofactor={cofactor:g})",
            },
            {
                "key": "3groups_AF488",
                "cond": "CD206",
                "ref_group": "M1",
                "raw_col": COL_CD206,
                "trans_col": "_cd206_trans",
                "ref_label": "M1 CD206",
                "title": "CD206 Single-Stain: M0 vs M1 vs M2 (AF488)",
                "xlabel": f"{COL_CD206} (ArcSinh, cofactor={cofactor:g})",
            },
        ]
        ov_prepared = {}
        for cfg in overlay_configs:
            subs = {g: df[(df["group"] == g) & (df["condition"] == cfg["cond"])] for g in GROUP_ORDER}
            arrays_t = [subs[g][cfg["trans_col"]].values for g in GROUP_ORDER]
            xlim = _compute_quantile_limits(arrays_t, q_low=0.05, q_high=99.95, margin_frac=0.06)
            bin_edges = np.linspace(xlim[0], xlim[1], bins + 1)
            max_c = max(int(np.histogram(arr, bins=bin_edges)[0].max()) for arr in arrays_t)
            y_upper = max(10, int(np.ceil(max_c * 1.38)))
            ov_prepared[cfg["key"]] = {
                "cfg": cfg,
                "subs": subs,
                "xlim": xlim,
                "bin_edges": bin_edges,
                "y_upper": y_upper,
            }

        ov_stats = {cfg["key"]: {} for cfg in overlay_configs}
        for pct in percentiles:
            pct_tag = f"p{int(pct)}"
            fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2), dpi=200)
            for idx, cfg in enumerate(overlay_configs):
                d = ov_prepared[cfg["key"]]
                subs = d["subs"]
                trace_specs = [
                    (
                        subs[g][cfg["trans_col"]].values,
                        subs[g][cfg["raw_col"]].values,
                        GROUP_COLORS[g],
                        f"{g} {cfg['cond']}",
                    )
                    for g in GROUP_ORDER
                ]
                ref_t = subs[cfg["ref_group"]][cfg["trans_col"]].values
                thr, pct_list = _draw_gate_histogram_panel(
                    ax=axes[idx],
                    trace_specs=trace_specs,
                    ref_trans=ref_t,
                    ref_label=cfg["ref_label"],
                    percentile=pct,
                    xlim=d["xlim"],
                    bin_edges=d["bin_edges"],
                    y_upper=d["y_upper"],
                    xlabel=cfg["xlabel"],
                    title=cfg["title"],
                    show_ylabel=(idx == 0),
                )
                ov_stats[cfg["key"]][pct] = (thr, dict(zip(GROUP_ORDER, pct_list)))

            fig.suptitle(
                f"Single-Stain 3-Group Overlay (M0 / M1 / M2, Gate: Opposite-Pole {pct_tag}) — Gated & After Unmixing",
                fontsize=13.2,
                fontweight="bold",
                y=1.02,
            )
            plt.tight_layout()
            out_ov = os.path.join(hist_dir, f"hist_3groups_M0_M1_M2_{pct_tag}_1x2.png")
            fig.savefig(out_ov, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved: {out_ov}")

        for cfg in overlay_configs:
            d = ov_prepared[cfg["key"]]
            subs = d["subs"]
            fmo_sample = subs[cfg["ref_group"]]["sample_name"].iloc[0]
            thr95, p95_map = ov_stats[cfg["key"]].get(95.0, (float("nan"), {}))
            thr99, p99_map = ov_stats[cfg["key"]].get(99.0, (float("nan"), {}))
            for g in GROUP_ORDER:
                sub = subs[g]
                vals_r = sub[cfg["raw_col"]].values
                vals_t = sub[cfg["trans_col"]].values
                rows.append(
                    {
                        "comparison": cfg["key"],
                        "marker_column": cfg["raw_col"],
                        "well": sub["well"].iloc[0],
                        "group": g,
                        "condition": cfg["cond"],
                        "sample_name": sub["sample_name"].iloc[0],
                        "n_events": len(sub),
                        "raw_median": float(np.median(vals_r)),
                        "arcsinh_median": float(np.median(vals_t)),
                        "fmo_control_sample": fmo_sample,
                        "thr_p95_arcsinh": thr95,
                        "pos_pct_p95": p95_map.get(g, float("nan")),
                        "thr_p99_arcsinh": thr99,
                        "pos_pct_p99": p99_map.get(g, float("nan")),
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
    parser.add_argument("--no-gate", action="store_true", help="入力 CSV に対して追加の散乱光フィルタを掛けない")
    parser.add_argument("--gate-json", type=str, default=None, help="GUI等で作成した2Dゲート JSON ファイルパス")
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

    gate_dict = None if args.no_gate else (load_gate_json(args.gate_json) if args.gate_json else None)
    fsc_th = None if args.no_gate else args.min_fsc
    ssc_th = None if args.no_gate else args.min_ssc
    df = load_and_filter_csv(
        args.csv, cofactor=args.cofactor, min_fsc=fsc_th, min_ssc=ssc_th, gate_dict=gate_dict
    )
    generate_single_stain_histograms(
        df, args.output_dir, cofactor=args.cofactor, bins=args.bins, percentiles=args.percentiles
    )
    generate_costain_scatter(df, args.output_dir, cofactor=args.cofactor)


if __name__ == "__main__":
    main()
