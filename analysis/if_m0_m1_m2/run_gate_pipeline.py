"""
ゲート条件別（ungated / gated/<gate_name>）に、
  1. FSC-A vs SSC-A ゲート概要図 (fsc_ssc_gate_overview.png / fsc_ssc_overview.png)
  2. CSV 出力 (wells + combined)
  3. 単染色比較ヒストグラム + 共染色散布図
  4. 共染色分極の統計解析 (univariate / PERMANOVA / 5-fold CV / 象限検定 + fig1〜fig5)
を一括実行し、フォルダを整理して保存する統合パイプラインランナー。

Usage:
    ./venv/bin/python analysis/if_m0_m1_m2/run_gate_pipeline.py \
      --data-dir "data/J774A.1_IF_CD86_CD206/96 Well Plate (standard) - 1/Sample Group - 1/Unmixing" \
      --dataset-name J774A.1_IF_CD86_CD206 \
      --mode gated \
      --gate-name custom_gate \
      --gate-json "analysis/results/J774A.1_IF_CD86_CD206/gated/custom_gate/fsc_ssc_gate.json"
"""

import argparse
import glob
import os
import sys

import fcsparser
import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.if_m0_m1_m2.analyze_costain_polarization import (
    COL_CD86,
    COL_CD206,
    has_true_fmo_controls,
    plot_fig1_violin_box,
    plot_fig2_effect_sizes,
    plot_fig3_quadrant_baseline,
    plot_fig4_2d_cv,
    plot_fig5_true_fmo_quadrants,
    run_multivariate_analysis,
    run_quadrant_baseline_analysis,
    run_true_fmo_quadrant_analysis,
    run_univariate_analysis,
)
from analysis.if_m0_m1_m2.export_if_m0_m1_m2_csv import export_stage_csv
from analysis.if_m0_m1_m2.run_if_m0_m1_m2_plots import (
    GROUP_ORDER,
    _compute_point_densities,
    configure_japanese_font,
    generate_costain_scatter,
    generate_single_stain_histograms,
    load_and_filter_csv,
)
from config import COFACTOR, RESULTS_DIR, apply_publication_style
from src.gating import (
    DEFAULT_X_COL,
    DEFAULT_Y_COL,
    GATE_FILENAME,
    apply_gate_values,
    describe_gate,
    load_gate_json,
    save_gate_json,
    validate_gate_dict,
)


def plot_fsc_ssc_gate_overview(
    data_dir: str,
    out_png: str,
    gate_dict: dict = None,
    min_fsc: float = None,
    min_ssc: float = None,
    title_label: str = "",
    max_plot_points: int = 36000,
) -> dict:
    """data_dir 内の全 .fcs を統合し、FSC-A vs SSC-A 密度散布図＋ゲート境界図を出力する。"""
    fcs_files = sorted(glob.glob(os.path.join(data_dir, "*.fcs")))
    if not fcs_files:
        raise FileNotFoundError(f".fcs ファイルが見つかりません: {data_dir}")

    fsc_all, ssc_all = [], []
    for fp in fcs_files:
        _, df_fcs = fcsparser.parse(fp, reformat_meta=True)
        if DEFAULT_X_COL not in df_fcs.columns or DEFAULT_Y_COL not in df_fcs.columns:
            continue
        fsc_all.append(np.asarray(df_fcs[DEFAULT_X_COL].to_numpy(), dtype=float))
        ssc_all.append(np.asarray(df_fcs[DEFAULT_Y_COL].to_numpy(), dtype=float))

    x_full = np.concatenate(fsc_all)
    y_full = np.concatenate(ssc_all)
    valid = np.isfinite(x_full) & np.isfinite(y_full)
    x_full = x_full[valid]
    y_full = y_full[valid]

    total_events = int(len(x_full))
    if gate_dict is not None:
        g = validate_gate_dict(gate_dict)
        mask = apply_gate_values(x_full, y_full, g)
        gate_desc = describe_gate(g)
    elif min_fsc is not None or min_ssc is not None:
        g = None
        mask = np.ones(total_events, dtype=bool)
        if min_fsc is not None:
            mask &= x_full > min_fsc
        if min_ssc is not None:
            mask &= y_full > min_ssc
        gate_desc = f"Threshold (FSC > {min_fsc or 0:,.0f}, SSC > {min_ssc or 0:,.0f})"
    else:
        g = None
        mask = np.ones(total_events, dtype=bool)
        gate_desc = "Ungated (All events)"

    gated_events = int(np.sum(mask))
    pct_gated = (100.0 * gated_events / total_events) if total_events > 0 else 0.0

    if total_events > max_plot_points:
        idx = np.linspace(0, total_events - 1, max_plot_points, dtype=int)
        xp, yp = x_full[idx], y_full[idx]
    else:
        xp, yp = x_full, y_full

    x_hi = float(max(500_000.0, np.percentile(x_full, 99.85) * 1.12))
    y_hi = float(max(500_000.0, np.percentile(y_full, 99.85) * 1.12))
    xlim = (-0.04 * x_hi, x_hi)
    ylim = (-0.04 * y_hi, y_hi)

    apply_publication_style()
    configure_japanese_font()

    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=200, layout="constrained")
    xs, ys, zs, vmax = _compute_point_densities(xp, yp, xlim, ylim, bins_2d=140)
    sc = ax.scatter(
        xs,
        ys,
        c=zs,
        cmap="jet",
        norm=LogNorm(vmin=1.0, vmax=max(vmax, 1.0)),
        s=2.6,
        linewidths=0,
        alpha=0.82,
        rasterized=True,
    )
    fig.colorbar(sc, ax=ax, label="Event Density (count/bin)", shrink=0.9, pad=0.02)

    if g is not None:
        if g["gate_type"] == "rectangle":
            rect = Rectangle(
                (g["x_min"], g["y_min"]),
                g["x_max"] - g["x_min"],
                g["y_max"] - g["y_min"],
                linewidth=2.2,
                edgecolor="#0b57d0",
                facecolor=(31 / 255, 111 / 255, 235 / 255, 0.08),
                zorder=6,
            )
            ax.add_patch(rect)
        else:
            t = np.linspace(0.0, 2.0 * np.pi, 256)
            rad = np.deg2rad(g["angle_deg"])
            cos_t, sin_t = np.cos(rad), np.sin(rad)
            u = g["rx"] * np.cos(t)
            v = g["ry"] * np.sin(t)
            ex = g["cx"] + u * cos_t - v * sin_t
            ey = g["cy"] + u * sin_t + v * cos_t
            ax.fill(ex, ey, color=(31 / 255, 111 / 255, 235 / 255, 0.08), zorder=5)
            ax.plot(ex, ey, color="#0b57d0", linewidth=2.2, zorder=6)
    elif min_fsc is not None or min_ssc is not None:
        if min_fsc is not None:
            ax.axvline(min_fsc, color="#0b57d0", linestyle="--", linewidth=2.0, zorder=6)
        if min_ssc is not None:
            ax.axhline(min_ssc, color="#0b57d0", linestyle="--", linewidth=2.0, zorder=6)

    ax.text(
        0.03,
        0.97,
        f"{title_label}\nGated: {gated_events:,} / {total_events:,} ({pct_gated:.1f}%)\n{gate_desc}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.6,
        color="#111111",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#0b57d0", alpha=0.92),
        zorder=8,
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val / 1e6:.1f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val / 1e6:.1f}"))
    ax.set_xlabel("FSC - Area ($\\times 10^6$)", fontsize=11)
    ax.set_ylabel("SSC - Area ($\\times 10^6$)", fontsize=11)
    ax.set_title(f"FSC-A / SSC-A Gate Overview — {title_label}", fontsize=12.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved gate overview: {out_png}")
    return {
        "total_events": total_events,
        "gated_events": gated_events,
        "pct_gated": pct_gated,
    }


def run_full_pipeline_for_gate(
    data_dir: str,
    dataset_name: str,
    mode: str,
    gate_name: str = None,
    gate_dict: dict = None,
    min_fsc: float = None,
    min_ssc: float = None,
    stage: str = "after",
    existing_combined_csv: str = None,
    results_root: str = RESULTS_DIR,
    cofactor: float = COFACTOR,
    has_sraw_pairs: bool = True,
) -> dict:
    """
    指定モード ("ungated" または "gated")・ゲート名ごとにフォルダを分け、
    CSV・概要図・ヒストグラム・散布図・分極統計解析をすべて生成する。
    """
    if mode not in ("ungated", "gated"):
        raise ValueError(f"mode は 'ungated' または 'gated' のみ指定可能です: {mode!r}")
    if mode == "gated" and not gate_name:
        raise ValueError("mode == 'gated' の場合は gate_name が必須です。")

    if mode == "ungated":
        target_root = os.path.join(results_root, dataset_name, "ungated")
        overview_name = "fsc_ssc_overview.png"
        title_label = "Ungated (No Scatter Gate)"
        active_gate = None
        fsc_th, ssc_th = None, None
    else:
        target_root = os.path.join(results_root, dataset_name, "gated", gate_name)
        overview_name = "fsc_ssc_gate_overview.png"
        title_label = f"Gated: {gate_name}"
        active_gate = validate_gate_dict(gate_dict) if gate_dict is not None else None
        fsc_th, ssc_th = (None, None) if active_gate is not None else (min_fsc, min_ssc)

    os.makedirs(target_root, exist_ok=True)
    if active_gate is not None:
        save_gate_json(active_gate, os.path.join(target_root, GATE_FILENAME))

    # 1. CSV 出力（既に作成済みの場合はスキップ）
    csv_root = os.path.join(target_root, "csv")
    if existing_combined_csv and os.path.isfile(existing_combined_csv):
        combined_csv = existing_combined_csv
    elif has_sraw_pairs:
        combined_csv = export_stage_csv(
            data_dir=data_dir,
            output_dir=csv_root,
            stage=stage,
            min_fsc=fsc_th,
            min_ssc=ssc_th,
            gate_dict=active_gate,
        )
    else:
        from src.gating_gui.server import _export_fcs_only_gated_csv

        if active_gate is not None:
            combined_csv = _export_fcs_only_gated_csv(data_dir, csv_root, gate_dict=active_gate)
        else:
            combined_csv = _export_fcs_only_gated_csv(
                data_dir,
                csv_root,
                gate_dict={
                    "gate_type": "rectangle",
                    "x_min": fsc_th if fsc_th is not None else -1e12,
                    "x_max": 1e12,
                    "y_min": ssc_th if ssc_th is not None else -1e12,
                    "y_max": 1e12,
                },
            )

    # 2. FSC/SSC ゲート概要図
    overview_png = os.path.join(target_root, overview_name)
    gate_stats = plot_fsc_ssc_gate_overview(
        data_dir=data_dir,
        out_png=overview_png,
        gate_dict=active_gate,
        min_fsc=fsc_th,
        min_ssc=ssc_th,
        title_label=title_label,
    )

    # 3. 単染色ヒストグラム + 共染色散布図（CSV 側で既にゲート済みのためフィルタなし）
    apply_publication_style()
    configure_japanese_font()
    df_all = load_and_filter_csv(combined_csv, cofactor=cofactor, min_fsc=None, min_ssc=None)

    has_hist = False
    has_scatter = False
    try:
        generate_single_stain_histograms(
            df_all, target_root, cofactor=cofactor, bins=200, percentiles=[95.0, 99.0]
        )
        has_hist = True
    except ValueError as exc:
        print(f"  [Skip histograms] {exc}")

    if not df_all[df_all["condition"] == "co"].empty:
        generate_costain_scatter(df_all, target_root, cofactor=cofactor)
        has_scatter = True

    # 4. 共染色分極統計解析
    stats_dir = os.path.join(target_root, "polarization_stats")
    has_stats = False
    df_co = df_all[df_all["condition"] == "co"].copy()
    if not df_co.empty and set(GROUP_ORDER).issubset(set(df_co["group"].unique())):
        os.makedirs(stats_dir, exist_ok=True)
        finite_mask = np.isfinite(df_co[COL_CD86].values) & np.isfinite(df_co[COL_CD206].values)
        if not np.all(finite_mask):
            df_co = df_co[finite_mask].copy()

        df_uni = run_univariate_analysis(df_co, stats_dir)
        _, multi_info = run_multivariate_analysis(df_co, stats_dir)
        _, quad_summary = run_quadrant_baseline_analysis(df_co, stats_dir)
        true_fmo_summary = None
        if has_true_fmo_controls(df_all):
            _, true_fmo_summary = run_true_fmo_quadrant_analysis(df_all, df_co, stats_dir)

        plot_fig1_violin_box(df_co, df_uni, stats_dir, cofactor=cofactor)
        plot_fig2_effect_sizes(df_uni, stats_dir)
        plot_fig3_quadrant_baseline(df_co, quad_summary, stats_dir, cofactor=cofactor)
        plot_fig4_2d_cv(df_co, multi_info, stats_dir, cofactor=cofactor)
        if true_fmo_summary is not None:
            plot_fig5_true_fmo_quadrants(df_co, true_fmo_summary, stats_dir, cofactor=cofactor)
        has_stats = True
    else:
        print("  [Skip polarization_stats] Co-stain M0/M1/M2 が揃っていません。")

    return {
        "target_root": target_root,
        "combined_csv": combined_csv,
        "overview_png": overview_png,
        "histograms_dir": os.path.join(target_root, "histograms") if has_hist else None,
        "scatter_dir": os.path.join(target_root, "scatter_by_phenotype") if has_scatter else None,
        "stats_dir": stats_dir if has_stats else None,
        "gate_stats": gate_stats,
    }


def main():
    parser = argparse.ArgumentParser(description="ゲート条件別 (ungated / gated/<gate_name>) フル解析パイプライン")
    parser.add_argument("--data-dir", required=True, type=str, help="入力データディレクトリ (.sraw/.fcs)")
    parser.add_argument("--dataset-name", required=True, type=str, help="analysis/results/ 配下のデータセット名")
    parser.add_argument("--mode", choices=["ungated", "gated"], required=True, help="ungated または gated")
    parser.add_argument("--gate-name", type=str, default=None, help="gated 時のゲートフォルダ名")
    parser.add_argument("--gate-json", type=str, default=None, help="2D ゲート JSON ファイルパス")
    parser.add_argument("--min-fsc", type=float, default=None, help="閾値ゲート時の FSC - Area 下限")
    parser.add_argument("--min-ssc", type=float, default=None, help="閾値ゲート時の SSC - Area 下限")
    parser.add_argument("--stage", choices=["before", "after"], default="after", help="ステージ名")
    parser.add_argument("--existing-csv", type=str, default=None, help="既存 combined CSV を再利用する場合のパス")
    parser.add_argument("--overview-only", action="store_true", help="FSC/SSC ゲート概要図のみ生成する")
    args = parser.parse_args()

    gate_dict = load_gate_json(args.gate_json) if args.gate_json else None
    if args.overview_only:
        if args.mode == "ungated":
            out_png = os.path.join(RESULTS_DIR, args.dataset_name, "ungated", "fsc_ssc_overview.png")
            title_lbl = "Ungated (No Scatter Gate)"
        else:
            out_png = os.path.join(RESULTS_DIR, args.dataset_name, "gated", args.gate_name, "fsc_ssc_gate_overview.png")
            title_lbl = f"Gated: {args.gate_name}"
        plot_fsc_ssc_gate_overview(
            data_dir=args.data_dir,
            out_png=out_png,
            gate_dict=gate_dict,
            min_fsc=args.min_fsc,
            min_ssc=args.min_ssc,
            title_label=title_lbl,
        )
        return

    res = run_full_pipeline_for_gate(
        data_dir=args.data_dir,
        dataset_name=args.dataset_name,
        mode=args.mode,
        gate_name=args.gate_name,
        gate_dict=gate_dict,
        min_fsc=args.min_fsc,
        min_ssc=args.min_ssc,
        stage=args.stage,
        existing_combined_csv=args.existing_csv,
    )
    print("\nPipeline completed:", res["target_root"])


if __name__ == "__main__":
    main()
