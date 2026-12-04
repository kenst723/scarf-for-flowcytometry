"""
J774A.1_IF_M0_M1_M2 (gated & after_unmixing) の共染色データ (A04 M0_co, B04 M1_co, C04 M2_co)
から、M1・M2 への分極が統計的かつ実質的に生じているかを多角的に検証するスクリプト。

実施する解析:
1. 1次元マーカー別ノンパラメトリック検定・効果量・95% ブートストラップ信頼区間
   - Kruskal-Wallis H 検定 + epsilon^2
   - ペアワイズ Mann-Whitney U (Holm-Bonferroni 補正), AUROC, Cliff's delta (95% CI),
     KS 統計量 D, Fold Change (raw 中央値比, 95% CI), Delta Median (ArcSinh, 95% CI)
2. 2次元多変量分離の評価
   - 2D PERMANOVA (ユークリッド分散分解 + 2,000回置換検定)
   - ペアワイズ 2D Mahalanobis 距離 D_M・Hotelling's T^2
   - Stratified 5-fold CV (Pipeline[StandardScaler, LogisticRegression/LDA], データリーク防止)
3. M0_co ベースライン (p95 / p99) 象限解析
   - 3x4 分割表 chi^2 検定 + Cramer's V
   - ペアワイズ 2x2 Fisher 正確検定 + オッズ比 (95% CI)

Usage:
    ./venv/bin/python analysis/if_m0_m1_m2/analyze_costain_polarization.py
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
from matplotlib.patches import Ellipse, Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# プロジェクトルートを path に追加
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from analysis.if_m0_m1_m2.run_if_m0_m1_m2_plots import (
    COL_CD86,
    COL_CD206,
    GROUP_COLORS,
    GROUP_ORDER,
    _compute_point_densities,
    _compute_quantile_limits,
    configure_japanese_font,
    load_and_filter_csv,
)
from config import COFACTOR, RESULTS_DIR, apply_publication_style
from src.gating import load_gate_json

DEFAULT_CSV_PATH = os.path.join(
    RESULTS_DIR,
    "J774A.1_IF_M0_M1_M2",
    "csv",
    "after_unmixing_gated",
    "combined_after_unmixing_gated.csv",
)
DEFAULT_OUTPUT_DIR = os.path.join(
    RESULTS_DIR,
    "J774A.1_IF_M0_M1_M2",
    "gated_after_unmixing",
    "polarization_stats",
)

PAIRWISE_COMPARISONS = [
    ("M1", "M0", "M1 vs M0"),
    ("M2", "M0", "M2 vs M0"),
    ("M1", "M2", "M1 vs M2"),
]

QUADRANT_ORDER = ["Q3_Basal", "Q4_M1_like", "Q1_M2_like", "Q2_Double_high"]
QUADRANT_LABELS = {
    "Q3_Basal": "Basal (CD86lo CD206lo)",
    "Q4_M1_like": "M1-like (CD86hi CD206lo)",
    "Q1_M2_like": "M2-like (CD86lo CD206hi)",
    "Q2_Double_high": "Double-high (CD86hi CD206hi)",
}
QUADRANT_COLORS = {
    "Q3_Basal": "#B0B7C3",
    "Q4_M1_like": "#D95F5F",
    "Q1_M2_like": "#54A24B",
    "Q2_Double_high": "#9467BD",
}


def interpret_cliffs_delta(delta: float) -> str:
    """Romano et al. (2006) 基準で Cliff's delta の効果量サイズを分類する。"""
    ad = abs(delta)
    if ad < 0.147:
        return "negligible"
    if ad < 0.33:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def holm_adjust(p_values: list) -> list:
    """Holm-Bonferroni 法で多重比較 p 値を補正する。"""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        val = min(1.0, p_val * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def format_p_label(p_val: float) -> str:
    """p 値を図表向けに視認性よく整形する。"""
    if p_val < 1e-300:
        return "p < 1e-300"
    if p_val < 1e-4:
        return f"p = {p_val:.1e}"
    return f"p = {p_val:.4f}"


def bootstrap_cliffs_delta(x1: np.ndarray, x2: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple:
    """Cliff's delta の点推定と 95% ブートストラップ CI を算出する。"""
    n1, n2 = len(x1), len(x2)
    u_stat, _ = stats.mannwhitneyu(x1, x2, alternative="two-sided")
    auroc = float(u_stat / (n1 * n2))
    delta_obs = 2.0 * auroc - 1.0

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        b1 = x1[rng.integers(0, n1, size=n1)]
        b2 = x2[rng.integers(0, n2, size=n2)]
        ranks = stats.rankdata(np.concatenate([b1, b2]), method="average")
        u_b = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
        deltas[b] = 2.0 * (u_b / (n1 * n2)) - 1.0

    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
    return delta_obs, float(ci_lo), float(ci_hi), auroc


def bootstrap_median_metrics(
    r1: np.ndarray,
    r2: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """raw 中央値比 (Fold Change) と ArcSinh 中央値差の点推定および 95% ブートストラップ CI を算出する。"""
    n1, n2 = len(r1), len(r2)
    med_r1, med_r2 = float(np.median(r1)), float(np.median(r2))
    med_t1, med_t2 = float(np.median(t1)), float(np.median(t2))

    fc_obs = float(med_r1 / med_r2) if med_r2 > 0 else float("nan")
    diff_obs = float(med_t1 - med_t2)

    rng = np.random.default_rng(seed)
    fc_boot = np.empty(n_boot, dtype=float)
    diff_boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        i1 = rng.integers(0, n1, size=n1)
        i2 = rng.integers(0, n2, size=n2)
        m_r1 = float(np.median(r1[i1]))
        m_r2 = float(np.median(r2[i2]))
        fc_boot[b] = m_r1 / m_r2 if m_r2 > 0 else np.nan
        diff_boot[b] = float(np.median(t1[i1]) - np.median(t2[i2]))

    fc_lo, fc_hi = np.nanpercentile(fc_boot, [2.5, 97.5])
    d_lo, d_hi = np.percentile(diff_boot, [2.5, 97.5])
    return {
        "fc_obs": fc_obs,
        "fc_ci_lo": float(fc_lo),
        "fc_ci_hi": float(fc_hi),
        "diff_obs": diff_obs,
        "diff_ci_lo": float(d_lo),
        "diff_ci_hi": float(d_hi),
    }


def run_univariate_analysis(df_co: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """1次元マーカー別の Kruskal-Wallis 検定・ペアワイズ検定・効果量・95% CI を算出する。"""
    markers = [
        ("CD86", COL_CD86, "_cd86_trans"),
        ("CD206", COL_CD206, "_cd206_trans"),
    ]
    rows = []

    for marker_name, raw_col, trans_col in markers:
        grp_trans = [df_co.loc[df_co["group"] == g, trans_col].values for g in GROUP_ORDER]
        h_stat, kw_p = stats.kruskal(*grp_trans)
        n_tot = sum(len(v) for v in grp_trans)
        k_grp = len(GROUP_ORDER)
        eps2 = float((h_stat - k_grp + 1) / (n_tot - k_grp))

        rows.append(
            {
                "test_level": "omnibus_kruskal",
                "marker": marker_name,
                "marker_column": raw_col,
                "comparison": "M0 vs M1 vs M2",
                "group_1": "all",
                "group_2": "all",
                "n_1": n_tot,
                "n_2": n_tot,
                "median_raw_1": float("nan"),
                "median_raw_2": float("nan"),
                "median_arcsinh_1": float("nan"),
                "median_arcsinh_2": float("nan"),
                "kw_H": float(h_stat),
                "kw_epsilon2": eps2,
                "mwu_U": float("nan"),
                "p_value": float(kw_p),
                "p_adj_holm": float(kw_p),
                "auroc": float("nan"),
                "cliffs_delta": float("nan"),
                "cliffs_delta_ci95_lo": float("nan"),
                "cliffs_delta_ci95_hi": float("nan"),
                "cliffs_magnitude": "",
                "ks_D": float("nan"),
                "ks_p": float("nan"),
                "fold_change_raw": float("nan"),
                "fc_ci95_lo": float("nan"),
                "fc_ci95_hi": float("nan"),
                "delta_median_arcsinh": float("nan"),
                "delta_median_ci95_lo": float("nan"),
                "delta_median_ci95_hi": float("nan"),
            }
        )

        raw_p_list = []
        pair_records = []
        for g1, g2, cmp_label in PAIRWISE_COMPARISONS:
            s1 = df_co[df_co["group"] == g1]
            s2 = df_co[df_co["group"] == g2]
            t1, t2 = s1[trans_col].values, s2[trans_col].values
            r1, r2 = s1[raw_col].values, s2[raw_col].values

            u_stat, mwu_p = stats.mannwhitneyu(t1, t2, alternative="two-sided")
            delta_obs, d_lo, d_hi, auroc = bootstrap_cliffs_delta(t1, t2, n_boot=1000, seed=42)
            ks_d, ks_p = stats.ks_2samp(t1, t2)
            med_stats = bootstrap_median_metrics(r1, r2, t1, t2, n_boot=2000, seed=42)

            raw_p_list.append(float(mwu_p))
            pair_records.append(
                {
                    "test_level": "pairwise",
                    "marker": marker_name,
                    "marker_column": raw_col,
                    "comparison": cmp_label,
                    "group_1": g1,
                    "group_2": g2,
                    "n_1": len(t1),
                    "n_2": len(t2),
                    "median_raw_1": float(np.median(r1)),
                    "median_raw_2": float(np.median(r2)),
                    "median_arcsinh_1": float(np.median(t1)),
                    "median_arcsinh_2": float(np.median(t2)),
                    "kw_H": float("nan"),
                    "kw_epsilon2": float("nan"),
                    "mwu_U": float(u_stat),
                    "p_value": float(mwu_p),
                    "p_adj_holm": float("nan"),
                    "auroc": auroc,
                    "cliffs_delta": delta_obs,
                    "cliffs_delta_ci95_lo": d_lo,
                    "cliffs_delta_ci95_hi": d_hi,
                    "cliffs_magnitude": interpret_cliffs_delta(delta_obs),
                    "ks_D": float(ks_d),
                    "ks_p": float(ks_p),
                    "fold_change_raw": med_stats["fc_obs"],
                    "fc_ci95_lo": med_stats["fc_ci_lo"],
                    "fc_ci95_hi": med_stats["fc_ci_hi"],
                    "delta_median_arcsinh": med_stats["diff_obs"],
                    "delta_median_ci95_lo": med_stats["diff_ci_lo"],
                    "delta_median_ci95_hi": med_stats["diff_ci_hi"],
                }
            )

        adj_p_list = holm_adjust(raw_p_list)
        for rec, p_adj in zip(pair_records, adj_p_list):
            rec["p_adj_holm"] = p_adj
            rows.append(rec)

    df_uni = pd.DataFrame(rows)
    out_csv = os.path.join(output_dir, "univariate_tests_summary.csv")
    df_uni.to_csv(out_csv, index=False)
    print(f"  Saved: {out_csv}")
    return df_uni


def _permanova_euclidean(X: np.ndarray, labels: np.ndarray, n_perm: int = 2000, seed: int = 42) -> tuple:
    """ユークリッド距離に基づく厳密 PERMANOVA (pseudo-F, R^2, permutation p-value)。"""
    unique_labels, inv = np.unique(labels, return_inverse=True)
    k = len(unique_labels)
    n = len(labels)
    grand_mean = X.mean(axis=0)
    ss_total = float(np.sum((X - grand_mean) ** 2))

    def _calc_ssa(inv_arr):
        ssa = 0.0
        for g_idx in range(k):
            mask = inv_arr == g_idx
            cnt = int(np.sum(mask))
            if cnt > 0:
                diff = X[mask].mean(axis=0) - grand_mean
                ssa += cnt * float(np.dot(diff, diff))
        return ssa

    ss_between = _calc_ssa(inv)
    ss_within = ss_total - ss_between
    r2_obs = ss_between / ss_total if ss_total > 0 else 0.0
    f_obs = (ss_between / (k - 1)) / (ss_within / (n - k)) if ss_within > 0 else float("inf")

    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(n_perm):
        perm_inv = rng.permutation(inv)
        ssa_p = _calc_ssa(perm_inv)
        ssw_p = ss_total - ssa_p
        f_p = (ssa_p / (k - 1)) / (ssw_p / (n - k)) if ssw_p > 0 else float("inf")
        if f_p >= f_obs:
            ge_count += 1

    p_perm = float((ge_count + 1) / (n_perm + 1))
    return float(f_obs), float(r2_obs), p_perm


def _mahalanobis_hotelling(X1: np.ndarray, X2: np.ndarray) -> tuple:
    """2群の 2D Mahalanobis 距離と Hotelling's T^2 F 検定を算出する。"""
    n1, p = X1.shape
    n2, _ = X2.shape
    mu1, mu2 = X1.mean(axis=0), X2.mean(axis=0)
    s1 = np.cov(X1, rowvar=False, ddof=1)
    s2 = np.cov(X2, rowvar=False, ddof=1)
    s_pooled = ((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2)
    diff = mu1 - mu2
    inv_s = np.linalg.inv(s_pooled)
    dm2 = float(diff @ inv_s @ diff)
    dm = float(np.sqrt(max(dm2, 0.0)))
    t2 = (n1 * n2 / (n1 + n2)) * dm2
    df1 = p
    df2 = n1 + n2 - p - 1
    f_stat = float(((df2) / ((n1 + n2 - 2) * p)) * t2)
    p_val = float(stats.f.sf(f_stat, df1, df2))
    return dm, float(t2), f_stat, p_val


def run_multivariate_analysis(df_co: pd.DataFrame, output_dir: str) -> tuple:
    """2D PERMANOVA・Mahalanobis 距離・Stratified 5-fold CV 分類評価を実行する。"""
    X_raw = df_co[["_cd86_trans", "_cd206_trans"]].values
    y = df_co["group"].values
    X_std = StandardScaler().fit_transform(X_raw)

    rows = []

    # 1. PERMANOVA (全体 & ペアワイズ)
    f_all, r2_all, p_all = _permanova_euclidean(X_std, y, n_perm=2000, seed=42)
    rows.append(
        {
            "analysis_type": "permanova_omnibus",
            "target": "M0 vs M1 vs M2",
            "n_total": len(y),
            "pseudo_F": f_all,
            "R2": r2_all,
            "perm_p": p_all,
            "mahalanobis_D": float("nan"),
            "hotelling_T2": float("nan"),
            "hotelling_F": float("nan"),
            "hotelling_p": float("nan"),
            "cv_accuracy": float("nan"),
            "cv_balanced_accuracy": float("nan"),
            "cv_macro_f1": float("nan"),
            "m0_recall": float("nan"),
            "m1_recall": float("nan"),
            "m2_recall": float("nan"),
            "m0_f1": float("nan"),
            "m1_f1": float("nan"),
            "m2_f1": float("nan"),
        }
    )

    for g1, g2, cmp_label in PAIRWISE_COMPARISONS:
        mask = np.isin(y, [g1, g2])
        X_pair = X_std[mask]
        y_pair = y[mask]
        f_p, r2_p, p_p = _permanova_euclidean(X_pair, y_pair, n_perm=2000, seed=42)
        dm, t2, h_f, h_p = _mahalanobis_hotelling(X_raw[y == g1], X_raw[y == g2])
        rows.append(
            {
                "analysis_type": "permanova_and_mahalanobis_pairwise",
                "target": cmp_label,
                "n_total": int(np.sum(mask)),
                "pseudo_F": f_p,
                "R2": r2_p,
                "perm_p": p_p,
                "mahalanobis_D": dm,
                "hotelling_T2": t2,
                "hotelling_F": h_f,
                "hotelling_p": h_p,
                "cv_accuracy": float("nan"),
                "cv_balanced_accuracy": float("nan"),
                "cv_macro_f1": float("nan"),
                "m0_recall": float("nan"),
                "m1_recall": float("nan"),
                "m2_recall": float("nan"),
                "m0_f1": float("nan"),
                "m1_f1": float("nan"),
                "m2_f1": float("nan"),
            }
        )

    # 2. Stratified 5-fold Cross-Validation (リーク防止のため Pipeline 内でスケーリング)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = [
        (
            "LogisticRegression_balanced",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)),
            ]),
        ),
        (
            "LinearDiscriminantAnalysis",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LinearDiscriminantAnalysis()),
            ]),
        ),
    ]

    cv_details = {}
    for model_name, pipe in models:
        y_pred = cross_val_predict(pipe, X_raw, y, cv=skf)
        acc = float(accuracy_score(y, y_pred))
        b_acc = float(balanced_accuracy_score(y, y_pred))
        m_f1 = float(f1_score(y, y_pred, average="macro"))
        rep = classification_report(y, y_pred, labels=GROUP_ORDER, output_dict=True, zero_division=0)
        cm = confusion_matrix(y, y_pred, labels=GROUP_ORDER)

        rows.append(
            {
                "analysis_type": "cv_5fold_classification",
                "target": model_name,
                "n_total": len(y),
                "pseudo_F": float("nan"),
                "R2": float("nan"),
                "perm_p": float("nan"),
                "mahalanobis_D": float("nan"),
                "hotelling_T2": float("nan"),
                "hotelling_F": float("nan"),
                "hotelling_p": float("nan"),
                "cv_accuracy": acc,
                "cv_balanced_accuracy": b_acc,
                "cv_macro_f1": m_f1,
                "m0_recall": float(rep["M0"]["recall"]),
                "m1_recall": float(rep["M1"]["recall"]),
                "m2_recall": float(rep["M2"]["recall"]),
                "m0_f1": float(rep["M0"]["f1-score"]),
                "m1_f1": float(rep["M1"]["f1-score"]),
                "m2_f1": float(rep["M2"]["f1-score"]),
            }
        )
        cv_details[model_name] = {
            "pipeline": pipe.fit(X_raw, y),
            "cm": cm,
            "accuracy": acc,
            "balanced_accuracy": b_acc,
            "macro_f1": m_f1,
        }

    df_multi = pd.DataFrame(rows)
    out_csv = os.path.join(output_dir, "multivariate_permanova_and_cv.csv")
    df_multi.to_csv(out_csv, index=False)
    print(f"  Saved: {out_csv}")
    return df_multi, {"f_all": f_all, "r2_all": r2_all, "p_all": p_all, "cv": cv_details}


def _fisher_or_with_ci(a: int, b: int, c: int, d: int) -> tuple:
    """2×2 分割表 [[a, b], [c, d]] の Fisher 正確検定と Haldane-Anscombe 補正 95% CI を返す。"""
    or_exact, p_val = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    log_or = np.log((aa * dd) / (bb * cc))
    se = np.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    or_ci_lo = float(np.exp(log_or - 1.96 * se))
    or_ci_hi = float(np.exp(log_or + 1.96 * se))
    return float(or_exact), or_ci_lo, or_ci_hi, float(p_val)


def _classify_quadrants(x: np.ndarray, y: np.ndarray, x_thr: float, y_thr: float) -> np.ndarray:
    """(CD86, CD206) の 2D 閾値に基づき 4 象限ラベル配列を返す。"""
    labels = np.empty(len(x), dtype=object)
    labels[(x <= x_thr) & (y <= y_thr)] = "Q3_Basal"
    labels[(x > x_thr) & (y <= y_thr)] = "Q4_M1_like"
    labels[(x <= x_thr) & (y > y_thr)] = "Q1_M2_like"
    labels[(x > x_thr) & (y > y_thr)] = "Q2_Double_high"
    return labels


def run_quadrant_baseline_analysis(df_co: pd.DataFrame, output_dir: str) -> tuple:
    """M0_co (p95 / p99) をベースラインとした 4 象限 chi^2 / Cramer's V / Fisher 正確検定を実行する。"""
    sub_m0 = df_co[df_co["group"] == "M0"]
    rows = []
    quad_summary = {}

    for q in (95.0, 99.0):
        x_thr = float(np.percentile(sub_m0["_cd86_trans"].values, q))
        y_thr = float(np.percentile(sub_m0["_cd206_trans"].values, q))

        ctab = np.zeros((len(GROUP_ORDER), len(QUADRANT_ORDER)), dtype=int)
        group_counts = {}
        for r_idx, g in enumerate(GROUP_ORDER):
            sub_g = df_co[df_co["group"] == g]
            q_labels = _classify_quadrants(sub_g["_cd86_trans"].values, sub_g["_cd206_trans"].values, x_thr, y_thr)
            counts = {qname: int(np.sum(q_labels == qname)) for qname in QUADRANT_ORDER}
            group_counts[g] = counts
            for c_idx, qname in enumerate(QUADRANT_ORDER):
                ctab[r_idx, c_idx] = counts[qname]

        chi2, chi2_p, dof, _ = stats.chi2_contingency(ctab)
        n_total = int(ctab.sum())
        cramers_v = float(np.sqrt(chi2 / (n_total * (min(ctab.shape) - 1))))

        for g in GROUP_ORDER:
            n_g = sum(group_counts[g].values())
            rows.append(
                {
                    "baseline_percentile": q,
                    "test_type": "chi2_3x4_distribution",
                    "comparison": g,
                    "target_quadrant": "all_4_quadrants",
                    "cd86_thr_arcsinh": x_thr,
                    "cd206_thr_arcsinh": y_thr,
                    "n_events": n_g,
                    "Q3_Basal_pct": 100.0 * group_counts[g]["Q3_Basal"] / n_g,
                    "Q4_M1_like_pct": 100.0 * group_counts[g]["Q4_M1_like"] / n_g,
                    "Q1_M2_like_pct": 100.0 * group_counts[g]["Q1_M2_like"] / n_g,
                    "Q2_Double_high_pct": 100.0 * group_counts[g]["Q2_Double_high"] / n_g,
                    "chi2_stat": float(chi2),
                    "chi2_dof": int(dof),
                    "cramers_V": cramers_v,
                    "odds_ratio": float("nan"),
                    "or_ci95_lo": float("nan"),
                    "or_ci95_hi": float("nan"),
                    "p_value": float(chi2_p),
                }
            )

        # ペアワイズ 2x2 Fisher 正確検定 (特異性確認のため M1-like と M2-like の両方を検定)
        for tg in ("M1", "M2"):
            n_tg = sum(group_counts[tg].values())
            n_m0 = sum(group_counts["M0"].values())
            for qname in ("Q4_M1_like", "Q1_M2_like"):
                a = group_counts[tg][qname]
                b = n_tg - a
                c = group_counts["M0"][qname]
                d = n_m0 - c
                or_val, or_lo, or_hi, f_p = _fisher_or_with_ci(a, b, c, d)
                rows.append(
                    {
                        "baseline_percentile": q,
                        "test_type": "fisher_2x2_vs_M0",
                        "comparison": f"{tg} vs M0",
                        "target_quadrant": qname,
                        "cd86_thr_arcsinh": x_thr,
                        "cd206_thr_arcsinh": y_thr,
                        "n_events": n_tg,
                        "Q3_Basal_pct": 100.0 * group_counts[tg]["Q3_Basal"] / n_tg,
                        "Q4_M1_like_pct": 100.0 * group_counts[tg]["Q4_M1_like"] / n_tg,
                        "Q1_M2_like_pct": 100.0 * group_counts[tg]["Q1_M2_like"] / n_tg,
                        "Q2_Double_high_pct": 100.0 * group_counts[tg]["Q2_Double_high"] / n_tg,
                        "chi2_stat": float("nan"),
                        "chi2_dof": np.nan,
                        "cramers_V": float("nan"),
                        "odds_ratio": or_val,
                        "or_ci95_lo": or_lo,
                        "or_ci95_hi": or_hi,
                        "p_value": f_p,
                    }
                )

        quad_summary[q] = {
            "x_thr": x_thr,
            "y_thr": y_thr,
            "group_counts": group_counts,
            "chi2": float(chi2),
            "chi2_p": float(chi2_p),
            "cramers_v": cramers_v,
        }

    df_quad = pd.DataFrame(rows)
    out_csv = os.path.join(output_dir, "quadrant_baseline_tests.csv")
    df_quad.to_csv(out_csv, index=False)
    print(f"  Saved: {out_csv}")
    return df_quad, quad_summary


def plot_fig1_violin_box(df_co: pd.DataFrame, df_uni: pd.DataFrame, output_dir: str, cofactor: float):
    """Fig 1: CD86 / CD206 分布のバイオリン・ボックスプロット + ペアワイズ Cliff's delta ブラケット。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.2), dpi=200)
    markers = [
        ("CD86", COL_CD86, "_cd86_trans", f"CD86: {COL_CD86} (ArcSinh, cofactor={cofactor:g})"),
        ("CD206", COL_CD206, "_cd206_trans", f"CD206: {COL_CD206} (ArcSinh, cofactor={cofactor:g})"),
    ]

    for idx, (m_name, _, trans_col, ylabel) in enumerate(markers):
        ax = axes[idx]
        data_list = [df_co.loc[df_co["group"] == g, trans_col].values for g in GROUP_ORDER]
        positions = [1, 2, 3]

        parts = ax.violinplot(data_list, positions=positions, widths=0.72, showmeans=False, showmedians=False, showextrema=False)
        for body, g in zip(parts["bodies"], GROUP_ORDER):
            body.set_facecolor(GROUP_COLORS[g])
            body.set_edgecolor("black")
            body.set_linewidth(0.8)
            body.set_alpha(0.32)

        bp = ax.boxplot(
            data_list,
            positions=positions,
            widths=0.22,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="black", linewidth=2.0),
            whiskerprops=dict(color="#333333", linewidth=1.2),
            capprops=dict(color="#333333", linewidth=1.2),
        )
        for patch, g in zip(bp["boxes"], GROUP_ORDER):
            patch.set_facecolor(GROUP_COLORS[g])
            patch.set_edgecolor("black")
            patch.set_alpha(0.75)

        # 中央値ラベル
        for pos, vals in zip(positions, data_list):
            med = float(np.median(vals))
            ax.text(
                pos + 0.16,
                med,
                f"Med={med:.2f}",
                va="center",
                ha="left",
                fontsize=8.3,
                color="#222222",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cccccc", alpha=0.88),
            )

        # 範囲とペアワイズ比較ブラケット
        all_vals = np.concatenate(data_list)
        y_lo = float(np.percentile(all_vals, 0.2))
        y_hi = float(np.percentile(all_vals, 99.8))
        span = max(y_hi - y_lo, 1.0)
        base_y = y_hi + span * 0.08
        step_y = span * 0.14

        sub_uni = df_uni[(df_uni["marker"] == m_name) & (df_uni["test_level"] == "pairwise")]
        kw_row = df_uni[(df_uni["marker"] == m_name) & (df_uni["test_level"] == "omnibus_kruskal")].iloc[0]

        bracket_pairs = [("M1 vs M0", 1, 2, 0), ("M2 vs M0", 1, 3, 2), ("M1 vs M2", 2, 3, 1)]
        for cmp_label, x1, x2, level in bracket_pairs:
            row = sub_uni[sub_uni["comparison"] == cmp_label].iloc[0]
            y_b = base_y + level * step_y
            h_b = span * 0.025
            ax.plot([x1, x1, x2, x2], [y_b, y_b + h_b, y_b + h_b, y_b], color="#222222", linewidth=1.1)
            txt = f"δ = {row['cliffs_delta']:+.2f} ({row['cliffs_magnitude']}), {format_p_label(row['p_adj_holm'])}"
            ax.text(0.5 * (x1 + x2), y_b + h_b * 1.25, txt, ha="center", va="bottom", fontsize=8.2, color="#111111")

        ax.set_ylim(y_lo - span * 0.08, base_y + 2.85 * step_y)
        ax.set_xticks(positions)
        ax.set_xticklabels([f"{g}_co\n(n={len(v):,})" for g, v in zip(GROUP_ORDER, data_list)], fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(
            f"{m_name} Distribution\n(Kruskal-Wallis H={kw_row['kw_H']:,.1f}, ε²={kw_row['kw_epsilon2']:.3f}, {format_p_label(kw_row['p_value'])})",
            fontsize=11,
            fontweight="bold",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9.5)

    fig.suptitle("Co-stain Marker Distributions & Nonparametric Effect Sizes (Gated, After Unmixing)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "fig1_marker_distributions_violin_box.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_fig2_effect_sizes(df_uni: pd.DataFrame, output_dir: str):
    """Fig 2: Cliff's delta (95% CI) と Fold Change (95% CI) のフォレストプロット。"""
    sub = df_uni[df_uni["test_level"] == "pairwise"].copy()
    sub["label"] = sub["marker"] + ": " + sub["comparison"]
    sub = sub.iloc[::-1].reset_index(drop=True)  # 上から CD86 -> CD206 の順に並べる

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=200, sharey=True)
    y_pos = np.arange(len(sub))
    colors = ["#D95F5F" if m == "CD86" else "#54A24B" for m in sub["marker"]]

    # 左: Cliff's delta
    ax = axes[0]
    for thr in (-0.474, -0.33, -0.147, 0.147, 0.33, 0.474):
        ls = ":" if abs(thr) < 0.4 else "--"
        ax.axvline(thr, color="#cccccc", linestyle=ls, linewidth=1.0, zorder=0)
    ax.axvline(0.0, color="#333333", linestyle="-", linewidth=1.1, zorder=1)

    for idx, row in sub.iterrows():
        c = colors[idx]
        ax.errorbar(
            row["cliffs_delta"],
            idx,
            xerr=[[row["cliffs_delta"] - row["cliffs_delta_ci95_lo"]], [row["cliffs_delta_ci95_hi"] - row["cliffs_delta"]]],
            fmt="o",
            color=c,
            ecolor=c,
            elinewidth=2.0,
            capsize=4,
            markersize=7,
            zorder=3,
        )
        ax.text(
            row["cliffs_delta"],
            idx + 0.22,
            f"{row['cliffs_delta']:+.3f} ({row['cliffs_magnitude']})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=6,
        )

    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-0.6, len(sub) - 0.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["label"], fontsize=10)
    ax.set_xlabel("Cliff's δ (95% Bootstrap CI)", fontsize=11)
    ax.set_title("Effect Size (Cliff's δ)\nDashed lines: ±0.147 (small), ±0.33 (med), ±0.474 (large)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 右: Fold Change
    ax = axes[1]
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=1.2, zorder=1)
    finite_hi = sub["fc_ci95_hi"][np.isfinite(sub["fc_ci95_hi"])]
    max_fc = float(finite_hi.max()) if not finite_hi.empty else 2.0
    max_fc = max(max_fc, 1.5)
    for idx, row in sub.iterrows():
        c = colors[idx]
        fc_val = float(row["fold_change_raw"])
        lo_val = float(row["fc_ci95_lo"])
        hi_val = float(row["fc_ci95_hi"])
        if not (np.isfinite(fc_val) and np.isfinite(lo_val) and np.isfinite(hi_val)):
            continue
        ax.errorbar(
            fc_val,
            idx,
            xerr=[[max(0.0, fc_val - lo_val)], [max(0.0, hi_val - fc_val)]],
            fmt="s",
            color=c,
            ecolor=c,
            elinewidth=2.0,
            capsize=4,
            markersize=6.5,
            zorder=3,
        )
        if fc_val < 0.18 * max_fc:
            x_pos = max(fc_val, 0.02 * max_fc)
            ha_align = "left"
        else:
            x_pos = fc_val
            ha_align = "center"
        ax.text(
            x_pos,
            idx + 0.22,
            f"{fc_val:.2f}× [{lo_val:.2f}–{hi_val:.2f}]",
            ha=ha_align,
            va="bottom",
            fontsize=8.5,
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=6,
        )

    ax.set_xlim(0.0, max_fc * 1.22)
    ax.set_xlabel("Median Fold Change (Raw Intensity Ratio, 95% CI)", fontsize=11)
    ax.set_title("Median Fold Change (Raw Intensity Ratio)\nDashed line: 1.0× (No Change)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Polarization Specificity: Effect Size & Fold Change (Gated, After Unmixing)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "fig2_effect_size_and_fold_change.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_fig3_quadrant_baseline(df_co: pd.DataFrame, quad_summary: dict, output_dir: str, cofactor: float):
    """Fig 3: M0_co p95 ベースライン象限 2D 散布図 (上段 1x3) + p95/p99 構成比棒グラフ (下段 1x2)。"""
    fig = plt.figure(figsize=(16.2, 9.6), dpi=200, layout="constrained")
    gs = gridspec.GridSpec(2, 6, figure=fig, height_ratios=[1.25, 1.0])

    xlim = _compute_quantile_limits([df_co["_cd86_trans"].values], q_low=0.1, q_high=99.9, margin_frac=0.06)
    ylim = _compute_quantile_limits([df_co["_cd206_trans"].values], q_low=0.1, q_high=99.9, margin_frac=0.06)

    shared_vmax = 1.0
    for g in GROUP_ORDER:
        sub_g = df_co[df_co["group"] == g]
        _, _, _, vmax_g = _compute_point_densities(
            sub_g["_cd86_trans"].values, sub_g["_cd206_trans"].values, xlim, ylim, bins_2d=120
        )
        shared_vmax = max(shared_vmax, vmax_g)

    q95 = quad_summary[95.0]
    x_thr, y_thr = q95["x_thr"], q95["y_thr"]
    xlabel = f"CD86: {COL_CD86} (ArcSinh, cofactor={cofactor:g})"
    ylabel = f"CD206: {COL_CD206} (ArcSinh, cofactor={cofactor:g})"

    top_axes = []
    last_sc = None
    for idx, g in enumerate(GROUP_ORDER):
        ax = fig.add_subplot(gs[0, idx * 2:(idx + 1) * 2])
        top_axes.append(ax)
        sub_g = df_co[df_co["group"] == g]
        x, y = sub_g["_cd86_trans"].values, sub_g["_cd206_trans"].values
        xs, ys, zs, _ = _compute_point_densities(x, y, xlim, ylim, bins_2d=120)
        last_sc = ax.scatter(xs, ys, c=zs, cmap="jet", norm=LogNorm(vmin=1.0, vmax=shared_vmax),
                             s=2.8, linewidths=0, alpha=0.85, rasterized=True)
        ax.axvline(x_thr, color="#222222", linestyle="--", linewidth=1.2, zorder=5)
        ax.axhline(y_thr, color="#222222", linestyle="--", linewidth=1.2, zorder=5)

        cnts = q95["group_counts"][g]
        n_g = len(sub_g)
        bbox_kw = dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.88)
        ax.text(0.03, 0.97, f"M2-like (Q1)\n{100*cnts['Q1_M2_like']/n_g:.1f}%", transform=ax.transAxes, ha="left", va="top", fontsize=8, bbox=bbox_kw)
        ax.text(0.97, 0.97, f"Double-hi (Q2)\n{100*cnts['Q2_Double_high']/n_g:.1f}%", transform=ax.transAxes, ha="right", va="top", fontsize=8, bbox=bbox_kw)
        ax.text(0.03, 0.03, f"Basal (Q3)\n{100*cnts['Q3_Basal']/n_g:.1f}%", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, bbox=bbox_kw)
        ax.text(0.97, 0.03, f"M1-like (Q4)\n{100*cnts['Q4_M1_like']/n_g:.1f}%", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, bbox=bbox_kw)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel(xlabel, fontsize=10)
        if idx == 0:
            ax.set_ylabel(ylabel, fontsize=10)
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(f"{sub_g['well'].iloc[0]}: {g} Co-stain (n={n_g:,})", fontsize=11, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if last_sc is not None:
        fig.colorbar(last_sc, ax=top_axes, label="Event Density (count/bin)", shrink=0.92, pad=0.015)

    # 下段 1×2: p95 と p99 積み上げ棒グラフ
    for idx, q in enumerate((95.0, 99.0)):
        ax = fig.add_subplot(gs[1, idx * 3:(idx + 1) * 3])
        qs = quad_summary[q]
        bottoms = np.zeros(len(GROUP_ORDER))
        x_idx = np.arange(len(GROUP_ORDER))

        for qname in QUADRANT_ORDER:
            pcts = np.array([100.0 * qs["group_counts"][g][qname] / sum(qs["group_counts"][g].values()) for g in GROUP_ORDER])
            bars = ax.bar(x_idx, pcts, bottom=bottoms, width=0.55, color=QUADRANT_COLORS[qname],
                          edgecolor="white", linewidth=0.8, label=QUADRANT_LABELS[qname])
            for bx, by_bot, val in zip(x_idx, bottoms, pcts):
                if val >= 6.5:
                    ax.text(bx, by_bot + val * 0.5, f"{val:.1f}%", ha="center", va="center", fontsize=8.8, color="white", fontweight="bold")
            bottoms += pcts

        ax.set_xticks(x_idx)
        ax.set_xticklabels([f"{g}_co" for g in GROUP_ORDER], fontsize=10.5)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Percentage of Events (%)", fontsize=10.5)
        ax.set_title(
            f"Quadrant Composition (M0_co p{q:g} Baseline)\n"
            f"χ² = {qs['chi2']:,.1f}, {format_p_label(qs['chi2_p'])}, Cramér's V = {qs['cramers_v']:.3f}",
            fontsize=11,
            fontweight="bold",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 1:
            ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, facecolor="white", edgecolor="#cccccc")

    fig.suptitle("M0_co Baseline Quadrant Analysis of Co-stain Polarization (Gated, After Unmixing)", fontsize=13.5, fontweight="bold")
    out_path = os.path.join(output_dir, "fig3_costain_m0_baseline_quadrants.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


TRUE_FMO_QUADRANT_ORDER = ["Q3_Double_neg", "Q4_CD86_pos", "Q1_CD206_pos", "Q2_Double_pos"]
TRUE_FMO_QUADRANT_LABELS = {
    "Q3_Double_neg": "CD86- CD206- (Q3)",
    "Q4_CD86_pos": "CD86+ CD206- (Q4)",
    "Q1_CD206_pos": "CD86- CD206+ (Q1)",
    "Q2_Double_pos": "CD86+ CD206+ (Q2)",
}
TRUE_FMO_QUADRANT_COLORS = {
    "Q3_Double_neg": "#B0B7C3",
    "Q4_CD86_pos": "#D95F5F",
    "Q1_CD206_pos": "#54A24B",
    "Q2_Double_pos": "#9467BD",
}


def has_true_fmo_controls(df_all: pd.DataFrame) -> bool:
    """全表現型 (M0/M1/M2) に真の表現型一致 FMO (CD86 単染色 & CD206 単染色) が揃っているか判定する。"""
    for g in GROUP_ORDER:
        has_cd86_fmo = not df_all[(df_all["group"] == g) & (df_all["condition"] == "CD206")].empty
        has_cd206_fmo = not df_all[(df_all["group"] == g) & (df_all["condition"] == "CD86")].empty
        if not (has_cd86_fmo and has_cd206_fmo):
            return False
    return True


def _classify_true_fmo_quadrants(x: np.ndarray, y: np.ndarray, x_thr: float, y_thr: float) -> np.ndarray:
    """表現型一致 FMO 閾値に基づき 4 象限ラベル配列を返す。"""
    labels = np.empty(len(x), dtype=object)
    labels[(x <= x_thr) & (y <= y_thr)] = "Q3_Double_neg"
    labels[(x > x_thr) & (y <= y_thr)] = "Q4_CD86_pos"
    labels[(x <= x_thr) & (y > y_thr)] = "Q1_CD206_pos"
    labels[(x > x_thr) & (y > y_thr)] = "Q2_Double_pos"
    return labels


def run_true_fmo_quadrant_analysis(df_all: pd.DataFrame, df_co: pd.DataFrame, output_dir: str) -> tuple:
    """表現型一致 FMO (p95 / p99) を閾値とした 4 象限 chi^2 / Cramer's V / Fisher 正確検定を実行する。"""
    rows = []
    fmo_summary = {}

    for q in (95.0, 99.0):
        thresholds = {}
        group_counts = {}
        ctab = np.zeros((len(GROUP_ORDER), len(TRUE_FMO_QUADRANT_ORDER)), dtype=int)

        for r_idx, g in enumerate(GROUP_ORDER):
            fmo_cd86 = df_all[(df_all["group"] == g) & (df_all["condition"] == "CD206")]
            fmo_cd206 = df_all[(df_all["group"] == g) & (df_all["condition"] == "CD86")]
            x_thr = float(np.percentile(fmo_cd86["_cd86_trans"].values, q))
            y_thr = float(np.percentile(fmo_cd206["_cd206_trans"].values, q))
            thresholds[g] = {
                "x_thr": x_thr,
                "y_thr": y_thr,
                "cd86_fmo_sample": str(fmo_cd86["sample_name"].iloc[0]),
                "cd206_fmo_sample": str(fmo_cd206["sample_name"].iloc[0]),
            }

            sub_g = df_co[df_co["group"] == g]
            q_labels = _classify_true_fmo_quadrants(
                sub_g["_cd86_trans"].values, sub_g["_cd206_trans"].values, x_thr, y_thr
            )
            counts = {qname: int(np.sum(q_labels == qname)) for qname in TRUE_FMO_QUADRANT_ORDER}
            group_counts[g] = counts
            for c_idx, qname in enumerate(TRUE_FMO_QUADRANT_ORDER):
                ctab[r_idx, c_idx] = counts[qname]

        chi2, chi2_p, dof, _ = stats.chi2_contingency(ctab)
        n_total = int(ctab.sum())
        cramers_v = float(np.sqrt(chi2 / (n_total * (min(ctab.shape) - 1))))

        for g in GROUP_ORDER:
            n_g = sum(group_counts[g].values())
            cnts = group_counts[g]
            rows.append(
                {
                    "fmo_percentile": q,
                    "test_type": "chi2_3x4_distribution",
                    "comparison": g,
                    "target_gate": "all_4_quadrants",
                    "cd86_fmo_sample": thresholds[g]["cd86_fmo_sample"],
                    "cd206_fmo_sample": thresholds[g]["cd206_fmo_sample"],
                    "cd86_thr_arcsinh": thresholds[g]["x_thr"],
                    "cd206_thr_arcsinh": thresholds[g]["y_thr"],
                    "n_events": n_g,
                    "Q3_Double_neg_pct": 100.0 * cnts["Q3_Double_neg"] / n_g,
                    "Q4_CD86_pos_pct": 100.0 * cnts["Q4_CD86_pos"] / n_g,
                    "Q1_CD206_pos_pct": 100.0 * cnts["Q1_CD206_pos"] / n_g,
                    "Q2_Double_pos_pct": 100.0 * cnts["Q2_Double_pos"] / n_g,
                    "total_CD86_pos_pct": 100.0 * (cnts["Q2_Double_pos"] + cnts["Q4_CD86_pos"]) / n_g,
                    "total_CD206_pos_pct": 100.0 * (cnts["Q1_CD206_pos"] + cnts["Q2_Double_pos"]) / n_g,
                    "chi2_stat": float(chi2),
                    "chi2_dof": int(dof),
                    "cramers_V": cramers_v,
                    "odds_ratio": float("nan"),
                    "or_ci95_lo": float("nan"),
                    "or_ci95_hi": float("nan"),
                    "p_value": float(chi2_p),
                }
            )

        for g1, g2, cmp_label in [("M1", "M0", "M1 vs M0"), ("M2", "M0", "M2 vs M0"), ("M2", "M1", "M2 vs M1")]:
            n_1 = sum(group_counts[g1].values())
            n_2 = sum(group_counts[g2].values())
            cnt1 = group_counts[g1]
            cnt2 = group_counts[g2]
            targets = [
                ("CD206_pos_total", cnt1["Q1_CD206_pos"] + cnt1["Q2_Double_pos"], cnt2["Q1_CD206_pos"] + cnt2["Q2_Double_pos"]),
                ("Q2_Double_pos", cnt1["Q2_Double_pos"], cnt2["Q2_Double_pos"]),
            ]
            for tname, a, c in targets:
                b = n_1 - a
                d = n_2 - c
                or_val, or_lo, or_hi, f_p = _fisher_or_with_ci(a, b, c, d)
                rows.append(
                    {
                        "fmo_percentile": q,
                        "test_type": "fisher_2x2",
                        "comparison": cmp_label,
                        "target_gate": tname,
                        "cd86_fmo_sample": thresholds[g1]["cd86_fmo_sample"],
                        "cd206_fmo_sample": thresholds[g1]["cd206_fmo_sample"],
                        "cd86_thr_arcsinh": thresholds[g1]["x_thr"],
                        "cd206_thr_arcsinh": thresholds[g1]["y_thr"],
                        "n_events": n_1,
                        "Q3_Double_neg_pct": 100.0 * cnt1["Q3_Double_neg"] / n_1,
                        "Q4_CD86_pos_pct": 100.0 * cnt1["Q4_CD86_pos"] / n_1,
                        "Q1_CD206_pos_pct": 100.0 * cnt1["Q1_CD206_pos"] / n_1,
                        "Q2_Double_pos_pct": 100.0 * cnt1["Q2_Double_pos"] / n_1,
                        "total_CD86_pos_pct": 100.0 * (cnt1["Q2_Double_pos"] + cnt1["Q4_CD86_pos"]) / n_1,
                        "total_CD206_pos_pct": 100.0 * (cnt1["Q1_CD206_pos"] + cnt1["Q2_Double_pos"]) / n_1,
                        "chi2_stat": float("nan"),
                        "chi2_dof": np.nan,
                        "cramers_V": float("nan"),
                        "odds_ratio": or_val,
                        "or_ci95_lo": or_lo,
                        "or_ci95_hi": or_hi,
                        "p_value": f_p,
                    }
                )

        fmo_summary[q] = {
            "thresholds": thresholds,
            "group_counts": group_counts,
            "chi2": float(chi2),
            "chi2_p": float(chi2_p),
            "cramers_v": cramers_v,
        }

    df_fmo = pd.DataFrame(rows)
    out_csv = os.path.join(output_dir, "true_fmo_quadrant_tests.csv")
    df_fmo.to_csv(out_csv, index=False)
    print(f"  Saved: {out_csv}")
    return df_fmo, fmo_summary


def plot_fig5_true_fmo_quadrants(df_co: pd.DataFrame, fmo_summary: dict, output_dir: str, cofactor: float):
    """Fig 5: 表現型一致 FMO p99 象限 2D 散布図 (上段 1x3) + p95/p99 構成比棒グラフ (下段 1x2)。"""
    fig = plt.figure(figsize=(16.2, 9.6), dpi=200, layout="constrained")
    gs = gridspec.GridSpec(2, 6, figure=fig, height_ratios=[1.25, 1.0])

    xlim = _compute_quantile_limits([df_co["_cd86_trans"].values], q_low=0.1, q_high=99.9, margin_frac=0.06)
    ylim = _compute_quantile_limits([df_co["_cd206_trans"].values], q_low=0.1, q_high=99.9, margin_frac=0.06)

    shared_vmax = 1.0
    for g in GROUP_ORDER:
        sub_g = df_co[df_co["group"] == g]
        _, _, _, vmax_g = _compute_point_densities(
            sub_g["_cd86_trans"].values, sub_g["_cd206_trans"].values, xlim, ylim, bins_2d=120
        )
        shared_vmax = max(shared_vmax, vmax_g)

    q99 = fmo_summary[99.0]
    xlabel = f"CD86: {COL_CD86} (ArcSinh, cofactor={cofactor:g})"
    ylabel = f"CD206: {COL_CD206} (ArcSinh, cofactor={cofactor:g})"

    top_axes = []
    last_sc = None
    for idx, g in enumerate(GROUP_ORDER):
        ax = fig.add_subplot(gs[0, idx * 2:(idx + 1) * 2])
        top_axes.append(ax)
        sub_g = df_co[df_co["group"] == g]
        x, y = sub_g["_cd86_trans"].values, sub_g["_cd206_trans"].values
        xs, ys, zs, _ = _compute_point_densities(x, y, xlim, ylim, bins_2d=120)
        last_sc = ax.scatter(
            xs, ys, c=zs, cmap="jet", norm=LogNorm(vmin=1.0, vmax=shared_vmax),
            s=2.8, linewidths=0, alpha=0.85, rasterized=True
        )
        x_thr = q99["thresholds"][g]["x_thr"]
        y_thr = q99["thresholds"][g]["y_thr"]
        ax.axvline(x_thr, color="#222222", linestyle="--", linewidth=1.2, zorder=5)
        ax.axhline(y_thr, color="#222222", linestyle="--", linewidth=1.2, zorder=5)

        cnts = q99["group_counts"][g]
        n_g = len(sub_g)
        bbox_kw = dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.92)
        ax.text(0.03, 0.97, f"Q1: CD206+\n{100*cnts['Q1_CD206_pos']/n_g:.1f}%", transform=ax.transAxes, ha="left", va="top", fontsize=8, bbox=bbox_kw, zorder=8)
        ax.text(0.97, 0.97, f"Q2: Double+\n{100*cnts['Q2_Double_pos']/n_g:.1f}%", transform=ax.transAxes, ha="right", va="top", fontsize=8, bbox=bbox_kw, zorder=8)
        ax.text(0.03, 0.03, f"Q3: Double-\n{100*cnts['Q3_Double_neg']/n_g:.1f}%", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, bbox=bbox_kw, zorder=8)
        ax.text(0.97, 0.03, f"Q4: CD86+\n{100*cnts['Q4_CD86_pos']/n_g:.1f}%", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, bbox=bbox_kw, zorder=8)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel(xlabel, fontsize=10)
        if idx == 0:
            ax.set_ylabel(ylabel, fontsize=10)
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(
            f"{sub_g['well'].iloc[0]}: {g} Co-stain (n={n_g:,})\n"
            f"FMO p99: x={x_thr:.2f}, y={y_thr:.2f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if last_sc is not None:
        fig.colorbar(last_sc, ax=top_axes, label="Event Density (count/bin)", shrink=0.92, pad=0.015)

    for idx, q in enumerate((95.0, 99.0)):
        ax = fig.add_subplot(gs[1, idx * 3:(idx + 1) * 3])
        fs = fmo_summary[q]
        bottoms = np.zeros(len(GROUP_ORDER))
        x_idx = np.arange(len(GROUP_ORDER))

        for qname in TRUE_FMO_QUADRANT_ORDER:
            pcts = np.array([100.0 * fs["group_counts"][g][qname] / sum(fs["group_counts"][g].values()) for g in GROUP_ORDER])
            ax.bar(
                x_idx, pcts, bottom=bottoms, width=0.55, color=TRUE_FMO_QUADRANT_COLORS[qname],
                edgecolor="white", linewidth=0.8, label=TRUE_FMO_QUADRANT_LABELS[qname]
            )
            for bx, by_bot, val in zip(x_idx, bottoms, pcts):
                if val >= 6.5:
                    ax.text(bx, by_bot + val * 0.5, f"{val:.1f}%", ha="center", va="center", fontsize=8.8, color="white", fontweight="bold")
            bottoms += pcts

        ax.set_xticks(x_idx)
        ax.set_xticklabels([f"{g}_co" for g in GROUP_ORDER], fontsize=10.5)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Percentage of Events (%)", fontsize=10.5)
        ax.set_title(
            f"Quadrant Composition (True Matched FMO p{q:g})\n"
            f"χ² = {fs['chi2']:,.1f}, {format_p_label(fs['chi2_p'])}, Cramér's V = {fs['cramers_v']:.3f}",
            fontsize=11,
            fontweight="bold",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 1:
            ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, facecolor="white", edgecolor="#cccccc")

    fig.suptitle("True Phenotype-Matched FMO Quadrant Analysis of Co-stain Polarization (Gated, After Unmixing)", fontsize=13.5, fontweight="bold")
    out_path = os.path.join(output_dir, "fig5_costain_true_fmo_quadrants.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def _draw_cov_ellipse(ax, pts: np.ndarray, color: str, n_std: float = 1.0):
    """2D 点群の n_std 共分散楕円を描画する。"""
    cov = np.cov(pts, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2.0 * n_std * np.sqrt(np.maximum(vals, 0.0))
    ell = Ellipse(xy=pts.mean(axis=0), width=width, height=height, angle=theta,
                  edgecolor=color, facecolor="none", linestyle="-", linewidth=1.8, zorder=5)
    ax.add_patch(ell)


def plot_fig4_2d_cv(df_co: pd.DataFrame, multi_info: dict, output_dir: str, cofactor: float, seed: int = 42):
    """Fig 4: 2D 決定境界＋共分散楕円 (左) と 5-fold CV 混同行列 (右)。"""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=200)

    xlim = _compute_quantile_limits([df_co["_cd86_trans"].values], q_low=0.1, q_high=99.9, margin_frac=0.06)
    ylim = _compute_quantile_limits([df_co["_cd206_trans"].values], q_low=0.1, q_high=99.9, margin_frac=0.06)

    lr_info = multi_info["cv"]["LogisticRegression_balanced"]
    pipe = lr_info["pipeline"]
    cm = lr_info["cm"]

    # 左: 決定境界背景 + 散布図 + 1SD楕円
    ax = axes[0]
    xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], 240), np.linspace(ylim[0], ylim[1], 240))
    grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
    pred_cls = pipe.predict(grid_pts)
    cls_to_int = {g: i for i, g in enumerate(GROUP_ORDER)}
    zz = np.vectorize(cls_to_int.get)(pred_cls).reshape(xx.shape)

    from matplotlib.colors import ListedColormap
    bg_cmap = ListedColormap([GROUP_COLORS[g] for g in GROUP_ORDER])
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5, 2.5], cmap=bg_cmap, alpha=0.12, zorder=0)

    xs_list, ys_list, cs_list = [], [], []
    for g in GROUP_ORDER:
        sub_g = df_co[df_co["group"] == g]
        xs_list.append(sub_g["_cd86_trans"].values)
        ys_list.append(sub_g["_cd206_trans"].values)
        cs_list.extend([GROUP_COLORS[g]] * len(sub_g))
    x_all, y_all, c_all = np.concatenate(xs_list), np.concatenate(ys_list), np.array(cs_list)
    perm = np.random.default_rng(seed).permutation(len(x_all))

    ax.scatter(x_all[perm], y_all[perm], c=c_all[perm], s=2.5, alpha=0.20, linewidths=0, rasterized=True, zorder=2)

    for g in GROUP_ORDER:
        sub_g = df_co[df_co["group"] == g]
        pts = sub_g[["_cd86_trans", "_cd206_trans"]].values
        _draw_cov_ellipse(ax, pts, GROUP_COLORS[g], n_std=1.0)
        mx, my = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
        ax.scatter([mx], [my], color=GROUP_COLORS[g], edgecolor="black", linewidth=1.4, s=85, zorder=6,
                   label=f"{g}_co (n={len(sub_g):,})")

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(f"CD86: {COL_CD86} (ArcSinh, cofactor={cofactor:g})", fontsize=10.5)
    ax.set_ylabel(f"CD206: {COL_CD206} (ArcSinh, cofactor={cofactor:g})", fontsize=10.5)
    ax.set_title(
        f"2D Separation & Logistic Decision Regions\n(PERMANOVA pseudo-F={multi_info['f_all']:,.1f}, R²={multi_info['r2_all']:.3f}, p={multi_info['p_all']:.4f})",
        fontsize=11,
        fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.8, loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.92)

    # 右: 混同行列ヒートマップ (行正規化)
    ax = axes[1]
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, label="Row-Normalized Recall", shrink=0.86)

    for r in range(len(GROUP_ORDER)):
        for c in range(len(GROUP_ORDER)):
            val_pct = 100.0 * cm_norm[r, c]
            txt_color = "white" if cm_norm[r, c] > 0.55 else "#111111"
            ax.text(c, r, f"{val_pct:.1f}%\n({cm[r, c]:,})", ha="center", va="center",
                    fontsize=10, fontweight="bold", color=txt_color)

    ax.set_xticks(range(len(GROUP_ORDER)))
    ax.set_yticks(range(len(GROUP_ORDER)))
    ax.set_xticklabels([f"Pred {g}" for g in GROUP_ORDER], fontsize=10)
    ax.set_yticklabels([f"True {g}" for g in GROUP_ORDER], fontsize=10)
    ax.set_title(
        f"Stratified 5-Fold CV Confusion Matrix (Logistic Regression)\n"
        f"(Balanced Acc={lr_info['balanced_accuracy']*100:.1f}%, Macro F1={lr_info['macro_f1']:.3f}, Acc={lr_info['accuracy']*100:.1f}%)",
        fontsize=11,
        fontweight="bold",
    )

    fig.suptitle("2D Multivariate Polarization Separation & Cross-Validation (Gated, After Unmixing)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "fig4_2d_separation_and_cv_confusion.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="共染色データの M0/M1/M2 分極に関する統計検証・可視化")
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV_PATH, help="入力結合 CSV のパス")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="出力ディレクトリ")
    parser.add_argument("--min-fsc", type=float, default=200000.0, help="FSC - Area 下限閾値")
    parser.add_argument("--min-ssc", type=float, default=200000.0, help="SSC - Area 下限閾値")
    parser.add_argument("--no-gate", action="store_true", help="入力 CSV に対して追加の散乱光フィルタを掛けない")
    parser.add_argument("--gate-json", type=str, default=None, help="GUI等で作成した2Dゲート JSON ファイルパス")
    parser.add_argument("--cofactor", type=float, default=COFACTOR, help="ArcSinh cofactor")
    args = parser.parse_args()

    apply_publication_style()
    configure_japanese_font()
    os.makedirs(args.output_dir, exist_ok=True)

    gate_dict = None if args.no_gate else (load_gate_json(args.gate_json) if args.gate_json else None)
    fsc_th = None if args.no_gate else args.min_fsc
    ssc_th = None if args.no_gate else args.min_ssc
    df_all = load_and_filter_csv(
        args.csv, cofactor=args.cofactor, min_fsc=fsc_th, min_ssc=ssc_th, gate_dict=gate_dict
    )
    df_co = df_all[df_all["condition"] == "co"].copy()
    if df_co.empty:
        raise ValueError("共染色 ('co') データが見つかりません。")

    # 欠損値・非有限値チェック
    n_before = len(df_co)
    finite_mask = np.isfinite(df_co[COL_CD86].values) & np.isfinite(df_co[COL_CD206].values)
    n_nonfinite = int(n_before - np.sum(finite_mask))
    print(f"[Data Check] Co-stain rows={n_before:,}, non-finite/missing removed={n_nonfinite}")
    if n_nonfinite > 0:
        df_co = df_co[finite_mask].copy()

    for g in GROUP_ORDER:
        sub_g = df_co[df_co["group"] == g]
        print(f"  {sub_g['sample_name'].iloc[0]}: n={len(sub_g):,}, "
              f"CD86 Med={sub_g[COL_CD86].median():,.1f}, CD206 Med={sub_g[COL_CD206].median():,.1f}")

    print("\n[1/3] Running univariate nonparametric tests & bootstrap CIs...")
    df_uni = run_univariate_analysis(df_co, args.output_dir)

    print("[2/3] Running 2D PERMANOVA, Mahalanobis D, and 5-fold CV...")
    _, multi_info = run_multivariate_analysis(df_co, args.output_dir)

    print("[3/3] Running M0_co baseline quadrant tests...")
    _, quad_summary = run_quadrant_baseline_analysis(df_co, args.output_dir)

    true_fmo_summary = None
    if has_true_fmo_controls(df_all):
        print("[3b] True phenotype-matched FMO controls detected; running FMO quadrant tests...")
        _, true_fmo_summary = run_true_fmo_quadrant_analysis(df_all, df_co, args.output_dir)

    print("\nGenerating polarization figures...")
    plot_fig1_violin_box(df_co, df_uni, args.output_dir, cofactor=args.cofactor)
    plot_fig2_effect_sizes(df_uni, args.output_dir)
    plot_fig3_quadrant_baseline(df_co, quad_summary, args.output_dir, cofactor=args.cofactor)
    plot_fig4_2d_cv(df_co, multi_info, args.output_dir, cofactor=args.cofactor)
    if true_fmo_summary is not None:
        plot_fig5_true_fmo_quadrants(df_co, true_fmo_summary, args.output_dir, cofactor=args.cofactor)


if __name__ == "__main__":
    main()
