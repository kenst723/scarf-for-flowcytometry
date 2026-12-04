"""
免疫蛍光染色 (IF) 陽性率制約付き Parametric UMAP (Learning from Label Proportions: LLP)

目的
----
従来の Contrastive Parametric UMAP では「M2 誘導ウェル = 100% 全細胞が M2 分極」と仮定して
学習していたため、未分極細胞にも無理なハードラベルを与えてしまっていた。
本スクリプトでは無染色ウェル (A01_M0, B01_M1, C01_M2) の自家蛍光スペクトルと形態 (SSC/FSC) のみを
入力とし、IF 単染色反対極 p95 陽性率 (例: CD86+ 82.5%/88.1%/5.0%, CD206+ 4.8%/5.0%/41.0%) を
集団レベル教師信号 (KL + 分位点一致 + ソフト対照損失) として与えることで、
  1. 抗体色素の蛍光リークなしに、真に分極したサブポピュレーションの潜在地図を学習
  2. 2D UMAP 上に直接「仮想 CD86+ / CD206+ ゲート境界線」を構築し、無染色細胞から陽性確率を予測
  3. 同一条件 (train/val/test) 上で Unsupervised / 100% Hard-Label / LLP (提案法) を比較検証
を行う。

Usage
-----
    ./venv/bin/python analysis/macrophage/run_macrophage_llp_param_umap.py
"""

import argparse
import json
import math
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
import torch
import torch.nn as nn
import torch.nn.functional as F
from umap.umap_ import find_ab_params

from analysis.if_m0_m1_m2.analyze_costain_polarization import bootstrap_cliffs_delta, format_p_label
from analysis.if_m0_m1_m2.run_if_m0_m1_m2_plots import configure_japanese_font
from analysis.macrophage.run_macrophage_param_umap import (
    OrthoContrastiveUMAPLoss,
    ParametricUMAPEncoder,
    build_fuzzy_graph,
    evaluate as evaluate_embedding,
    pearson_matrix,
    train_model as train_baseline_model,
)
from analysis.macrophage.run_macrophage_reference_map import ReferenceTransform
from config import RESULTS_DIR, apply_publication_style
from src.macrophage_io import FSC_COL, SSC_COL, parse_wavelength

DEFAULT_WELLS_DIR = os.path.join(
    RESULTS_DIR,
    "J774A.1_IF_CD86_CD206",
    "gated",
    "custom_gate",
    "csv",
    "after_unmixing_gated",
    "wells",
)
DEFAULT_HIST_SUMMARY = os.path.join(
    RESULTS_DIR,
    "J774A.1_IF_CD86_CD206",
    "gated",
    "custom_gate",
    "histogram_summary.csv",
)
DEFAULT_OUT_DIR = os.path.join(RESULTS_DIR, "J774A.1_IF_CD86_CD206", "LLP_ParamUMAP")

GROUP_ORDER = ["M0", "M1", "M2"]
GROUP_COLORS = {
    "M0": "#4C78A8",
    "M1": "#D95F5F",
    "M2": "#54A24B",
}
WELL_MAP = {
    "M0": "A01_M0_unstained.csv",
    "M1": "B01_M1_unstained.csv",
    "M2": "C01_M2_unstained.csv",
}
MARKERS = ["CD86", "CD206"]


# =====================================================================
# 1. データ & ターゲット陽性率の読み込み
# =====================================================================
def load_target_if_proportions(hist_summary_csv: str, percentile_tag: str = "p95") -> np.ndarray:
    """
    histogram_summary.csv から反対極基準単染色陽性率を読み込み、
    shape (3, 2) = ([M0, M1, M2], [CD86+, CD206+]) の目標比率行列を返す。
    """
    if not os.path.isfile(hist_summary_csv):
        raise FileNotFoundError(f"histogram_summary.csv が見つかりません: {hist_summary_csv}")
    df_h = pd.read_csv(hist_summary_csv)
    col_pct = "pos_pct_p95" if percentile_tag == "p95" else "pos_pct_p99"

    targets = np.zeros((len(GROUP_ORDER), 2), dtype=np.float32)
    cmp_map = [("3groups_PE_Cy7", 0), ("3groups_AF488", 1)]
    for cmp_name, m_idx in cmp_map:
        sub = df_h[df_h["comparison"] == cmp_name]
        if sub.empty:
            raise ValueError(f"'{cmp_name}' が {hist_summary_csv} に存在しません。")
        for g_idx, g in enumerate(GROUP_ORDER):
            row = sub[sub["group"] == g]
            if row.empty:
                raise ValueError(f"'{cmp_name}' のグループ '{g}' が見つかりません。")
            targets[g_idx, m_idx] = float(row[col_pct].iloc[0]) / 100.0
    return targets


def load_unstained_wells(wells_dir: str) -> tuple:
    """無染色 3 ウェルを読み込み、非有限行・ゼロ強度行を検査の上結合して返す。"""
    frames = []
    for g in GROUP_ORDER:
        fpath = os.path.join(wells_dir, WELL_MAP[g])
        if not os.path.isfile(fpath):
            raise FileNotFoundError(f"無染色ウェル CSV が見つかりません: {fpath}")
        df_w = pd.read_csv(fpath)
        df_w["label"] = g
        frames.append(df_w)

    df = pd.concat(frames, ignore_index=True)
    all_spec_cols = sorted(
        [c for c in df.columns if c.startswith("Area_") and c.endswith("nm")],
        key=parse_wavelength,
    )
    if not all_spec_cols:
        raise RuntimeError("Area_*nm スペクトル列が見つかりません。")

    used_cols = all_spec_cols + [SSC_COL, FSC_COL]
    finite_mask = np.isfinite(df[used_cols].to_numpy(dtype=float)).all(axis=1)
    n_nonfinite = int((~finite_mask).sum())
    print(f"[Data Check] Total rows={len(df):,}, non-finite/missing removed={n_nonfinite}")
    if n_nonfinite > 0:
        df = df[finite_mask].reset_index(drop=True)

    r_sum = np.clip(df[all_spec_cols].to_numpy(dtype=float), 0.0, None).sum(axis=1)
    zero_mask = r_sum <= 0.0
    n_zero = int(zero_mask.sum())
    print(f"[Data Check] Zero/non-positive intensity rows removed={n_zero}")
    if n_zero > 0:
        df = df[~zero_mask].reset_index(drop=True)

    return df, all_spec_cols


# =====================================================================
# 2. 前処理変換・LLP Parametric UMAP モデル & 損失関数 (v2)
# =====================================================================
class StandardizedSpectralTransform(ReferenceTransform):
    """
    ReferenceTransform を拡張し、エンコーダー入力時のみ正規化波形 v(λ) を
    train のチャネル平均・標準偏差で標準化した上 1/sqrt(n_spec) 倍する。
    これによりスペクトル形状ブロック全体の分散和が 1.0 となり、
    log r_z / log SSC_z / log FSC_z と対等なスケールで学習できる。
    """

    def __init__(self, n_spec: int, eps: float = 1e-8):
        super().__init__(n_spec, eps)
        self.register_buffer("v_mean", torch.zeros(n_spec))
        self.register_buffer("v_std", torch.ones(n_spec))

    @torch.no_grad()
    def fit(self, x_raw_train, v_graph_weight=None, morph_weight_scale=1.0):
        super().fit(x_raw_train, v_graph_weight=v_graph_weight, morph_weight_scale=morph_weight_scale)
        _, v = self._standardized(x_raw_train)
        self.v_mean.copy_(v.mean(dim=0))
        self.v_std.copy_(v.std(dim=0).clamp_min(1e-4))
        return self

    def forward(self, x_raw):
        z, v = self._standardized(x_raw)
        v_normed = ((v - self.v_mean) / self.v_std) / math.sqrt(float(self.n_spec))
        return torch.cat([z[:, :1], v_normed, z[:, 1:]], dim=1)


class LLPParametricUMAPModel(nn.Module):
    """
    共有 128D バックボーンから 2D UMAP ヘッド (z_head) と
    128D 表現上の非線形仮想マーカー MLP ヘッド (marker_head) を分岐させるモデル。
    2D 座標上への直接線形ヘッドを廃することで、UMAP 多様体の 1 次元潰れを防ぐ。
    """

    def __init__(
        self,
        transform: StandardizedSpectralTransform,
        hidden=(256, 256, 128),
        init_probs: np.ndarray = None,
    ):
        super().__init__()
        self.transform = transform
        layers = []
        d_in = transform.out_dim
        for h in hidden:
            layers += [nn.Linear(d_in, h), nn.LayerNorm(h), nn.SiLU()]
            d_in = h
        self.backbone = nn.Sequential(*layers)
        self.z_head = nn.Linear(d_in, 2)
        self.marker_head = nn.Sequential(
            nn.Dropout(0.10),
            nn.Linear(d_in, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )
        if init_probs is not None:
            p_c = np.clip(np.asarray(init_probs, dtype=np.float32), 1e-4, 1.0 - 1e-4)
            bias_init = np.log(p_c / (1.0 - p_c))
            with torch.no_grad():
                self.marker_head[-1].bias.copy_(torch.as_tensor(bias_init, dtype=torch.float32))

    def forward(self, x_raw: torch.Tensor) -> tuple:
        h = self.backbone(self.transform(x_raw))
        z = self.z_head(h)
        logits = self.marker_head(h)
        probs = torch.sigmoid(logits)
        return z, logits, probs


class LLPUMAPLoss(nn.Module):
    """
    ピンチフリー LLP 損失関数:
      L_total = L_UMAP + gamma_llp * L_bag_KL + lambda_ent(t) * L_ent
                + alpha_soft(t) * L_soft_contrast + beta * L_corr(within virtual_quad)
    """

    def __init__(
        self,
        a: float,
        b: float,
        target_proportions: np.ndarray,
        gamma_llp: float = 6.0,
        lambda_ent: float = 0.03,
        alpha_soft: float = 0.5,
        beta: float = 0.15,
        margin: float = 3.0,
        warmup_epochs: int = 15,
        min_class_size: int = 16,
    ):
        super().__init__()
        self.umap_helper = OrthoContrastiveUMAPLoss(
            a=a, b=b, alpha=0.0, beta=beta, corr_mode="within_class", min_class_size=min_class_size
        )
        self.register_buffer("target_props", torch.as_tensor(target_proportions, dtype=torch.float32))
        self.gamma_llp = float(gamma_llp)
        self.lambda_ent = float(lambda_ent)
        self.alpha_soft = float(alpha_soft)
        self.beta = float(beta)
        self.margin = float(margin)
        self.warmup_epochs = int(warmup_epochs)
        self.min_class_size = int(min_class_size)
        self.eps = 1e-5

    def bag_kl_loss(self, probs: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        kl_terms = []
        for c_idx in range(self.target_props.shape[0]):
            mask = y == c_idx
            if int(mask.sum()) < self.min_class_size:
                continue
            p_bar = probs[mask].mean(dim=0).clamp(self.eps, 1.0 - self.eps)
            pi = self.target_props[c_idx].clamp(self.eps, 1.0 - self.eps)
            kl = pi * torch.log(pi / p_bar) + (1.0 - pi) * torch.log((1.0 - pi) / (1.0 - p_bar))
            kl_terms.append(kl.mean())
        return torch.stack(kl_terms).mean() if kl_terms else probs.new_zeros(())

    def soft_contrastive_loss(self, z: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        b_size = z.shape[0]
        if b_size > 512:
            sub_idx = torch.randperm(b_size, device=z.device)[:512]
            z_sub = z[sub_idx]
            p_sub = probs[sub_idx].detach()
        else:
            z_sub = z
            p_sub = probs.detach()

        w_ij = torch.cdist(p_sub, p_sub, p=2.0) / math.sqrt(2.0)
        d2 = torch.cdist(z_sub, z_sub, p=2.0) ** 2
        d = torch.sqrt(d2 + 1e-4)

        zero = z.new_zeros(())
        repel_mask = w_ij > 0.50
        l_repel = (
            0.5 * ((w_ij[repel_mask] ** 2) * F.relu(self.margin - d[repel_mask]).pow(2)).mean()
            if repel_mask.any()
            else zero
        )

        eye = torch.eye(z_sub.shape[0], dtype=torch.bool, device=z.device)
        attract_mask = (w_ij < 0.15) & (~eye)
        l_attract = (
            0.06 * 0.5 * (((1.0 - w_ij[attract_mask]) ** 2) * d2[attract_mask]).mean()
            if attract_mask.any()
            else zero
        )
        return l_repel + l_attract

    def forward(
        self,
        z_head: torch.Tensor,
        z_tail: torch.Tensor,
        z_cells: torch.Tensor,
        probs_cells: torch.Tensor,
        y_cells: torch.Tensor,
        s_cells: torch.Tensor,
        epoch: int,
    ) -> tuple:
        l_umap = self.umap_helper.umap_loss(z_head, z_tail)
        l_kl = self.bag_kl_loss(probs_cells, y_cells)

        p_c = probs_cells.clamp(self.eps, 1.0 - self.eps)
        l_ent = -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log(1.0 - p_c)).mean()
        ent_weight = self.lambda_ent * float(np.clip((epoch - 10) / 20.0, 0.0, 1.0))

        soft_weight = self.alpha_soft * float(np.clip((epoch - self.warmup_epochs) / 20.0, 0.0, 1.0))
        l_soft = self.soft_contrastive_loss(z_cells, probs_cells) if soft_weight > 0.0 else z_cells.new_zeros(())

        # 予測された仮想 4 象限内で形態相関を抑制し、分極に伴う真の形態変化は保持する
        quad_ids = (probs_cells.detach()[:, 0] > 0.5).long() + 2 * (probs_cells.detach()[:, 1] > 0.5).long()
        l_corr = self.umap_helper.corr_loss(z_cells, s_cells, quad_ids) if self.beta > 0 else z_cells.new_zeros(())

        total = (
            l_umap
            + self.gamma_llp * l_kl
            + ent_weight * l_ent
            + soft_weight * l_soft
            + self.beta * l_corr
        )
        parts = {
            "total": float(total.item()),
            "umap": float(l_umap.item()),
            "bag_kl": float(l_kl.item()),
            "entropy": float(ent_weight * l_ent.item()),
            "soft_contrast": float(soft_weight * l_soft.item()),
            "corr": float(l_corr.item()),
        }
        return total, parts


def train_llp_model(
    model: LLPParametricUMAPModel,
    loss_fn: LLPUMAPLoss,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    head: np.ndarray,
    tail: np.ndarray,
    weight: np.ndarray,
    epochs: int = 100,
    cell_batch: int = 2048,
    edge_batch: int = 4096,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    steps_per_epoch: int = 30,
    log_every: int = 10,
) -> pd.DataFrame:
    """エッジバッチ + セルバッチで LLP Parametric UMAP を学習する。"""
    device = X_train.device
    n = X_train.shape[0]
    head_t = torch.as_tensor(head, device=device)
    tail_t = torch.as_tensor(tail, device=device)
    cdf = torch.cumsum(torch.as_tensor(weight, dtype=torch.float64, device=device), dim=0)
    cdf = cdf / cdf[-1]
    n_edges = len(weight)
    cell_batch = min(cell_batch, n)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = []
    model.train()
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        acc = {"total": 0.0, "umap": 0.0, "bag_kl": 0.0, "entropy": 0.0, "soft_contrast": 0.0, "corr": 0.0}
        for step in range(steps_per_epoch):
            start = (step * cell_batch) % n
            if start + cell_batch > n:
                perm = torch.randperm(n, device=device)
                start = 0
            idx_cells = perm[start : start + cell_batch]

            u = torch.rand(edge_batch, dtype=torch.float64, device=device)
            e = torch.searchsorted(cdf, u).clamp_max(n_edges - 1)
            idx_head, idx_tail = head_t[e], tail_t[e]

            x_all = torch.cat([X_train[idx_head], X_train[idx_tail], X_train[idx_cells]], dim=0)
            z_all, _, probs_all = model(x_all)
            z_head, z_tail, z_cells = torch.split(z_all, [edge_batch, edge_batch, len(idx_cells)])
            probs_cells = probs_all[-len(idx_cells) :]

            s_cells = model.transform.morph_features(X_train[idx_cells])
            total, parts = loss_fn(
                z_head,
                z_tail,
                z_cells,
                probs_cells,
                y_train[idx_cells],
                s_cells,
                epoch=epoch,
            )

            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            for k in acc:
                acc[k] += parts[k]
        sched.step()

        rec = {k: v / steps_per_epoch for k, v in acc.items()}
        rec["epoch"] = epoch
        history.append(rec)
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(
                f"  epoch {epoch:3d}/{epochs} | total {rec['total']:.4f} | umap {rec['umap']:.3f} | "
                f"kl {rec['bag_kl']:.4f} | ent {rec['entropy']:.3f} | "
                f"soft {rec['soft_contrast']:.3f} | corr {rec['corr']:.3f} | {time.time() - t0:.0f}s"
            )
    model.eval()
    return pd.DataFrame(history)


@torch.no_grad()
def predict_llp(model: LLPParametricUMAPModel, X: torch.Tensor, batch: int = 8192) -> tuple:
    model.eval()
    zs, logits_list, probs_list = [], [], []
    for i in range(0, X.shape[0], batch):
        z, lg, pr = model(X[i : i + batch])
        zs.append(z.cpu().numpy())
        logits_list.append(lg.cpu().numpy())
        probs_list.append(pr.cpu().numpy())
    return np.concatenate(zs), np.concatenate(logits_list), np.concatenate(probs_list)


# =====================================================================
# 3. 評価・ブートストラップキャリブレーション・可視化
# =====================================================================
def compute_unstained_bayes_bound(
    X_tr_np: np.ndarray, y_tr: np.ndarray, X_te_np: np.ndarray, y_te: np.ndarray, seed: int
) -> dict:
    """
    無染色入力特徴量のみから M0/M1 vs M2 を識別できる経験的ベイズ全変動距離 (TVD) 上限と
    ROC-AUC を、train のみで学習・held-out test のみで評価して返す。
    """
    y_tr_bin = (y_tr != 2).astype(int)
    y_te_bin = (y_te != 2).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=seed).fit(X_tr_np, y_tr_bin)
    p_te = clf.predict_proba(X_te_np)[:, 1]
    auc = float(roc_auc_score(y_te_bin, p_te))
    ts = np.linspace(0.0, 1.0, 501)
    p_m0 = p_te[y_te == 0]
    p_m1 = p_te[y_te == 1]
    p_m2 = p_te[y_te == 2]
    tvd_m1_m2 = float(max(abs((p_m1 > t).mean() - (p_m2 > t).mean()) for t in ts) * 100.0)
    tvd_m0_m2 = float(max(abs((p_m0 > t).mean() - (p_m2 > t).mean()) for t in ts) * 100.0)
    return {
        "roc_auc_m01_vs_m2": auc,
        "bayes_tvd_m1_vs_m2_pct": tvd_m1_m2,
        "bayes_tvd_m0_vs_m2_pct": tvd_m0_m2,
    }


def tune_thresholds_on_val(y_val: np.ndarray, probs_val: np.ndarray, target_props: np.ndarray) -> np.ndarray:
    """Val 分割のみを用いて各マーカーの二値化閾値 t_m in [0.20, 0.80] を最適化する (Test リーク防止)。"""
    grid = np.linspace(0.20, 0.80, 601)
    thresholds = np.zeros(target_props.shape[1], dtype=np.float32)
    for m_idx in range(target_props.shape[1]):
        best_t = 0.5
        best_score = float("inf")
        for t in grid:
            errs = []
            for g_idx in range(len(GROUP_ORDER)):
                mask = y_val == g_idx
                pred_rate = float((probs_val[mask, m_idx] > t).mean())
                errs.append(abs(pred_rate - float(target_props[g_idx, m_idx])))
            score = float(np.mean(errs)) + 1e-4 * abs(float(t) - 0.5)
            if score < best_score:
                best_score = score
                best_t = float(t)
        thresholds[m_idx] = best_t
    return thresholds


def compute_calibration_table(
    y_test: np.ndarray,
    probs_test: np.ndarray,
    target_props: np.ndarray,
    thresholds: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Test データ上の予測陽性率 (val 校正閾値 & raw 0.5)・平均確率・95% ブートストラップ CI・IF 目標値との誤差を算出する。"""
    rng = np.random.default_rng(seed)
    rows = []
    for g_idx, g in enumerate(GROUP_ORDER):
        mask = y_test == g_idx
        n_g = int(mask.sum())
        for m_idx, m_name in enumerate(MARKERS):
            thr = float(thresholds[m_idx])
            p_vals = probs_test[mask, m_idx]
            hard_pos = (p_vals > thr).astype(float)
            raw05_pct = float((p_vals > 0.5).mean()) * 100.0
            mean_prob = float(p_vals.mean()) * 100.0
            hard_pct = float(hard_pos.mean()) * 100.0
            boot_hard = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                idx_b = rng.integers(0, n_g, size=n_g)
                boot_hard[b] = hard_pos[idx_b].mean() * 100.0
            ci_lo, ci_hi = np.percentile(boot_hard, [2.5, 97.5])
            target_pct = float(target_props[g_idx, m_idx]) * 100.0
            rows.append(
                {
                    "group": g,
                    "marker": m_name,
                    "n_test_unstained": n_g,
                    "val_threshold": thr,
                    "target_if_pos_pct": target_pct,
                    "pred_test_mean_prob_pct": mean_prob,
                    "pred_test_raw05_pos_pct": raw05_pct,
                    "pred_test_hard_pos_pct": hard_pct,
                    "pred_test_ci95_lo": float(ci_lo),
                    "pred_test_ci95_hi": float(ci_hi),
                    "abs_err_hard_pct_pt": abs(hard_pct - target_pct),
                    "abs_err_mean_prob_pct_pt": abs(mean_prob - target_pct),
                }
            )
    return pd.DataFrame(rows)


def assign_virtual_quadrants(probs: np.ndarray, thresholds: np.ndarray = None) -> np.ndarray:
    """(p_CD86, p_CD206) > threshold により仮想 4 象限ラベル配列を返す。"""
    t0 = 0.5 if thresholds is None else float(thresholds[0])
    t1 = 0.5 if thresholds is None else float(thresholds[1])
    c86 = probs[:, 0] > t0
    c206 = probs[:, 1] > t1
    out = np.empty(len(probs), dtype=object)
    out[(~c86) & (~c206)] = "CD86- CD206-"
    out[(c86) & (~c206)] = "CD86+ CD206-"
    out[(~c86) & (c206)] = "CD86- CD206+"
    out[(c86) & (c206)] = "CD86+ CD206+"
    return out


def plot_fig1_comparison(results_dict: dict, labels_test: np.ndarray, out_path: str):
    """Fig 1: 3モデル（Unsupervised / Hard-Label / Proposed LLP）の Test UMAP 比較。"""
    panels = [
        ("unsupervised", "A. Unsupervised Parametric UMAP\n(No IF / No Labels)"),
        ("hard_label", "B. Conventional 100% Hard-Label UMAP\n(Forces ~59% Unpolarized M2 into M2 Cluster)"),
        ("llp_if_proportions", "C. Proposed LLP Parametric UMAP\n(Guided by Unstained Spectra + IF Proportions)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=200, layout="constrained")
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(labels_test))
    colors_perm = [GROUP_COLORS[g] for g in labels_test[perm]]
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=GROUP_COLORS[g], markersize=7,
               label=f"{g} (n={(labels_test == g).sum():,})")
        for g in GROUP_ORDER
    ]

    for idx, (key, title) in enumerate(panels):
        ax = axes[idx]
        res = results_dict[key]
        Z = res["Z_test"]
        ax.scatter(Z[perm, 0], Z[perm, 1], s=5.0, alpha=0.50, c=colors_perm, rasterized=True)
        metrics = res["metrics"]
        ax.set_title(
            f"{title}\nTest kNN bAcc={metrics['test_knn15_balanced_accuracy']*100:.1f}%, "
            f"Sil={metrics['test_silhouette']:.2f}, wc-corr²={metrics['test_within_class_sum_sq_pearson']:.3f}",
            fontsize=10.2,
            fontweight="bold",
        )
        ax.set_xlabel("UMAP Z1", fontsize=10)
        if idx == 0:
            ax.set_ylabel("UMAP Z2", fontsize=10)
            ax.legend(handles=legend_handles, fontsize=8.8, loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Unstained Autofluorescence + Morphology Embedding: Unsupervised vs Hard-Label vs IF-Guided LLP (Held-out Test)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_fig2_virtual_gating_and_calibration(
    Z_train: np.ndarray,
    probs_train: np.ndarray,
    Z_test: np.ndarray,
    labels_test: np.ndarray,
    probs_test: np.ndarray,
    thresholds: np.ndarray,
    df_cal: pd.DataFrame,
    out_path: str,
):
    """Fig 2: (1) kNN 平滑仮想ゲート境界付き UMAP, (2) 仮想 CD86+ 確率, (3) 仮想 CD206+ 確率, (4) IF 目標 vs 予測キャリブレーション。"""
    fig, axes = plt.subplots(1, 4, figsize=(21.5, 5.3), dpi=200, layout="constrained")

    x_lo, x_hi = np.percentile(Z_test[:, 0], [0.2, 99.8])
    y_lo, y_hi = np.percentile(Z_test[:, 1], [0.2, 99.8])
    xm, ym = (x_hi - x_lo) * 0.08, (y_hi - y_lo) * 0.08
    xlim = (float(x_lo - xm), float(x_hi + xm))
    ylim = (float(y_lo - ym), float(y_hi + ym))

    # Train データ上で 2D kNN 回帰場を構築し、平滑な仮想ゲート等高線を描画 (Test リークなし)
    gx, gy = np.meshgrid(np.linspace(xlim[0], xlim[1], 180), np.linspace(ylim[0], ylim[1], 180))
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
    knn_reg = KNeighborsRegressor(n_neighbors=35, weights="distance").fit(Z_train, probs_train)
    p_grid = knn_reg.predict(grid_pts).reshape(180, 180, 2)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(labels_test))
    colors_perm = [GROUP_COLORS[g] for g in labels_test[perm]]

    # パネル 1: ウェル表現型 + 平滑仮想ゲート境界等高線
    ax = axes[0]
    ax.contourf(gx, gy, p_grid[:, :, 0], levels=[float(thresholds[0]), 1.05], colors=["#D95F5F"], alpha=0.08)
    ax.contourf(gx, gy, p_grid[:, :, 1], levels=[float(thresholds[1]), 1.05], colors=["#54A24B"], alpha=0.10)
    ax.scatter(Z_test[perm, 0], Z_test[perm, 1], s=5.0, alpha=0.48, c=colors_perm, rasterized=True)
    ax.contour(gx, gy, p_grid[:, :, 0], levels=[float(thresholds[0])], colors=["#B22222"], linestyles="--", linewidths=1.8)
    ax.contour(gx, gy, p_grid[:, :, 1], levels=[float(thresholds[1])], colors=["#0B6E4F"], linestyles="--", linewidths=1.8)

    handles_p1 = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=GROUP_COLORS[g], markersize=6.5, label=g)
        for g in GROUP_ORDER
    ] + [
        Line2D([0], [0], color="#B22222", linestyle="--", linewidth=1.8, label=f"Virtual CD86+ (p>{thresholds[0]:.2f})"),
        Line2D([0], [0], color="#0B6E4F", linestyle="--", linewidth=1.8, label=f"Virtual CD206+ (p>{thresholds[1]:.2f})"),
    ]
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("UMAP Z1", fontsize=10)
    ax.set_ylabel("UMAP Z2", fontsize=10)
    ax.set_title("Smooth 2D Virtual Gate Contours\non Unstained Test UMAP", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(handles=handles_p1, fontsize=7.8, loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc")

    # パネル 2, 3: 連続予測確率マップ
    for idx, (m_idx, m_title) in enumerate([(0, "Virtual P(CD86+ | Spectrum, Morph)"), (1, "Virtual P(CD206+ | Spectrum, Morph)")]):
        ax = axes[idx + 1]
        sc = ax.scatter(
            Z_test[perm, 0],
            Z_test[perm, 1],
            c=probs_test[perm, m_idx],
            s=5.0,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            alpha=0.70,
            rasterized=True,
        )
        ax.contour(
            gx,
            gy,
            p_grid[:, :, m_idx],
            levels=[float(thresholds[m_idx])],
            colors=["#FFFFFF"],
            linestyles="--",
            linewidths=1.6,
        )
        fig.colorbar(sc, ax=ax, label="Predicted Prob", shrink=0.88)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("UMAP Z1", fontsize=10)
        ax.set_title(f"{m_title}\n(Dashed: p = {thresholds[m_idx]:.2f})", fontsize=10.5, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # パネル 4: IF 実測 % vs 無染色テスト予測 %
    ax = axes[3]
    x_pos = np.arange(len(df_cal))
    bar_w = 0.36
    x_labels = [f"{r['group']}\n{r['marker']}" for _, r in df_cal.iterrows()]
    y_if = df_cal["target_if_pos_pct"].values
    y_pred = df_cal["pred_test_hard_pos_pct"].values
    yerr_lo = np.maximum(0.0, y_pred - df_cal["pred_test_ci95_lo"].values)
    yerr_hi = np.maximum(0.0, df_cal["pred_test_ci95_hi"].values - y_pred)

    ax.bar(x_pos - bar_w / 2, y_if, width=bar_w, color="#4C78A8", alpha=0.88, label="Measured IF % (Stained)")
    ax.bar(
        x_pos + bar_w / 2,
        y_pred,
        width=bar_w,
        color="#E45756",
        alpha=0.88,
        yerr=[yerr_lo, yerr_hi],
        capsize=3,
        label="Predicted Unstained Test % (95% CI)",
    )
    for xp, yi, yp, yh in zip(x_pos, y_if, y_pred, yerr_hi):
        ax.text(xp - bar_w / 2, yi + 1.5, f"{yi:.1f}", ha="center", va="bottom", fontsize=7.2, color="#2C5282")
        ax.text(xp + bar_w / 2, yp + yh + 1.5, f"{yp:.1f}", ha="center", va="bottom", fontsize=7.2, color="#9B2C2C")

    mae = float(df_cal["abs_err_hard_pct_pt"].mean())
    cd206_mae = float(df_cal[df_cal["marker"] == "CD206"]["abs_err_hard_pct_pt"].mean())
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylim(0, 116)
    ax.set_ylabel("Marker Positive Rate (%)", fontsize=10)
    ax.set_title(
        f"IF vs Unstained Test Calibration\n(CD206 MAE={cd206_mae:.2f}% pt | All={mae:.2f}% pt)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc")

    fig.suptitle(
        "Virtual Marker Gating & Proportion Calibration on Held-out Unstained Cells (Test Split)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_fig3_m2_subpopulation_discovery(
    df_all: pd.DataFrame,
    probs_all: np.ndarray,
    spec_cols: list,
    thresholds: np.ndarray,
    out_path: str,
) -> pd.DataFrame:
    """
    Fig 3: 無染色 C01_M2_unstained 内で「仮想 CD206+」と予測された細胞と「仮想 CD206-」と予測された細胞の
    正規化自家蛍光スペクトル波形 v(λ)・総強度・SSC/FSC の違いを可視化し、CSV に保存する。
    """
    wls = np.array([parse_wavelength(c) for c in spec_cols])
    x_spec = np.clip(df_all[spec_cols].to_numpy(dtype=float), 0.0, None)
    r_tot = x_spec.sum(axis=1)
    v_norm = x_spec / (r_tot[:, None] + 1e-8)

    thr206 = float(thresholds[1])
    m2_mask = (df_all["label"].values == "M2")
    m2_pos_mask = m2_mask & (probs_all[:, 1] > thr206)
    m2_neg_mask = m2_mask & (probs_all[:, 1] <= thr206)
    m1_mask = (df_all["label"].values == "M1")
    m0_mask = (df_all["label"].values == "M0")

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.2), dpi=200, layout="constrained")

    # パネル A: 正規化自家蛍光スペクトル波形 v(λ)
    ax = axes[0]
    curves = [
        (m2_pos_mask, "#2E8B57", f"M2 Virtual CD206+ (n={m2_pos_mask.sum():,})", "-"),
        (m2_neg_mask, "#93C47D", f"M2 Virtual CD206- (n={m2_neg_mask.sum():,})", "--"),
        (m1_mask, "#D95F5F", f"M1 Reference (n={m1_mask.sum():,})", ":"),
        (m0_mask, "#4C78A8", f"M0 Reference (n={m0_mask.sum():,})", ":"),
    ]
    for mask, color, label, ls in curves:
        med = np.median(v_norm[mask], axis=0)
        q25, q75 = np.percentile(v_norm[mask], [25, 75], axis=0)
        ax.plot(wls, med, color=color, linestyle=ls, linewidth=2.0, label=label)
        if color == "#2E8B57":
            ax.fill_between(wls, q25, q75, color=color, alpha=0.18)
    ax.set_xlabel("Wavelength (nm)", fontsize=10.5)
    ax.set_ylabel("Normalized Autofluorescence Intensity v(λ)", fontsize=10.5)
    ax.set_title("A. Normalized Autofluorescence Spectrum\nwithin Unstained M2 Subpopulations", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc")

    # パネル B: M2 仮想 CD206+ vs CD206- の波長別差分スペクトル (Effect size d per wavelength)
    ax = axes[1]
    diff_med = (np.median(v_norm[m2_pos_mask], axis=0) - np.median(v_norm[m2_neg_mask], axis=0)) * 100.0
    ax.axhline(0.0, color="#333333", linestyle="-", linewidth=1.0)
    pos_bar = diff_med >= 0
    ax.bar(wls[pos_bar], diff_med[pos_bar], width=6.0, color="#2E8B57", alpha=0.82, label="Higher in Virtual CD206+")
    ax.bar(wls[~pos_bar], diff_med[~pos_bar], width=6.0, color="#D95F5F", alpha=0.75, label="Lower in Virtual CD206+")
    ax.set_xlabel("Wavelength (nm)", fontsize=10.5)
    ax.set_ylabel("ΔNormalized Fraction (% points)", fontsize=10.5)
    ax.set_title("B. Spectral Shift: M2 Virtual CD206+ minus CD206-\n(Where Polarized M2 Differs from Unpolarized M2)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.5, loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc")

    # パネル C: log1p(r), log1p(SSC-A), log1p(FSC-A) の Cliff's delta 比較
    ax = axes[2]
    log_r = np.log1p(r_tot)
    log_ssc = np.log1p(np.clip(df_all[SSC_COL].to_numpy(dtype=float), 0.0, None))
    log_fsc = np.log1p(np.clip(df_all[FSC_COL].to_numpy(dtype=float), 0.0, None))

    feats = [
        ("Total AF\nlog1p(r)", log_r),
        ("Granularity\nlog1p(SSC-A)", log_ssc),
        ("Cell Size\nlog1p(FSC-A)", log_fsc),
    ]
    sub_rows = []
    positions = np.arange(len(feats))
    width = 0.34
    for i, (fname, fvals) in enumerate(feats):
        v_pos = fvals[m2_pos_mask]
        v_neg = fvals[m2_neg_mask]
        # Z-score relative to M2_all for clean side-by-side scaling
        mu_m2, sd_m2 = float(fvals[m2_mask].mean()), float(fvals[m2_mask].std() + 1e-8)
        z_pos = (v_pos - mu_m2) / sd_m2
        z_neg = (v_neg - mu_m2) / sd_m2
        _, p_u = stats.mannwhitneyu(v_pos, v_neg, alternative="two-sided")
        delta, c_lo, c_hi, _ = bootstrap_cliffs_delta(v_pos, v_neg, n_boot=500, seed=42)
        sub_rows.append(
            {
                "feature": fname.replace("\n", " "),
                "m2_cd206pos_median": float(np.median(v_pos)),
                "m2_cd206neg_median": float(np.median(v_neg)),
                "cliffs_delta": delta,
                "cliffs_ci95_lo": c_lo,
                "cliffs_ci95_hi": c_hi,
                "mwu_p": float(p_u),
            }
        )
        bp1 = ax.boxplot([z_neg], positions=[i - width / 2], widths=0.28, patch_artist=True, showfliers=False,
                         medianprops=dict(color="black", linewidth=1.8))
        bp2 = ax.boxplot([z_pos], positions=[i + width / 2], widths=0.28, patch_artist=True, showfliers=False,
                         medianprops=dict(color="black", linewidth=1.8))
        bp1["boxes"][0].set_facecolor("#93C47D")
        bp1["boxes"][0].set_alpha(0.75)
        bp2["boxes"][0].set_facecolor("#2E8B57")
        bp2["boxes"][0].set_alpha(0.88)
        ax.text(i, 2.90, f"δ={delta:+.2f}\n{format_p_label(p_u)}", ha="center", va="bottom", fontsize=8.3, color="#111111")

    ax.axhline(0.0, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_xticks(positions)
    ax.set_xticklabels([f[0] for f in feats], fontsize=9.5)
    ax.set_ylim(-2.6, 3.80)
    ax.set_ylabel("Standardized Value within M2 (Z-score)", fontsize=10)
    ax.set_title("C. Intensity & Morphology Profile\n(Green: M2 Virtual CD206+ vs Light: CD206-)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Spectral & Morphological Signature of Polarized Subpopulation inside Unstained M2 (C01_M2_unstained)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return pd.DataFrame(sub_rows)


def plot_fig4_loss_and_quadrants(
    history: pd.DataFrame,
    labels_test: np.ndarray,
    probs_test: np.ndarray,
    thresholds: np.ndarray,
    out_path: str,
):
    """Fig 4: LLP 学習損失曲線 (左) と Test セット上の仮想 4 象限構成比 (右)。"""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), dpi=200, layout="constrained")

    ax = axes[0]
    for col, lbl in [
        ("umap", "L_UMAP"),
        ("bag_kl", "L_bag_KL"),
        ("entropy", "λ(t) L_ent"),
        ("soft_contrast", "α(t) L_soft_contrast"),
        ("corr", "L_corr (virtual_quad)"),
    ]:
        ax.plot(history["epoch"], history[col], linewidth=1.9, label=lbl)
    ax.set_xlabel("Epoch", fontsize=10.5)
    ax.set_ylabel("Loss", fontsize=10.5)
    ax.set_title("LLP Parametric UMAP Training Loss Curves", fontsize=11.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.8, loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc")

    ax = axes[1]
    quads = assign_virtual_quadrants(probs_test, thresholds=thresholds)
    q_order = ["CD86- CD206-", "CD86+ CD206-", "CD86- CD206+", "CD86+ CD206+"]
    q_colors = {
        "CD86- CD206-": "#B0B7C3",
        "CD86+ CD206-": "#D95F5F",
        "CD86- CD206+": "#54A24B",
        "CD86+ CD206+": "#9467BD",
    }
    x_idx = np.arange(len(GROUP_ORDER))
    bottoms = np.zeros(len(GROUP_ORDER))
    for qname in q_order:
        pcts = np.array(
            [100.0 * np.mean(quads[labels_test == g] == qname) for g in GROUP_ORDER]
        )
        ax.bar(x_idx, pcts, bottom=bottoms, width=0.52, color=q_colors[qname], edgecolor="white", label=qname)
        for bx, by, val in zip(x_idx, bottoms, pcts):
            if val >= 6.5:
                ax.text(bx, by + val * 0.5, f"{val:.1f}%", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
        bottoms += pcts

    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{g}_unstained\n(n={(labels_test == g).sum():,})" for g in GROUP_ORDER], fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage of Unstained Test Cells (%)", fontsize=10.5)
    ax.set_title("Virtual 4-Quadrant Composition on Held-out Test Set\n(Predicted from Spectrum + Morphology Only)", fontsize=11.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.8, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, facecolor="white", edgecolor="#cccccc")

    fig.suptitle("Training Convergence & Virtual Phenotype Composition (Unstained Held-out Test)", fontsize=13.5, fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# =====================================================================
# 4. メイン実験パイプライン
# =====================================================================
def run(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)
    apply_publication_style()
    configure_japanese_font()

    print("\n" + "=" * 60 + "\nStep 1: データ読み込み & リーク防止分割\n" + "=" * 60)
    df, all_spec_cols = load_unstained_wells(args.wells_dir)
    target_props = load_target_if_proportions(args.hist_summary_csv, percentile_tag="p95")
    for g_idx, g in enumerate(GROUP_ORDER):
        print(f"  Target IF p95 [{g}]: CD86+ = {target_props[g_idx, 0]*100:.2f}%, CD206+ = {target_props[g_idx, 1]*100:.2f}%")

    labels_all = df["label"].values
    class_to_idx = {g: i for i, g in enumerate(GROUP_ORDER)}
    y_all = np.array([class_to_idx[l] for l in labels_all], dtype=np.int64)

    # 先に train (70%) / val (10%) / test (20%) に層化分割
    idx_tr_val, idx_te = train_test_split(np.arange(len(df)), test_size=0.20, stratify=y_all, random_state=args.seed)
    idx_tr, idx_va = train_test_split(idx_tr_val, test_size=0.125, stratify=y_all[idx_tr_val], random_state=args.seed)
    split_arr = np.empty(len(df), dtype=object)
    split_arr[idx_tr] = "train"
    split_arr[idx_va] = "val"
    split_arr[idx_te] = "test"
    print(f"  Split sizes: train={len(idx_tr):,}, val={len(idx_va):,}, test={len(idx_te):,}")

    # train のみで有効波長を選択 (未励起チャネル 420nm, 450nm 等を自動除外)
    tr_medians = df.iloc[idx_tr][all_spec_cols].median(axis=0)
    spec_cols = [c for c in all_spec_cols if float(tr_medians[c]) > 1.0]
    excluded = [c for c in all_spec_cols if c not in spec_cols]
    print(f"  Active wavelength channels selected on train ({len(spec_cols)}): {spec_cols[0]}..{spec_cols[-1]}")
    print(f"  Excluded low-signal channels ({len(excluded)}): {excluded}")

    X_raw_np = df[spec_cols + [SSC_COL, FSC_COL]].to_numpy(dtype=np.float32)
    X_tr = torch.as_tensor(X_raw_np[idx_tr], device=device)
    X_va = torch.as_tensor(X_raw_np[idx_va], device=device)
    X_te = torch.as_tensor(X_raw_np[idx_te], device=device)
    X_full = torch.as_tensor(X_raw_np, device=device)
    y_tr_t = torch.as_tensor(y_all[idx_tr], device=device)

    # train のみで StandardizedSpectralTransform を fit & kNN グラフ構築
    base_transform = StandardizedSpectralTransform(n_spec=len(spec_cols)).to(device)
    base_transform.fit(X_tr, morph_weight_scale=1.0)
    G_tr = base_transform.graph_features(X_tr).cpu().numpy()
    head, tail, weight = build_fuzzy_graph(G_tr, n_neighbors=args.n_neighbors, metric="euclidean", seed=args.seed)
    a, b = find_ab_params(1.0, args.min_dist)
    print(f"  UMAP kernel params: a={a:.4f}, b={b:.4f}")

    # ================================================================
    # Step 2: 3モデルの比較学習 (同一 split・同一 graph 上で公平評価)
    # ================================================================
    results_dict = {}
    comp_rows = []
    steps_per_epoch = args.steps_per_epoch

    for model_key, desc in [
        ("unsupervised", "Unsupervised Parametric UMAP (alpha=0, beta=0)"),
        ("hard_label", f"100% Hard-Label Ortho-Contrastive UMAP (alpha=1.0, beta={args.beta})"),
    ]:
        print("\n" + "-" * 60 + f"\nTraining [{model_key}]: {desc}\n" + "-" * 60)
        torch.manual_seed(args.seed)
        tf_m = StandardizedSpectralTransform(n_spec=len(spec_cols)).to(device)
        tf_m.load_state_dict(base_transform.state_dict())
        enc = ParametricUMAPEncoder(tf_m, n_components=2).to(device)
        alpha_v = 0.0 if model_key == "unsupervised" else 1.0
        beta_v = 0.0 if model_key == "unsupervised" else args.beta
        lfn = OrthoContrastiveUMAPLoss(a=a, b=b, alpha=alpha_v, beta=beta_v, margin=args.margin, corr_mode="within_class")
        hist = train_baseline_model(
            enc,
            lfn,
            X_tr,
            y_tr_t,
            head,
            tail,
            weight,
            epochs=args.epochs,
            cell_batch=args.cell_batch,
            edge_batch=args.edge_batch,
            lr=args.lr,
            steps_per_epoch=steps_per_epoch,
            log_every=20,
        )
        enc.eval()
        with torch.no_grad():
            Z_tr_m = enc(X_tr).cpu().numpy()
            Z_te_m = enc(X_te).cpu().numpy()
        morph_te = tf_m.morph_features(X_te).cpu().numpy()
        metrics_m = evaluate_embedding(Z_tr_m, y_all[idx_tr], Z_te_m, y_all[idx_te], morph_te, args.seed)
        results_dict[model_key] = {"Z_test": Z_te_m, "metrics": metrics_m, "history": hist}
        comp_rows.append(
            {
                "model": model_key,
                "test_knn15_balanced_accuracy": metrics_m["test_knn15_balanced_accuracy"],
                "test_silhouette": metrics_m["test_silhouette"],
                "test_within_class_sum_sq_pearson": metrics_m["test_within_class_sum_sq_pearson"],
                "test_global_sum_sq_pearson": metrics_m["test_sum_sq_pearson"],
            }
        )

    # 3. 提案手法: IF 陽性率制約付き LLP Parametric UMAP (v2)
    print("\n" + "-" * 60 + "\nTraining [llp_if_proportions]: Proposed IF-Guided LLP Parametric UMAP (v2)\n" + "-" * 60)
    torch.manual_seed(args.seed)
    tf_llp = StandardizedSpectralTransform(n_spec=len(spec_cols)).to(device)
    tf_llp.load_state_dict(base_transform.state_dict())
    init_probs = target_props[y_all[idx_tr]].mean(axis=0)
    llp_model = LLPParametricUMAPModel(tf_llp, init_probs=init_probs).to(device)
    llp_loss = LLPUMAPLoss(
        a=a,
        b=b,
        target_proportions=target_props,
        gamma_llp=args.gamma_llp,
        lambda_ent=args.lambda_ent,
        alpha_soft=args.alpha_soft,
        beta=args.beta,
        margin=args.margin,
        warmup_epochs=args.warmup_epochs,
    ).to(device)
    llp_hist = train_llp_model(
        llp_model,
        llp_loss,
        X_tr,
        y_tr_t,
        head,
        tail,
        weight,
        epochs=args.epochs,
        cell_batch=args.cell_batch,
        edge_batch=args.edge_batch,
        lr=args.lr,
        steps_per_epoch=steps_per_epoch,
        log_every=10,
    )

    Z_tr_llp, _, probs_tr_llp = predict_llp(llp_model, X_tr)
    _, _, probs_va_llp = predict_llp(llp_model, X_va)
    thresholds = tune_thresholds_on_val(y_all[idx_va], probs_va_llp, target_props)
    print(f"  Val-tuned probability thresholds (leak-free): CD86+ > {thresholds[0]:.3f}, CD206+ > {thresholds[1]:.3f}")

    Z_te_llp, _, probs_te_llp = predict_llp(llp_model, X_te)
    Z_all_llp, _, probs_all_llp = predict_llp(llp_model, X_full)

    morph_te = tf_llp.morph_features(X_te).cpu().numpy()
    metrics_llp = evaluate_embedding(Z_tr_llp, y_all[idx_tr], Z_te_llp, y_all[idx_te], morph_te, args.seed)
    results_dict["llp_if_proportions"] = {"Z_test": Z_te_llp, "metrics": metrics_llp, "history": llp_hist}
    comp_rows.append(
        {
            "model": "llp_if_proportions",
            "test_knn15_balanced_accuracy": metrics_llp["test_knn15_balanced_accuracy"],
            "test_silhouette": metrics_llp["test_silhouette"],
            "test_within_class_sum_sq_pearson": metrics_llp["test_within_class_sum_sq_pearson"],
            "test_global_sum_sq_pearson": metrics_llp["test_sum_sq_pearson"],
        }
    )

    # ================================================================
    # Step 3: 結果保存・キャリブレーション・可視化
    # ================================================================
    print("\n" + "=" * 60 + "\nStep 3: 評価・キャリブレーション・図表生成\n" + "=" * 60)
    df_comp = pd.DataFrame(comp_rows)
    comp_csv = os.path.join(args.output_dir, "comparison_metrics.csv")
    df_comp.to_csv(comp_csv, index=False)
    print(f"  Saved: {comp_csv}")
    print(df_comp.to_string(index=False))

    df_cal = compute_calibration_table(y_all[idx_te], probs_te_llp, target_props, thresholds=thresholds, n_boot=1000, seed=args.seed)
    cal_csv = os.path.join(args.output_dir, "llp_proportion_calibration.csv")
    df_cal.to_csv(cal_csv, index=False)
    print(f"\n  Saved: {cal_csv}")
    print(df_cal.to_string(index=False))

    bayes_bound = compute_unstained_bayes_bound(
        X_raw_np[idx_tr], y_all[idx_tr], X_raw_np[idx_te], y_all[idx_te], seed=args.seed
    )
    cd206_mae = float(df_cal[df_cal["marker"] == "CD206"]["abs_err_hard_pct_pt"].mean())
    cd86_m1 = float(df_cal[(df_cal["group"] == "M1") & (df_cal["marker"] == "CD86")]["pred_test_hard_pos_pct"].iloc[0])
    cd86_m2 = float(df_cal[(df_cal["group"] == "M2") & (df_cal["marker"] == "CD86")]["pred_test_hard_pos_pct"].iloc[0])
    cd86_gap = cd86_m1 - cd86_m2
    print(
        f"\n  [Bayes TVD Upper Bound on Unstained Inputs] ROC-AUC(M0/M1 vs M2)={bayes_bound['roc_auc_m01_vs_m2']:.4f}, "
        f"Max |P+(M1)-P+(M2)|={bayes_bound['bayes_tvd_m1_vs_m2_pct']:.2f}%, "
        f"Max |P+(M0)-P+(M2)|={bayes_bound['bayes_tvd_m0_vs_m2_pct']:.2f}%"
    )
    print(f"  [LLP Test Performance] CD206 MAE={cd206_mae:.2f}% pt | CD86 M1-M2 gap={cd86_gap:.2f}% pt")

    plot_fig1_comparison(results_dict, labels_all[idx_te], os.path.join(args.output_dir, "fig1_model_comparison_1x3.png"))
    plot_fig2_virtual_gating_and_calibration(
        Z_tr_llp,
        probs_tr_llp,
        Z_te_llp,
        labels_all[idx_te],
        probs_te_llp,
        thresholds,
        df_cal,
        os.path.join(args.output_dir, "fig2_llp_virtual_gating_and_calibration.png"),
    )
    df_sub = plot_fig3_m2_subpopulation_discovery(
        df, probs_all_llp, spec_cols, thresholds, os.path.join(args.output_dir, "fig3_m2_subpopulation_spectral_discovery.png")
    )
    sub_csv = os.path.join(args.output_dir, "m2_subpopulation_features.csv")
    df_sub.to_csv(sub_csv, index=False)
    print(f"  Saved: {sub_csv}")

    plot_fig4_loss_and_quadrants(
        llp_hist,
        labels_all[idx_te],
        probs_te_llp,
        thresholds,
        os.path.join(args.output_dir, "fig4_loss_and_quadrant_composition.png"),
    )

    # 全細胞埋め込み CSV + チェックポイント保存
    df_emb = df[["well", "group", "condition", "sample_name", SSC_COL, FSC_COL]].copy()
    df_emb["split"] = split_arr
    df_emb["Z1"] = Z_all_llp[:, 0]
    df_emb["Z2"] = Z_all_llp[:, 1]
    df_emb["prob_CD86_pos"] = probs_all_llp[:, 0]
    df_emb["prob_CD206_pos"] = probs_all_llp[:, 1]
    df_emb["virtual_quadrant"] = assign_virtual_quadrants(probs_all_llp, thresholds=thresholds)
    df_emb["log1p_r"] = np.log1p(np.clip(df[spec_cols].to_numpy(dtype=float), 0.0, None).sum(axis=1))
    emb_csv = os.path.join(args.output_dir, "embedding_all_cells.csv")
    df_emb.to_csv(emb_csv, index=False)
    print(f"  Saved: {emb_csv}")

    ckpt_path = os.path.join(args.output_dir, "llp_encoder.pt")
    torch.save(
        {
            "state_dict": llp_model.state_dict(),
            "n_spec": len(spec_cols),
            "spec_cols": spec_cols,
            "groups": GROUP_ORDER,
            "markers": MARKERS,
            "target_proportions": target_props.tolist(),
            "val_thresholds": thresholds.tolist(),
            "a": a,
            "b": b,
            "args": vars(args),
        },
        ckpt_path,
    )
    print(f"  Saved checkpoint: {ckpt_path}")

    summary_json = {
        "target_proportions": target_props.tolist(),
        "val_thresholds": thresholds.tolist(),
        "test_calibration_mae_hard_pct": float(df_cal["abs_err_hard_pct_pt"].mean()),
        "test_calibration_mae_prob_pct": float(df_cal["abs_err_mean_prob_pct_pt"].mean()),
        "test_cd206_mae_hard_pct": cd206_mae,
        "test_cd86_gap_m1_minus_m2_pct": cd86_gap,
        "unstained_bayes_separability": bayes_bound,
        "comparison_metrics": comp_rows,
        "m2_subpopulation_features": df_sub.to_dict(orient="records"),
    }
    with open(os.path.join(args.output_dir, "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)


def main():
    p = argparse.ArgumentParser(description="IF 陽性率制約付き Parametric UMAP (LLP 学習)")
    p.add_argument("--wells-dir", type=str, default=DEFAULT_WELLS_DIR, help="custom_gate ウェル別 CSV ディレクトリ")
    p.add_argument("--hist-summary-csv", type=str, default=DEFAULT_HIST_SUMMARY, help="単染色陽性率を含む histogram_summary.csv")
    p.add_argument("--output-dir", type=str, default=DEFAULT_OUT_DIR, help="結果出力ディレクトリ")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--n-neighbors", type=int, default=30)
    p.add_argument("--min-dist", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--steps-per-epoch", type=int, default=30)
    p.add_argument("--cell-batch", type=int, default=2048)
    p.add_argument("--edge-batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--gamma-llp", type=float, default=6.0)
    p.add_argument("--lambda-ent", type=float, default=0.03)
    p.add_argument("--alpha-soft", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.15)
    p.add_argument("--margin", type=float, default=3.0)
    p.add_argument("--warmup-epochs", type=int, default=15)
    run(p.parse_args())


if __name__ == "__main__":
    main()
