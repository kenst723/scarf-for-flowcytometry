"""
Macrophage Set Transformer（細胞集合アテンションによる表現型混合比・IF陽性率・擬似時系列＋2D UMAP同時推定）

目的
----
1細胞単位の無染色スペクトル＋形態解析では、M2 分極処理後も約 33% の細胞が
M0 と光学的に重なるため、単細胞レベルの理論分離上限（Bayes TVD ≈ 43.3%）が存在する。
本スクリプトでは Set Transformer (Lee et al., ICML 2019: ISAB + PMA + SAB) を導入し、
複数の無染色細胞を集合 (Set) として同時に入力・アテンション集約することで:
  1. サンプル単位の表現型混合比 (M0, M1, M2) および IF 陽性率 (% CD86+, % CD206+) の高精度推定
  2. 擬似時系列トラッキング (M0 -> M1 / M0 -> M2 の進行度 alpha in [0, 1]) と将来時系列サンプルの投影 (`project`)
  3. 共有 128D 細胞特徴上での 2D Parametric UMAP 埋め込みと PMA Attention 重要度の可視化
を単一モデルで実現し、DeepSets (平均プーリング) および単細胞ベースラインと同一分割上で比較する。

Usage
-----
    # 学習・アブレーション評価・可視化 (既定: train モード)
    ./venv/bin/python analysis/macrophage/run_macrophage_set_transformer.py

    # 学習済み重みを用いて時系列 CSV (0h, 3h, 6h...) を安全に投影
    ./venv/bin/python analysis/macrophage/run_macrophage_set_transformer.py project \
        --weights analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/set_transformer_weights.pt \
        --config analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/set_transformer_config.json \
        --inputs path/to/0h.csv path/to/6h.csv path/to/24h.csv \
        --labels 0h 6h 24h \
        --output-dir analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/projected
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
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import torch
import torch.nn as nn
import torch.nn.functional as F
from umap.umap_ import find_ab_params

from analysis.if_m0_m1_m2.run_if_m0_m1_m2_plots import configure_japanese_font
from analysis.macrophage.run_macrophage_llp_param_umap import (
    DEFAULT_HIST_SUMMARY,
    DEFAULT_WELLS_DIR,
    GROUP_COLORS,
    GROUP_ORDER,
    LLPUMAPLoss,
    MARKERS,
    StandardizedSpectralTransform,
    load_target_if_proportions,
    load_unstained_wells,
)
from analysis.macrophage.run_macrophage_param_umap import (
    build_fuzzy_graph,
    evaluate as evaluate_embedding,
)
from config import RESULTS_DIR, apply_publication_style
from src.macrophage_io import FSC_COL, SSC_COL, parse_wavelength

DEFAULT_OUT_DIR = os.path.join(RESULTS_DIR, "J774A.1_IF_CD86_CD206", "SetTransformer")


# =====================================================================
# 0. パス検証ヘルパー（セキュリティ対策）
# =====================================================================
def _validate_path(path: str, must_exist: bool = False, allowed_exts: tuple = None) -> str:
    """パスを正規化し、存在確認および拡張子検証を行う。"""
    resolved = os.path.realpath(os.path.abspath(path))
    if must_exist and not os.path.exists(resolved):
        raise FileNotFoundError(f"指定パスが見つかりません: {resolved}")
    if allowed_exts is not None:
        lower = resolved.lower()
        if not any(lower.endswith(ext) for ext in allowed_exts):
            raise ValueError(f"許可されていない拡張子です ({allowed_exts}): {resolved}")
    return resolved


# =====================================================================
# 1. Set Transformer アーキテクチャ & DeepSets ベースライン
# =====================================================================
class MultiheadAttentionBlock(nn.Module):
    """Set Transformer の基本構成要素 MAB(Q, K)。Attention 重みの返却にも対応。"""

    def __init__(self, d_model: int = 128, num_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model は num_heads で割り切れる必要があります。")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.fc_q = nn.Linear(d_model, d_model)
        self.fc_k = nn.Linear(d_model, d_model)
        self.fc_v = nn.Linear(d_model, d_model)
        self.fc_o = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, q_in: torch.Tensor, k_in: torch.Tensor, return_attn: bool = False):
        bsz, n_q, _ = q_in.shape
        n_k = k_in.shape[1]

        q = self.fc_q(q_in).view(bsz, n_q, self.num_heads, self.d_head).transpose(1, 2)
        k = self.fc_k(k_in).view(bsz, n_k, self.num_heads, self.d_head).transpose(1, 2)
        v = self.fc_v(k_in).view(bsz, n_k, self.num_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.d_head))
        attn = torch.softmax(scores, dim=-1)  # (B, H, N_q, N_k)
        attn_eff = self.drop(attn) if self.training else attn

        ctx = torch.matmul(attn_eff, v).transpose(1, 2).contiguous().view(bsz, n_q, self.d_model)
        h = self.norm1(q_in + self.fc_o(ctx))
        out = self.norm2(h + self.ffn(h))
        if return_attn:
            return out, attn.mean(dim=1)  # ヘッド平均重み: (B, N_q, N_k)
        return out


class InducedSetAttentionBlock(nn.Module):
    """計算量 O(N m) で任意セット長 N>=1 に対応する ISAB(X)。"""

    def __init__(self, d_model: int = 128, num_heads: int = 4, m_inducing: int = 16, dropout: float = 0.0):
        super().__init__()
        self.inducing_points = nn.Parameter(torch.randn(1, m_inducing, d_model) * 0.02)
        self.mab0 = MultiheadAttentionBlock(d_model, num_heads, dropout=dropout)
        self.mab1 = MultiheadAttentionBlock(d_model, num_heads, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        h_ind = self.mab0(self.inducing_points.expand(bsz, -1, -1), x)
        return self.mab1(x, h_ind)


class PoolingByMultiheadAttention(nn.Module):
    """k 個の学習可能シードに対する Attention 集約 PMA(X)。各細胞の寄与重みも返す。"""

    def __init__(self, d_model: int = 128, num_heads: int = 4, k_seeds: int = 3, dropout: float = 0.0):
        super().__init__()
        self.seed_vectors = nn.Parameter(torch.randn(1, k_seeds, d_model) * 0.02)
        self.ffn_in = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.mab = MultiheadAttentionBlock(d_model, num_heads, dropout=dropout)

    def forward(self, x: torch.Tensor) -> tuple:
        bsz = x.shape[0]
        seeds = self.seed_vectors.expand(bsz, -1, -1)
        pooled, attn_seeds = self.mab(seeds, self.ffn_in(x), return_attn=True)
        return pooled, attn_seeds  # pooled: (B, k, D), attn_seeds: (B, k, N)


class MacrophageSetTransformer(nn.Module):
    """
    分離型 UMAP / Set トランクを持つ Set Transformer (v2):
      - UMAP ブランチ (umap_trunk -> z_head, cell_marker_head): 2D UMAP + 単細胞仮想マーカー確率
      - 集合ブランチ (set_trunk -> 残差 ISAB x2 -> 表現型シード PMA(k=3) + モーメント結合):
        表現型混合比 (w_M0, w_M1, w_M2), サンプル IF 陽性率 (CD86+, CD206+),
        64D 集合埋め込み e_set, 細胞ごとの正規化 PMA Attention 重み (平均=1.0)
    """

    def __init__(
        self,
        transform: StandardizedSpectralTransform,
        d_model: int = 128,
        num_heads: int = 4,
        m_inducing: int = 16,
        k_seeds: int = 3,
        init_probs: np.ndarray = None,
    ):
        super().__init__()
        self.transform = transform
        self.d_model = d_model
        self.k_seeds = k_seeds

        d_in = transform.out_dim
        # 1. UMAP / 単細胞ブランチ
        self.umap_trunk = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.z_head = nn.Linear(d_model, 2)
        self.cell_marker_head = nn.Sequential(
            nn.Dropout(0.10),
            nn.Linear(d_model, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )
        if init_probs is not None:
            p_c = np.clip(np.asarray(init_probs, dtype=np.float32), 1e-4, 1.0 - 1e-4)
            bias_init = np.log(p_c / (1.0 - p_c))
            with torch.no_grad():
                self.cell_marker_head[-1].bias.copy_(torch.as_tensor(bias_init, dtype=torch.float32))

        # 2. 集合 Set Transformer ブランチ (dropout=0.0 で比率推定の雑音と過平滑化を防止)
        self.set_trunk = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.isab1 = InducedSetAttentionBlock(d_model, num_heads=num_heads, m_inducing=m_inducing, dropout=0.0)
        self.isab2 = InducedSetAttentionBlock(d_model, num_heads=num_heads, m_inducing=m_inducing, dropout=0.0)
        self.pma = PoolingByMultiheadAttention(d_model, num_heads=num_heads, k_seeds=k_seeds, dropout=0.0)
        self.seed_sab = MultiheadAttentionBlock(d_model, num_heads=num_heads, dropout=0.0)
        self.seed_cls = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(k_seeds)])

        self.set_proj = nn.Sequential(
            nn.Linear((k_seeds + 2) * d_model, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.comp_head = nn.Linear(64, len(GROUP_ORDER))
        self.prop_head = nn.Linear(64, len(MARKERS))

    def forward_cells(self, x_raw: torch.Tensor) -> tuple:
        h = self.umap_trunk(self.transform(x_raw))
        z = self.z_head(h)
        logits = self.cell_marker_head(h)
        probs = torch.sigmoid(logits)
        return z, logits, probs

    def forward_set(self, x_set_raw: torch.Tensor) -> dict:
        bsz, n_cells, d_raw = x_set_raw.shape
        x_flat = x_set_raw.reshape(bsz * n_cells, d_raw)
        h_set = self.set_trunk(self.transform(x_flat)).view(bsz, n_cells, self.d_model)

        ctx = h_set + 0.5 * self.isab2(self.isab1(h_set))
        seeds, seed_attn = self.pma(ctx)  # seeds: (B, K, D), seed_attn: (B, K, N)
        seeds = self.seed_sab(seeds, seeds)

        seed_logits = torch.cat([head(seeds[:, g, :]) for g, head in enumerate(self.seed_cls)], dim=-1)
        mean_pool = ctx.mean(dim=1)
        std_pool = torch.sqrt(ctx.var(dim=1, unbiased=False) + 1e-6)
        set_feat = torch.cat([seeds.reshape(bsz, self.k_seeds * self.d_model), mean_pool, std_pool], dim=-1)

        e_set = self.set_proj(set_feat)
        if self.k_seeds == len(GROUP_ORDER):
            comp_logits = self.comp_head(e_set) + 0.5 * seed_logits
        else:
            comp_logits = self.comp_head(e_set)
        w_hat = torch.softmax(comp_logits, dim=-1)
        pi_hat = torch.sigmoid(self.prop_head(e_set))

        attn_norm = (w_hat.detach().unsqueeze(-1) * seed_attn).sum(dim=1) * float(n_cells)
        return {
            "w_hat": w_hat,
            "comp_logits": comp_logits,
            "pi_hat": pi_hat,
            "e_set": e_set,
            "attn_norm": attn_norm,
            "seed_attn_norm": seed_attn * float(n_cells),
        }


class DeepSetsBaseline(nn.Module):
    """自己注意なし・単純平均プーリング (MeanPool) のみを用いる集合モデルベースライン。"""

    def __init__(self, transform: StandardizedSpectralTransform, d_model: int = 128):
        super().__init__()
        self.transform = transform
        self.d_model = d_model
        d_in = transform.out_dim
        self.cell_encoder = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.set_proj = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.comp_head = nn.Linear(64, len(GROUP_ORDER))
        self.prop_head = nn.Linear(64, len(MARKERS))

    def forward_set(self, x_set_raw: torch.Tensor) -> dict:
        bsz, n_cells, d_raw = x_set_raw.shape
        h_flat = self.cell_encoder(self.transform(x_set_raw.reshape(bsz * n_cells, d_raw)))
        pooled = h_flat.view(bsz, n_cells, self.d_model).mean(dim=1)
        e_set = self.set_proj(pooled)
        w_hat = torch.softmax(self.comp_head(e_set), dim=-1)
        pi_hat = torch.sigmoid(self.prop_head(e_set))
        return {"w_hat": w_hat, "pi_hat": pi_hat, "e_set": e_set}


# =====================================================================
# 2. 集合サンプリング & 損失計算
# =====================================================================
def sample_cell_sets(
    X_pool: torch.Tensor,
    y_pool_np: np.ndarray,
    target_props: np.ndarray,
    batch_sets: int,
    set_size: int,
    rng: np.random.Generator,
    mode: str = "mixed",
    fixed_weights: np.ndarray = None,
) -> tuple:
    """
    指定分割プール (X_pool, y_pool_np) のみから順序不変な細胞集合バッチをサンプリングする。
    mode='mixed': 35% 純粋クラス, 20% M0->M1, 20% M0->M2, 25% Dirichlet(0.7,0.7,0.7)
    mode='pure': 3 クラスを均等に抽出
    mode='fixed': fixed_weights (3,) または (B, 3) で抽出
    """
    device = X_pool.device
    pools = [np.where(y_pool_np == g)[0] for g in range(len(GROUP_ORDER))]

    w_targets = np.zeros((batch_sets, len(GROUP_ORDER)), dtype=np.float64)
    if mode == "pure":
        for b in range(batch_sets):
            w_targets[b, b % len(GROUP_ORDER)] = 1.0
    elif mode == "fixed":
        fw = np.asarray(fixed_weights, dtype=np.float64)
        if fw.ndim == 1:
            w_targets[:] = fw[None, :] / fw.sum()
        else:
            w_targets[:] = fw / fw.sum(axis=1, keepdims=True)
    else:
        for b in range(batch_sets):
            u = rng.random()
            if u < 0.35:
                g = int(rng.integers(0, len(GROUP_ORDER)))
                w_targets[b, g] = 1.0
            elif u < 0.55:
                alpha = float(rng.random())
                w_targets[b] = [1.0 - alpha, alpha, 0.0]
            elif u < 0.75:
                alpha = float(rng.random())
                w_targets[b] = [1.0 - alpha, 0.0, alpha]
            else:
                w_targets[b] = rng.dirichlet([0.7, 0.7, 0.7])

    idx_mat = np.empty((batch_sets, set_size), dtype=np.int64)
    y_mat = np.empty((batch_sets, set_size), dtype=np.int64)
    w_realized = np.zeros((batch_sets, len(GROUP_ORDER)), dtype=np.float32)

    for b in range(batch_sets):
        p_b = np.clip(w_targets[b].astype(np.float64), 0.0, None)
        p_b = p_b / p_b.sum()
        if p_b[:-1].sum() > 1.0:
            p_b = p_b / (p_b.sum() + 1e-12)
        counts = rng.multinomial(set_size, p_b)
        chosen = []
        chosen_y = []
        for g_idx, cnt in enumerate(counts):
            if cnt <= 0:
                continue
            pool_g = pools[g_idx]
            replace = cnt > len(pool_g)
            sel = rng.choice(pool_g, size=int(cnt), replace=replace)
            chosen.append(sel)
            chosen_y.append(np.full(int(cnt), g_idx, dtype=np.int64))
        c_idx = np.concatenate(chosen)
        c_y = np.concatenate(chosen_y)
        perm = rng.permutation(set_size)
        idx_mat[b] = c_idx[perm]
        y_mat[b] = c_y[perm]
        w_realized[b] = counts.astype(np.float32) / float(set_size)

    pi_target_np = w_realized @ target_props
    idx_t = torch.as_tensor(idx_mat, device=device)
    X_set = X_pool[idx_t]
    y_cells = torch.as_tensor(y_mat, device=device)
    w_t = torch.as_tensor(w_realized, device=device)
    pi_t = torch.as_tensor(pi_target_np, device=device)
    return X_set, y_cells, w_t, pi_t


def compute_set_losses(w_hat: torch.Tensor, pi_hat: torch.Tensor, w_true: torch.Tensor, pi_true: torch.Tensor) -> tuple:
    """混合比 KL 損失および IF 陽性率損失（Bernoulli KL + Smooth L1）を返す。"""
    eps = 1e-6
    w_t = w_true.clamp_min(0.0)
    w_p = w_hat.clamp(eps, 1.0)
    l_comp = (w_t * torch.log((w_t + eps) / w_p)).sum(dim=1).mean()

    p_t = pi_true.clamp(eps, 1.0 - eps)
    p_p = pi_hat.clamp(eps, 1.0 - eps)
    kl_prop = p_t * torch.log(p_t / p_p) + (1.0 - p_t) * torch.log((1.0 - p_t) / (1.0 - p_p))
    l_prop = kl_prop.mean() + 0.5 * F.smooth_l1_loss(pi_hat, pi_true, beta=0.02)
    return l_comp, l_prop


# =====================================================================
# 3. 学習ループ
# =====================================================================
def train_set_transformer(
    model: MacrophageSetTransformer,
    cell_loss_fn: LLPUMAPLoss,
    X_tr: torch.Tensor,
    y_tr_np: np.ndarray,
    target_props: np.ndarray,
    head: np.ndarray,
    tail: np.ndarray,
    weight: np.ndarray,
    epochs: int = 100,
    set_epochs: int = 120,
    steps_per_epoch: int = 30,
    batch_sets: int = 24,
    set_size: int = 256,
    cell_batch: int = 2048,
    edge_batch: int = 4096,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    log_every: int = 20,
) -> pd.DataFrame:
    """
    2段階最適化により勾配競合なしに学習する:
      Stage A: umap_trunk + z_head + cell_marker_head (2D UMAP + 単細胞 LLP)
      Stage B: set_trunk + ISAB + PMA + seed_SAB (集合混合比 + IF 陽性率 KL+L1)
    """
    device = X_tr.device
    rng = np.random.default_rng(seed)
    y_tr_t = torch.as_tensor(y_tr_np, device=device)
    n_tr = X_tr.shape[0]
    head_t = torch.as_tensor(head, device=device)
    tail_t = torch.as_tensor(tail, device=device)
    cdf = torch.cumsum(torch.as_tensor(weight, dtype=torch.float64, device=device), dim=0)
    cdf = cdf / cdf[-1]
    n_edges = len(weight)
    cell_batch = min(cell_batch, n_tr)

    # --- Stage A: UMAP / 単細胞 LLP ブランチ ---
    print("  [Stage A] Training Cell UMAP + LLP branch (100 epochs)...")
    umap_params = list(model.umap_trunk.parameters()) + list(model.z_head.parameters()) + list(model.cell_marker_head.parameters())
    opt_a = torch.optim.AdamW(umap_params, lr=lr, weight_decay=weight_decay)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=epochs)

    hist_a = []
    model.train()
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_tr, device=device)
        acc = {"umap": 0.0, "bag_kl": 0.0, "soft_contrast": 0.0}
        for step in range(steps_per_epoch):
            start = (step * cell_batch) % n_tr
            if start + cell_batch > n_tr:
                perm = torch.randperm(n_tr, device=device)
                start = 0
            idx_cells = perm[start : start + cell_batch]

            u = torch.rand(edge_batch, dtype=torch.float64, device=device)
            e = torch.searchsorted(cdf, u).clamp_max(n_edges - 1)
            idx_head, idx_tail = head_t[e], tail_t[e]

            z_all, _, probs_all = model.forward_cells(torch.cat([X_tr[idx_head], X_tr[idx_tail], X_tr[idx_cells]], dim=0))
            z_head, z_tail, z_cells = torch.split(z_all, [edge_batch, edge_batch, len(idx_cells)])
            p_cells = probs_all[-len(idx_cells) :]
            s_cells = model.transform.morph_features(X_tr[idx_cells])
            loss_a, parts = cell_loss_fn(z_head, z_tail, z_cells, p_cells, y_tr_t[idx_cells], s_cells, epoch=epoch)

            opt_a.zero_grad(set_to_none=True)
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(umap_params, max_norm=5.0)
            opt_a.step()
            for k in acc:
                acc[k] += parts[k]
        sched_a.step()
        hist_a.append({k: v / steps_per_epoch for k, v in acc.items()})
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            r_a = hist_a[-1]
            print(f"    Stage A epoch {epoch:3d}/{epochs} | umap {r_a['umap']:.3f} | kl {r_a['bag_kl']:.4f} | soft {r_a['soft_contrast']:.3f} | {time.time() - t0:.0f}s")

    # --- Stage B: Set Transformer ブランチ (UMAP 枝を固定して純粋に集合統計を学習) ---
    print(f"  [Stage B] Training Set Transformer branch ({set_epochs} epochs)...")
    for p in umap_params:
        p.requires_grad_(False)
    set_params = (
        list(model.set_trunk.parameters())
        + list(model.isab1.parameters())
        + list(model.isab2.parameters())
        + list(model.pma.parameters())
        + list(model.seed_sab.parameters())
        + list(model.seed_cls.parameters())
        + list(model.set_proj.parameters())
        + list(model.comp_head.parameters())
        + list(model.prop_head.parameters())
    )
    opt_b = torch.optim.AdamW(set_params, lr=lr, weight_decay=weight_decay)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=set_epochs)

    hist_b = []
    t1 = time.time()
    for epoch in range(1, set_epochs + 1):
        acc_b = {"set_total": 0.0, "set_comp": 0.0, "set_prop": 0.0}
        for _ in range(steps_per_epoch):
            X_set, _, w_true, pi_true = sample_cell_sets(
                X_tr, y_tr_np, target_props, batch_sets=batch_sets, set_size=set_size, rng=rng, mode="mixed"
            )
            out_set = model.forward_set(X_set)
            l_comp, l_prop = compute_set_losses(out_set["w_hat"], out_set["pi_hat"], w_true, pi_true)
            total = 2.5 * l_comp + 5.0 * l_prop + 1.5 * F.l1_loss(out_set["pi_hat"], pi_true) + 0.5 * F.l1_loss(out_set["w_hat"], w_true)

            opt_b.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(set_params, max_norm=5.0)
            opt_b.step()
            acc_b["set_total"] += float(total.item())
            acc_b["set_comp"] += float(l_comp.item())
            acc_b["set_prop"] += float(l_prop.item())
        sched_b.step()
        hist_b.append({k: v / steps_per_epoch for k, v in acc_b.items()})
        if epoch == 1 or epoch % log_every == 0 or epoch == set_epochs:
            r_b = hist_b[-1]
            print(f"    Stage B epoch {epoch:3d}/{set_epochs} | total {r_b['set_total']:.4f} | comp {r_b['set_comp']:.4f} | prop {r_b['set_prop']:.4f} | {time.time() - t1:.0f}s")

    for p in umap_params:
        p.requires_grad_(True)
    model.eval()

    # 両ステージの損失を 0〜100% 進捗軸に揃えて統合履歴を返す
    df_a = pd.DataFrame(hist_a)
    df_b = pd.DataFrame(hist_b)
    pct_grid = np.linspace(1.0, 100.0, 100)
    xa = np.linspace(1.0, 100.0, len(df_a))
    xb = np.linspace(1.0, 100.0, len(df_b))
    out_hist = pd.DataFrame({"progress_pct": pct_grid})
    for col in ("umap", "bag_kl", "soft_contrast"):
        out_hist[col] = np.interp(pct_grid, xa, df_a[col].values)
    for col in ("set_comp", "set_prop", "set_total"):
        out_hist[col] = np.interp(pct_grid, xb, df_b[col].values)
    return out_hist


def train_deepsets_baseline(
    model: DeepSetsBaseline,
    X_tr: torch.Tensor,
    y_tr_np: np.ndarray,
    target_props: np.ndarray,
    epochs: int = 120,
    steps_per_epoch: int = 30,
    batch_sets: int = 24,
    set_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    log_every: int = 30,
) -> pd.DataFrame:
    """DeepSets (MeanPool) ベースラインを同一セット生成プロトコルおよび同一損失式上で学習する。"""
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = []
    model.train()
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        acc_tot, acc_comp, acc_prop = 0.0, 0.0, 0.0
        for _ in range(steps_per_epoch):
            X_set, _, w_true, pi_true = sample_cell_sets(
                X_tr, y_tr_np, target_props, batch_sets=batch_sets, set_size=set_size, rng=rng, mode="mixed"
            )
            out = model.forward_set(X_set)
            l_comp, l_prop = compute_set_losses(out["w_hat"], out["pi_hat"], w_true, pi_true)
            total = 2.5 * l_comp + 5.0 * l_prop + 1.5 * F.l1_loss(out["pi_hat"], pi_true) + 0.5 * F.l1_loss(out["w_hat"], w_true)
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            acc_tot += float(total.item())
            acc_comp += float(l_comp.item())
            acc_prop += float(l_prop.item())
        sched.step()
        history.append({"epoch": epoch, "total": acc_tot / steps_per_epoch, "comp": acc_comp / steps_per_epoch, "prop": acc_prop / steps_per_epoch})
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(
                f"  epoch {epoch:3d}/{epochs} | total {history[-1]['total']:.4f} | "
                f"comp {history[-1]['comp']:.4f} | prop {history[-1]['prop']:.4f} | {time.time() - t0:.0f}s"
            )
    model.eval()
    return pd.DataFrame(history)


# =====================================================================
# 4. 独立テスト評価・アブレーション・疑似時系列検証
# =====================================================================
@torch.no_grad()
def predict_cells_batched(model: MacrophageSetTransformer, X: torch.Tensor, batch: int = 8192) -> tuple:
    model.eval()
    zs, logits_l, probs_l = [], [], []
    for i in range(0, X.shape[0], batch):
        z, lg, pr = model.forward_cells(X[i : i + batch])
        zs.append(z.cpu().numpy())
        logits_l.append(lg.cpu().numpy())
        probs_l.append(pr.cpu().numpy())
    return np.concatenate(zs), np.concatenate(logits_l), np.concatenate(probs_l)


@torch.no_grad()
def evaluate_set_size_scaling(
    st_model: MacrophageSetTransformer,
    ds_model: DeepSetsBaseline,
    knn_sc: KNeighborsClassifier,
    X_te: torch.Tensor,
    y_te_np: np.ndarray,
    Z_te_np: np.ndarray,
    target_props: np.ndarray,
    sizes: list = (1, 16, 32, 64, 128, 256, 512),
    n_sets_per_class: int = 150,
    seed: int = 42,
) -> tuple:
    """セットサイズ N=1..512 ごとの Balanced Accuracy + 95% ブートストラップ CI と N=256 混同行列を返す。"""
    st_model.eval()
    ds_model.eval()
    rng = np.random.default_rng(seed)
    sc_preds_all = knn_sc.predict(Z_te_np)

    rows = []
    cm_256 = None
    for n_sz in sizes:
        if n_sz == 1:
            # 単細胞は全 test 細胞 (n=2,490) をそのまま N=1 として評価
            X_in = X_te.unsqueeze(1)
            y_true = y_te_np
            st_pred, ds_pred = [], []
            for i in range(0, len(X_in), 512):
                st_pred.append(st_model.forward_set(X_in[i : i + 512])["w_hat"].argmax(dim=-1).cpu().numpy())
                ds_pred.append(ds_model.forward_set(X_in[i : i + 512])["w_hat"].argmax(dim=-1).cpu().numpy())
            preds_by_model = {
                "Set Transformer (ISAB+PMA)": np.concatenate(st_pred),
                "DeepSets (MeanPool)": np.concatenate(ds_pred),
                "Single-Cell 15-NN Vote": sc_preds_all,
            }
        else:
            pools = [np.where(y_te_np == g)[0] for g in range(len(GROUP_ORDER))]
            idx_list, y_true_list = [], []
            for g_idx in range(len(GROUP_ORDER)):
                pool_g = pools[g_idx]
                replace = n_sz > len(pool_g)
                for _ in range(n_sets_per_class):
                    idx_list.append(rng.choice(pool_g, size=n_sz, replace=replace))
                    y_true_list.append(g_idx)
            idx_arr = np.stack(idx_list, axis=0)
            y_true = np.asarray(y_true_list, dtype=np.int64)
            X_sets = X_te[torch.as_tensor(idx_arr, device=X_te.device)]

            st_pred, ds_pred = [], []
            bs = 32 if n_sz >= 256 else 64
            for i in range(0, len(X_sets), bs):
                st_pred.append(st_model.forward_set(X_sets[i : i + bs])["w_hat"].argmax(dim=-1).cpu().numpy())
                ds_pred.append(ds_model.forward_set(X_sets[i : i + bs])["w_hat"].argmax(dim=-1).cpu().numpy())
            # Single-Cell 15-NN 多数決
            sc_set_votes = sc_preds_all[idx_arr]
            vote_counts = np.stack([(sc_set_votes == g).sum(axis=1) for g in range(len(GROUP_ORDER))], axis=1)
            sc_maj = vote_counts.argmax(axis=1)

            st_cat = np.concatenate(st_pred)
            preds_by_model = {
                "Set Transformer (ISAB+PMA)": st_cat,
                "DeepSets (MeanPool)": np.concatenate(ds_pred),
                "Single-Cell 15-NN Vote": sc_maj,
            }
            if n_sz == 256:
                cm_256 = confusion_matrix(y_true, st_cat, labels=[0, 1, 2])

        for m_name, y_hat in preds_by_model.items():
            bacc = float(balanced_accuracy_score(y_true, y_hat))
            boot = np.empty(400, dtype=float)
            n_eval = len(y_true)
            for b in range(400):
                ib = rng.integers(0, n_eval, size=n_eval)
                boot[b] = balanced_accuracy_score(y_true[ib], y_hat[ib])
            ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
            rows.append(
                {
                    "set_size": int(n_sz),
                    "model": m_name,
                    "n_eval_sets": int(n_eval),
                    "balanced_accuracy_pct": bacc * 100.0,
                    "ci95_lo_pct": float(ci_lo) * 100.0,
                    "ci95_hi_pct": float(ci_hi) * 100.0,
                }
            )
    return pd.DataFrame(rows), cm_256


@torch.no_grad()
def evaluate_set_proportion_calibration(
    st_model: MacrophageSetTransformer,
    ds_model: DeepSetsBaseline,
    X_te: torch.Tensor,
    y_te_np: np.ndarray,
    cell_probs_te: np.ndarray,
    target_props: np.ndarray,
    set_size: int = 256,
    n_sets_per_class: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """純粋テスト集合 (N=256, 各群200集合) に対する IF 陽性率推定精度を比較する。"""
    st_model.eval()
    ds_model.eval()
    rng = np.random.default_rng(seed + 1)
    pools = [np.where(y_te_np == g)[0] for g in range(len(GROUP_ORDER))]

    rows = []
    for g_idx, g_name in enumerate(GROUP_ORDER):
        pool_g = pools[g_idx]
        idx_arr = np.stack([rng.choice(pool_g, size=set_size, replace=(set_size > len(pool_g))) for _ in range(n_sets_per_class)])
        X_sets = X_te[torch.as_tensor(idx_arr, device=X_te.device)]

        st_pi, ds_pi = [], []
        for i in range(0, len(X_sets), 32):
            st_pi.append(st_model.forward_set(X_sets[i : i + 32])["pi_hat"].cpu().numpy())
            ds_pi.append(ds_model.forward_set(X_sets[i : i + 32])["pi_hat"].cpu().numpy())
        st_pi_np = np.concatenate(st_pi) * 100.0
        ds_pi_np = np.concatenate(ds_pi) * 100.0
        sc_pi_np = cell_probs_te[idx_arr].mean(axis=1) * 100.0

        for m_idx, m_name in enumerate(MARKERS):
            target_pct = float(target_props[g_idx, m_idx]) * 100.0
            for mdl_name, arr in [
                ("Set Transformer (ISAB+PMA)", st_pi_np[:, m_idx]),
                ("DeepSets (MeanPool)", ds_pi_np[:, m_idx]),
                ("Single-Cell Mean Prob", sc_pi_np[:, m_idx]),
            ]:
                mean_v = float(arr.mean())
                lo, hi = np.percentile(arr, [2.5, 97.5])
                rows.append(
                    {
                        "group": g_name,
                        "marker": m_name,
                        "model": mdl_name,
                        "target_if_pos_pct": target_pct,
                        "pred_mean_pct": mean_v,
                        "ci95_lo_pct": float(lo),
                        "ci95_hi_pct": float(hi),
                        "abs_err_pct_pt": abs(mean_v - target_pct),
                    }
                )
    return pd.DataFrame(rows)


@torch.no_grad()
def evaluate_pseudotime_trajectories(
    st_model: MacrophageSetTransformer,
    ds_model: DeepSetsBaseline,
    X_te: torch.Tensor,
    y_te_np: np.ndarray,
    target_props: np.ndarray,
    set_size: int = 256,
    n_sets_per_step: int = 60,
    seed: int = 42,
) -> tuple:
    """M0 -> M2 および M0 -> M1 の疑似時系列混合軌跡 (alpha = 0.0..1.0) を評価する。"""
    st_model.eval()
    ds_model.eval()
    rng = np.random.default_rng(seed + 2)
    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    rows = []
    pca_embeddings = []
    pca_meta = []

    trajectories = [("M0_to_M2", 2), ("M0_to_M1", 1)]
    for traj_name, target_idx in trajectories:
        for alpha in alphas:
            w_vec = np.zeros(len(GROUP_ORDER), dtype=np.float32)
            w_vec[0] = 1.0 - alpha
            w_vec[target_idx] = alpha
            X_set, _, w_real, pi_real = sample_cell_sets(
                X_te, y_te_np, target_props, batch_sets=n_sets_per_step, set_size=set_size, rng=rng, mode="fixed", fixed_weights=w_vec
            )
            st_out = st_model.forward_set(X_set)
            ds_out = ds_model.forward_set(X_set)

            w_real_np = w_real.cpu().numpy()
            pi_real_np = pi_real.cpu().numpy() * 100.0
            st_w = st_out["w_hat"].cpu().numpy()
            ds_w = ds_out["w_hat"].cpu().numpy()
            st_pi = st_out["pi_hat"].cpu().numpy() * 100.0
            ds_pi = ds_out["pi_hat"].cpu().numpy() * 100.0

            pca_embeddings.append(st_out["e_set"].cpu().numpy())
            for k in range(n_sets_per_step):
                pca_meta.append({"trajectory": traj_name, "alpha": alpha, "w_real_target": float(w_real_np[k, target_idx])})

            true_a = w_real_np[:, target_idx]
            st_a = st_w[:, target_idx]
            ds_a = ds_w[:, target_idx]
            rows.append(
                {
                    "trajectory": traj_name,
                    "target_alpha": float(alpha),
                    "realized_alpha_mean": float(true_a.mean()),
                    "st_pred_alpha_mean": float(st_a.mean()),
                    "st_pred_alpha_lo": float(np.percentile(st_a, 2.5)),
                    "st_pred_alpha_hi": float(np.percentile(st_a, 97.5)),
                    "st_alpha_abs_err": float(np.mean(np.abs(st_a - true_a))),
                    "ds_pred_alpha_mean": float(ds_a.mean()),
                    "ds_alpha_abs_err": float(np.mean(np.abs(ds_a - true_a))),
                    "true_cd86_pct": float(pi_real_np[:, 0].mean()),
                    "st_cd86_pct": float(st_pi[:, 0].mean()),
                    "st_cd86_lo": float(np.percentile(st_pi[:, 0], 2.5)),
                    "st_cd86_hi": float(np.percentile(st_pi[:, 0], 97.5)),
                    "true_cd206_pct": float(pi_real_np[:, 1].mean()),
                    "st_cd206_pct": float(st_pi[:, 1].mean()),
                    "st_cd206_lo": float(np.percentile(st_pi[:, 1], 2.5)),
                    "st_cd206_hi": float(np.percentile(st_pi[:, 1], 97.5)),
                }
            )

    df_traj = pd.DataFrame(rows)
    e_cat = np.concatenate(pca_embeddings, axis=0)
    df_meta = pd.DataFrame(pca_meta)
    return df_traj, e_cat, df_meta


@torch.no_grad()
def compute_cell_attention_scores(
    st_model: MacrophageSetTransformer,
    X_te: torch.Tensor,
    y_te_np: np.ndarray,
    set_size: int = 256,
    n_passes: int = 12,
    seed: int = 42,
) -> np.ndarray:
    """Test データ各細胞の群内 PMA Attention 重要度 (平均=1.0) を複数回シャッフル通過で安定推定する。"""
    st_model.eval()
    rng = np.random.default_rng(seed + 3)
    attn_sum = np.zeros(len(X_te), dtype=np.float64)
    attn_cnt = np.zeros(len(X_te), dtype=np.float64)

    for g_idx in range(len(GROUP_ORDER)):
        pool = np.where(y_te_np == g_idx)[0]
        n_g = len(pool)
        for _ in range(n_passes):
            perm = rng.permutation(pool)
            n_chunks = max(1, n_g // set_size)
            chunks = np.array_split(perm, n_chunks)
            for ch in chunks:
                if len(ch) < 8:
                    continue
                x_s = X_te[torch.as_tensor(ch, device=X_te.device)].unsqueeze(0)
                out = st_model.forward_set(x_s)
                if out["seed_attn_norm"].shape[1] == len(GROUP_ORDER):
                    a_np = out["seed_attn_norm"][0, g_idx].cpu().numpy()
                else:
                    a_np = out["attn_norm"][0].cpu().numpy()
                attn_sum[ch] += a_np
                attn_cnt[ch] += 1.0

    return (attn_sum / np.maximum(attn_cnt, 1.0)).astype(np.float32)


# =====================================================================
# 5. 可視化（fig1〜fig4）
# =====================================================================
def plot_fig1_scaling_and_calibration(
    df_scale: pd.DataFrame,
    cm_256: np.ndarray,
    df_cal: pd.DataFrame,
    out_path: str,
):
    """Fig 1: (A) セットサイズスケーリング, (B) N=256 混同行列, (C) IF 陽性率キャリブレーション比較。"""
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.4), dpi=200, layout="constrained")

    # Panel A: Set-Size Scaling
    ax = axes[0]
    styles = [
        ("Set Transformer (ISAB+PMA)", "#D95F5F", "-o", 2.4),
        ("DeepSets (MeanPool)", "#4C78A8", "--s", 2.0),
        ("Single-Cell 15-NN Vote", "#7F8C8D", ":^", 1.9),
    ]
    sizes = sorted(df_scale["set_size"].unique())
    x_idx = np.arange(len(sizes))
    for m_name, col, fmt, lw in styles:
        sub = df_scale[df_scale["model"] == m_name].sort_values("set_size")
        ax.plot(x_idx, sub["balanced_accuracy_pct"].values, fmt, color=col, linewidth=lw, markersize=6, label=m_name)
        ax.fill_between(x_idx, sub["ci95_lo_pct"].values, sub["ci95_hi_pct"].values, color=col, alpha=0.14)
    ax.axhline(33.3, color="#999999", linestyle="--", linewidth=0.9, label="Chance (33.3%)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(s) for s in sizes], fontsize=9.5)
    ax.set_ylim(28, 104)
    ax.set_xlabel("Cells Observed per Set (N)", fontsize=10.5)
    ax.set_ylabel("Pure Test Balanced Accuracy (%)", fontsize=10.5)
    ax.set_title("A. Set-Size Scaling on Held-out Test Cells\n(Multi-Cell Attention Overcomes Single-Cell Overlap)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.3, loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc")

    # Panel B: Confusion Matrix at N=256
    ax = axes[1]
    cm_pct = cm_256.astype(float) / np.maximum(cm_256.sum(axis=1, keepdims=True), 1.0) * 100.0
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0)
    fig.colorbar(im, ax=ax, label="Row Accuracy (%)", shrink=0.84)
    for r in range(3):
        for c in range(3):
            txt_col = "white" if cm_pct[r, c] > 55.0 else "#111111"
            ax.text(c, r, f"{cm_pct[r, c]:.1f}%\n({cm_256[r, c]})", ha="center", va="center", color=txt_col, fontsize=9.5, fontweight="bold")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([f"Pred {g}" for g in GROUP_ORDER], fontsize=10)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels([f"True {g}" for g in GROUP_ORDER], fontsize=10)
    acc_256 = np.trace(cm_256) / float(cm_256.sum()) * 100.0
    ax.set_title(f"B. Set Transformer Confusion Matrix (N=256)\nOverall Test Set Accuracy = {acc_256:.1f}%", fontsize=11, fontweight="bold")

    # Panel C: IF % Calibration Comparison
    ax = axes[2]
    st_sub = df_cal[df_cal["model"] == "Set Transformer (ISAB+PMA)"].reset_index(drop=True)
    sc_sub = df_cal[df_cal["model"] == "Single-Cell Mean Prob"].reset_index(drop=True)
    x_pos = np.arange(len(st_sub))
    bar_w = 0.26
    x_labels = [f"{r['group']}\n{r['marker']}" for _, r in st_sub.iterrows()]

    y_if = st_sub["target_if_pos_pct"].values
    y_sc = sc_sub["pred_mean_pct"].values
    y_st = st_sub["pred_mean_pct"].values
    err_lo = np.maximum(0.0, y_st - st_sub["ci95_lo_pct"].values)
    err_hi = np.maximum(0.0, st_sub["ci95_hi_pct"].values - y_st)

    ax.bar(x_pos - bar_w, y_if, width=bar_w, color="#4C78A8", alpha=0.90, label="Measured IF % (Stained)")
    ax.bar(x_pos, y_sc, width=bar_w, color="#B0B7C3", alpha=0.90, label="Single-Cell Prob Mean %")
    ax.bar(x_pos + bar_w, y_st, width=bar_w, color="#D95F5F", alpha=0.90, yerr=[err_lo, err_hi], capsize=2.5, label="Set Transformer % (N=256)")

    for xp, yi, yst, eh in zip(x_pos, y_if, y_st, err_hi):
        ax.text(xp - bar_w, yi + 1.5, f"{yi:.1f}", ha="center", va="bottom", fontsize=6.8, color="#2C5282")
        ax.text(xp + bar_w, yst + eh + 1.5, f"{yst:.1f}", ha="center", va="bottom", fontsize=6.8, color="#9B2C2C", fontweight="bold")

    mae_cd86 = float(st_sub[st_sub["marker"] == "CD86"]["abs_err_pct_pt"].mean())
    mae_cd206 = float(st_sub[st_sub["marker"] == "CD206"]["abs_err_pct_pt"].mean())
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=9.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Predicted Positive Rate (%)", fontsize=10.5)
    ax.set_title(
        f"C. Sample-Level IF Calibration (N=256 Test Sets)\nSet Transformer MAE: CD86={mae_cd86:.2f}% | CD206={mae_cd206:.2f}%",
        fontsize=10.8,
        fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.9, loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc")

    fig.suptitle(
        "Set Transformer (ISAB + PMA) Sample-Level Phenotype & IF Proportion Prediction (Held-out Test)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_fig2_pseudotime_trajectories(
    df_traj: pd.DataFrame,
    e_cat: np.ndarray,
    df_meta: pd.DataFrame,
    out_path: str,
):
    """Fig 2: M0->M2 軌跡, M0->M1 軌跡, および Set Embedding 空間の分岐軌跡。"""
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.4), dpi=200, layout="constrained")

    for idx, (traj_key, title_lbl) in enumerate([("M0_to_M2", "A. Pseudo-Time M0 → M2 Trajectory"), ("M0_to_M1", "B. Pseudo-Time M0 → M1 Trajectory")]):
        ax = axes[idx]
        sub = df_traj[df_traj["trajectory"] == traj_key].sort_values("target_alpha")
        x_a = sub["realized_alpha_mean"].values * 100.0
        ax.plot([0, 100], [0, 100], linestyle=":", color="#444444", linewidth=1.2, label="Ideal 100·α Identity")

        ax.plot(x_a, sub["st_pred_alpha_mean"].values * 100.0, "-o", color="#222222", linewidth=2.2, label="Pred Polarization 100·α (95% CI)")
        ax.fill_between(x_a, sub["st_pred_alpha_lo"].values * 100.0, sub["st_pred_alpha_hi"].values * 100.0, color="#222222", alpha=0.14)

        ax.plot(x_a, sub["st_cd86_pct"].values, "-s", color="#D95F5F", linewidth=1.9, label="Pred CD86+ % (IF True: dashed)")
        ax.plot(x_a, sub["true_cd86_pct"].values, "--", color="#D95F5F", alpha=0.6, linewidth=1.2)
        ax.plot(x_a, sub["st_cd206_pct"].values, "-^", color="#54A24B", linewidth=1.9, label="Pred CD206+ % (IF True: dashed)")
        ax.plot(x_a, sub["true_cd206_pct"].values, "--", color="#54A24B", alpha=0.6, linewidth=1.2)

        alpha_mae = float(sub["st_alpha_abs_err"].mean()) * 100.0
        r_val = float(np.corrcoef(x_a, sub["st_pred_alpha_mean"].values * 100.0)[0, 1])
        ax.set_xlim(-4, 104)
        ax.set_ylim(-4, 106)
        ax.set_xlabel("True Mixture Progress α (% Polarized Cells)", fontsize=10.2)
        ax.set_ylabel("Predicted Progress / Marker Rate (%)", fontsize=10.2)
        ax.set_title(f"{title_lbl}\n(Mix α MAE={alpha_mae:.2f}% pt, r={r_val:.3f})", fontsize=11, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=7.6, loc="center left" if idx == 0 else "lower right", frameon=True, facecolor="white", edgecolor="#cccccc")

    # Panel C: PCA of 64D Set Embeddings
    ax = axes[2]
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(e_cat)
    var = pca.explained_variance_ratio_ * 100.0
    m_m2 = (df_meta["trajectory"] == "M0_to_M2").values
    m_m1 = (df_meta["trajectory"] == "M0_to_M1").values
    ax.scatter(coords[m_m2, 0], coords[m_m2, 1], c=df_meta.loc[m_m2, "alpha"].values, cmap="Greens", vmin=-0.15, vmax=1.1, s=18, alpha=0.75, label="M0 → M2 Sets")
    ax.scatter(coords[m_m1, 0], coords[m_m1, 1], c=df_meta.loc[m_m1, "alpha"].values, cmap="Reds", vmin=-0.15, vmax=1.1, s=18, alpha=0.75, label="M0 → M1 Sets")

    # α 段階ごとのセントロイドを矢印・線で結ぶ
    for traj_key, col, end_lbl in [("M0_to_M2", "#1B7837", "M2 (100%)"), ("M0_to_M1", "#B2182B", "M1 (100%)")]:
        cents = []
        for a_val in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            mask = (df_meta["trajectory"] == traj_key).values & (np.isclose(df_meta["alpha"].values, a_val))
            cents.append(coords[mask].mean(axis=0))
        cents = np.array(cents)
        ax.plot(cents[:, 0], cents[:, 1], "-o", color=col, linewidth=2.3, markersize=5.5, zorder=5)
        ax.text(
            cents[-1, 0], cents[-1, 1] + 0.18, end_lbl, ha="center", va="bottom",
            fontsize=9.2, fontweight="bold", color=col, zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, alpha=0.88),
        )
    c_m0 = coords[np.isclose(df_meta["alpha"].values, 0.0)].mean(axis=0)
    ax.text(
        c_m0[0], c_m0[1] - 0.22, "M0 (0%)", ha="center", va="top",
        fontsize=9.5, fontweight="bold", color="#2C5282", zorder=6,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#2C5282", alpha=0.88),
    )

    ax.set_xlabel(f"Set Embedding PC1 ({var[0]:.1f}%)", fontsize=10.2)
    ax.set_ylabel(f"Set Embedding PC2 ({var[1]:.1f}%)", fontsize=10.2)
    ax.set_title("C. Branching Trajectory in Set Embedding Space\n(64D Set Transformer Representation, N=256)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Pseudo-Time Polarization Trajectory & Continuous IF Prediction (Held-out Test Sets)", fontsize=13.5, fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_fig3_umap_and_attention(
    Z_te: np.ndarray,
    labels_te: np.ndarray,
    attn_te: np.ndarray,
    df_te: pd.DataFrame,
    spec_cols: list,
    out_path: str,
):
    """Fig 3: Test 2D UMAP・M1/M2 内 PMA Attention 重要度マップ・高 Attention 細胞のスペクトルシフト。"""
    fig, axes = plt.subplots(1, 4, figsize=(21.6, 5.2), dpi=200, layout="constrained")
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(Z_te))
    colors_perm = [GROUP_COLORS[g] for g in labels_te[perm]]

    x_lo, x_hi = np.percentile(Z_te[:, 0], [0.2, 99.8])
    y_lo, y_hi = np.percentile(Z_te[:, 1], [0.2, 99.8])
    xm, ym = (x_hi - x_lo) * 0.08, (y_hi - y_lo) * 0.08
    xlim, ylim = (float(x_lo - xm), float(x_hi + xm)), (float(y_lo - ym), float(y_hi + ym))

    # Panel 1: UMAP by phenotype
    ax = axes[0]
    ax.scatter(Z_te[perm, 0], Z_te[perm, 1], s=5.0, alpha=0.52, c=colors_perm, rasterized=True)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=GROUP_COLORS[g], markersize=6.8, label=f"{g} (n={(labels_te == g).sum():,})")
        for g in GROUP_ORDER
    ]
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("UMAP Z1", fontsize=10)
    ax.set_ylabel("UMAP Z2", fontsize=10)
    ax.set_title("A. Shared Cell 2D UMAP\n(Held-out Test Cells)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(handles=handles, fontsize=8.5, loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc")

    # Panels 2 & 3: Attention maps on M1 and M2
    vmin, vmax = float(np.percentile(attn_te, 3)), float(np.percentile(attn_te, 97))
    for idx, (grp, p_lbl) in enumerate([("M1", "B. M1 Set PMA Attention Weight"), ("M2", "C. M2 Set PMA Attention Weight")]):
        ax = axes[idx + 1]
        ax.scatter(Z_te[perm, 0], Z_te[perm, 1], s=3.5, alpha=0.14, color="#CCCCCC", rasterized=True)
        m_g = labels_te == grp
        order_g = np.where(m_g)[0][np.argsort(attn_te[m_g])]
        sc = ax.scatter(Z_te[order_g, 0], Z_te[order_g, 1], c=attn_te[order_g], cmap="magma", vmin=vmin, vmax=vmax, s=9.0, alpha=0.85, rasterized=True)
        fig.colorbar(sc, ax=ax, label="Normalized PMA Attn (N·a_i)", shrink=0.86)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("UMAP Z1", fontsize=10)
        ax.set_title(f"{p_lbl}\n(Mean = 1.0; >1 = Key Driver Cells)", fontsize=10.8, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel 4: High-Attention M2 vs Low-Attention M2 spectral shift
    ax = axes[3]
    wls = np.array([parse_wavelength(c) for c in spec_cols])
    x_spec = np.clip(df_te[spec_cols].to_numpy(dtype=float), 0.0, None)
    v_norm = x_spec / (x_spec.sum(axis=1, keepdims=True) + 1e-8)
    m2_idx = np.where(labels_te == "M2")[0]
    q75, q25 = np.percentile(attn_te[m2_idx], [75, 25])
    hi_m2 = m2_idx[attn_te[m2_idx] >= q75]
    lo_m2 = m2_idx[attn_te[m2_idx] <= q25]
    diff_v = (np.median(v_norm[hi_m2], axis=0) - np.median(v_norm[lo_m2], axis=0)) * 100.0
    pos = diff_v >= 0
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    ax.bar(wls[pos], diff_v[pos], width=6.0, color="#2E8B57", alpha=0.82, label="Enriched in Top-25% Attn M2")
    ax.bar(wls[~pos], diff_v[~pos], width=6.0, color="#D95F5F", alpha=0.75, label="Depleted in Top-25% Attn M2")
    ax.set_xlabel("Wavelength (nm)", fontsize=10)
    ax.set_ylabel("ΔNormalized Fraction (% pt)", fontsize=10)
    ax.set_title("D. Spectral Signature Attended in M2\n(Top 25% vs Bottom 25% PMA Attention)", fontsize=10.8, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc")

    fig.suptitle("Cell-Level 2D UMAP & Interpretability via PMA Set Attention (Held-out Test)", fontsize=13.5, fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_fig4_training_and_ablation(
    st_hist: pd.DataFrame,
    df_scale: pd.DataFrame,
    df_cal: pd.DataFrame,
    out_path: str,
):
    """Fig 4: Set Transformer 学習曲線 (左) と 3 手法アブレーション比較 (右)。"""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0), dpi=200, layout="constrained")

    ax = axes[0]
    for col, lbl in [
        ("set_comp", "Stage B: L_set_comp (Mixture KL)"),
        ("set_prop", "Stage B: L_set_prop (IF % KL+L1)"),
        ("umap", "Stage A: L_UMAP"),
        ("bag_kl", "Stage A: L_cell_bag_KL"),
        ("soft_contrast", "Stage A: α(t) L_soft_contrast"),
    ]:
        ax.plot(st_hist["progress_pct"], st_hist[col], linewidth=1.9, label=lbl)
    ax.set_xlabel("Training Progress (%)", fontsize=10.5)
    ax.set_ylabel("Loss", fontsize=10.5)
    ax.set_title("A. Two-Stage Decoupled Convergence (UMAP + Set Transformer)", fontsize=11.2, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.6, loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc")

    # Panel B: Ablation bar chart at N=256
    ax = axes[1]
    metrics_labels = ["Pure Set\n3-Class bAcc (%)", "Sample CD86+\nCalib 100-MAE", "Sample CD206+\nCalib 100-MAE"]
    mdl_configs = [
        ("Single-Cell 15-NN Vote", "Single-Cell Mean Prob", "#B0B7C3", "Single-Cell Baseline"),
        ("DeepSets (MeanPool)", "DeepSets (MeanPool)", "#4C78A8", "DeepSets (MeanPool)"),
        ("Set Transformer (ISAB+PMA)", "Set Transformer (ISAB+PMA)", "#D95F5F", "Set Transformer (ISAB+PMA)"),
    ]
    x = np.arange(len(metrics_labels))
    bar_w = 0.25
    for idx, (m_scale, m_cal, col, lbl) in enumerate(mdl_configs):
        bacc_v = float(df_scale[(df_scale["set_size"] == 256) & (df_scale["model"] == m_scale)]["balanced_accuracy_pct"].iloc[0])
        sub_cal = df_cal[df_cal["model"] == m_cal]
        cd86_acc = 100.0 - float(sub_cal[sub_cal["marker"] == "CD86"]["abs_err_pct_pt"].mean())
        cd206_acc = 100.0 - float(sub_cal[sub_cal["marker"] == "CD206"]["abs_err_pct_pt"].mean())
        vals = [bacc_v, cd86_acc, cd206_acc]
        offset = (idx - 1) * bar_w
        ax.bar(x + offset, vals, width=bar_w, color=col, alpha=0.88, label=lbl)
        for xv, vv in zip(x + offset, vals):
            ax.text(xv, vv + 1.2, f"{vv:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold" if idx == 2 else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels, fontsize=9.8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Score (%)", fontsize=10.5)
    ax.set_title("B. Quantitative Ablation at Set Size N=256 (Held-out Test)", fontsize=11.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.4, loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc")

    fig.suptitle("Training Dynamics & Ablation: Single-Cell vs DeepSets vs Set Transformer", fontsize=13.5, fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# =====================================================================
# 6. サブコマンド 1: 学習・アブレーション検証 (`train`)
# =====================================================================
def run_train(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    wells_dir = _validate_path(args.wells_dir, must_exist=True)
    hist_csv = _validate_path(args.hist_summary_csv, must_exist=True, allowed_exts=(".csv",))
    out_dir = _validate_path(args.output_dir, must_exist=False)
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()
    configure_japanese_font()

    print("\n" + "=" * 60 + "\nStep 1: データ読み込み & リーク防止分割 (train/val/test)\n" + "=" * 60)
    df, all_spec_cols = load_unstained_wells(wells_dir)
    target_props = load_target_if_proportions(hist_csv, percentile_tag="p95")
    labels_all = df["label"].values
    class_to_idx = {g: i for i, g in enumerate(GROUP_ORDER)}
    y_all = np.array([class_to_idx[l] for l in labels_all], dtype=np.int64)

    # 既存 LLP スクリプトと完全同一の分割 (70 / 10 / 20, seed=42)
    idx_tr_val, idx_te = train_test_split(np.arange(len(df)), test_size=0.20, stratify=y_all, random_state=args.seed)
    idx_tr, idx_va = train_test_split(idx_tr_val, test_size=0.125, stratify=y_all[idx_tr_val], random_state=args.seed)
    print(f"  Split sizes: train={len(idx_tr):,}, val={len(idx_va):,}, test={len(idx_te):,}")

    tr_medians = df.iloc[idx_tr][all_spec_cols].median(axis=0)
    spec_cols = [c for c in all_spec_cols if float(tr_medians[c]) > 1.0]
    print(f"  Active wavelength channels on train ({len(spec_cols)}): {spec_cols[0]}..{spec_cols[-1]}")

    X_raw_np = df[spec_cols + [SSC_COL, FSC_COL]].to_numpy(dtype=np.float32)
    X_tr = torch.as_tensor(X_raw_np[idx_tr], device=device)
    X_te = torch.as_tensor(X_raw_np[idx_te], device=device)
    y_tr_np, y_te_np = y_all[idx_tr], y_all[idx_te]

    base_transform = StandardizedSpectralTransform(n_spec=len(spec_cols)).to(device)
    base_transform.fit(X_tr, morph_weight_scale=1.0)
    G_tr = base_transform.graph_features(X_tr).cpu().numpy()
    head, tail, weight = build_fuzzy_graph(G_tr, n_neighbors=args.n_neighbors, metric="euclidean", seed=args.seed)
    a, b = find_ab_params(1.0, args.min_dist)

    print("\n" + "-" * 60 + "\nStep 2a: DeepSets (MeanPool) ベースライン学習\n" + "-" * 60)
    set_epochs = max(args.epochs, 120)
    torch.manual_seed(args.seed)
    tf_ds = StandardizedSpectralTransform(n_spec=len(spec_cols)).to(device)
    tf_ds.load_state_dict(base_transform.state_dict())
    ds_model = DeepSetsBaseline(tf_ds, d_model=args.d_model).to(device)
    train_deepsets_baseline(
        ds_model, X_tr, y_tr_np, target_props, epochs=set_epochs, steps_per_epoch=args.steps_per_epoch,
        batch_sets=args.batch_sets, set_size=args.set_size, lr=args.lr, seed=args.seed
    )

    print("\n" + "-" * 60 + "\nStep 2b: Macrophage Set Transformer (v2: UMAP/Set 分離学習) 学習\n" + "-" * 60)
    torch.manual_seed(args.seed)
    tf_st = StandardizedSpectralTransform(n_spec=len(spec_cols)).to(device)
    tf_st.load_state_dict(base_transform.state_dict())
    init_probs = target_props[y_tr_np].mean(axis=0)
    st_model = MacrophageSetTransformer(
        tf_st, d_model=args.d_model, num_heads=args.num_heads, m_inducing=args.m_inducing, k_seeds=args.k_seeds, init_probs=init_probs
    ).to(device)
    cell_loss_fn = LLPUMAPLoss(
        a=a, b=b, target_proportions=target_props, gamma_llp=6.0, lambda_ent=0.03, alpha_soft=0.5, beta=0.15, margin=3.0, warmup_epochs=15
    ).to(device)
    st_hist = train_set_transformer(
        st_model, cell_loss_fn, X_tr, y_tr_np, target_props, head, tail, weight,
        epochs=args.epochs, set_epochs=set_epochs, steps_per_epoch=args.steps_per_epoch,
        batch_sets=args.batch_sets, set_size=args.set_size, edge_batch=args.edge_batch, lr=args.lr, seed=args.seed
    )

    print("\n" + "=" * 60 + "\nStep 3: 独立テスト評価・アブレーション・時系列検証\n" + "=" * 60)
    Z_tr_st, _, _ = predict_cells_batched(st_model, X_tr)
    Z_te_st, _, cell_probs_te = predict_cells_batched(st_model, X_te)
    morph_te = tf_st.morph_features(X_te).cpu().numpy()
    umap_metrics = evaluate_embedding(Z_tr_st, y_tr_np, Z_te_st, y_te_np, morph_te, args.seed)
    knn_sc = KNeighborsClassifier(n_neighbors=15).fit(Z_tr_st, y_tr_np)

    df_scale, cm_256 = evaluate_set_size_scaling(
        st_model, ds_model, knn_sc, X_te, y_te_np, Z_te_st, target_props, seed=args.seed
    )
    scale_csv = os.path.join(out_dir, "set_size_scaling.csv")
    df_scale.to_csv(scale_csv, index=False)
    print(f"  Saved: {scale_csv}")
    print(df_scale[df_scale["set_size"].isin([1, 64, 256])].to_string(index=False))

    df_cal = evaluate_set_proportion_calibration(
        st_model, ds_model, X_te, y_te_np, cell_probs_te, target_props, set_size=256, seed=args.seed
    )
    cal_csv = os.path.join(out_dir, "set_proportion_calibration.csv")
    df_cal.to_csv(cal_csv, index=False)
    print(f"\n  Saved: {cal_csv}")
    print(df_cal[df_cal["model"] == "Set Transformer (ISAB+PMA)"].to_string(index=False))

    df_traj, e_cat, df_meta = evaluate_pseudotime_trajectories(
        st_model, ds_model, X_te, y_te_np, target_props, set_size=256, seed=args.seed
    )
    traj_csv = os.path.join(out_dir, "pseudotime_trajectory_metrics.csv")
    df_traj.to_csv(traj_csv, index=False)
    print(f"\n  Saved: {traj_csv}")

    attn_te = compute_cell_attention_scores(st_model, X_te, y_te_np, set_size=256, seed=args.seed)
    df_te = df.iloc[idx_te].copy().reset_index(drop=True)
    df_te_out = df_te[["well", "group", "condition", "sample_name", SSC_COL, FSC_COL]].copy()
    df_te_out["Z1"] = Z_te_st[:, 0]
    df_te_out["Z2"] = Z_te_st[:, 1]
    df_te_out["cell_prob_CD86"] = cell_probs_te[:, 0]
    df_te_out["cell_prob_CD206"] = cell_probs_te[:, 1]
    df_te_out["pma_attention_norm"] = attn_te
    te_csv = os.path.join(out_dir, "embedding_test_cells_attention.csv")
    df_te_out.to_csv(te_csv, index=False)
    print(f"  Saved: {te_csv}")

    plot_fig1_scaling_and_calibration(df_scale, cm_256, df_cal, os.path.join(out_dir, "fig1_set_size_scaling_and_model_comparison.png"))
    plot_fig2_pseudotime_trajectories(df_traj, e_cat, df_meta, os.path.join(out_dir, "fig2_pseudotime_trajectory_tracking.png"))
    plot_fig3_umap_and_attention(Z_te_st, labels_all[idx_te], attn_te, df_te, spec_cols, os.path.join(out_dir, "fig3_umap_and_attention_map.png"))
    plot_fig4_training_and_ablation(st_hist, df_scale, df_cal, os.path.join(out_dir, "fig4_training_curves_and_ablation.png"))

    # 重みは state_dict() (純粋テンソル) のみ保存し、構成は JSON で分離保存 (weights_only=True 対応)
    weights_path = os.path.join(out_dir, "set_transformer_weights.pt")
    config_path = os.path.join(out_dir, "set_transformer_config.json")
    torch.save(st_model.state_dict(), weights_path)
    config_obj = {
        "n_spec": len(spec_cols),
        "spec_cols": spec_cols,
        "ssc_col": SSC_COL,
        "fsc_col": FSC_COL,
        "groups": GROUP_ORDER,
        "markers": MARKERS,
        "d_model": args.d_model,
        "num_heads": args.num_heads,
        "m_inducing": args.m_inducing,
        "k_seeds": args.k_seeds,
        "target_proportions": target_props.tolist(),
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_obj, f, indent=2, ensure_ascii=False)
    print(f"  Saved safe weights & config: {weights_path}, {config_path}")

    st_256_bacc = float(df_scale[(df_scale["set_size"] == 256) & (df_scale["model"] == "Set Transformer (ISAB+PMA)")]["balanced_accuracy_pct"].iloc[0])
    ds_256_bacc = float(df_scale[(df_scale["set_size"] == 256) & (df_scale["model"] == "DeepSets (MeanPool)")]["balanced_accuracy_pct"].iloc[0])
    sc_256_bacc = float(df_scale[(df_scale["set_size"] == 256) & (df_scale["model"] == "Single-Cell 15-NN Vote")]["balanced_accuracy_pct"].iloc[0])
    st_cal_sub = df_cal[df_cal["model"] == "Set Transformer (ISAB+PMA)"]
    summary = {
        "pure_test_bacc_n256_pct": {"set_transformer": st_256_bacc, "deepsets": ds_256_bacc, "single_cell_knn_vote": sc_256_bacc},
        "set_cd86_mae_n256_pct": float(st_cal_sub[st_cal_sub["marker"] == "CD86"]["abs_err_pct_pt"].mean()),
        "set_cd206_mae_n256_pct": float(st_cal_sub[st_cal_sub["marker"] == "CD206"]["abs_err_pct_pt"].mean()),
        "pseudotime_m0_m2_alpha_mae_pct": float(df_traj[df_traj["trajectory"] == "M0_to_M2"]["st_alpha_abs_err"].mean() * 100.0),
        "pseudotime_m0_m1_alpha_mae_pct": float(df_traj[df_traj["trajectory"] == "M0_to_M1"]["st_alpha_abs_err"].mean() * 100.0),
        "cell_umap_metrics": {k: float(v) for k, v in umap_metrics.items() if isinstance(v, (int, float, np.floating))},
    }
    with open(os.path.join(out_dir, "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Summary JSON saved. N=256 bAcc={st_256_bacc:.2f}%, CD86 MAE={summary['set_cd86_mae_n256_pct']:.2f}%, CD206 MAE={summary['set_cd206_mae_n256_pct']:.2f}%")


# =====================================================================
# 7. サブコマンド 2: 時系列サンプル投影 (`project`)
# =====================================================================
@torch.no_grad()
def run_project(args):
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    weights_path = _validate_path(args.weights, must_exist=True, allowed_exts=(".pt", ".pth"))
    config_path = _validate_path(args.config, must_exist=True, allowed_exts=(".json",))
    out_dir = _validate_path(args.output_dir, must_exist=False)
    os.makedirs(out_dir, exist_ok=True)
    apply_publication_style()
    configure_japanese_font()

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    spec_cols = cfg["spec_cols"]
    ssc_col = cfg.get("ssc_col", SSC_COL)
    fsc_col = cfg.get("fsc_col", FSC_COL)
    tf = StandardizedSpectralTransform(n_spec=int(cfg["n_spec"])).to(device)
    model = MacrophageSetTransformer(
        tf,
        d_model=int(cfg["d_model"]),
        num_heads=int(cfg["num_heads"]),
        m_inducing=int(cfg["m_inducing"]),
        k_seeds=int(cfg["k_seeds"]),
    ).to(device)
    # セキュリティ要件: weights_only=True により任意コード実行リスクを排除して読込
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    input_paths = [_validate_path(p, must_exist=True, allowed_exts=(".csv",)) for p in args.inputs]
    if args.labels is not None:
        if len(args.labels) != len(input_paths):
            raise ValueError("--labels の数は --inputs と一致させてください。")
        sample_labels = list(args.labels)
    else:
        sample_labels = [os.path.splitext(os.path.basename(p))[0] for p in input_paths]

    rng = np.random.default_rng(args.seed)
    summary_rows = []
    cell_frames = []

    for csv_path, s_lbl in zip(input_paths, sample_labels):
        df_in = pd.read_csv(csv_path)
        req_cols = spec_cols + [ssc_col, fsc_col]
        missing = [c for c in req_cols if c not in df_in.columns]
        if missing:
            raise KeyError(f"{csv_path} に必要列が不足しています: {missing[:5]}")
        x_np = df_in[req_cols].to_numpy(dtype=np.float32)
        finite = np.isfinite(x_np).all(axis=1)
        x_np = x_np[finite]
        df_in = df_in[finite].reset_index(drop=True)
        if len(df_in) == 0:
            raise ValueError(f"{csv_path} に有効な細胞行がありません。")

        X_t = torch.as_tensor(x_np, device=device)
        z_cells, _, probs_cells = predict_cells_batched(model, X_t)

        n_sub = min(int(args.set_size), len(x_np))
        idx_ens = np.stack([rng.choice(len(x_np), size=n_sub, replace=False) for _ in range(args.n_ensembles)], axis=0)
        X_ens = X_t[torch.as_tensor(idx_ens, device=device)]
        w_list, pi_list = [], []
        attn_sum = np.zeros(len(x_np), dtype=np.float64)
        attn_cnt = np.zeros(len(x_np), dtype=np.float64)
        for i in range(0, len(X_ens), 25):
            out = model.forward_set(X_ens[i : i + 25])
            w_list.append(out["w_hat"].cpu().numpy())
            pi_list.append(out["pi_hat"].cpu().numpy())
            a_batch = out["attn_norm"].cpu().numpy()
            for j in range(len(a_batch)):
                idx_j = idx_ens[i + j]
                attn_sum[idx_j] += a_batch[j]
                attn_cnt[idx_j] += 1.0

        w_ens = np.concatenate(w_list, axis=0) * 100.0
        pi_ens = np.concatenate(pi_list, axis=0) * 100.0
        attn_cell = (attn_sum / np.maximum(attn_cnt, 1.0)).astype(np.float32)

        summary_rows.append(
            {
                "sample_label": s_lbl,
                "n_cells": int(len(x_np)),
                "ensemble_set_size": int(n_sub),
                "w_M0_pct": float(w_ens[:, 0].mean()),
                "w_M1_pct": float(w_ens[:, 1].mean()),
                "w_M2_pct": float(w_ens[:, 2].mean()),
                "w_M1_ci95_lo": float(np.percentile(w_ens[:, 1], 2.5)),
                "w_M1_ci95_hi": float(np.percentile(w_ens[:, 1], 97.5)),
                "w_M2_ci95_lo": float(np.percentile(w_ens[:, 2], 2.5)),
                "w_M2_ci95_hi": float(np.percentile(w_ens[:, 2], 97.5)),
                "pred_CD86_pct": float(pi_ens[:, 0].mean()),
                "pred_CD86_ci95_lo": float(np.percentile(pi_ens[:, 0], 2.5)),
                "pred_CD86_ci95_hi": float(np.percentile(pi_ens[:, 0], 97.5)),
                "pred_CD206_pct": float(pi_ens[:, 1].mean()),
                "pred_CD206_ci95_lo": float(np.percentile(pi_ens[:, 1], 2.5)),
                "pred_CD206_ci95_hi": float(np.percentile(pi_ens[:, 1], 97.5)),
            }
        )
        df_c = pd.DataFrame(
            {
                "sample_label": s_lbl,
                "Z1": z_cells[:, 0],
                "Z2": z_cells[:, 1],
                "cell_prob_CD86": probs_cells[:, 0],
                "cell_prob_CD206": probs_cells[:, 1],
                "pma_attention_norm": attn_cell,
            }
        )
        cell_frames.append(df_c)

    df_sum = pd.DataFrame(summary_rows)
    sum_csv = os.path.join(out_dir, "projected_timecourse_summary.csv")
    df_sum.to_csv(sum_csv, index=False)
    df_cells_all = pd.concat(cell_frames, ignore_index=True)
    cells_csv = os.path.join(out_dir, "projected_cells_umap_attention.csv")
    df_cells_all.to_csv(cells_csv, index=False)
    print(f"  Saved: {sum_csv}\n{df_sum.to_string(index=False)}")

    # 投影時系列の可視化
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.0), dpi=200, layout="constrained")
    x = np.arange(len(df_sum))
    ax = axes[0]
    ax.plot(x, df_sum["w_M0_pct"], "-o", color=GROUP_COLORS["M0"], linewidth=2.0, label="M0 Fraction (%)")
    ax.plot(x, df_sum["w_M1_pct"], "-s", color=GROUP_COLORS["M1"], linewidth=2.0, label="M1 Fraction (%)")
    ax.plot(x, df_sum["w_M2_pct"], "-^", color=GROUP_COLORS["M2"], linewidth=2.0, label="M2 Fraction (%)")
    ax.fill_between(x, df_sum["w_M2_ci95_lo"], df_sum["w_M2_ci95_hi"], color=GROUP_COLORS["M2"], alpha=0.15)
    ax.set_xticks(x)
    ax.set_xticklabels(df_sum["sample_label"], fontsize=9.5)
    ax.set_ylim(-4, 106)
    ax.set_ylabel("Estimated Phenotype Mixture (%)", fontsize=10.5)
    ax.set_title("A. Projected Phenotype Mixture Across Samples", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#cccccc")

    ax = axes[1]
    ax.plot(x, df_sum["pred_CD86_pct"], "-s", color="#D95F5F", linewidth=2.2, label="Pred IF CD86+ (%)")
    ax.fill_between(x, df_sum["pred_CD86_ci95_lo"], df_sum["pred_CD86_ci95_hi"], color="#D95F5F", alpha=0.15)
    ax.plot(x, df_sum["pred_CD206_pct"], "-^", color="#54A24B", linewidth=2.2, label="Pred IF CD206+ (%)")
    ax.fill_between(x, df_sum["pred_CD206_ci95_lo"], df_sum["pred_CD206_ci95_hi"], color="#54A24B", alpha=0.15)
    ax.set_xticks(x)
    ax.set_xticklabels(df_sum["sample_label"], fontsize=9.5)
    ax.set_ylim(-4, 106)
    ax.set_ylabel("Predicted IF Positive Rate (%)", fontsize=10.5)
    ax.set_title("B. Predicted Marker Trajectory (Label-Free)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#cccccc")

    ax = axes[2]
    cmap_s = plt.get_cmap("viridis")(np.linspace(0.1, 0.92, len(sample_labels)))
    for c_idx, (s_lbl, col) in enumerate(zip(sample_labels, cmap_s)):
        sub = df_cells_all[df_cells_all["sample_label"] == s_lbl]
        ax.scatter(sub["Z1"], sub["Z2"], s=6.0, alpha=0.45, color=col, label=s_lbl, rasterized=True)
    ax.set_xlabel("UMAP Z1", fontsize=10)
    ax.set_ylabel("UMAP Z2", fontsize=10)
    ax.set_title("C. Projected Cells on Fixed UMAP Coordinates", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(markerscale=2.5, fontsize=8.5, loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc")

    fig_path = os.path.join(out_dir, "fig_projected_timecourse.png")
    fig.suptitle("Set Transformer Projection on Unstained Time-Course / New Samples", fontsize=13.2, fontweight="bold")
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fig_path}")


# =====================================================================
# 8. CLI エントリポイント
# =====================================================================
def _add_common_train_args(p: argparse.ArgumentParser):
    p.add_argument("--wells-dir", type=str, default=DEFAULT_WELLS_DIR)
    p.add_argument("--hist-summary-csv", type=str, default=DEFAULT_HIST_SUMMARY)
    p.add_argument("--output-dir", type=str, default=DEFAULT_OUT_DIR)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--n-neighbors", type=int, default=30)
    p.add_argument("--min-dist", type=float, default=0.1)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--m-inducing", type=int, default=16)
    p.add_argument("--k-seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--steps-per-epoch", type=int, default=30)
    p.add_argument("--batch-sets", type=int, default=24)
    p.add_argument("--set-size", type=int, default=256)
    p.add_argument("--edge-batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)


def main():
    raw_argv = sys.argv[1:]
    if not raw_argv or raw_argv[0] not in ("train", "project", "-h", "--help"):
        raw_argv = ["train"] + raw_argv

    parser = argparse.ArgumentParser(description="Macrophage Set Transformer (学習・時系列投影 CLI)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("train", help="Set Transformer & DeepSets 比較学習および評価")
    _add_common_train_args(p_tr)

    p_pr = sub.add_parser("project", help="保存済み重みを用いて新規・時系列サンプル CSV を投影")
    p_pr.add_argument("--weights", type=str, required=True, help="set_transformer_weights.pt のパス")
    p_pr.add_argument("--config", type=str, required=True, help="set_transformer_config.json のパス")
    p_pr.add_argument("--inputs", nargs="+", required=True, help="無染色サンプル CSV のパス群")
    p_pr.add_argument("--labels", nargs="+", default=None, help="各入力の表示名 (例: 0h 6h 24h)")
    p_pr.add_argument("--output-dir", type=str, default=os.path.join(DEFAULT_OUT_DIR, "projected"))
    p_pr.add_argument("--set-size", type=int, default=256)
    p_pr.add_argument("--n-ensembles", type=int, default=50)
    p_pr.add_argument("--seed", type=int, default=42)
    p_pr.add_argument("--device", type=str, default="auto")

    args = parser.parse_args(raw_argv)
    if args.command == "train":
        run_train(args)
    else:
        run_project(args)


if __name__ == "__main__":
    main()
