"""
直交化 + Contrastive 付き Parametric UMAP (マクロファージ自家蛍光)

背景
----
通常の UMAP では
  (1) SSC/FSC (形態情報) がトポロジーを支配し、表現型ごとに分離されない
  (2) 表現型間で波形はほぼ同じで「強度」だけが異なるため、分断されたクラスターではなく
      連続的なグラデーションとして埋め込まれてしまう
という問題がある。

提案手法
--------
1. 物理的意味に基づく事前変換 (PhysicsInformedTransform)
       x_raw = (x_spec, SSC, FSC)
       r = ||x_spec||_1           (自家蛍光の総強度)
       v = x_spec / r             (正規化波形 = 方向ベクトル, 単体上の点)
       X_trans = (log r, v, log SSC, log FSC)   ※ スカラー量は log1p + 標準化
2. 3 項の損失で Encoder を学習
       L_total = L_UMAP + alpha * L_phenotype + beta * L_corr
       - L_UMAP      : Parametric UMAP の交差エントロピー (グラフは (log r, v) のみで構築)
       - L_phenotype : Hadsell 型 Contrastive Loss (表現型ラベル)
       - L_corr      : Z と (SSC, FSC) のピアソン相関の二乗和 (形態情報の忘却)
                       --corr-mode within_class (既定): 表現型ごとに相関を計算 (表現型間の形態差は許す)
                       --corr-mode global             : 全細胞で相関を計算

Usage
-----
    # 実データ
    python analysis/macrophage/run_macrophage_param_umap.py --experiment 'Experiment 2026!06!23 10!55' --rack '24 Tube Rack (5mL) - 1'

    # アブレーション (素の Parametric UMAP)
    python analysis/macrophage/run_macrophage_param_umap.py ... --alpha 0 --beta 0

    # 合成データでの動作確認
    python analysis/macrophage/run_macrophage_param_umap.py --smoke-test --epochs 5
"""

import os
import sys
import json
import time
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import silhouette_score, balanced_accuracy_score

from umap.umap_ import fuzzy_simplicial_set, find_ab_params

from config import EXPERIMENTS, RESULTS_DIR, apply_publication_style
from src.macrophage_io import (
    SSC_COL, FSC_COL, SPEC_EXCLUDE_RANGE, LABEL_COLORS,
    parse_wavelength as _parse_wavelength, load_dataset, clean_dataset,
)


# =====================================================================
# 1. ゲーティング・合成データ生成
# =====================================================================
def gate_cells(df, groups, seed, mahalanobis_threshold_sq=0.5):
    """
    v3 と同じロジックのゲーティング (描画は省略)。
      1) シングレット: FSC-A / FSC-H 比の IQR による外れ値除去
      2) 主集団: FSC-A vs SSC-A の GMM (n=2) で最大成分を選び、マハラノビス距離^2 < 閾値
    """
    df = df.copy()

    # --- 1. シングレットゲート ---
    if 'FSC - Height' in df.columns:
        keep = np.zeros(len(df), dtype=bool)
        for grp in groups:
            m = (df['label'] == grp).values
            if not m.any():
                continue
            fsc_a = df.loc[m, 'FSC - Area'].values
            fsc_h = df.loc[m, 'FSC - Height'].values
            valid = fsc_h > 0
            ratio = np.zeros_like(fsc_a, dtype=float)
            ratio[valid] = fsc_a[valid] / fsc_h[valid]
            q25, q75 = np.percentile(ratio[valid], [25, 75])
            iqr = q75 - q25
            ok = valid & (ratio >= q25 - 1.5 * iqr) & (ratio <= q75 + 1.5 * iqr)
            keep[np.where(m)[0][ok]] = True
            print(f"  [{grp}] シングレット: {ok.sum()} / {m.sum()} を保持")
        df = df[keep].reset_index(drop=True)

    # --- 2. FSC/SSC GMM ゲート ---
    keep = np.zeros(len(df), dtype=bool)
    for grp in groups:
        m = (df['label'] == grp).values
        if not m.any():
            continue
        X_gate = np.column_stack([df.loc[m, FSC_COL].values, df.loc[m, SSC_COL].values])
        gmm = GaussianMixture(n_components=2, random_state=seed)
        preds = gmm.fit_predict(X_gate)
        main = np.argmax(gmm.weights_)
        diff = X_gate - gmm.means_[main]
        inv_cov = np.linalg.inv(gmm.covariances_[main])
        maha_sq = np.sum(diff @ inv_cov * diff, axis=1)
        ok = (preds == main) & (maha_sq < mahalanobis_threshold_sq)
        keep[np.where(m)[0][ok]] = True
        print(f"  [{grp}] GMM ゲート: {ok.sum()} / {m.sum()} を保持")
    return df[keep].reset_index(drop=True)


def make_synthetic_dataset(n_per_class=1500, n_spec=32, seed=0):
    """
    動作確認用の合成データ。
    - 3 クラスで波形は共通、総強度 r だけがクラスごとに異なる (分布は重なる)
    - FSC/SSC は r と部分的に相関し、クラスとは無関係な形態のばらつきを多く含む
    """
    rng = np.random.default_rng(seed)
    wl = np.linspace(420, 800, n_spec)
    waveform = np.exp(-0.5 * ((wl - 520) / 60) ** 2) + 0.3 * np.exp(-0.5 * ((wl - 680) / 40) ** 2)
    waveform /= waveform.sum()

    frames = []
    for k, lab in enumerate(['M0', 'M1', 'M2']):
        size = rng.normal(0, 0.4, n_per_class)                    # 細胞サイズ (形態の潜在因子)
        log_r = 9.0 + 0.6 * k + 0.5 * size + rng.normal(0, 0.15, n_per_class)
        r = np.exp(log_r)
        spec = r[:, None] * waveform[None, :] * (1 + rng.normal(0, 0.05, (n_per_class, n_spec)))
        fsc = np.exp(12.0 + size + rng.normal(0, 0.1, n_per_class))
        ssc = np.exp(11.5 + 0.8 * size + rng.normal(0, 0.2, n_per_class))
        df = pd.DataFrame(spec, columns=[f'Area_{w:.1f}nm'.replace('.', '_') for w in wl])
        df[FSC_COL] = fsc
        df[SSC_COL] = ssc
        df['label'] = lab
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    spec_cols = [c for c in df.columns if c.startswith('Area_')]
    return df, spec_cols


# =====================================================================
# 2. 前処理レイヤー
# =====================================================================
class PhysicsInformedTransform(nn.Module):
    """
    x_raw = (x_spec[0:n_spec], SSC, FSC) を物理的意味のある座標に変換するレイヤー。

        r = ||max(x_spec, 0)||_1          : 自家蛍光の総強度 (スカラー)
        v = max(x_spec, 0) / r            : 正規化波形 (和が 1 の方向ベクトル)

    r, SSC, FSC は裾が重い (対数正規に近い) ため log1p をとってから train の統計量で標準化する。
    v は単体上の点なので変換しない。

    出力:
        forward(x)        -> X_trans = (log r_z, v, log SSC_z, log FSC_z)   [エンコーダー入力]
        graph_features(x) -> (log r_z, w * v)                              [UMAP の kNN グラフ用]
        morph_features(x) -> (log SSC_z, log FSC_z)                        [L_corr 用]

    パラメータは学習しない (統計量は buffer として state_dict に保存される)。
    """

    def __init__(self, n_spec, eps=1e-8):
        super().__init__()
        self.n_spec = n_spec
        self.eps = eps
        # (log r, log SSC, log FSC) の平均・標準偏差
        self.register_buffer('scalar_mean', torch.zeros(3))
        self.register_buffer('scalar_std', torch.ones(3))
        # グラフ用の v ブロックの重み w
        self.register_buffer('v_graph_weight', torch.tensor(1.0))

    @property
    def out_dim(self):
        return self.n_spec + 3

    def _decompose(self, x_raw):
        x_spec = torch.clamp(x_raw[:, :self.n_spec], min=0.0)
        ssc = torch.clamp(x_raw[:, self.n_spec], min=0.0)
        fsc = torch.clamp(x_raw[:, self.n_spec + 1], min=0.0)
        r = x_spec.sum(dim=1)
        v = x_spec / (r.unsqueeze(1) + self.eps)
        log_scalars = torch.log1p(torch.stack([r, ssc, fsc], dim=1))   # (N, 3)
        return log_scalars, v

    def _standardized(self, x_raw):
        log_scalars, v = self._decompose(x_raw)
        z = (log_scalars - self.scalar_mean) / self.scalar_std
        return z, v

    @torch.no_grad()
    def fit(self, x_raw_train, v_graph_weight=None):
        """train データだけで統計量を推定する (test への情報漏洩を防ぐ)。"""
        log_scalars, v = self._decompose(x_raw_train)
        self.scalar_mean.copy_(log_scalars.mean(dim=0))
        self.scalar_std.copy_(log_scalars.std(dim=0).clamp_min(1e-6))
        if v_graph_weight is None:
            # v ブロックの総分散 sum_j Var(v_j) を、標準化済み log r の分散 (= 1) に揃える:
            #   Var_total(w v) = w^2 * sum_j Var(v_j) = 1  →  w = 1 / sqrt(sum_j Var(v_j))
            total_var = v.var(dim=0).sum().clamp_min(1e-12)
            v_graph_weight = float(1.0 / torch.sqrt(total_var))
        self.v_graph_weight.fill_(v_graph_weight)
        return self

    def forward(self, x_raw):
        z, v = self._standardized(x_raw)
        return torch.cat([z[:, :1], v, z[:, 1:]], dim=1)

    @torch.no_grad()
    def graph_features(self, x_raw):
        z, v = self._standardized(x_raw)
        return torch.cat([z[:, :1], self.v_graph_weight * v], dim=1)

    @torch.no_grad()
    def morph_features(self, x_raw):
        z, _ = self._standardized(x_raw)
        return z[:, 1:]

    @torch.no_grad()
    def log_scalars(self, x_raw):
        """可視化用: 標準化前の (log r, log SSC, log FSC)"""
        return self._decompose(x_raw)[0]


# =====================================================================
# 3. エンコーダー
# =====================================================================
class ParametricUMAPEncoder(nn.Module):
    """前処理レイヤー + MLP。forward(x_raw) で生の入力から潜在表現 Z を返す。"""

    def __init__(self, transform, n_components=2, hidden=(256, 256, 128), dropout=0.0):
        super().__init__()
        self.transform = transform
        layers = []
        d_in = transform.out_dim
        for h in hidden:
            # BatchNorm ではなく LayerNorm を使う: 学習時は「エッジ端点 + セルバッチ」を
            # 連結して 1 回で順伝播するため、サンプル間で統計量を共有しない正規化が適切
            layers += [nn.Linear(d_in, h), nn.LayerNorm(h), nn.SiLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d_in = h
        layers.append(nn.Linear(d_in, n_components))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_raw):
        return self.mlp(self.transform(x_raw))


# =====================================================================
# 4. UMAP のファジィ単体集合グラフ
# =====================================================================
def build_fuzzy_graph(graph_features, n_neighbors, metric, seed, prune_epochs=200):
    """
    高次元側のファジィ単体集合 P = {p_ij} を構築し、エッジのリストを返す。

    p_ij = p_{j|i} + p_{i|j} - p_{j|i} p_{i|j}   (fuzzy union)
    p_{j|i} = exp(-(d_ij - rho_i) / sigma_i)     (rho_i: 最近傍距離, sigma_i: 局所スケール)

    umap-learn と同じく、重みが max / prune_epochs 未満の弱いエッジは削除する。
    """
    P = fuzzy_simplicial_set(
        graph_features, n_neighbors=n_neighbors,
        random_state=np.random.RandomState(seed), metric=metric,
    )[0].tocoo()
    P.sum_duplicates()
    keep = P.data >= P.data.max() / float(prune_epochs)
    head, tail, weight = P.row[keep], P.col[keep], P.data[keep]
    print(f"  ファジィグラフ: {len(weight)} エッジ (n_neighbors={n_neighbors})")
    return head.astype(np.int64), tail.astype(np.int64), weight.astype(np.float32)


# =====================================================================
# 5. 損失関数
# =====================================================================
class OrthoContrastiveUMAPLoss(nn.Module):
    """
    L_total = L_UMAP + alpha * L_phenotype + beta * L_corr

    Parameters
    ----------
    a, b : float
        低次元側カーネル q(d) = 1 / (1 + a d^{2b}) のパラメータ (find_ab_params で min_dist から決まる)
    alpha, beta : float
        各正則化項の重み
    margin : float
        Contrastive Loss のマージン m (埋め込み空間の距離の単位)
    negative_sample_rate : int
        正例エッジ 1 本あたりの負例数
    repulsion_strength : float
        UMAP の斥力項の重み (umap-learn の既定値 1.0)
    corr_mode : {'within_class', 'global'}
        L_corr の相関を表現型ごとに計算するか、全細胞で計算するか
    min_class_size : int
        within_class のとき、バッチ内の細胞数がこれ未満のクラスは相関推定が不安定なので除外する
    """

    def __init__(self, a, b, alpha=1.0, beta=1.0, margin=5.0,
                 negative_sample_rate=5, repulsion_strength=1.0, eps=1e-4,
                 corr_mode='within_class', min_class_size=16):
        super().__init__()
        if corr_mode not in ('within_class', 'global'):
            raise ValueError(f"corr_mode は 'within_class' か 'global': {corr_mode}")
        self.a = float(a)
        self.b = float(b)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.margin = float(margin)
        self.negative_sample_rate = int(negative_sample_rate)
        self.repulsion_strength = float(repulsion_strength)
        self.eps = eps
        self.corr_mode = corr_mode
        self.min_class_size = int(min_class_size)

    # -----------------------------------------------------------------
    # (1) L_UMAP: ファジィ単体集合間の交差エントロピー
    # -----------------------------------------------------------------
    def umap_loss(self, z_head, z_tail):
        """
        UMAP の目的関数は、高次元のファジィ集合 P と低次元のファジィ集合 Q の交差エントロピー

            CE(P, Q) = Σ_ij [ p_ij log(p_ij / q_ij) + (1 - p_ij) log((1 - p_ij) / (1 - q_ij)) ]

        である。q_ij に依存する部分だけ残すと

            CE ≃ Σ_ij [ - p_ij log q_ij  -  (1 - p_ij) log(1 - q_ij) ]
                        ~~~~~~~~~~~~~~~      ~~~~~~~~~~~~~~~~~~~~~~~~~~
                           引力 (attraction)        斥力 (repulsion)

        全ペアの和は O(N^2) なので、確率的に近似する:
          - 引力項: エッジ (i, j) を p_ij に比例してサンプリングすれば、その期待値は
                    Σ p_ij (-log q_ij) に比例する → サンプルしたエッジでは目標を 1 として -log q_ij
          - 斥力項: ほとんどのペアで p_ij ≈ 0 なので、ランダムなペア (負例) を目標 0 として
                    -log(1 - q_ij)  (負例はバッチ内の tail をシャッフルして作る: umap-learn と同じ)

        低次元側の類似度 (Student-t 型の重い裾をもつカーネル):
            q_ij = 1 / (1 + a * d_ij^{2b}),   d_ij = ||z_i - z_j||_2

        数値安定のため、対数を直接計算する:
            log q       = -log(1 + a d^{2b})
            log (1 - q) =  log(a d^{2b}) - log(1 + a d^{2b})
        """
        nsr = self.negative_sample_rate

        # --- 正例 (グラフのエッジ) ---
        d2_pos = ((z_head - z_tail) ** 2).sum(dim=1)

        # --- 負例: head を nsr 回複製し、tail をシャッフルしてランダムなペアを作る ---
        z_neg_from = z_head.repeat_interleave(nsr, dim=0)
        z_neg_to = z_tail.repeat_interleave(nsr, dim=0)
        z_neg_to = z_neg_to[torch.randperm(z_neg_to.shape[0], device=z_neg_to.device)]
        d2_neg = ((z_neg_from - z_neg_to) ** 2).sum(dim=1)

        # d^{2b} = (d^2)^b。d=0 で log が発散しないよう eps を加える
        def log_a_d2b(d2):
            return np.log(self.a) + self.b * torch.log(d2 + self.eps)

        # 引力: -log q = log(1 + a d^{2b}) = softplus(log(a d^{2b}))
        ce_pos = F.softplus(log_a_d2b(d2_pos))
        # 斥力: -log(1 - q) = log(1 + a d^{2b}) - log(a d^{2b}) = softplus(-log(a d^{2b}))
        ce_neg = F.softplus(-log_a_d2b(d2_neg)) * self.repulsion_strength

        # umap-learn の ParametricUMAP と同様に、正例と負例をまとめて平均をとる
        return torch.cat([ce_pos, ce_neg]).mean()

    # -----------------------------------------------------------------
    # (2) L_phenotype: Hadsell 型 Contrastive Loss
    # -----------------------------------------------------------------
    def phenotype_loss(self, z, y):
        """
        Hadsell, Chopra & LeCun (2006) のペア型 Contrastive Loss:

            L(i, j) = 1/2 * d_ij^2                      (y_i == y_j: 同じ表現型は近づける)
                      1/2 * max(0, m - d_ij)^2          (y_i != y_j: マージン m まで遠ざける)

        - 異なる表現型どうしでも、距離が m 以上離れていれば勾配は 0 になる。
          そのため、クラスター間に「最低 m のすき間」を作る働きをし、UMAP 側のグローバルな配置を
          過度に壊さない。
        - バッチ内の全ペア (B^2) を使う。正例ペアと負例ペアは数が大きく違う
          (K クラスなら正例は約 1/K) ため、それぞれ別に平均してから足し、
          引力と斥力の強さが釣り合うようにする。
        """
        B = z.shape[0]
        d2 = torch.cdist(z, z, p=2.0) ** 2                       # (B, B) 二乗距離
        same = y.unsqueeze(0) == y.unsqueeze(1)
        eye = torch.eye(B, dtype=torch.bool, device=z.device)
        pos_mask = same & ~eye
        neg_mask = ~same

        zero = z.new_zeros(())
        # 同じクラス: d^2 を最小化
        loss_pos = 0.5 * d2[pos_mask].mean() if pos_mask.any() else zero
        # 異なるクラス: hinge。d = sqrt(d^2) の d=0 での勾配発散を eps で防ぐ
        if neg_mask.any():
            d_neg = torch.sqrt(d2[neg_mask] + self.eps)
            loss_neg = 0.5 * F.relu(self.margin - d_neg).pow(2).mean()
        else:
            loss_neg = zero
        return loss_pos + loss_neg

    # -----------------------------------------------------------------
    # (3) L_corr: 形態情報との直交化ペナルティ
    # -----------------------------------------------------------------
    def _sum_sq_pearson(self, z, s):
        """
        潜在表現 Z (B, d_z) と形態情報 S = (log SSC_z, log FSC_z) (B, 2) の
        ピアソン相関行列 C (d_z, 2) を計算し、その Frobenius ノルムの二乗を返す:

            C_kl = Cov(Z_k, S_l) / (σ(Z_k) σ(S_l))
            L_corr = Σ_k Σ_l C_kl^2

        - C_kl^2 は「Z_k の分散のうち S_l で線形に説明できる割合 (決定係数 R^2)」に一致する。
          したがって L_corr → 0 は、Z のどの軸にも SSC/FSC の線形な情報が残らないことを意味する。
        - 相関はスケール不変なので、Z 全体を縮めて損失をごまかすことはできない。
        - 注意: ピアソン相関が消せるのは「線形」の依存だけである。非線形の依存
          (例: |SSC| の大小で Z が二峰に分かれる) は残りうる。
        - バッチ内で推定するので、バッチサイズが小さいと推定がばらつく
          (cell_batch は 512 以上を推奨)。
        """
        zc = z - z.mean(dim=0, keepdim=True)
        sc = s - s.mean(dim=0, keepdim=True)
        n = z.shape[0] - 1
        cov = zc.T @ sc / n                                       # (d_z, 2)
        std_z = torch.sqrt((zc ** 2).sum(dim=0) / n + self.eps)   # (d_z,)
        std_s = torch.sqrt((sc ** 2).sum(dim=0) / n + self.eps)   # (2,)
        corr = cov / (std_z.unsqueeze(1) * std_s.unsqueeze(0))
        return (corr ** 2).sum()

    def corr_loss(self, z, s, y):
        """
        corr_mode='global':
            L_corr = Σ_kl C_kl^2   (全細胞で計算)

        corr_mode='within_class' (既定):
            L_corr = Σ_c (n_c / N) Σ_kl C^{(c)}_kl^2
            C^{(c)} は表現型 c に属する細胞だけで計算した相関行列。

        なぜ表現型ごとに計算するのか:
            実データでは表現型そのものが形態と交絡している (例: M1 は SSC が高い)。
            全体相関を 0 にすると「表現型の間の形態の違い」まで消そうとするため、
            表現型を分けようとする L_phenotype と両立できない。
            相関の分散分解で考えると
                Cov(Z, S) = E_c[Cov(Z, S | c)]  +  Cov(E[Z|c], E[S|c])
                            ~~~~~~~~~~~~~~~~~~      ~~~~~~~~~~~~~~~~~~~~~~
                              クラス内の項             クラス間の項
            のうち、within_class は第 1 項 (表現型の中での形態のばらつき) だけを罰する。
            第 2 項 (表現型間の形態の差) は L_phenotype に任せる。
            → 「同じ表現型の中で、細胞の大きさや粒度の違いで Z が動かない」ことを要求する。
        """
        if self.corr_mode == 'global':
            return self._sum_sq_pearson(z, s)

        total, n_used = z.new_zeros(()), 0
        for c in torch.unique(y):
            m = y == c
            n_c = int(m.sum())
            if n_c < self.min_class_size:
                continue
            total = total + n_c * self._sum_sq_pearson(z[m], s[m])
            n_used += n_c
        return total / n_used if n_used > 0 else total

    # -----------------------------------------------------------------
    def forward(self, z_head, z_tail, z_cells, y_cells, s_cells):
        l_umap = self.umap_loss(z_head, z_tail)
        l_phen = self.phenotype_loss(z_cells, y_cells) if self.alpha > 0 else z_cells.new_zeros(())
        l_corr = self.corr_loss(z_cells, s_cells, y_cells) if self.beta > 0 else z_cells.new_zeros(())
        total = l_umap + self.alpha * l_phen + self.beta * l_corr
        parts = {
            'total': total.item(), 'umap': l_umap.item(),
            'phenotype': l_phen.item(), 'corr': l_corr.item(),
        }
        return total, parts


# =====================================================================
# 6. 学習ループ
# =====================================================================
def train_model(encoder, loss_fn, X_train, y_train, head, tail, weight,
                epochs=100, cell_batch=1024, edge_batch=4096, lr=1e-3,
                weight_decay=1e-4, steps_per_epoch=None, log_every=5):
    """
    1 ステップで、次の 2 種類のミニバッチを使う。
      - エッジバッチ: ファジィグラフのエッジを重み p_ij に比例してサンプリング → L_UMAP
      - セルバッチ : train の細胞を一様にサンプリング (ラベル付き)         → L_phenotype, L_corr
    両方の点をまとめて 1 回でエンコーダーに通し、3 項の勾配を同時に計算する。
    """
    device = X_train.device
    n = X_train.shape[0]
    head_t = torch.as_tensor(head, device=device)
    tail_t = torch.as_tensor(tail, device=device)
    # エッジを p_ij に比例してサンプリングするための累積分布 (searchsorted で O(log E))
    cdf = torch.cumsum(torch.as_tensor(weight, dtype=torch.float64, device=device), dim=0)
    cdf = cdf / cdf[-1]
    n_edges = len(weight)

    cell_batch = min(cell_batch, n)
    if steps_per_epoch is None:
        steps_per_epoch = max(1, n // cell_batch)   # セルバッチで train を約 1 周

    opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = []
    encoder.train()
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        acc = {'total': 0.0, 'umap': 0.0, 'phenotype': 0.0, 'corr': 0.0}
        for step in range(steps_per_epoch):
            # --- セルバッチ (足りなくなったら並べ替えをやり直す) ---
            start = (step * cell_batch) % n
            if start + cell_batch > n:
                perm = torch.randperm(n, device=device)
                start = 0
            idx_cells = perm[start:start + cell_batch]

            # --- エッジバッチ: p_ij に比例してサンプリング ---
            u = torch.rand(edge_batch, dtype=torch.float64, device=device)
            e = torch.searchsorted(cdf, u).clamp_max(n_edges - 1)
            idx_head, idx_tail = head_t[e], tail_t[e]

            # --- まとめて順伝播 ---
            x_all = torch.cat([X_train[idx_head], X_train[idx_tail], X_train[idx_cells]], dim=0)
            z_all = encoder(x_all)
            z_head, z_tail, z_cells = torch.split(z_all, [edge_batch, edge_batch, len(idx_cells)])

            # 形態情報は入力から決まる定数 (学習対象ではない)
            s_cells = encoder.transform.morph_features(X_train[idx_cells])

            total, parts = loss_fn(z_head, z_tail, z_cells, y_train[idx_cells], s_cells)

            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=5.0)
            opt.step()
            for k in acc:
                acc[k] += parts[k]
        sched.step()

        rec = {k: v / steps_per_epoch for k, v in acc.items()}
        rec['epoch'] = epoch
        history.append(rec)
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(f"  epoch {epoch:4d}/{epochs} | total {rec['total']:.4f} | "
                  f"umap {rec['umap']:.4f} | phen {rec['phenotype']:.4f} | "
                  f"corr {rec['corr']:.4f} | {time.time() - t0:.0f}s")
    encoder.eval()
    return pd.DataFrame(history)


@torch.no_grad()
def embed(encoder, X, batch=16384):
    encoder.eval()
    return torch.cat([encoder(X[i:i + batch]) for i in range(0, X.shape[0], batch)]).cpu().numpy()


# =====================================================================
# 7. 評価・可視化
# =====================================================================
def pearson_matrix(A, B):
    """A (N, p), B (N, q) の列どうしのピアソン相関 (p, q)"""
    A = (A - A.mean(0)) / (A.std(0) + 1e-12)
    B = (B - B.mean(0)) / (B.std(0) + 1e-12)
    return A.T @ B / A.shape[0]


def within_class_sum_sq_pearson(Z, morph, y):
    """表現型ごとの Σ相関^2 を細胞数で重み付け平均したもの (L_corr within_class の評価版)"""
    vals, ns = [], []
    for c in np.unique(y):
        m = y == c
        vals.append(float((pearson_matrix(Z[m], morph[m]) ** 2).sum()))
        ns.append(m.sum())
    return float(np.average(vals, weights=ns)), dict(zip([int(c) for c in np.unique(y)], vals))


def evaluate(Z_train, y_train, Z_test, y_test, morph_test, seed):
    corr = pearson_matrix(Z_test, morph_test)
    wc_mean, wc_per_class = within_class_sum_sq_pearson(Z_test, morph_test, y_test)
    knn = KNeighborsClassifier(n_neighbors=15).fit(Z_train, y_train)
    bacc = balanced_accuracy_score(y_test, knn.predict(Z_test))
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(Z_test), size=min(5000, len(Z_test)), replace=False)
    sil = silhouette_score(Z_test[sub], y_test[sub]) if len(np.unique(y_test[sub])) > 1 else float('nan')
    return {
        'test_abs_pearson_Z_vs_logSSC': np.abs(corr[:, 0]).tolist(),
        'test_abs_pearson_Z_vs_logFSC': np.abs(corr[:, 1]).tolist(),
        'test_sum_sq_pearson': float((corr ** 2).sum()),
        'test_within_class_sum_sq_pearson': wc_mean,
        'test_within_class_sum_sq_pearson_per_class': wc_per_class,
        'test_knn15_balanced_accuracy': float(bacc),
        'test_silhouette': float(sil),
    }


def plot_history(history, out_path):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), dpi=150)
    for ax, key in zip(axes, ['total', 'umap', 'phenotype', 'corr']):
        ax.plot(history['epoch'], history[key], lw=2)
        ax.set_title(f'L_{key}')
        ax.set_xlabel('epoch')
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_embedding_labels(Z_train, lab_train, Z_test, lab_test, groups, out_path, title):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), dpi=200, sharex=True, sharey=True)
    for ax, Z, lab, name in [(axes[0], Z_train, lab_train, 'train'), (axes[1], Z_test, lab_test, 'test')]:
        for g in groups:
            m = lab == g
            if m.any():
                ax.scatter(Z[m, 0], Z[m, 1], s=2, alpha=0.4, c=LABEL_COLORS.get(g, '#888888'), label=g)
        ax.set_title(f'{title} ({name})', fontweight='bold')
        ax.set_xlabel('Z1')
        ax.set_ylabel('Z2')
        ax.legend(markerscale=5)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_embedding_continuous(Z, values, names, out_path, title):
    fig, axes = plt.subplots(1, len(names), figsize=(7 * len(names), 6), dpi=200)
    for ax, val, name in zip(np.atleast_1d(axes), values.T, names):
        vmin, vmax = np.percentile(val, [1, 99])
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=val, s=2, alpha=0.5, cmap='viridis', vmin=vmin, vmax=vmax)
        fig.colorbar(sc, ax=ax, label=name)
        ax.set_title(f'{title}: {name}', fontweight='bold')
        ax.set_xlabel('Z1')
        ax.set_ylabel('Z2')
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


# =====================================================================
# メインパイプライン
# =====================================================================
def run(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != 'auto'
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Device: {device}")

    # ---------------------------------------------------------------
    # Step 1: データ
    # ---------------------------------------------------------------
    print("=" * 60 + "\nStep 1: データ読み込み・ゲーティング\n" + "=" * 60)
    groups = args.groups or ['M0', 'M1', 'M2']
    if args.smoke_test:
        df, spec_cols = make_synthetic_dataset(seed=args.seed)
        results_root = os.path.join(RESULTS_DIR, '_smoke_test')
    else:
        if not (args.experiment and args.rack):
            raise SystemExit("--experiment と --rack を指定してください (または --smoke-test)")
        date_str = EXPERIMENTS.get(args.experiment, args.experiment)
        results_root = os.path.join(RESULTS_DIR, date_str)
        temp_dir = os.path.join(results_root, 'ParamUMAP', '_temp')
        os.makedirs(temp_dir, exist_ok=True)
        df, spec_cols = load_dataset(args.experiment, args.rack, groups, temp_dir)
        df = gate_cells(df, groups, args.seed)
    df = clean_dataset(df, spec_cols)
    groups = [g for g in groups if (df['label'] == g).any()]

    run_name = f'a{args.alpha:g}_b{args.beta:g}' + (f'_{args.corr_mode}' if args.beta > 0 else '')
    out_dir = os.path.join(results_root, 'ParamUMAP', run_name)
    os.makedirs(out_dir, exist_ok=True)

    # x_raw = (x_spec, SSC, FSC)
    X_raw = df[spec_cols + [SSC_COL, FSC_COL]].values.astype(np.float32)
    labels = df['label'].values
    class_to_idx = {g: i for i, g in enumerate(groups)}
    y = np.array([class_to_idx[l] for l in labels], dtype=np.int64)
    print(f"  入力次元: {X_raw.shape[1]} (スペクトル {len(spec_cols)} + SSC + FSC), 細胞数: {len(X_raw)}")
    for g in groups:
        print(f"    {g}: {(labels == g).sum()}")

    # ---------------------------------------------------------------
    # Step 2: 分割 → 前処理の fit (train のみ)
    # ---------------------------------------------------------------
    print("=" * 60 + "\nStep 2: train/test 分割と前処理\n" + "=" * 60)
    idx_tr, idx_te = train_test_split(
        np.arange(len(X_raw)), test_size=args.test_size, stratify=y, random_state=args.seed)
    X_tr = torch.as_tensor(X_raw[idx_tr], device=device)
    X_te = torch.as_tensor(X_raw[idx_te], device=device)
    y_tr = torch.as_tensor(y[idx_tr], device=device)

    transform = PhysicsInformedTransform(n_spec=len(spec_cols)).to(device)
    transform.fit(X_tr, v_graph_weight=args.graph_v_weight)
    print(f"  log-scalar 平均 (r, SSC, FSC): {transform.scalar_mean.cpu().numpy().round(3)}")
    print(f"  log-scalar 標準偏差           : {transform.scalar_std.cpu().numpy().round(3)}")
    print(f"  グラフ用 v の重み w           : {transform.v_graph_weight.item():.3f}")

    # 計画 (B): r と形態情報の交絡を確認する
    ls_tr = transform.log_scalars(X_tr).cpu().numpy()
    c_rm = pearson_matrix(ls_tr[:, :1], ls_tr[:, 1:])[0]
    print(f"  [交絡チェック] corr(log r, log SSC) = {c_rm[0]:+.3f}, corr(log r, log FSC) = {c_rm[1]:+.3f}")
    if np.max(np.abs(c_rm)) > 0.5:
        print("  ⚠ r と形態情報の相関が強いです。L_corr が r の情報まで消す可能性があります。")

    # ---------------------------------------------------------------
    # Step 3: ファジィグラフ (train の (log r, w v) のみ)
    # ---------------------------------------------------------------
    print("=" * 60 + "\nStep 3: UMAP ファジィ単体集合グラフ構築\n" + "=" * 60)
    G_tr = transform.graph_features(X_tr).cpu().numpy()
    head, tail, weight = build_fuzzy_graph(G_tr, args.n_neighbors, args.metric, args.seed)
    a, b = find_ab_params(1.0, args.min_dist)
    print(f"  低次元カーネル: a={a:.4f}, b={b:.4f} (min_dist={args.min_dist})")

    # ---------------------------------------------------------------
    # Step 4: 学習
    # ---------------------------------------------------------------
    print("=" * 60 + f"\nStep 4: 学習 (alpha={args.alpha}, beta={args.beta}, margin={args.margin})\n" + "=" * 60)
    encoder = ParametricUMAPEncoder(transform, n_components=2).to(device)
    loss_fn = OrthoContrastiveUMAPLoss(
        a, b, alpha=args.alpha, beta=args.beta, margin=args.margin,
        negative_sample_rate=args.negative_sample_rate, corr_mode=args.corr_mode)
    history = train_model(
        encoder, loss_fn, X_tr, y_tr, head, tail, weight,
        epochs=args.epochs, cell_batch=args.cell_batch, edge_batch=args.edge_batch,
        lr=args.lr, weight_decay=args.weight_decay, steps_per_epoch=args.steps_per_epoch)

    # ---------------------------------------------------------------
    # Step 5: 評価・出力
    # ---------------------------------------------------------------
    print("=" * 60 + "\nStep 5: 評価・出力\n" + "=" * 60)
    Z_tr, Z_te = embed(encoder, X_tr), embed(encoder, X_te)
    morph_te = transform.morph_features(X_te).cpu().numpy()
    metrics = evaluate(Z_tr, y[idx_tr], Z_te, y[idx_te], morph_te, args.seed)
    metrics['corr_logr_vs_logSSC_logFSC_train'] = c_rm.tolist()
    metrics['args'] = vars(args)
    for k, v in metrics.items():
        if k != 'args':
            print(f"  {k}: {v}")
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, default=str)

    apply_publication_style()
    history.to_csv(os.path.join(out_dir, 'loss_history.csv'), index=False)
    plot_history(history, os.path.join(out_dir, 'loss_history.png'))
    title = f'ParamUMAP (α={args.alpha:g}, β={args.beta:g})'
    plot_embedding_labels(Z_tr, labels[idx_tr], Z_te, labels[idx_te], groups,
                          os.path.join(out_dir, 'embedding_labels.png'), title)
    ls_te = transform.log_scalars(X_te).cpu().numpy()
    plot_embedding_continuous(Z_te, ls_te, ['log1p(r)', 'log1p(SSC-A)', 'log1p(FSC-A)'],
                              os.path.join(out_dir, 'embedding_test_scalars.png'), title)

    df_out = df[[SSC_COL, FSC_COL, 'label']].copy()
    df_out['split'] = 'train'
    df_out.loc[idx_te, 'split'] = 'test'
    df_out['Z1'], df_out['Z2'] = np.nan, np.nan
    df_out.loc[idx_tr, ['Z1', 'Z2']] = Z_tr
    df_out.loc[idx_te, ['Z1', 'Z2']] = Z_te
    df_out['log1p_r'] = np.log1p(np.clip(df[spec_cols].values, 0, None).sum(1))
    df_out.to_csv(os.path.join(out_dir, 'embedding.csv'), index=False)

    torch.save({
        'state_dict': encoder.state_dict(),
        'n_spec': len(spec_cols), 'spec_cols': spec_cols,
        'groups': groups, 'a': a, 'b': b, 'args': vars(args),
    }, os.path.join(out_dir, 'encoder.pt'))
    print(f"  出力先: {out_dir}")
    return metrics


def main():
    p = argparse.ArgumentParser(description='直交化 + Contrastive 付き Parametric UMAP')
    p.add_argument('--experiment', type=str, default=None)
    p.add_argument('--rack', type=str, default=None)
    p.add_argument('--groups', type=str, nargs='+', default=None)
    p.add_argument('--smoke-test', action='store_true', help='合成データで動作確認')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--test-size', type=float, default=0.2)
    p.add_argument('--device', type=str, default='auto')
    # UMAP
    p.add_argument('--n-neighbors', type=int, default=30)
    p.add_argument('--min-dist', type=float, default=0.1)
    p.add_argument('--metric', type=str, default='euclidean')
    p.add_argument('--negative-sample-rate', type=int, default=5)
    p.add_argument('--graph-v-weight', type=float, default=None,
                   help='グラフ用 v ブロックの重み w (未指定なら総分散を log r と揃える自動値)')
    # 損失
    p.add_argument('--alpha', type=float, default=1.0, help='L_phenotype の重み')
    p.add_argument('--beta', type=float, default=1.0, help='L_corr の重み')
    p.add_argument('--margin', type=float, default=5.0, help='Contrastive Loss のマージン m')
    p.add_argument('--corr-mode', type=str, default='within_class', choices=['within_class', 'global'],
                   help='L_corr を表現型ごとに計算するか (within_class)、全細胞で計算するか (global)')
    # 最適化
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--cell-batch', type=int, default=1024)
    p.add_argument('--edge-batch', type=int, default=4096)
    p.add_argument('--steps-per-epoch', type=int, default=None)
    run(p.parse_args())


if __name__ == '__main__':
    main()
