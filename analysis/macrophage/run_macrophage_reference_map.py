"""
ラベルなしの参照地図 (Parametric UMAP) と、時系列サンプルの固定座標への投影

目的
----
分極 24h の M0/M1/M2 から、表現型ラベルを一切使わずに 2D の地図を学習して凍結する。
将来取得する時系列サンプル (分極開始から 3 時間ごと) を同じ座標に写し、
分布の移り変わりを、あとから色付けして観察する。

設計
----
- 損失は L_UMAP のみ (alpha = beta = 0)。ラベルは事後の色付け・評価・領域の判定にだけ使う
- kNN グラフの特徴量 = (log r_z, w_v * v, w_m * log SSC_z, w_m * log FSC_z)
    形態は表現型の違いを担う情報なので、グラフに含める。重み w_m の倍率は調整できる
- ゲートと前処理の統計量は参照データで 1 回だけ fit し、全サンプルに同じものを適用する
- 投影時は、参照データの範囲外にある細胞に印を付ける (k 近傍距離による検出)

Usage
-----
    # (1) 地図づくり
    python analysis/macrophage/run_macrophage_reference_map.py fit \
        --experiment 'Experiment 2026!06!23 10!55' --rack '24 Tube Rack (5mL) - 1' \
        --morph-weights 0 0.5 1 2

    # (2) 投影 (学習はしない)
    python analysis/macrophage/run_macrophage_reference_map.py project \
        --model 'analysis/results/<実験>/ReferenceMap/morph_w1/reference_map.pt' \
        --experiment '<実験>' --rack '<ラック>' --samples M1_0h M1_3h M1_6h \
        --sample-labels 0h 3h 6h

    # 合成データでの動作確認
    python analysis/macrophage/run_macrophage_reference_map.py fit --smoke-test --epochs 5
    python analysis/macrophage/run_macrophage_reference_map.py project --smoke-test --model <...>
"""

import os
import sys
import json
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch

from scipy.stats import multivariate_normal, gaussian_kde, wasserstein_distance
from sklearn.model_selection import train_test_split
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics import silhouette_score, balanced_accuracy_score

from umap.umap_ import find_ab_params

from config import EXPERIMENTS, RESULTS_DIR, apply_publication_style
from src.macrophage_io import (
    SSC_COL, FSC_COL, FSC_H_COL, LABEL_COLORS,
    load_dataset, clean_dataset, balance_groups,
)
from analysis.macrophage.run_macrophage_param_umap import (
    make_synthetic_dataset,
    PhysicsInformedTransform, ParametricUMAPEncoder,
    build_fuzzy_graph, OrthoContrastiveUMAPLoss, train_model, embed, pearson_matrix,
)

OOD_K = 15                 # 範囲外の検出に使う近傍数
OOD_PERCENTILE = 99.0      # 参照データの test 細胞での k 近傍距離の、この百分位を閾値にする
REGION_K = 15              # 領域判定 (事後ラベルの kNN) の近傍数


# =====================================================================
# 1. 前処理レイヤー (形態をグラフに含める版)
# =====================================================================
class ReferenceTransform(PhysicsInformedTransform):
    """
    PhysicsInformedTransform を拡張し、kNN グラフの特徴量に形態を加える。

        graph = (log r_z, w_v * v, w_m * log SSC_z, w_m * log FSC_z)

    重みの自動値 (倍率 1 のとき):
        v の部分     : w_v^2 * Σ_j Var(v_j)                 = 1  (= log r_z の分散)
        形態の部分   : w_m^2 * (Var(log SSC_z) + Var(log FSC_z)) = 1
    つまり、強度・波形・形態の 3 つの部分が、グラフの距離に同じ総分散で寄与する。
    morph_weight_scale で形態の部分だけ倍率を掛ける (0 なら形態をグラフから除外)。
    エンコーダーの入力は親クラスと同じ (log r_z, v, log SSC_z, log FSC_z)。
    """

    def __init__(self, n_spec, eps=1e-8):
        super().__init__(n_spec, eps)
        self.register_buffer('morph_graph_weight', torch.tensor(1.0))

    @torch.no_grad()
    def fit(self, x_raw_train, v_graph_weight=None, morph_weight_scale=1.0):
        super().fit(x_raw_train, v_graph_weight=v_graph_weight)
        z, _ = self._standardized(x_raw_train)
        morph_var = z[:, 1:].var(dim=0).sum().clamp_min(1e-12)    # 標準化直後なので約 2
        self.morph_graph_weight.fill_(float(morph_weight_scale / torch.sqrt(morph_var)))
        return self

    @torch.no_grad()
    def graph_features(self, x_raw):
        z, v = self._standardized(x_raw)
        parts = [z[:, :1], self.v_graph_weight * v]
        if self.morph_graph_weight.item() > 0:
            parts.append(self.morph_graph_weight * z[:, 1:])
        return torch.cat(parts, dim=1)


# =====================================================================
# 2. 固定ゲート
# =====================================================================
class FixedGate:
    """
    参照データで 1 回だけ fit し、全サンプルに同じゲートを適用する。
      1) シングレット: FSC-A / FSC-H 比が [lo, hi] (IQR × 1.5 の範囲) に入る
      2) 主集団     : FSC-A vs SSC-A の GMM (n=2) で主成分に属し、かつマハラノビス距離^2 < 閾値

    v3 はグループごとに GMM を fit し直すが、ラベルの無い時系列サンプルに同じ基準を
    適用するため、ここでは全参照データ (M0 + M1 + M2) をまとめて 1 回だけ fit する。
    パラメータは数値だけで保存し、sklearn のオブジェクトに依存せずに再適用できるようにする。
    """

    def __init__(self, maha_threshold_sq=0.5, seed=42):
        self.maha_threshold_sq = maha_threshold_sq
        self.seed = seed
        self.params = None

    @staticmethod
    def _ratio(df):
        h = df[FSC_H_COL].values
        valid = h > 0
        ratio = np.full(len(df), np.nan)
        ratio[valid] = df[FSC_COL].values[valid] / h[valid]
        return ratio

    def fit(self, df):
        p = {'maha_threshold_sq': self.maha_threshold_sq, 'use_singlet': FSC_H_COL in df.columns}
        singlet = np.ones(len(df), dtype=bool)
        if p['use_singlet']:
            ratio = self._ratio(df)
            q25, q75 = np.nanpercentile(ratio, [25, 75])
            iqr = q75 - q25
            p['ratio_lo'], p['ratio_hi'] = float(q25 - 1.5 * iqr), float(q75 + 1.5 * iqr)
            singlet = (ratio >= p['ratio_lo']) & (ratio <= p['ratio_hi'])

        X = np.column_stack([df[FSC_COL].values, df[SSC_COL].values])[singlet]
        gmm = GaussianMixture(n_components=2, random_state=self.seed).fit(X)
        p['gmm_weights'] = gmm.weights_.tolist()
        p['gmm_means'] = gmm.means_.tolist()
        p['gmm_covs'] = gmm.covariances_.tolist()
        p['main'] = int(np.argmax(gmm.weights_))
        self.params = p
        return self

    def mask(self, df):
        p = self.params
        keep = np.ones(len(df), dtype=bool)
        if p['use_singlet']:
            if FSC_H_COL not in df.columns:
                raise RuntimeError(f"参照データでは '{FSC_H_COL}' でゲートしたが、このデータにはありません。")
            ratio = self._ratio(df)
            keep &= (ratio >= p['ratio_lo']) & (ratio <= p['ratio_hi'])

        X = np.column_stack([df[FSC_COL].values, df[SSC_COL].values])
        # GMM の事後確率が最大の成分 = 主成分 か (sklearn の predict と同じ判定)
        loglik = np.column_stack([
            np.log(w) + multivariate_normal(mean=m, cov=c).logpdf(X)
            for w, m, c in zip(p['gmm_weights'], p['gmm_means'], p['gmm_covs'])
        ])
        main = p['main']
        diff = X - np.asarray(p['gmm_means'][main])
        inv_cov = np.linalg.inv(np.asarray(p['gmm_covs'][main]))
        maha_sq = np.sum(diff @ inv_cov * diff, axis=1)
        keep &= (loglik.argmax(axis=1) == main) & (maha_sq < p['maha_threshold_sq'])
        return keep

    def apply(self, df, name_col='label'):
        keep = self.mask(df)
        for g in pd.unique(df[name_col]):
            m = (df[name_col] == g).values
            print(f"  [{g}] 固定ゲート: {keep[m].sum()} / {m.sum()} を保持")
        return df[keep].reset_index(drop=True)

    def state(self):
        return {'params': self.params, 'maha_threshold_sq': self.maha_threshold_sq, 'seed': self.seed}

    @classmethod
    def from_state(cls, s):
        g = cls(s['maha_threshold_sq'], s['seed'])
        g.params = s['params']
        return g


# =====================================================================
# 3. 共通ユーティリティ
# =====================================================================
def raw_matrix(df, spec_cols):
    """x_raw = (x_spec, SSC, FSC)"""
    return df[spec_cols + [SSC_COL, FSC_COL]].values.astype(np.float32)


def fixed_limits(Z, margin=0.08):
    lo, hi = Z.min(axis=0), Z.max(axis=0)
    pad = (hi - lo) * margin
    return [float(lo[0] - pad[0]), float(hi[0] + pad[0])], [float(lo[1] - pad[1]), float(hi[1] + pad[1])]


def mean_knn_distance(nn, X, k):
    d, _ = nn.kneighbors(X, n_neighbors=k)
    return d.mean(axis=1)


def sliced_wasserstein(A, B, n_proj=64, max_n=3000, seed=0):
    """
    2 次元の分布間の Wasserstein 距離を、ランダムな 1 次元射影の平均で近似する (Sliced Wasserstein)。
    1 次元の Wasserstein 距離は厳密に計算できるので、方向をランダムに変えて平均をとる。
    """
    rng = np.random.default_rng(seed)
    if len(A) > max_n:
        A = A[rng.choice(len(A), max_n, replace=False)]
    if len(B) > max_n:
        B = B[rng.choice(len(B), max_n, replace=False)]
    dirs = rng.normal(size=(n_proj, A.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return float(np.mean([wasserstein_distance(A @ d, B @ d) for d in dirs]))


def label_colors(names):
    cmap = plt.get_cmap('viridis')
    return {n: LABEL_COLORS.get(n, cmap(i / max(1, len(names) - 1))) for i, n in enumerate(names)}


# =====================================================================
# 4. 描画
# =====================================================================
def plot_reference(Z, labels, groups, xlim, ylim, out_path, title):
    fig, ax = plt.subplots(figsize=(8, 7), dpi=200)
    for g in groups:
        m = labels == g
        ax.scatter(Z[m, 0], Z[m, 1], s=2, alpha=0.4, c=[LABEL_COLORS.get(g, '#888888')], label=g)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel('Z1')
    ax.set_ylabel('Z2')
    ax.set_title(title, fontweight='bold')
    ax.legend(markerscale=5)
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_continuous(Z, values, names, xlim, ylim, out_path, title):
    fig, axes = plt.subplots(1, len(names), figsize=(7 * len(names), 6), dpi=200)
    for ax, val, name in zip(np.atleast_1d(axes), values.T, names):
        vmin, vmax = np.percentile(val, [1, 99])
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=val, s=2, alpha=0.5, cmap='viridis', vmin=vmin, vmax=vmax)
        fig.colorbar(sc, ax=ax, label=name)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(f'{title}: {name}', fontweight='bold')
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def _kde_contour(ax, Z, xlim, ylim, color, max_n=3000, seed=0):
    if len(Z) < 10:
        return
    rng = np.random.default_rng(seed)
    if len(Z) > max_n:
        Z = Z[rng.choice(len(Z), max_n, replace=False)]
    kde = gaussian_kde(Z.T)
    xx, yy = np.meshgrid(np.linspace(*xlim, 150), np.linspace(*ylim, 150))
    dens = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    # 密度の高い方から 25 / 50 / 75 / 90 % の細胞を含む等高線
    sorted_d = np.sort(kde(Z.T))[::-1]
    levels = sorted(set(float(sorted_d[int(q * (len(sorted_d) - 1))]) for q in (0.9, 0.75, 0.5, 0.25)))
    if len(levels) >= 2:
        ax.contour(xx, yy, dens, levels=levels, colors=[color], linewidths=1.2)


def plot_projection_grid(Z_ref, lab_ref, ref_groups, proj, names, xlim, ylim, out_path):
    """参照地図を背景 (表現型ごとに淡く色付け) にして、サンプルごとの散布図と KDE 等高線を固定軸で並べる"""
    n = len(names)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.5 * ncol, 5 * nrow), dpi=200, squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        for g in ref_groups:
            m = lab_ref == g
            ax.scatter(Z_ref[m, 0], Z_ref[m, 1], s=1, alpha=0.08, c=[LABEL_COLORS.get(g, '#bbbbbb')])
        Z = proj[name]['Z']
        ood = proj[name]['ood']
        ax.scatter(Z[~ood, 0], Z[~ood, 1], s=2, alpha=0.35, c='black')
        ax.scatter(Z[ood, 0], Z[ood, 1], s=4, alpha=0.6, c='red', marker='x')
        _kde_contour(ax, Z[~ood], xlim, ylim, color='darkorange')
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(f'{name}  (n={len(Z)}, out_of_range {ood.mean():.1%})', fontsize=11, fontweight='bold')
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_trajectory(Z_ref, lab_ref, ref_groups, centroids, names, xlim, ylim, out_path):
    fig, ax = plt.subplots(figsize=(8, 7), dpi=200)
    for g in ref_groups:
        m = lab_ref == g
        ax.scatter(Z_ref[m, 0], Z_ref[m, 1], s=1, alpha=0.15, c=[LABEL_COLORS.get(g, '#bbbbbb')], label=f'ref {g}')
    C = np.array([centroids[n] for n in names])
    ax.plot(C[:, 0], C[:, 1], '-', c='black', lw=1.5, zorder=3)
    sc = ax.scatter(C[:, 0], C[:, 1], c=np.arange(len(names)), cmap='viridis', s=80, zorder=4, edgecolor='k')
    for (x, y), n in zip(C, names):
        ax.annotate(n, (x, y), textcoords='offset points', xytext=(6, 6), fontsize=10)
    fig.colorbar(sc, ax=ax, label='sample order')
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title('Centroid trajectory on the fixed reference map', fontweight='bold')
    ax.legend(markerscale=6, loc='best')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_region_fractions(frac_df, out_path):
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(frac_df)), 5), dpi=200)
    bottom = np.zeros(len(frac_df))
    for col in frac_df.columns:
        color = LABEL_COLORS.get(col, 'red' if col == 'out_of_range' else '#888888')
        ax.bar(frac_df.index, frac_df[col].values, bottom=bottom, color=color, label=col, edgecolor='k', lw=0.5)
        bottom += frac_df[col].values
    ax.set_ylabel('fraction of cells')
    ax.set_ylim(0, 1)
    ax.set_title('Reference region occupancy per sample', fontweight='bold')
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
    plt.xticks(rotation=45, ha='right')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


# =====================================================================
# 5. 地図の読み込み
# =====================================================================
def load_reference_map(path, device):
    # 数値・文字列・テンソルだけで保存しているので weights_only=True で安全に読み込める
    bundle = torch.load(path, map_location=device, weights_only=True)
    transform = ReferenceTransform(n_spec=bundle['n_spec'])
    encoder = ParametricUMAPEncoder(transform, n_components=2, hidden=tuple(bundle['hidden']))
    encoder.load_state_dict(bundle['state_dict'])
    encoder.to(device).eval()
    gate = FixedGate.from_state(bundle['gate'])
    return bundle, encoder, gate


# =====================================================================
# 6. fit: 参照地図の学習
# =====================================================================
def run_fit(args, device):
    groups = args.groups or ['M0', 'M1', 'M2']
    print("=" * 60 + "\nStep 1: 参照データの読み込み・固定ゲート\n" + "=" * 60)
    if args.smoke_test:
        df, spec_cols = make_synthetic_dataset(seed=args.seed)
        root = os.path.join(RESULTS_DIR, '_smoke_test', 'ReferenceMap')
    else:
        date_str = EXPERIMENTS.get(args.experiment, args.experiment)
        root = os.path.join(RESULTS_DIR, date_str, 'ReferenceMap')
        df, spec_cols = load_dataset(args.experiment, args.rack, groups, os.path.join(root, '_temp'))
    os.makedirs(root, exist_ok=True)

    gate = FixedGate(maha_threshold_sq=args.gate_threshold, seed=args.seed).fit(df)
    df = gate.apply(df)
    df = clean_dataset(df, spec_cols)
    groups = [g for g in groups if (df['label'] == g).any()]
    df = balance_groups(df, args.seed)

    X_raw = raw_matrix(df, spec_cols)
    labels = df['label'].values   # 事後の色付け・評価専用 (学習には使わない)
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=args.test_size,
                                      stratify=labels, random_state=args.seed)
    X_tr = torch.as_tensor(X_raw[idx_tr], device=device)
    X_te = torch.as_tensor(X_raw[idx_te], device=device)
    X_all = torch.as_tensor(X_raw, device=device)
    # ラベルの代わりのダミー。alpha = beta = 0 なので損失には使われない
    y_dummy = torch.zeros(len(idx_tr), dtype=torch.long, device=device)

    a, b = find_ab_params(1.0, args.min_dist)
    summary = []
    for w in args.morph_weights:
        tag = f'morph_w{w:g}'
        out_dir = os.path.join(root, tag)
        os.makedirs(out_dir, exist_ok=True)
        print("=" * 60 + f"\nStep 2: 地図の学習 [{tag}]\n" + "=" * 60)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        transform = ReferenceTransform(n_spec=len(spec_cols)).to(device)
        transform.fit(X_tr, morph_weight_scale=w)
        print(f"  グラフの重み: w_v={transform.v_graph_weight.item():.3f}, "
              f"w_m={transform.morph_graph_weight.item():.3f}")
        G_tr = transform.graph_features(X_tr).cpu().numpy()
        G_te = transform.graph_features(X_te).cpu().numpy()
        head, tail, weight = build_fuzzy_graph(G_tr, args.n_neighbors, 'euclidean', args.seed)

        encoder = ParametricUMAPEncoder(transform, n_components=2).to(device)
        loss_fn = OrthoContrastiveUMAPLoss(a, b, alpha=0.0, beta=0.0,
                                           negative_sample_rate=args.negative_sample_rate)
        history = train_model(encoder, loss_fn, X_tr, y_dummy, head, tail, weight,
                              epochs=args.epochs, edge_batch=args.edge_batch, lr=args.lr,
                              steps_per_epoch=args.steps_per_epoch, log_every=20)

        Z_all = embed(encoder, X_all)
        Z_tr, Z_te = Z_all[idx_tr], Z_all[idx_te]
        xlim, ylim = fixed_limits(Z_all)

        # --- 事後の評価 (ラベルはここで初めて使う) ---
        knn = KNeighborsClassifier(n_neighbors=REGION_K).fit(Z_tr, labels[idx_tr])
        bacc = balanced_accuracy_score(labels[idx_te], knn.predict(Z_te))
        sil = silhouette_score(Z_te, labels[idx_te])
        morph_te = transform.morph_features(X_te).cpu().numpy()
        corr = pearson_matrix(Z_te, morph_te)

        # --- 比較対象: 同じグラフ特徴量の通常の UMAP (ラベルなし) ---
        base = {}
        if not args.no_baseline:
            import umap
            reducer = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=args.min_dist,
                                random_state=args.seed)
            B_tr = reducer.fit_transform(G_tr)
            B_te = reducer.transform(G_te)
            kb = KNeighborsClassifier(n_neighbors=REGION_K).fit(B_tr, labels[idx_tr])
            base = {'baseline_knn_bacc': float(balanced_accuracy_score(labels[idx_te], kb.predict(B_te))),
                    'baseline_silhouette': float(silhouette_score(B_te, labels[idx_te]))}
            bl_lim = fixed_limits(np.vstack([B_tr, B_te]))
            plot_reference(np.vstack([B_tr, B_te]), np.concatenate([labels[idx_tr], labels[idx_te]]),
                           groups, *bl_lim, os.path.join(out_dir, 'baseline_umap_labels.png'),
                           f'Standard UMAP (same graph features, {tag})')

        # --- 範囲外の検出の閾値: 参照 test 細胞の、参照 train への k 近傍距離の 99 パーセンタイル ---
        nn = NearestNeighbors(n_neighbors=OOD_K).fit(G_tr)
        ood_thr = float(np.percentile(mean_knn_distance(nn, G_te, OOD_K), OOD_PERCENTILE))

        rec = {'morph_weight': w, 'knn_bacc': float(bacc), 'silhouette': float(sil),
               'abs_corr_Z_logSSC': np.abs(corr[:, 0]).round(3).tolist(),
               'abs_corr_Z_logFSC': np.abs(corr[:, 1]).round(3).tolist(),
               'ood_threshold': ood_thr, 'final_umap_loss': float(history['umap'].iloc[-1]), **base}
        summary.append(rec)
        print(f"  [事後評価] kNN bacc={bacc:.3f}, silhouette={sil:.3f}, "
              f"|corr(Z, logSSC)|={rec['abs_corr_Z_logSSC']}, |corr(Z, logFSC)|={rec['abs_corr_Z_logFSC']}")
        if base:
            print(f"  [比較: 通常の UMAP] kNN bacc={base['baseline_knn_bacc']:.3f}, "
                  f"silhouette={base['baseline_silhouette']:.3f}")

        # --- 図 ---
        apply_publication_style()
        plot_reference(Z_all, labels, groups, xlim, ylim, os.path.join(out_dir, 'reference_labels.png'),
                       f'Reference map ({tag}) — colored post hoc')
        ls = transform.log_scalars(X_all).cpu().numpy()
        plot_continuous(Z_all, ls, ['log1p(r)', 'log1p(SSC-A)', 'log1p(FSC-A)'], xlim, ylim,
                        os.path.join(out_dir, 'reference_scalars.png'), tag)
        history.to_csv(os.path.join(out_dir, 'loss_history.csv'), index=False)

        # --- 保存 (数値・文字列・テンソルのみ) ---
        bundle = {
            'state_dict': encoder.state_dict(),
            'n_spec': len(spec_cols), 'spec_cols': list(spec_cols), 'hidden': [256, 256, 128],
            'gate': gate.state(),
            'ref_Z': torch.as_tensor(Z_all), 'ref_labels': [str(l) for l in labels],
            'ref_groups': list(groups),
            'ref_graph_train': torch.as_tensor(G_tr), 'ood_threshold': ood_thr, 'ood_k': OOD_K,
            'xlim': xlim, 'ylim': ylim, 'a': float(a), 'b': float(b),
            'morph_weight': float(w), 'reference_experiment': str(args.experiment),
            'args': {k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v))
                     for k, v in vars(args).items() if k != 'func'},
        }
        model_path = os.path.join(out_dir, 'reference_map.pt')
        torch.save(bundle, model_path)

        # --- 保存した地図を読み直して、同じ座標が再現されるかを確認 ---
        _, enc2, _ = load_reference_map(model_path, device)
        max_diff = float(np.abs(embed(enc2, X_all) - Z_all).max())
        print(f"  保存 → 読み込みの再現性チェック: 最大誤差 {max_diff:.2e}")
        assert max_diff < 1e-4, "保存した地図から同じ座標が再現できません"
        print(f"  地図を保存: {model_path}")

    pd.DataFrame(summary).to_csv(os.path.join(root, 'summary.csv'), index=False)
    with open(os.path.join(root, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("=" * 60 + "\n形態の重みごとの比較\n" + "=" * 60)
    print(pd.DataFrame(summary)[['morph_weight', 'knn_bacc', 'silhouette'] +
                                (['baseline_knn_bacc', 'baseline_silhouette'] if not args.no_baseline else [])
                                ].to_string(index=False))


# =====================================================================
# 7. project: 固定座標への投影
# =====================================================================
def run_project(args, device):
    bundle, encoder, gate = load_reference_map(args.model, device)
    spec_cols = bundle['spec_cols']
    xlim, ylim = bundle['xlim'], bundle['ylim']
    Z_ref = bundle['ref_Z'].cpu().numpy()
    lab_ref = np.array(bundle['ref_labels'])
    ref_groups = bundle['ref_groups']
    print(f"地図: {args.model} (形態の重み {bundle['morph_weight']:g}, 参照 {bundle['reference_experiment']})")

    print("=" * 60 + "\nStep 1: サンプルの読み込み・固定ゲート (fit し直さない)\n" + "=" * 60)
    if args.smoke_test:
        df, cols = make_synthetic_dataset(n_per_class=800, seed=args.seed + 1)
        tag = '_smoke_test'
    else:
        df, cols = load_dataset(args.experiment, args.rack, args.samples,
                                os.path.join(os.path.dirname(args.model), '_temp'))
        tag = EXPERIMENTS.get(args.experiment, args.experiment)
    missing = [c for c in spec_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"参照地図のスペクトル列がデータにありません: {missing}")
    df = gate.apply(df)
    df = clean_dataset(df, spec_cols)

    samples = list(pd.unique(df['label'])) if args.smoke_test else [s for s in args.samples if (df['label'] == s).any()]
    display = dict(zip(samples, args.sample_labels)) if args.sample_labels else {s: s for s in samples}
    names = [display[s] for s in samples]

    out_dir = args.out_dir or os.path.join(os.path.dirname(args.model), 'projections', tag)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60 + "\nStep 2: 凍結した地図への投影\n" + "=" * 60)
    X = torch.as_tensor(raw_matrix(df, spec_cols), device=device)
    Z = embed(encoder, X)
    G = encoder.transform.graph_features(X).cpu().numpy()
    nn = NearestNeighbors(n_neighbors=bundle['ood_k']).fit(bundle['ref_graph_train'].cpu().numpy())
    knn_dist = mean_knn_distance(nn, G, bundle['ood_k'])
    ood = knn_dist > bundle['ood_threshold']
    region_clf = KNeighborsClassifier(n_neighbors=REGION_K).fit(Z_ref, lab_ref)
    region = region_clf.predict(Z)

    proj, centroids, frac_rows = {}, {}, {}
    for s, n in zip(samples, names):
        m = (df['label'] == s).values
        proj[n] = {'Z': Z[m], 'ood': ood[m]}
        centroids[n] = Z[m][~ood[m]].mean(axis=0) if (~ood[m]).any() else Z[m].mean(axis=0)
        row = {g: float(((region[m] == g) & ~ood[m]).mean()) for g in ref_groups}
        row['out_of_range'] = float(ood[m].mean())
        frac_rows[n] = row
        print(f"  {n}: n={m.sum()}, out_of_range={ood[m].mean():.1%}, "
              + ", ".join(f"{g}={row[g]:.1%}" for g in ref_groups))
    frac_df = pd.DataFrame(frac_rows).T[ref_groups + ['out_of_range']]

    # 分布間の距離 (サンプル同士と、参照の各表現型との距離)
    dist_sets = {**{n: proj[n]['Z'][~proj[n]['ood']] for n in names},
                 **{f'ref_{g}': Z_ref[lab_ref == g] for g in ref_groups}}
    keys = list(dist_sets)
    too_small = [k for k, v in dist_sets.items() if len(v) < 10]
    if too_small:
        print(f"  ⚠ 範囲内の細胞が 10 個未満のため、分布間の距離を NaN にします: {too_small}")
    W = pd.DataFrame([[np.nan if (i in too_small or j in too_small)
                       else sliced_wasserstein(dist_sets[i], dist_sets[j], seed=args.seed) for j in keys]
                      for i in keys], index=keys, columns=keys)

    print("=" * 60 + "\nStep 3: 出力\n" + "=" * 60)
    apply_publication_style()
    plot_projection_grid(Z_ref, lab_ref, ref_groups, proj, names, xlim, ylim,
                         os.path.join(out_dir, 'projection_grid.png'))
    plot_trajectory(Z_ref, lab_ref, ref_groups, centroids, names, xlim, ylim,
                    os.path.join(out_dir, 'centroid_trajectory.png'))
    plot_region_fractions(frac_df, os.path.join(out_dir, 'region_fractions.png'))
    frac_df.to_csv(os.path.join(out_dir, 'region_fractions.csv'))
    W.to_csv(os.path.join(out_dir, 'sliced_wasserstein.csv'))
    pd.DataFrame({n: c for n, c in centroids.items()}, index=['Z1', 'Z2']).T.to_csv(
        os.path.join(out_dir, 'centroids.csv'))
    out = df[[SSC_COL, FSC_COL]].copy()
    out['sample'] = [display[s] for s in df['label']]
    out['Z1'], out['Z2'] = Z[:, 0], Z[:, 1]
    out['knn_dist_to_reference'] = knn_dist
    out['out_of_range'] = ood
    out['region'] = region
    out.to_csv(os.path.join(out_dir, 'projected_cells.csv'), index=False)
    print("\n  分布間の距離 (Sliced Wasserstein):\n" + W.round(3).to_string())
    print(f"  出力先: {out_dir}")


# =====================================================================
# CLI
# =====================================================================
def main():
    p = argparse.ArgumentParser(description='ラベルなしの参照地図と時系列サンプルの投影')
    sub = p.add_subparsers(dest='cmd', required=True)

    def common(sp):
        sp.add_argument('--experiment', type=str, default=None)
        sp.add_argument('--rack', type=str, default=None)
        sp.add_argument('--smoke-test', action='store_true', help='合成データで動作確認')
        sp.add_argument('--seed', type=int, default=42)
        sp.add_argument('--device', type=str, default='auto')

    f = sub.add_parser('fit', help='参照地図を学習して保存する')
    common(f)
    f.add_argument('--groups', type=str, nargs='+', default=None, help='参照に使うグループ (既定: M0 M1 M2)')
    f.add_argument('--morph-weights', type=float, nargs='+', default=[0.0, 0.5, 1.0, 2.0],
                   help='形態の重みの倍率 (自動値に掛ける。0 なら形態をグラフから除外)')
    f.add_argument('--gate-threshold', type=float, default=0.5, help='GMM ゲートのマハラノビス距離^2 の閾値')
    f.add_argument('--test-size', type=float, default=0.2)
    f.add_argument('--n-neighbors', type=int, default=30)
    f.add_argument('--min-dist', type=float, default=0.1)
    f.add_argument('--negative-sample-rate', type=int, default=5)
    f.add_argument('--epochs', type=int, default=100)
    f.add_argument('--steps-per-epoch', type=int, default=50)
    f.add_argument('--edge-batch', type=int, default=4096)
    f.add_argument('--lr', type=float, default=1e-3)
    f.add_argument('--no-baseline', action='store_true', help='通常の UMAP との比較を省略する')

    pr = sub.add_parser('project', help='保存した地図にサンプルを投影する (学習しない)')
    common(pr)
    pr.add_argument('--model', type=str, required=True, help='fit で保存した reference_map.pt')
    pr.add_argument('--samples', type=str, nargs='+', default=None,
                    help='ラック内のサンプルフォルダ名 (時間順に並べる)')
    pr.add_argument('--sample-labels', type=str, nargs='+', default=None, help='表示名 (例: 0h 3h 6h)')
    pr.add_argument('--out-dir', type=str, default=None)

    args = p.parse_args()
    if not args.smoke_test and not (args.experiment and args.rack):
        raise SystemExit('--experiment と --rack を指定してください (または --smoke-test)')
    if args.cmd == 'project' and not args.smoke_test and not args.samples:
        raise SystemExit('--samples を指定してください')
    if args.cmd == 'project' and args.sample_labels and args.samples and len(args.sample_labels) != len(args.samples):
        raise SystemExit('--sample-labels の数は --samples と同じにしてください')

    device = torch.device(args.device if args.device != 'auto'
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Device: {device}")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    run_fit(args, device) if args.cmd == 'fit' else run_project(args, device)


if __name__ == '__main__':
    main()
