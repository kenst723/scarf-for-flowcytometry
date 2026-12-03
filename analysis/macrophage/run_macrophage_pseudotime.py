"""
マクロファージ自家蛍光 Diffusion Pseudotime 解析

既存の UMAP 解析結果 CSV を読み込み、Diffusion Map を計算して
M0 → M2 分化軸を Pseudotime として定量化する。

方法:
    1. 特徴量空間で k-NN グラフを構築
    2. Gaussian kernel で遷移確率行列を構築
    3. 拡散距離の固有値分解 (Diffusion Map)
    4. Root 細胞 (M0 最密領域) から Diffusion Pseudotime を計算
    5. UMAP 上に Pseudotime をオーバーレイ表示

出力:
    - macrophage_dpt_on_umap.png        : UMAP + Pseudotime カラーマップ
    - macrophage_dpt_histogram.png       : M0/M2 ラベル別 Pseudotime 分布
    - macrophage_dpt_violin.png          : M0/M2 バイオリンプロット
    - macrophage_dpt_diffmap.png         : Diffusion Component 1 vs 2
    - macrophage_dpt_diffmap_labeled.png : Diffusion Component (M0/M2 着色)
    - macrophage_dpt_statistics.txt      : 統計検定結果
    - macrophage_combined_with_dpt.csv   : Pseudotime 付き CSV

Usage:
    python analysis/macrophage/run_macrophage_pseudotime.py
"""

import os
import sys
import argparse

# プロジェクトルートを path に追加
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm
from sklearn.preprocessing import StandardScaler
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.stats import mannwhitneyu, ks_2samp

# GPU NearestNeighbors チェック
try:
    from cuml.neighbors import NearestNeighbors as cuNN
    HAS_CUML = True
except ImportError:
    from sklearn.neighbors import NearestNeighbors as skNN
    HAS_CUML = False

from config import (
    COFACTOR, EXPERIMENTS, RESULTS_DIR, apply_publication_style,
)


# =====================================================================
# 定数
# =====================================================================
LABEL_COLORS = {
    'M0': '#2196F3',   # blue
    'M2': '#FF5722',   # orange-red
}


# =====================================================================
# Diffusion Map 計算
# =====================================================================
def compute_diffusion_map(X, n_neighbors=30, n_components=10, alpha=1.0):
    """
    特徴量行列から Diffusion Map を計算する (ベクトル化版)。

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        前処理済み特徴量行列
    n_neighbors : int
        k-NN の k
    n_components : int
        保持する拡散成分数
    alpha : float
        密度正規化パラメータ (1.0 = 標準的な密度正規化)

    Returns
    -------
    diffusion_coords : np.ndarray, shape (n_samples, n_components)
        拡散座標
    eigenvalues : np.ndarray
        固有値
    transition_matrix : scipy.sparse.csr_matrix
        遷移確率行列
    """
    n_samples = X.shape[0]

    # Step 1: k-NN グラフ構築
    if HAS_CUML:
        print(f"  Computing {n_neighbors}-NN graph for {n_samples} cells (GPU cuML) ...")
        nn = cuNN(n_neighbors=n_neighbors, metric='euclidean')
    else:
        print(f"  Computing {n_neighbors}-NN graph for {n_samples} cells (CPU sklearn) ...")
        nn = skNN(n_neighbors=n_neighbors, metric='euclidean', n_jobs=-1)
    nn.fit(X)
    distances, indices = nn.kneighbors(X)
    # cuML returns cupy arrays; convert to numpy
    if HAS_CUML:
        import cupy as cp
        if hasattr(distances, 'get'):
            distances = distances.get()
        if hasattr(indices, 'get'):
            indices = indices.get()

    # Step 2: Adaptive Gaussian kernel (ベクトル化)
    # 各細胞の局所スケール = k番目の近傍までの距離
    sigma = distances[:, -1].copy()  # shape (n_samples,)
    sigma[sigma == 0] = 1e-10  # ゼロ除算防止

    print("  Building kernel matrix (vectorized) ...")
    # rows: 各細胞のインデックスを k 回繰り返す
    rows = np.repeat(np.arange(n_samples), n_neighbors)
    # cols: indices をフラットにする
    cols = indices.ravel()
    # distances もフラット化
    dists_flat = distances.ravel()

    # Adaptive kernel: K(i,j) = exp(-d^2 / (sigma_i * sigma_j))
    sigma_i = sigma[rows]
    sigma_j = sigma[cols]
    vals = np.exp(-(dists_flat ** 2) / (sigma_i * sigma_j))

    K = csr_matrix((vals, (rows, cols)), shape=(n_samples, n_samples))
    # 対称化
    K = (K + K.T) / 2.0

    # Step 3: 密度正規化 (alpha normalization)
    if alpha > 0:
        print(f"  Density normalization (alpha={alpha}) ...")
        q = np.array(K.sum(axis=1)).flatten()
        q[q == 0] = 1e-10
        q_alpha = q ** alpha
        D_inv = csr_matrix(
            (1.0 / q_alpha, (np.arange(n_samples), np.arange(n_samples))),
            shape=(n_samples, n_samples)
        )
        K = D_inv @ K @ D_inv

    # Step 4: 行和正規化 → 遷移確率行列 T
    print("  Computing transition matrix ...")
    row_sums = np.array(K.sum(axis=1)).flatten()
    row_sums[row_sums == 0] = 1e-10
    D_inv = csr_matrix(
        (1.0 / row_sums, (np.arange(n_samples), np.arange(n_samples))),
        shape=(n_samples, n_samples)
    )
    T = D_inv @ K

    # Step 5: 固有値分解
    print(f"  Eigendecomposition (n_components={n_components}) ...")
    n_eig = n_components + 1  # 最初の固有値 (≈1) は除外
    eigenvalues, eigenvectors = eigsh(T, k=n_eig, which='LM')

    # 降順にソート
    sort_idx = np.argsort(-eigenvalues)
    eigenvalues = eigenvalues[sort_idx]
    eigenvectors = eigenvectors[:, sort_idx]

    # 最初の成分 (定常分布, ≈1) を除外
    eigenvalues = eigenvalues[1:]
    eigenvectors = eigenvectors[:, 1:]

    # 拡散座標 = 固有ベクトル * 固有値
    diffusion_coords = eigenvectors * eigenvalues[np.newaxis, :]

    print(f"  Top eigenvalues: {eigenvalues[:5]}")

    return diffusion_coords, eigenvalues, T


# =====================================================================
# Diffusion Pseudotime 計算
# =====================================================================
def compute_dpt(diffusion_coords, eigenvalues, root_idx):
    """
    Root 細胞からの Diffusion Pseudotime を計算する。

    DPT(i, root) = sqrt( sum_k (lambda_k^2 * (psi_k(i) - psi_k(root))^2) )

    Parameters
    ----------
    diffusion_coords : np.ndarray, shape (n_samples, n_components)
    eigenvalues : np.ndarray
    root_idx : int
        Root 細胞のインデックス

    Returns
    -------
    dpt : np.ndarray, shape (n_samples,)
        Pseudotime 値
    """
    # 各成分の差
    diff = diffusion_coords - diffusion_coords[root_idx, :]
    # 固有値で重み付け
    weighted_diff = diff * eigenvalues[np.newaxis, :]
    # L2 距離
    dpt = np.sqrt(np.sum(weighted_diff ** 2, axis=1))

    return dpt


def find_root_cell(umap_coords, labels, root_label='M0'):
    """
    指定ラベルの細胞群のうち、UMAP 空間での密度が最も高い点を root とする。
    (M0 集団の中心的な細胞 = 最も典型的な M0 細胞)

    Parameters
    ----------
    umap_coords : np.ndarray, shape (n_samples, 2)
    labels : np.ndarray
    root_label : str

    Returns
    -------
    root_idx : int
        全サンプル中での root 細胞のインデックス
    """
    mask = labels == root_label
    idx_in_full = np.where(mask)[0]
    coords_subset = umap_coords[mask]

    # k-NN 密度推定 (k=30)
    k = min(30, len(coords_subset) - 1)
    if HAS_CUML:
        nn = cuNN(n_neighbors=k, metric='euclidean')
    else:
        nn = skNN(n_neighbors=k, metric='euclidean')
    nn.fit(coords_subset)
    distances, _ = nn.kneighbors(coords_subset)
    if HAS_CUML and hasattr(distances, 'get'):
        distances = distances.get()
    # 平均距離が小さい = 密度が高い
    mean_dist = distances.mean(axis=1)
    densest_local_idx = np.argmin(mean_dist)

    root_idx = idx_in_full[densest_local_idx]
    print(f"  Root cell: index={root_idx} (label={root_label}, "
          f"UMAP=({umap_coords[root_idx, 0]:.2f}, {umap_coords[root_idx, 1]:.2f}))")

    return root_idx


# =====================================================================
# プロット関数群
# =====================================================================
def plot_dpt_on_umap(umap_coords, dpt, root_idx, output_path, title=None):
    """UMAP 上に Pseudotime をカラーマップで表示"""
    apply_publication_style()
    fig = plt.figure(figsize=(9, 7), dpi=200)
    ax = fig.add_axes([0.1, 0.1, 0.72, 0.8])

    # Pseudotime でソート (低い値が下に来ないように)
    sort_idx = np.argsort(dpt)
    sc = ax.scatter(
        umap_coords[sort_idx, 0], umap_coords[sort_idx, 1],
        c=dpt[sort_idx], cmap='viridis', s=2, alpha=0.5,
        vmin=np.percentile(dpt, 1), vmax=np.percentile(dpt, 99)
    )

    # Root 細胞をマーク
    ax.scatter(
        umap_coords[root_idx, 0], umap_coords[root_idx, 1],
        c='red', s=120, marker='*', edgecolors='black', linewidths=0.8,
        zorder=10, label='Root (M0)'
    )

    x_margin = (umap_coords[:, 0].max() - umap_coords[:, 0].min()) * 0.05
    y_margin = (umap_coords[:, 1].max() - umap_coords[:, 1].min()) * 0.05
    ax.set_xlim(umap_coords[:, 0].min() - x_margin, umap_coords[:, 0].max() + x_margin)
    ax.set_ylim(umap_coords[:, 1].min() - y_margin, umap_coords[:, 1].max() + y_margin)
    ax.set_xlabel('UMAP 1', fontsize=11)
    ax.set_ylabel('UMAP 2', fontsize=11)
    if title is None:
        title = 'Diffusion Pseudotime on UMAP'
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='best')

    cax = fig.add_axes([0.84, 0.1, 0.03, 0.8])
    fig.colorbar(sc, cax=cax, label='Pseudotime')

    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_dpt_histogram(dpt, labels, groups, output_path):
    """M0/M2 ラベル別 Pseudotime ヒストグラム"""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)

    for grp in groups:
        mask = labels == grp
        color = LABEL_COLORS.get(grp, '#888888')
        ax.hist(
            dpt[mask], bins=80, density=True, alpha=0.5,
            color=color, label=grp, edgecolor='none'
        )

    ax.set_xlabel('Diffusion Pseudotime', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Pseudotime Distribution by Group', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_dpt_violin(dpt, labels, groups, output_path):
    """M0/M2 バイオリンプロット"""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(5, 6), dpi=200)

    data = [dpt[labels == grp] for grp in groups]
    positions = np.arange(len(groups))

    parts = ax.violinplot(data, positions=positions, showmeans=True,
                          showmedians=True, showextrema=False)

    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(LABEL_COLORS.get(groups[i], '#888888'))
        pc.set_alpha(0.7)

    parts['cmeans'].set_color('black')
    parts['cmedians'].set_color('black')
    parts['cmedians'].set_linestyle('--')

    # 個別データ点をジッター付きでオーバーレイ (サブサンプル)
    for i, grp in enumerate(groups):
        grp_dpt = dpt[labels == grp]
        n_show = min(500, len(grp_dpt))
        if n_show < len(grp_dpt):
            show_idx = np.random.choice(len(grp_dpt), n_show, replace=False)
            grp_dpt = grp_dpt[show_idx]
        jitter = np.random.normal(0, 0.04, size=len(grp_dpt))
        ax.scatter(
            positions[i] + jitter, grp_dpt,
            c=LABEL_COLORS.get(grp, '#888888'), s=1, alpha=0.15,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(groups, fontsize=12)
    ax.set_ylabel('Diffusion Pseudotime', fontsize=12)
    ax.set_title('Pseudotime by Group', fontsize=13, fontweight='bold')

    # 統計検定結果をプロット上に表示
    stat_u, p_u = mannwhitneyu(
        dpt[labels == groups[0]], dpt[labels == groups[1]], alternative='two-sided'
    )
    p_text = f'p = {p_u:.2e}' if p_u < 0.001 else f'p = {p_u:.4f}'
    # ブラケット描画
    y_max = max(d.max() for d in data) * 1.05
    ax.plot([0, 0, 1, 1], [y_max, y_max * 1.02, y_max * 1.02, y_max],
            lw=1, c='black')
    ax.text(0.5, y_max * 1.03, f'Mann-Whitney U\n{p_text}',
            ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_diffusion_map(dc, labels, groups, root_idx, output_path_plain,
                       output_path_labeled, output_path_dpt=None, dpt=None):
    """Diffusion Component 1 vs 2 プロット"""
    apply_publication_style()

    # --- Plain (全体灰色) ---
    fig1 = plt.figure(figsize=(8, 7), dpi=200)
    ax1 = fig1.add_axes([0.1, 0.1, 0.75, 0.8])
    ax1.scatter(dc[:, 0], dc[:, 1], c='#808080', s=2, alpha=0.4)
    ax1.scatter(dc[root_idx, 0], dc[root_idx, 1],
                c='red', s=120, marker='*', edgecolors='black',
                linewidths=0.8, zorder=10, label='Root (M0)')
    ax1.set_xlabel('Diffusion Component 1', fontsize=11)
    ax1.set_ylabel('Diffusion Component 2', fontsize=11)
    ax1.set_title('Diffusion Map', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    fig1.savefig(output_path_plain, bbox_inches='tight')
    plt.close(fig1)
    print(f"  Saved: {output_path_plain}")

    # --- Labeled (M0/M2 色分け) ---
    fig2 = plt.figure(figsize=(8, 7), dpi=200)
    ax2 = fig2.add_axes([0.1, 0.1, 0.75, 0.8])
    for grp in groups:
        mask = labels == grp
        ax2.scatter(dc[mask, 0], dc[mask, 1],
                    c=LABEL_COLORS.get(grp, '#888888'), s=2, alpha=0.4, label=grp)
    ax2.scatter(dc[root_idx, 0], dc[root_idx, 1],
                c='red', s=120, marker='*', edgecolors='black',
                linewidths=0.8, zorder=10)
    ax2.set_xlabel('Diffusion Component 1', fontsize=11)
    ax2.set_ylabel('Diffusion Component 2', fontsize=11)
    ax2.set_title('Diffusion Map (M0 / M2)', fontsize=13, fontweight='bold')
    ax2.legend(markerscale=5, fontsize=11)
    fig2.savefig(output_path_labeled, bbox_inches='tight')
    plt.close(fig2)
    print(f"  Saved: {output_path_labeled}")

    # --- DPT colored diffusion map ---
    if output_path_dpt is not None and dpt is not None:
        fig3 = plt.figure(figsize=(9, 7), dpi=200)
        ax3 = fig3.add_axes([0.1, 0.1, 0.72, 0.8])
        sort_idx = np.argsort(dpt)
        sc3 = ax3.scatter(
            dc[sort_idx, 0], dc[sort_idx, 1],
            c=dpt[sort_idx], cmap='viridis', s=2, alpha=0.5,
            vmin=np.percentile(dpt, 1), vmax=np.percentile(dpt, 99)
        )
        ax3.scatter(dc[root_idx, 0], dc[root_idx, 1],
                    c='red', s=120, marker='*', edgecolors='black',
                    linewidths=0.8, zorder=10, label='Root')
        ax3.set_xlabel('Diffusion Component 1', fontsize=11)
        ax3.set_ylabel('Diffusion Component 2', fontsize=11)
        ax3.set_title('Diffusion Map (colored by Pseudotime)',
                       fontsize=13, fontweight='bold')
        ax3.legend(fontsize=10)
        cax3 = fig3.add_axes([0.84, 0.1, 0.03, 0.8])
        fig3.colorbar(sc3, cax=cax3, label='Pseudotime')
        fig3.savefig(output_path_dpt, bbox_inches='tight')
        plt.close(fig3)
        print(f"  Saved: {output_path_dpt}")


def plot_dpt_per_group_umap(umap_coords, dpt, labels, groups, root_idx,
                            results_dir):
    """各グループを個別にハイライトして Pseudotime で色付け"""
    apply_publication_style()

    vmin = np.percentile(dpt, 1)
    vmax = np.percentile(dpt, 99)

    for grp in groups:
        fig = plt.figure(figsize=(9, 7), dpi=200)
        ax = fig.add_axes([0.1, 0.1, 0.72, 0.8])

        # 背景: 全データを薄いグレー
        ax.scatter(umap_coords[:, 0], umap_coords[:, 1],
                   c='#E0E0E0', s=2, alpha=0.3)

        # 前景: ターゲットグループのみ pseudotime カラー
        mask = labels == grp
        if mask.any():
            grp_dpt = dpt[mask]
            sort_idx = np.argsort(grp_dpt)
            grp_umap = umap_coords[mask]
            sc = ax.scatter(
                grp_umap[sort_idx, 0], grp_umap[sort_idx, 1],
                c=grp_dpt[sort_idx], cmap='viridis', s=2, alpha=0.6,
                vmin=vmin, vmax=vmax
            )

        # Root マーク
        ax.scatter(umap_coords[root_idx, 0], umap_coords[root_idx, 1],
                   c='red', s=120, marker='*', edgecolors='black',
                   linewidths=0.8, zorder=10)

        x_margin = (umap_coords[:, 0].max() - umap_coords[:, 0].min()) * 0.05
        y_margin = (umap_coords[:, 1].max() - umap_coords[:, 1].min()) * 0.05
        ax.set_xlim(umap_coords[:, 0].min() - x_margin,
                    umap_coords[:, 0].max() + x_margin)
        ax.set_ylim(umap_coords[:, 1].min() - y_margin,
                    umap_coords[:, 1].max() + y_margin)
        ax.set_xlabel('UMAP 1', fontsize=11)
        ax.set_ylabel('UMAP 2', fontsize=11)
        ax.set_title(f'Pseudotime on UMAP — {grp} only',
                     fontsize=13, fontweight='bold')

        if mask.any():
            cax = fig.add_axes([0.84, 0.1, 0.03, 0.8])
            fig.colorbar(sc, cax=cax, label='Pseudotime')

        out_path = os.path.join(results_dir, f'macrophage_dpt_umap_{grp}.png')
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {out_path}")


# =====================================================================
# 統計検定
# =====================================================================
def run_statistics(dpt, labels, groups, output_path):
    """Mann-Whitney U 検定 & KS 検定を実行し、結果をファイルに保存"""
    lines = []
    lines.append("=" * 60)
    lines.append("Diffusion Pseudotime 統計解析結果")
    lines.append("=" * 60)
    lines.append("")

    for grp in groups:
        grp_dpt = dpt[labels == grp]
        lines.append(f"  {grp}: n={len(grp_dpt)}, "
                     f"mean={grp_dpt.mean():.4f}, "
                     f"median={np.median(grp_dpt):.4f}, "
                     f"std={grp_dpt.std():.4f}, "
                     f"min={grp_dpt.min():.4f}, "
                     f"max={grp_dpt.max():.4f}")

    lines.append("")

    # Mann-Whitney U 検定
    dpt_g0 = dpt[labels == groups[0]]
    dpt_g1 = dpt[labels == groups[1]]
    stat_u, p_u = mannwhitneyu(dpt_g0, dpt_g1, alternative='two-sided')
    lines.append(f"Mann-Whitney U test ({groups[0]} vs {groups[1]}):")
    lines.append(f"  U statistic = {stat_u:.1f}")
    lines.append(f"  p-value     = {p_u:.2e}")
    lines.append(f"  Significant (p < 0.05): {'Yes' if p_u < 0.05 else 'No'}")
    lines.append(f"  Significant (p < 0.001): {'Yes' if p_u < 0.001 else 'No'}")
    lines.append("")

    # Effect size (rank-biserial correlation)
    n0, n1 = len(dpt_g0), len(dpt_g1)
    r_rb = 1 - (2 * stat_u) / (n0 * n1)
    lines.append(f"Effect size (rank-biserial correlation r):")
    lines.append(f"  r = {r_rb:.4f}")
    abs_r = abs(r_rb)
    if abs_r < 0.1:
        effect_label = "negligible"
    elif abs_r < 0.3:
        effect_label = "small"
    elif abs_r < 0.5:
        effect_label = "medium"
    else:
        effect_label = "large"
    lines.append(f"  Interpretation: {effect_label}")
    lines.append("")

    # KS 検定
    stat_ks, p_ks = ks_2samp(dpt_g0, dpt_g1)
    lines.append(f"Kolmogorov-Smirnov test ({groups[0]} vs {groups[1]}):")
    lines.append(f"  KS statistic = {stat_ks:.4f}")
    lines.append(f"  p-value      = {p_ks:.2e}")
    lines.append("")

    # Pseudotime direction の確認
    lines.append("Direction check:")
    mean_diff = dpt_g1.mean() - dpt_g0.mean()
    if mean_diff > 0:
        lines.append(f"  {groups[1]} has HIGHER pseudotime than {groups[0]} "
                     f"(Δmean = +{mean_diff:.4f})")
        lines.append(f"  → Pseudotime axis: {groups[0]} → {groups[1]}")
    else:
        lines.append(f"  {groups[0]} has HIGHER pseudotime than {groups[1]} "
                     f"(Δmean = {mean_diff:.4f})")
        lines.append(f"  → Pseudotime axis: {groups[1]} → {groups[0]}")

    lines.append("")
    lines.append("=" * 60)

    result_text = "\n".join(lines)
    print(result_text)

    with open(output_path, 'w') as f:
        f.write(result_text)
    print(f"\n  Saved: {output_path}")

    return {
        'mann_whitney_u': stat_u,
        'mann_whitney_p': p_u,
        'ks_stat': stat_ks,
        'ks_p': p_ks,
        'rank_biserial_r': r_rb,
        'effect_size': effect_label,
    }


# =====================================================================
# メインパイプライン
# =====================================================================
def run_pseudotime(experiment_folder, groups=None, cofactor=None,
                   n_neighbors=30, n_components=10, seed=42):
    """
    Parameters
    ----------
    experiment_folder : str
    groups : list[str]
    cofactor : float
    n_neighbors : int
        Diffusion Map の k-NN パラメータ
    n_components : int
        保持する拡散成分数
    seed : int
    """
    if cofactor is None:
        cofactor = COFACTOR
    if groups is None:
        groups = ['M0', 'M2']

    np.random.seed(seed)

    date_str = EXPERIMENTS.get(experiment_folder, experiment_folder)
    umap_dir = os.path.join(RESULTS_DIR, date_str, 'UMAP')
    results_dir = os.path.join(RESULTS_DIR, date_str, 'DPT')
    os.makedirs(results_dir, exist_ok=True)

    # =================================================================
    # Step 1: 既存 UMAP CSV 読み込み
    # =================================================================
    print("=" * 60)
    print("Step 1: UMAP 解析結果の読み込み")
    print("=" * 60)

    csv_path = os.path.join(umap_dir, 'macrophage_combined_with_umap.csv')
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} が見つかりません。先に UMAP 解析を実行してください。")
        return

    df = pd.read_csv(csv_path)
    print(f"  CSV 読み込み完了: {df.shape}")
    print(f"  ラベル分布: {df['label'].value_counts().to_dict()}")

    umap_coords = df[['UMAP1', 'UMAP2']].values
    labels = df['label'].values

    # =================================================================
    # Step 2: 前処理 (UMAP と同じ前処理を再現)
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 2: 特徴量の前処理")
    print("=" * 60)

    feature_cols = [c for c in df.columns if c not in ['label', 'UMAP1', 'UMAP2']]
    X = df[feature_cols].values

    print(f"  特徴量次元数: {X.shape[1]}")
    print(f"  総イベント数: {X.shape[0]}")

    # ArcSinh 変換 (散乱光以外) → StandardScaler
    X_arcsinh = np.zeros_like(X, dtype=float)
    for i, col in enumerate(feature_cols):
        if 'FSC' in col or 'SSC' in col:
            X_arcsinh[:, i] = X[:, i]
        else:
            X_arcsinh[:, i] = np.arcsinh(X[:, i] / cofactor)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_arcsinh)

    # =================================================================
    # Step 3: Diffusion Map 計算
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 3: Diffusion Map 計算")
    print("=" * 60)

    dc, eigenvalues, T = compute_diffusion_map(
        X_scaled, n_neighbors=n_neighbors, n_components=n_components
    )

    # =================================================================
    # Step 4: Root 細胞の選定 & DPT 計算
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 4: Diffusion Pseudotime 計算")
    print("=" * 60)

    root_idx = find_root_cell(umap_coords, labels, root_label='M0')
    dpt = compute_dpt(dc, eigenvalues, root_idx)

    # 正規化 (0-1 スケーリング)
    dpt_normalized = (dpt - dpt.min()) / (dpt.max() - dpt.min())

    print(f"  DPT range: [{dpt.min():.4f}, {dpt.max():.4f}]")
    print(f"  DPT (normalized) M0 mean: {dpt_normalized[labels == 'M0'].mean():.4f}")
    print(f"  DPT (normalized) M2 mean: {dpt_normalized[labels == 'M2'].mean():.4f}")

    # =================================================================
    # Step 5: CSV 出力
    # =================================================================
    df['DPT'] = dpt
    df['DPT_normalized'] = dpt_normalized
    df['DC1'] = dc[:, 0]
    df['DC2'] = dc[:, 1]
    csv_out = os.path.join(results_dir, 'macrophage_combined_with_dpt.csv')
    df.to_csv(csv_out, index=False)
    print(f"\n  DPT 付き CSV 保存: {csv_out}")

    # =================================================================
    # Step 6: プロット生成
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 6: プロット生成")
    print("=" * 60)

    # 6a: UMAP + DPT
    plot_dpt_on_umap(
        umap_coords, dpt_normalized, root_idx,
        os.path.join(results_dir, 'macrophage_dpt_on_umap.png'),
        title='Diffusion Pseudotime on UMAP (M0 → M2)'
    )

    # 6b: ヒストグラム
    plot_dpt_histogram(
        dpt_normalized, labels, groups,
        os.path.join(results_dir, 'macrophage_dpt_histogram.png')
    )

    # 6c: バイオリンプロット
    plot_dpt_violin(
        dpt_normalized, labels, groups,
        os.path.join(results_dir, 'macrophage_dpt_violin.png')
    )

    # 6d: Diffusion Map プロット
    plot_diffusion_map(
        dc, labels, groups, root_idx,
        output_path_plain=os.path.join(results_dir, 'macrophage_dpt_diffmap.png'),
        output_path_labeled=os.path.join(results_dir, 'macrophage_dpt_diffmap_labeled.png'),
        output_path_dpt=os.path.join(results_dir, 'macrophage_dpt_diffmap_dpt.png'),
        dpt=dpt_normalized,
    )

    # 6e: グループ別 UMAP + DPT
    plot_dpt_per_group_umap(
        umap_coords, dpt_normalized, labels, groups, root_idx, results_dir
    )

    # =================================================================
    # Step 7: 統計検定
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 7: 統計検定")
    print("=" * 60)

    stats = run_statistics(
        dpt_normalized, labels, groups,
        os.path.join(results_dir, 'macrophage_dpt_statistics.txt')
    )

    print("\nDone!")


# =====================================================================
# CLI
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description='マクロファージ (M0/M2) Diffusion Pseudotime 解析'
    )
    parser.add_argument('--experiment', type=str, required=True,
                        help='実験フォルダ名')
    parser.add_argument('--groups', type=str, nargs='+', default=None)
    parser.add_argument('--cofactor', type=float, default=None)
    parser.add_argument('--n-neighbors', type=int, default=30,
                        help='Diffusion Map k-NN パラメータ')
    parser.add_argument('--n-components', type=int, default=10,
                        help='Diffusion Map 成分数')
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    run_pseudotime(
        experiment_folder=args.experiment,
        groups=args.groups,
        cofactor=args.cofactor,
        n_neighbors=args.n_neighbors,
        n_components=args.n_components,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
