"""
マクロファージ自家蛍光 t-SNE パイプライン

M0 / M2 マクロファージの自家蛍光スペクトルデータを読み込み、
t-SNE で 2D 投影して細胞集団の分布を比較する。

出力:
    - macrophage_combined_with_tsne.csv   : 結合テーブル (38特徴量 + label + TSNE座標)
    - macrophage_tsne_plain.png : 無色 t-SNE
    - macrophage_tsne_labeled.png : M0/M2 ラベルカラー t-SNE
    - macrophage_spectral_M0.png  : M0 スペクトル密度ヒートマップ
    - macrophage_spectral_M2.png  : M2 スペクトル密度ヒートマップ

Usage:
    python analysis/macrophage/run_macrophage_tsne.py --experiment 'Experiment 2026!06!18 9!05' --rack '24 Tube Rack (5mL) - 1'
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
from matplotlib.colors import LogNorm
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
import copy
import fcsparser

# GPU t-SNE チェック
try:
    from cuml.manifold import TSNE as cuTSNE
    HAS_CUML = True
except ImportError:
    from sklearn.manifold import TSNE as skTSNE
    HAS_CUML = False

from config import (
    COFACTOR, EXPERIMENTS, RESULTS_DIR,
    get_experiment_data_dir, apply_publication_style,
)
from src.macrophage_io import SCATTER_COLS, load_and_merge


# =====================================================================
# 定数
# =====================================================================
# M0/M2 のプロット色
LABEL_COLORS = {
    'M0': '#2196F3',   # blue
    'M2': '#FF5722',   # orange-red
}


# =====================================================================
# Step 5 : スペクトル密度プロット (plot_spectral.py と同等)
# =====================================================================
def plot_spectral_density_from_array(data, wl_values, title, output_path):
    """
    2D numpy 配列からスペクトル密度ヒートマップを生成する。

    Parameters
    ----------
    data : np.ndarray, shape (n_events, n_channels)
    wl_values : list[float]
    title : str
    output_path : str
    """
    num_channels = data.shape[1]

    apply_publication_style()
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    cmap = copy.copy(plt.get_cmap('jet'))
    cmap.set_bad(color='white')

    # 強度ビニング (log scale)
    positive = data[data > 0]
    if len(positive) == 0:
        print(f"  Warning: No positive values for {title}. Skipping.")
        plt.close(fig)
        return

    intensity_min = max(positive.min(), 1e-1)
    intensity_max = data.max() * 1.5
    num_bins = 256
    intensity_bins = np.logspace(
        np.log10(intensity_min), np.log10(intensity_max), num_bins + 1
    )

    # チャネルごとにヒストグラム
    density = np.zeros((num_bins, num_channels))
    for i in range(num_channels):
        counts, _ = np.histogram(data[:, i], bins=intensity_bins)
        density[:, i] = counts
    density[density == 0] = np.nan

    # 波長位置に合わせてグリッドを生成
    x_grid = np.arange(400, 801, 1)
    density_grid = np.full((num_bins, len(x_grid) - 1), np.nan)
    for i in range(num_channels):
        center = wl_values[i]
        w = 10 if i < 2 else (wl_values[i] - wl_values[i - 1])
        start_idx = int(center - w / 2 - 400)
        end_idx = int(center + w / 2 - 400)
        start_idx = max(0, min(start_idx, len(x_grid) - 2))
        end_idx = max(0, min(end_idx, len(x_grid) - 1))
        for j in range(start_idx, end_idx):
            density_grid[:, j] = density[:, i]

    im = ax.pcolormesh(
        x_grid, intensity_bins, density_grid,
        cmap=cmap, norm=LogNorm(vmin=1, vmax=np.nanmax(density))
    )
    ax.set_xlabel('Wavelength (nm)', fontsize=11)
    ax.set_xlim(420, 800)
    ax.set_xticks([420, 515, 610, 705, 800])
    ax.set_xticklabels(['420', '515', '610', '705', '800'], fontsize=11)
    ax.set_yscale('log')
    ax.set_ylabel('Intensity (a.u., Log10)', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_facecolor('white')
    fig.colorbar(im, ax=ax, label='Event Count', pad=0.02, shrink=0.9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# =====================================================================
# メインパイプライン
# =====================================================================
def run_macrophage_tsne(experiment_folder, rack_name,
                        groups=None, cofactor=None, seed=42):
    """
    Parameters
    ----------
    experiment_folder : str
    rack_name : str
    groups : list[str] or None
        解析するグループ名 (デフォルト: ['M0', 'M2'])
    cofactor : float or None
    seed : int
    """
    if cofactor is None:
        cofactor = COFACTOR
    if groups is None:
        groups = ['M1', 'M0', 'M2']

    date_str = EXPERIMENTS.get(experiment_folder, experiment_folder)
    results_dir = os.path.join(RESULTS_DIR, date_str, 'tSNE')
    os.makedirs(results_dir, exist_ok=True)

    temp_dir = os.path.join(results_dir, '_temp_macrophage_tsne')
    os.makedirs(temp_dir, exist_ok=True)

    # =================================================================
    # Step 1-2: データ読み込み & CSV 結合
    # =================================================================
    print("=" * 60)
    print("Step 1-2: データ読み込み & CSV 結合テーブル作成")
    print("=" * 60)

    all_frames_wl = []
    all_frames_ch = []
    wl_cols = None

    for grp in groups:
        grp_dir = os.path.join(
            get_experiment_data_dir(experiment_folder), rack_name, grp
        )
        if not os.path.isdir(grp_dir):
            print(f"  Warning: {grp_dir} が見つかりません。スキップします。")
            continue
        df_wl, df_ch, wc = load_and_merge(grp, grp_dir, temp_dir)
        if df_wl is not None:
            all_frames_wl.append(df_wl)
            all_frames_ch.append(df_ch)
            if wl_cols is None:
                wl_cols = wc

    if not all_frames_wl:
        print("Error: 有効なデータが見つかりませんでした。")
        return

    df_all = pd.concat(all_frames_wl, ignore_index=True)
    csv_out = os.path.join(results_dir, 'macrophage_combined.csv')
    df_all.to_csv(csv_out, index=False)
    print(f"\n  結合 CSV (Wavelength) 保存: {csv_out}")
    print(f"  Shape: {df_all.shape}  (列: {list(df_all.columns)})")

    df_all_ch = pd.concat(all_frames_ch, ignore_index=True)
    csv_out_ch = os.path.join(results_dir, 'macrophage_combined_channel.csv')
    df_all_ch.to_csv(csv_out_ch, index=False)
    print(f"  結合 CSV (Channel)    保存: {csv_out_ch}")

    # 一時ディレクトリ削除
    try:
        os.rmdir(temp_dir)
    except OSError:
        pass

    # =================================================================
    # Step 2.5: 自動ゲーティング (Singlet Gating & FSC/SSC GMM)
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 2.5: 自動ゲーティング (Singlet & GMM)")
    print("=" * 60)
    
    # --- 1. Singlet Gating (FSC-A vs FSC-H) ---
    if 'FSC - Area' in df_all.columns and 'FSC - Height' in df_all.columns:
        print("  Running Singlet Gating on FSC-A / FSC-H ...")
        df_all['singlet_keep'] = False
        fig_singlet, ax_singlet = plt.subplots(figsize=(8, 7), dpi=200)

        for grp in groups:
            mask_grp = df_all['label'] == grp
            if not mask_grp.any():
                continue
            
            fsc_a = df_all.loc[mask_grp, 'FSC - Area'].values
            fsc_h = df_all.loc[mask_grp, 'FSC - Height'].values
            valid_mask = fsc_h > 0
            
            ratio = np.zeros_like(fsc_a)
            ratio[valid_mask] = fsc_a[valid_mask] / fsc_h[valid_mask]
            
            # IQRを使ってダブレット（外れ値）を除去
            q25, q75 = np.percentile(ratio[valid_mask], [25, 75])
            iqr = q75 - q25
            lower_bound = q25 - 1.5 * iqr
            upper_bound = q75 + 1.5 * iqr

            singlet_idx = valid_mask & (ratio >= lower_bound) & (ratio <= upper_bound)
            temp_keep = np.zeros(mask_grp.sum(), dtype=bool)
            temp_keep[singlet_idx] = True
            
            df_all.loc[mask_grp, 'singlet_keep'] = temp_keep
            print(f"  [{grp}] Singlet Gating: removed {np.sum(~temp_keep)} doublets/outliers. Keeping {np.sum(temp_keep)} singlets.")
            
            color = LABEL_COLORS.get(grp, 'blue')
            ax_singlet.scatter(fsc_h[~temp_keep], fsc_a[~temp_keep], s=2, c='gray', alpha=0.3)
            ax_singlet.scatter(fsc_h[temp_keep], fsc_a[temp_keep], s=2, c=color, alpha=0.5, label=f'{grp} Singlets')

        ax_singlet.set_xlim(0, 1.0e6)
        ax_singlet.set_ylim(0, 1.0e6)
        ax_singlet.set_xlabel('FSC-H (Linear)', fontsize=12)
        ax_singlet.set_ylabel('FSC-A (Linear)', fontsize=12)
        ax_singlet.set_title('Singlet Gating (FSC-A vs FSC-H)', fontsize=14, fontweight='bold')
        ax_singlet.legend(markerscale=5)
        plt.tight_layout()
        singlet_path = os.path.join(results_dir, 'macrophage_gating_singlet.png')
        fig_singlet.savefig(singlet_path)
        plt.close(fig_singlet)
        print(f"  Saved singlet gating plot: {singlet_path}")
        
        # ダブレットを除去したデータで上書き
        df_all = df_all[df_all['singlet_keep']].copy()
        df_all.drop(columns=['singlet_keep'], inplace=True)

    # --- 2. Main Population Gating (FSC-A vs SSC-A GMM) ---
    if 'FSC - Area' in df_all.columns and 'SSC - Area' in df_all.columns:
        print("  Running GMM on FSC-A / SSC-A for each group separately ...")
        
        df_all['gate_keep'] = False
        fig_gate, ax_gate = plt.subplots(figsize=(8, 7), dpi=200)
        
        for grp in groups:
            mask_grp = df_all['label'] == grp
            if not mask_grp.any():
                continue
                
            fsc_grp = np.arcsinh(df_all.loc[mask_grp, 'FSC - Area'].values / cofactor)
            ssc_grp = np.arcsinh(df_all.loc[mask_grp, 'SSC - Area'].values / cofactor)
            X_gate_grp = np.column_stack([fsc_grp, ssc_grp])
            
            gmm = GaussianMixture(n_components=2, random_state=seed)
            preds = gmm.fit_predict(X_gate_grp)
            
            # 最大のWeightを持つクラスタ（メインの細胞集団）を採用
            main_comp = np.argmax(gmm.weights_)
            
            # クラスタ中心と共分散行列からマハラノビス距離の2乗を計算
            center = gmm.means_[main_comp]
            covar = gmm.covariances_[main_comp]
            diff = X_gate_grp - center
            inv_covar = np.linalg.inv(covar)
            mahalanobis_sq = np.sum(np.dot(diff, inv_covar) * diff, axis=1)
            
            # M1はデブリが混じりやすいとのことでゲートを厳しく(狭く)設定
            # 2次元のカイ二乗分布: 95%CI=5.99, 90%CI=4.61, 80%CI=3.22, 68%CI=2.28
            if grp == 'M1':
                # さらにゲートを狭める
                threshold_sq = 1.5 
            elif grp == 'M0':
                # UMAP全体に散らばるのを防ぐため狭めつつも、細胞数(n)を確保できるバランス
                threshold_sq = 1.8
            else:
                # M2 
                threshold_sq = 2.5
                
            keep_idx = (preds == main_comp) & (mahalanobis_sq < threshold_sq)
            
            temp_keep = np.zeros(mask_grp.sum(), dtype=bool)
            temp_keep[keep_idx] = True
            
            df_all.loc[mask_grp, 'gate_keep'] = temp_keep
            
            print(f"  [{grp}] Gated out {np.sum(~temp_keep)} events. Keeping {np.sum(temp_keep)} events.")
            
            # --- 密度プロットとゲートのオーバーレイ (M0, M1, M2ごと) ---
            fig_d, ax_d = plt.subplots(figsize=(7, 6), dpi=150)
            fsc_a_orig = df_all.loc[mask_grp, 'FSC - Area'].values
            ssc_a_orig = df_all.loc[mask_grp, 'SSC - Area'].values
            
            # 2次元ヒストグラム(密度プロット)
            h = ax_d.hist2d(fsc_a_orig, ssc_a_orig, bins=150, cmap='jet', range=[[0, 1.0e6], [0, 1.0e6]], cmin=1)
            fig_d.colorbar(h[3], ax=ax_d, label='Event Count')
            
            # ゲートの等高線を描画
            xx = np.linspace(0, 1.0e6, 200)
            yy = np.linspace(0, 1.0e6, 200)
            XX, YY = np.meshgrid(xx, yy)
            XX_arc = np.arcsinh(XX / cofactor)
            YY_arc = np.arcsinh(YY / cofactor)
            grid_points = np.column_stack([XX_arc.ravel(), YY_arc.ravel()])
            diff_grid = grid_points - center
            mahalanobis_sq_grid = np.sum(np.dot(diff_grid, inv_covar) * diff_grid, axis=1)
            Z = mahalanobis_sq_grid.reshape(XX.shape)
            ax_d.contour(XX, YY, Z, levels=[threshold_sq], colors='red', linewidths=2)
            
            ax_d.set_xlabel('FSC-A (Linear)', fontsize=12)
            ax_d.set_ylabel('SSC-A (Linear)', fontsize=12)
            ax_d.set_title(f'{grp} Gating Density Overlay', fontsize=14, fontweight='bold')
            ax_d.set_xlim(0, 1.0e6)
            ax_d.set_ylim(0, 1.0e6)
            plt.tight_layout()
            density_path = os.path.join(results_dir, f'macrophage_gating_density_{grp}.png')
            fig_d.savefig(density_path)
            plt.close(fig_d)
            print(f"  Saved density gating plot: {density_path}")
            
            # ゲーティング結果のプロット (全体スキャッター用)
            color = LABEL_COLORS.get(grp, 'blue')
            ax_gate.scatter(df_all.loc[mask_grp, 'FSC - Area'].values[~temp_keep], 
                            df_all.loc[mask_grp, 'SSC - Area'].values[~temp_keep], 
                            s=2, c='gray', alpha=0.3)
            ax_gate.scatter(df_all.loc[mask_grp, 'FSC - Area'].values[temp_keep], 
                            df_all.loc[mask_grp, 'SSC - Area'].values[temp_keep], 
                            s=2, c=color, alpha=0.5, label=f'Kept ({grp})')
            
        gate_mask = df_all['gate_keep'].values
        
        ax_gate.set_xlim(0, 1.0e6)
        ax_gate.set_ylim(0, 1.0e6)
        ax_gate.set_xlabel('FSC-A (Linear)', fontsize=12)
        ax_gate.set_ylabel('SSC-A (Linear)', fontsize=12)
        ax_gate.set_title('Auto-Gating Result (Per-Group GMM n=2)', fontsize=14, fontweight='bold')
        ax_gate.legend(markerscale=5)
        plt.tight_layout()
        gate_path = os.path.join(results_dir, 'macrophage_gating_fsc_ssc.png')
        fig_gate.savefig(gate_path)
        plt.close(fig_gate)
        print(f"  Saved gating plot: {gate_path}")
        
        # フィルタリング適用
        df_pre_gating = df_all.copy()
        df_all = df_all[gate_mask].copy()
        df_all.drop(columns=['gate_keep'], inplace=True)
        df_pre_gating.drop(columns=['gate_keep'], inplace=True)

    # =================================================================
    # Step 3: t-SNE 前処理 & 計算
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 3: t-SNE 前処理 & 計算 (散乱光 + 波長Area/Height)")
    print("=" * 60)

    # t-SNE計算には label 以外のすべての特徴量を使用する
    feature_cols = [c for c in df_all.columns if c != 'label']
    X = df_all[feature_cols].values
    labels = df_all['label'].values

    print(f"  特徴量次元数: {X.shape[1]}")
    print(f"  総イベント数: {X.shape[0]}")

    # ArcSinh変換 (cofactor) -> StandardScaler
    print(f"  Applying ArcSinh transformation (cofactor={cofactor}) ...")
    X_trans = np.arcsinh(X / cofactor)

    print("  Applying StandardScaler ...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_trans)

    # t-SNE
    if HAS_CUML:
        print("  Running t-SNE (GPU cuML)...")
        reducer = cuTSNE(
            n_components=2, perplexity=50, random_state=seed
        )
    else:
        print("  Running t-SNE (CPU sklearn)...")
        reducer = skTSNE(
            n_components=2, perplexity=50, random_state=seed, n_jobs=-1
        )

    coords = reducer.fit_transform(X_scaled)
    print(f"  t-SNE 完了: shape={coords.shape}")

    # t-SNE座標をdf_allに保存してからCSVを再出力
    df_all['TSNE1'] = coords[:, 0]
    df_all['TSNE2'] = coords[:, 1]
    csv_out_with_tsne = os.path.join(results_dir, 'macrophage_combined_with_tsne.csv')
    df_all.to_csv(csv_out_with_tsne, index=False)
    print(f"  t-SNE座標付きCSV 保存: {csv_out_with_tsne}")

    # =================================================================
    # Step 4: t-SNE プロット
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 4: t-SNE プロット生成")
    print("=" * 60)

    apply_publication_style()

    # 全プロットで軸スケールを統一するための設定
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
    x_margin = (x_max - x_min) * 0.05
    y_margin = (y_max - y_min) * 0.05
    xlims = (x_min - x_margin, x_max + x_margin)
    ylims = (y_min - y_margin, y_max + y_margin)

    # --- 4a: 無色 t-SNE ---
    fig1 = plt.figure(figsize=(8, 7), dpi=200)
    ax1 = fig1.add_axes([0.1, 0.1, 0.75, 0.8])
    ax1.scatter(
        coords[:, 0], coords[:, 1],
        c='#808080', s=2, alpha=0.4,
    )
    ax1.set_xlim(xlims)
    ax1.set_ylim(ylims)
    ax1.set_xlabel('t-SNE 1', fontsize=11)
    ax1.set_ylabel('t-SNE 2', fontsize=11)
    ax1.set_title('Macrophage Autofluorescence t-SNE', fontsize=13, fontweight='bold')
    plain_path = os.path.join(results_dir, 'macrophage_tsne_plain.png')
    fig1.savefig(plain_path)
    plt.close(fig1)
    print(f"  Saved: {plain_path}")

    # --- 4b: ラベルカラー t-SNE ---
    fig2 = plt.figure(figsize=(8, 7), dpi=200)
    ax2 = fig2.add_axes([0.1, 0.1, 0.75, 0.8])
    for grp in groups:
        mask = labels == grp
        if not mask.any():
            continue
        color = LABEL_COLORS.get(grp, '#888888')
        ax2.scatter(
            coords[mask, 0], coords[mask, 1],
            c=color, s=2, alpha=0.4, label=grp,
        )
    ax2.set_xlim(xlims)
    ax2.set_ylim(ylims)
    ax2.set_xlabel('t-SNE 1', fontsize=11)
    ax2.set_ylabel('t-SNE 2', fontsize=11)
    ax2.set_title('Macrophage Autofluorescence t-SNE (M0 / M2)',
                   fontsize=13, fontweight='bold')
    ax2.legend(markerscale=5, fontsize=11, loc='best')
    labeled_path = os.path.join(results_dir, 'macrophage_tsne_labeled.png')
    fig2.savefig(labeled_path)
    plt.close(fig2)
    print(f"  Saved: {labeled_path}")

    # --- 4b-1: 単独ラベルカラー t-SNE (Highlighted) ---
    for target_grp in groups:
        fig_single = plt.figure(figsize=(8, 7), dpi=200)
        ax_single = fig_single.add_axes([0.1, 0.1, 0.75, 0.8])
        
        # まず全データを少し濃いめの灰色でプロット (背景)
        ax_single.scatter(
            coords[:, 0], coords[:, 1],
            c='#A0A0A0', s=2, alpha=0.5,
        )
        
        # ターゲットグループのみ色付きで上に重ねる
        mask = labels == target_grp
        if mask.any():
            color = LABEL_COLORS.get(target_grp, '#888888')
            ax_single.scatter(
                coords[mask, 0], coords[mask, 1],
                c=color, s=2, alpha=0.6, label=target_grp,
            )
            
        ax_single.set_xlim(xlims)
        ax_single.set_ylim(ylims)
        ax_single.set_xlabel('t-SNE 1', fontsize=11)
        ax_single.set_ylabel('t-SNE 2', fontsize=11)
        ax_single.set_title(f'Macrophage Autofluorescence t-SNE (Highlighted: {target_grp})',
                       fontsize=13, fontweight='bold')
        ax_single.legend(markerscale=5, fontsize=11, loc='best')
        single_path = os.path.join(results_dir, f'macrophage_tsne_highlight_{target_grp}.png')
        fig_single.savefig(single_path)
        plt.close(fig_single)
        print(f"  Saved: {single_path}")

    # --- 4c: FSC-A カラー t-SNE ---
    if 'FSC - Area' in df_all.columns:
        fig3 = plt.figure(figsize=(8, 7), dpi=200)
        ax3 = fig3.add_axes([0.1, 0.1, 0.75, 0.8])
        fsc_a = df_all['FSC - Area'].values
        vmin, vmax = np.percentile(fsc_a, [1, 99])
        sc3 = ax3.scatter(
            coords[:, 0], coords[:, 1],
            c=fsc_a, cmap='inferno', s=2, alpha=0.4,
            vmin=vmin, vmax=vmax
        )
        ax3.set_xlim(xlims)
        ax3.set_ylim(ylims)
        ax3.set_xlabel('t-SNE 1', fontsize=11)
        ax3.set_ylabel('t-SNE 2', fontsize=11)
        ax3.set_title('Macrophage Autofluorescence t-SNE (colored by FSC-A)', fontsize=13, fontweight='bold')
        
        cax3 = fig3.add_axes([0.87, 0.1, 0.03, 0.8])
        fig3.colorbar(sc3, cax=cax3, label='FSC-A (Linear)')
        
        fsc_path = os.path.join(results_dir, 'macrophage_tsne_fsca.png')
        fig3.savefig(fsc_path)
        plt.close(fig3)
        print(f"  Saved: {fsc_path}")

    # --- 4d: SSC-A カラー t-SNE ---
    if 'SSC - Area' in df_all.columns:
        fig4 = plt.figure(figsize=(8, 7), dpi=200)
        ax4 = fig4.add_axes([0.1, 0.1, 0.75, 0.8])
        ssc_a = df_all['SSC - Area'].values
        vmin, vmax = np.percentile(ssc_a, [1, 99])
        sc4 = ax4.scatter(
            coords[:, 0], coords[:, 1],
            c=ssc_a, cmap='inferno', s=2, alpha=0.4,
            vmin=vmin, vmax=vmax
        )
        ax4.set_xlim(xlims)
        ax4.set_ylim(ylims)
        ax4.set_xlabel('t-SNE 1', fontsize=11)
        ax4.set_ylabel('t-SNE 2', fontsize=11)
        ax4.set_title('Macrophage Autofluorescence t-SNE (colored by SSC-A)', fontsize=13, fontweight='bold')
        
        cax4 = fig4.add_axes([0.87, 0.1, 0.03, 0.8])
        fig4.colorbar(sc4, cax=cax4, label='SSC-A (Linear)')
        
        ssc_path = os.path.join(results_dir, 'macrophage_tsne_ssca.png')
        fig4.savefig(ssc_path)
        plt.close(fig4)
        print(f"  Saved: {ssc_path}")

    # --- 4g: 特定ラベルの SSC-A カラー t-SNE (背景は全体) ---
    if 'SSC - Area' in df_all.columns:
        ssc_a_all = df_all['SSC - Area'].values
        vmin_all, vmax_all = np.percentile(ssc_a_all, [1, 99])
        
        for target_grp in groups:
            fig_sg = plt.figure(figsize=(8, 7), dpi=200)
            ax_sg = fig_sg.add_axes([0.1, 0.1, 0.75, 0.8])
            
            # 背景: 全データを薄いグレーでプロット
            ax_sg.scatter(
                coords[:, 0], coords[:, 1],
                c='#E0E0E0', s=2, alpha=0.3,
            )
            
            # 前景: ターゲットグループだけを SSC-A で色付け
            mask = labels == target_grp
            if mask.any():
                sc_sg = ax_sg.scatter(
                    coords[mask, 0], coords[mask, 1],
                    c=ssc_a_all[mask], cmap='inferno', s=2, alpha=0.6,
                    vmin=vmin_all, vmax=vmax_all
                )
                
            ax_sg.set_xlim(xlims)
            ax_sg.set_ylim(ylims)
            ax_sg.set_xlabel('t-SNE 1', fontsize=11)
            ax_sg.set_ylabel('t-SNE 2', fontsize=11)
            ax_sg.set_title(f'Macrophage t-SNE: {target_grp} colored by SSC-A\n(Scale from All Groups)', fontsize=12, fontweight='bold')
            
            if mask.any():
                cax_sg = fig_sg.add_axes([0.87, 0.1, 0.03, 0.8])
                fig_sg.colorbar(sc_sg, cax=cax_sg, label='SSC-A (Linear, All Groups Scale)')
            
            sg_path = os.path.join(results_dir, f'macrophage_tsne_ssca_only_{target_grp}.png')
            fig_sg.savefig(sg_path)
            plt.close(fig_sg)
            print(f"  Saved: {sg_path}")

    # --- 4h: 特定ラベルの FSC-A カラー t-SNE (背景は全体) ---
    if 'FSC - Area' in df_all.columns:
        fsc_a_all = df_all['FSC - Area'].values
        vmin_fsc, vmax_fsc = np.percentile(fsc_a_all, [1, 99])
        
        for target_grp in groups:
            fig_fg = plt.figure(figsize=(8, 7), dpi=200)
            ax_fg = fig_fg.add_axes([0.1, 0.1, 0.75, 0.8])
            
            # 背景: 全データを薄いグレーでプロット
            ax_fg.scatter(
                coords[:, 0], coords[:, 1],
                c='#E0E0E0', s=2, alpha=0.3,
            )
            
            # 前景: ターゲットグループだけを FSC-A で色付け
            mask = labels == target_grp
            if mask.any():
                sc_fg = ax_fg.scatter(
                    coords[mask, 0], coords[mask, 1],
                    c=fsc_a_all[mask], cmap='inferno', s=2, alpha=0.6,
                    vmin=vmin_fsc, vmax=vmax_fsc
                )
                
            ax_fg.set_xlim(xlims)
            ax_fg.set_ylim(ylims)
            ax_fg.set_xlabel('t-SNE 1', fontsize=11)
            ax_fg.set_ylabel('t-SNE 2', fontsize=11)
            ax_fg.set_title(f'Macrophage t-SNE: {target_grp} colored by FSC-A\n(Scale from All Groups)', fontsize=12, fontweight='bold')
            
            if mask.any():
                cax_fg = fig_fg.add_axes([0.87, 0.1, 0.03, 0.8])
                fig_fg.colorbar(sc_fg, cax=cax_fg, label='FSC-A (Linear, All Groups Scale)')
            
            fg_path = os.path.join(results_dir, f'macrophage_tsne_fsca_only_{target_grp}.png')
            fig_fg.savefig(fg_path)
            plt.close(fig_fg)
            print(f"  Saved: {fg_path}")

    # =================================================================
    # --- 4f: 特定波長ごとのカラー t-SNE (すべての Area) ---
    target_wls = [] # [c for c in df_all.columns if c.startswith('Area_')]
    for wl in target_wls:
        fig_wl = plt.figure(figsize=(8, 7), dpi=200)
        ax_wl = fig_wl.add_axes([0.1, 0.1, 0.75, 0.8])
        wl_vals = np.arcsinh(np.maximum(df_all[wl].values, 0) / cofactor) # 蛍光はArcSinhが見やすい
        vmin, vmax = np.percentile(wl_vals, [1, 99])
        sc_wl = ax_wl.scatter(
            coords[:, 0], coords[:, 1],
            c=wl_vals, cmap='inferno', s=2, alpha=0.4,
            vmin=vmin, vmax=vmax
        )
        ax_wl.set_xlim(xlims)
        ax_wl.set_ylim(ylims)
        ax_wl.set_xlabel('t-SNE 1', fontsize=11)
        ax_wl.set_ylabel('t-SNE 2', fontsize=11)
        ax_wl.set_title(f't-SNE (colored by {wl})', fontsize=13, fontweight='bold')
        
        cax_wl = fig_wl.add_axes([0.87, 0.1, 0.03, 0.8])
        fig_wl.colorbar(sc_wl, cax=cax_wl, label=f'{wl} (ArcSinh)')
        
        wl_safe = wl.replace('.', '_').replace(' ', '_')
        wl_path = os.path.join(results_dir, f'macrophage_tsne_{wl_safe}.png')
        fig_wl.savefig(wl_path)
        plt.close(fig_wl)
        print(f"  Saved: {wl_path}")

    # =================================================================
    # Step 5: スペクトル密度プロット (M0, M2 各1枚)
    # =================================================================
    # (省略してもよいですが、一応残しています)

    print("\nDone!")


# =====================================================================
# CLI
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description='マクロファージ (M0/M2) 自家蛍光 t-SNE パイプライン'
    )
    parser.add_argument('--experiment', type=str, required=True,
                        help='実験フォルダ名 (例: "Experiment 2026!06!18 9!05")')
    parser.add_argument('--rack', type=str, required=True,
                        help='ラック名 (例: "24 Tube Rack (5mL) - 1")')
    parser.add_argument('--groups', type=str, nargs='+', default=None,
                        help='解析グループ名 (デフォルト: M0 M2)')
    parser.add_argument('--cofactor', type=float, default=None,
                        help='ArcSinh cofactor (デフォルト: 150)')
    parser.add_argument('--seed', type=int, default=42,
                        help='t-SNE 乱数シード')

    args = parser.parse_args()
    run_macrophage_tsne(
        experiment_folder=args.experiment,
        rack_name=args.rack,
        groups=args.groups,
        cofactor=args.cofactor,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
