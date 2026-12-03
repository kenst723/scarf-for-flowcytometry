"""
マクロファージ自家蛍光 Spectral Phasor パイプライン

M0 / M2 マクロファージの自家蛍光スペクトルデータを読み込み、
Spectral Phasor 変換を用いて 2D 投影 (G, S座標) して細胞集団の分布を比較する。

出力:
    - macrophage_combined.csv   : 結合テーブル (38特徴量 + label)
    - macrophage_phasor_plain.png : 無色 Phasor
    - macrophage_phasor_labeled.png : M0/M2 ラベルカラー Phasor
    - macrophage_spectral_M0.png  : M0 スペクトル密度ヒートマップ
    - macrophage_spectral_M2.png  : M2 スペクトル密度ヒートマップ

Usage:
    python analysis/macrophage/run_macrophage_phasor.py --experiment 'Experiment 2026!06!23 10!55' --rack '24 Tube Rack (5mL) - 1'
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
from sklearn.mixture import GaussianMixture
import copy
import fcsparser

from config import (
    COFACTOR, EXPERIMENTS, RESULTS_DIR,
    get_experiment_data_dir, apply_publication_style,
)
from src.macrophage_io import SCATTER_COLS, load_and_merge


# =====================================================================
# 定数
# =====================================================================
# M0/M1/M2 のプロット色
LABEL_COLORS = {
    'M0': 'mediumseagreen',# 緑 (見やすさ重視)
    'M1': 'lightcoral',    # パステルレッド
    'M2': 'lightskyblue',  # パステルブルー
}


# =====================================================================
# Step 5 : スペクトル密度プロット (plot_spectral.py と同等)
# =====================================================================
def plot_spectral_density_from_array(data, wl_values, title, output_path, global_min=None, global_max=None, global_density_max=None):
    """
    2D numpy 配列からスペクトル密度ヒートマップを生成する。

    Parameters
    ----------
    data : np.ndarray, shape (n_events, n_channels)
    wl_values : list[float]
    title : str
    output_path : str
    global_min : float or None
    global_max : float or None
    global_density_max : float or None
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

    intensity_min = max(positive.min(), 1e-1) if global_min is None else global_min
    intensity_max = data.max() * 1.5 if global_max is None else global_max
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

    vmax = np.nanmax(density) if global_density_max is None else global_density_max
    if np.isnan(vmax) or vmax <= 1:
        vmax = 10
        
    im = ax.pcolormesh(
        x_grid, intensity_bins, density_grid,
        cmap=cmap, norm=LogNorm(vmin=1, vmax=vmax)
    )
    ax.set_xlabel('Wavelength (nm)', fontsize=11)
    ax.set_xlim(420, 800)
    ax.set_xticks([420, 515, 610, 705, 800])
    ax.set_xticklabels(['420', '515', '610', '705', '800'], fontsize=11)
    ax.set_yscale('log')
    ax.set_ylabel('Intensity', fontsize=11)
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
def run_macrophage_phasor(experiment_folder, rack_name,
                        groups=None, cofactor=None, seed=42, include_scatter=False):
    """
    Parameters
    ----------
    experiment_folder : str
    rack_name : str
    groups : list[str] or None
        解析するグループ名 (デフォルト: ['M0', 'M1', 'M2'])
    cofactor : float or None
    seed : int
    include_scatter : bool
        FSC/SSCをUMAP学習に含めるかどうか
    """
    if cofactor is None:
        cofactor = COFACTOR
    if groups is None:
        groups = ['M1', 'M0', 'M2']

    date_str = EXPERIMENTS.get(experiment_folder, experiment_folder)
    results_dir = os.path.join(RESULTS_DIR, date_str, 'Phasor')
    os.makedirs(results_dir, exist_ok=True)

    temp_dir = os.path.join(results_dir, '_temp_macrophage')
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
    
    # =================================================================
    # --- フィルターによって値が0になっている波長 (617nm ~ 650nm) の列を削除 ---
    # =================================================================
    cols_to_drop = []
    for c in df_all.columns:
        if c.startswith('Area_') and c.endswith('nm'):
            val = float(c.replace('Area_', '').replace('nm', '').replace('_', '.'))
            if 617.0 <= val <= 651.0:
                cols_to_drop.append(c)
        elif c.startswith('Height_') and c.endswith('nm'):
            val = float(c.replace('Height_', '').replace('nm', '').replace('_', '.'))
            if 617.0 <= val <= 651.0:
                cols_to_drop.append(c)
                
    if cols_to_drop:
        df_all.drop(columns=cols_to_drop, inplace=True)
        wl_cols = [c for c in wl_cols if c not in cols_to_drop]
        print(f"\n  Dropped filter noise columns (617-650nm): {len(cols_to_drop)} columns")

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
            
            # より厳格なゲーティング: すべてのグループで非常に厳しいしきい値(1.0)を適用し、
            # 最も均質な「コア」の細胞のみを抽出してノイズを極限まで減らす
            threshold_sq = 0.5
                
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
    # Step 3: Spectral Phasor 変換
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 3: Spectral Phasor 変換")
    print("=" * 60)

    # Phasor計算には波長Area特徴量（Area_***nm）のみを使用します
    raw_feature_cols = [c for c in df_all.columns if c != 'label' and c.startswith('Area_') and c.endswith('nm')]
    
    # フィルターにより0値となっている不要な波長 (617nm ~ 650nm付近) を除外
    feature_cols = []
    for c in raw_feature_cols:
        val = float(c.replace('Area_', '').replace('nm', '').replace('_', '.'))
        if 617.0 <= val <= 651.0:
            continue
        feature_cols.append(c)
        
    X = df_all[feature_cols].values
    labels = df_all['label'].values

    print(f"  特徴量次元数 (波長数): {X.shape[1]}")
    print(f"  総イベント数: {X.shape[0]}")

    print("  Applying Phasor Transform ...")
    
    # 負値を0にする (ベースライン補正)
    X_nonneg = np.maximum(X, 0)
    
    # 波長 (nm) のリストを取得
    wl_floats = []
    for c in feature_cols:
        val = float(c.replace('Area_', '').replace('nm', '').replace('_', '.'))
        wl_floats.append(val)
    wl_floats = np.array(wl_floats)
    
    # 波長範囲から位相(theta)を計算
    # 測定波長範囲全体を 0 ~ 2π に対応させる
    wl_min = wl_floats.min()
    wl_max = wl_floats.max()
    L = wl_max - wl_min
    if L == 0:
        L = 1
        
    # n=1 (1st harmonic)
    n_harmonic = 1
    theta = 2 * np.pi * n_harmonic * (wl_floats - wl_min) / L
    
    # 強度の総和 (分母)
    denom = np.sum(X_nonneg, axis=1)
    denom[denom == 0] = 1e-9  # 0割り防止
    
    # G (コサイン成分) と S (サイン成分)
    G = np.sum(X_nonneg * np.cos(theta), axis=1) / denom
    S = np.sum(X_nonneg * np.sin(theta), axis=1) / denom

    coords = np.column_stack([G, S])
    print(f"  Phasor 変換完了: shape={coords.shape}")

    # 座標をdf_allに保存
    df_all['Phasor_G'] = coords[:, 0]
    df_all['Phasor_S'] = coords[:, 1]

    # Phasor座標付きCSVを保存
    csv_out_with_phasor = os.path.join(results_dir, 'macrophage_combined_with_phasor.csv')
    df_all.to_csv(csv_out_with_phasor, index=False)
    print(f"  Phasor座標付きCSV 保存: {csv_out_with_phasor}")

    # =================================================================
    # Step 4: Spectral Phasor プロット
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 4: Spectral Phasor プロット生成")
    print("=" * 60)

    apply_publication_style()

    # ユニバーサルサークル(単位円)を描画するためのヘルパー
    def draw_universal_circle(ax):
        circle = plt.Circle((0, 0), 1, color='gray', fill=False, linestyle='--', alpha=0.5)
        ax.add_patch(circle)
        # 基準となる波長位置を円周上にプロット
        for wl in [wl_min, wl_min + L/4, wl_min + L/2, wl_min + 3*L/4, wl_max]:
            t = 2 * np.pi * (wl - wl_min) / L
            ax.plot(np.cos(t), np.sin(t), 'k+', markersize=8)
            ax.text(np.cos(t)*1.1, np.sin(t)*1.1, f'{int(wl)}nm', 
                    ha='center', va='center', fontsize=9, color='black', alpha=0.7)

    # 軸スケールの統一
    xlims = (-1.2, 1.2)
    ylims = (-1.2, 1.2)

    # --- 4a: 無色 Phasor ---
    fig1 = plt.figure(figsize=(8, 8), dpi=200)
    ax1 = fig1.add_axes([0.1, 0.1, 0.8, 0.8])
    draw_universal_circle(ax1)
    ax1.scatter(
        coords[:, 0], coords[:, 1],
        c='#808080', s=2, alpha=0.4,
    )
    ax1.set_xlim(xlims)
    ax1.set_ylim(ylims)
    ax1.set_aspect('equal')
    ax1.set_xlabel('Phasor G', fontsize=11)
    ax1.set_ylabel('Phasor S', fontsize=11)
    ax1.set_title('Macrophage Autofluorescence Spectral Phasor', fontsize=13, fontweight='bold')
    plain_path = os.path.join(results_dir, 'macrophage_phasor_plain.png')
    fig1.savefig(plain_path)
    plt.close(fig1)
    print(f"  Saved: {plain_path}")

    # --- 4b: ラベルカラー Phasor ---
    fig2 = plt.figure(figsize=(8, 8), dpi=200)
    ax2 = fig2.add_axes([0.1, 0.1, 0.8, 0.8])
    draw_universal_circle(ax2)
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
    ax2.set_aspect('equal')
    ax2.set_xlabel('Phasor G', fontsize=11)
    ax2.set_ylabel('Phasor S', fontsize=11)
    ax2.set_title('Macrophage Autofluorescence Spectral Phasor (M0 / M1 / M2)',
                   fontsize=13, fontweight='bold')
    ax2.legend(markerscale=5, fontsize=11, loc='upper right')
    labeled_path = os.path.join(results_dir, 'macrophage_phasor_labeled.png')
    fig2.savefig(labeled_path)
    plt.close(fig2)
    print(f"  Saved: {labeled_path}")

    # --- 4c: 2D ヒストグラム (Phasor 密度プロット) ---
    fig3 = plt.figure(figsize=(8, 8), dpi=200)
    ax3 = fig3.add_axes([0.1, 0.1, 0.8, 0.8])
    draw_universal_circle(ax3)
    h = ax3.hist2d(coords[:, 0], coords[:, 1], bins=150, cmap='jet', range=[[-1.2, 1.2], [-1.2, 1.2]], cmin=1)
    fig3.colorbar(h[3], ax=ax3, label='Event Count', shrink=0.8)
    ax3.set_xlim(xlims)
    ax3.set_ylim(ylims)
    ax3.set_aspect('equal')
    ax3.set_xlabel('Phasor G', fontsize=11)
    ax3.set_ylabel('Phasor S', fontsize=11)
    ax3.set_title('Spectral Phasor Density Plot', fontsize=13, fontweight='bold')
    density_phasor_path = os.path.join(results_dir, 'macrophage_phasor_density.png')
    fig3.savefig(density_phasor_path)
    plt.close(fig3)
    print(f"  Saved: {density_phasor_path}")

    # =================================================================
    # Step 5: スペクトル密度プロット (M0, M2 各1枚)
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 5: スペクトル密度プロット生成")
    print("=" * 60)

    area_wl_cols = [c for c in wl_cols if c.startswith('Area_')]
    wl_values = [float(c.replace('Area_', '').replace('nm', '')) for c in area_wl_cols]

    # 全グループ共通の Y軸スケール (Intensity) を計算 (全細胞ベース)
    global_data = df_pre_gating[area_wl_cols].values
    global_positive = global_data[global_data > 0]
    global_min = max(global_positive.min(), 1e-1) if len(global_positive) > 0 else 1e-1
    global_max = global_data.max() * 1.5

    for grp in groups:
        # 1. すべての細胞 (All Cells)
        mask_all = df_pre_gating['label'] == grp
        if mask_all.any():
            data_wl_all = df_pre_gating.loc[mask_all, area_wl_cols].values
            out_path_all = os.path.join(results_dir, f'macrophage_spectral_all_cells_{grp}.png')
            plot_spectral_density_from_array(
                data_wl_all, wl_values,
                title=f'Spectral Density (All Cells) — {grp}',
                output_path=out_path_all,
                global_min=global_min,
                global_max=global_max
            )
            
        # 2. ゲーティングされた細胞 (Gated Cells)
        mask_gated = df_all['label'] == grp
        if mask_gated.any():
            data_wl_gated = df_all.loc[mask_gated, area_wl_cols].values
            out_path_gated = os.path.join(results_dir, f'macrophage_spectral_gated_{grp}.png')
            plot_spectral_density_from_array(
                data_wl_gated, wl_values,
                title=f'Spectral Density (Gated) — {grp}',
                output_path=out_path_gated,
                global_min=global_min,
                global_max=global_max
            )

    # =================================================================
    # Step 6: 平均スペクトル波形のオーバーラッププロット
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 6: 平均スペクトル波形のオーバーラッププロット生成")
    print("=" * 60)
    
    fig_mean, ax_mean = plt.subplots(figsize=(10, 6), dpi=200)
    
    for grp in groups:
        mask_gated = df_all['label'] == grp
        if mask_gated.any():
            data_wl_gated = df_all.loc[mask_gated, area_wl_cols].values
            mean_spectrum = np.mean(data_wl_gated, axis=0)
            color = LABEL_COLORS.get(grp, 'black')
            ax_mean.plot(wl_values, mean_spectrum, label=f'{grp} (n={mask_gated.sum()})', 
                         color=color, linewidth=2.5, alpha=0.9)
    
    ax_mean.set_xlabel('Wavelength (nm)', fontsize=12)
    ax_mean.set_ylabel('Mean Fluorescence Intensity (a.u.)', fontsize=12)
    ax_mean.set_title('Average Autofluorescence Spectral (Gated Cells)', fontsize=14, fontweight='bold')
    ax_mean.legend(loc='best', fontsize=11)
    
    mean_plot_path = os.path.join(results_dir, 'macrophage_spectral_mean_overlap.png')
    fig_mean.savefig(mean_plot_path, bbox_inches='tight')
    plt.close(fig_mean)
    print(f"  Saved: {mean_plot_path}")

# =====================================================================
# CLI
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description='マクロファージ (M0/M2) 自家蛍光 UMAP パイプライン'
    )
    parser.add_argument('--experiment', type=str, required=True,
                        help='実験フォルダ名 (例: "Experiment 2026!06!18 9!05")')
    parser.add_argument('--rack', type=str, required=True,
                        help='ラック名 (例: "24 Tube Rack (5mL) - 1")')
    parser.add_argument('--groups', type=str, nargs='+', default=None,
                        help='解析グループ名 (デフォルト: M0 M1 M2)')
    parser.add_argument('--cofactor', type=float, default=None,
                        help='ArcSinh cofactor (デフォルト: 150)')
    parser.add_argument('--seed', type=int, default=42,
                        help='UMAP 乱数シード')
    parser.add_argument('--include-scatter', action='store_true',
                        help='UMAP学習時にFSC, SSCを含めるかどうか (指定すると含める)')

    args = parser.parse_args()
    run_macrophage_phasor(
        experiment_folder=args.experiment,
        rack_name=args.rack,
        groups=args.groups,
        cofactor=args.cofactor,
        seed=args.seed,
        include_scatter=args.include_scatter,
    )


if __name__ == '__main__':
    main()
