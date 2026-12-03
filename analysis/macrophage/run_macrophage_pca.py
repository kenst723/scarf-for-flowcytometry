"""
マクロファージ自家蛍光 PCA パイプライン

M0 / M2 マクロファージの自家蛍光スペクトルデータを読み込み、
PCA で 2D 投影して細胞集団の分布を比較する。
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

# GPU PCA チェック
try:
    from cuml.decomposition import PCA as cuPCA
    HAS_CUML = True
except ImportError:
    try:
        from cuml import PCA as cuPCA
        HAS_CUML = True
    except ImportError:
        from sklearn.decomposition import PCA as skPCA
        HAS_CUML = False

from config import (
    COFACTOR, EXPERIMENTS, RESULTS_DIR,
    get_experiment_data_dir, apply_publication_style,
)
from src.macrophage_io import SCATTER_COLS, load_and_merge_wavelength as load_and_merge


# =====================================================================
# 定数
# =====================================================================
LABEL_COLORS = {
    'M0': '#2196F3',   # blue
    'M2': '#FF5722',   # orange-red
}


# =====================================================================
# メインパイプライン
# =====================================================================
def run_macrophage_pca(experiment_folder, rack_name,
                       groups=None, cofactor=None, seed=42):
    if cofactor is None:
        cofactor = COFACTOR
    if groups is None:
        groups = ['M0', 'M2']

    date_str = EXPERIMENTS.get(experiment_folder, experiment_folder)
    results_dir = os.path.join(RESULTS_DIR, date_str, 'PCA')
    os.makedirs(results_dir, exist_ok=True)

    temp_dir = os.path.join(results_dir, '_temp_macrophage_pca')
    os.makedirs(temp_dir, exist_ok=True)

    # =================================================================
    # Step 1-2: データ読み込み & CSV 結合
    # =================================================================
    print("=" * 60)
    print("Step 1-2: データ読み込み & CSV 結合テーブル作成")
    print("=" * 60)

    all_frames = []
    wl_cols = None

    for grp in groups:
        grp_dir = os.path.join(
            get_experiment_data_dir(experiment_folder), rack_name, grp
        )
        if not os.path.isdir(grp_dir):
            print(f"  Warning: {grp_dir} が見つかりません。スキップします。")
            continue
        df, wc = load_and_merge(grp, grp_dir, temp_dir)
        if df is not None:
            all_frames.append(df)
            if wl_cols is None:
                wl_cols = wc

    if not all_frames:
        print("Error: 有効なデータが見つかりませんでした。")
        return

    df_all = pd.concat(all_frames, ignore_index=True)

    # 一時ディレクトリ削除
    try:
        os.rmdir(temp_dir)
    except OSError:
        pass

    # =================================================================
    # Step 2.5: 自動ゲーティング (FSC/SSC GMM)
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 2.5: 自動ゲーティング (GMM)")
    print("=" * 60)
    
    if 'FSC - Area' in df_all.columns and 'SSC - Area' in df_all.columns:
        df_all['gate_keep'] = False
        
        for grp in groups:
            mask_grp = df_all['label'] == grp
            if not mask_grp.any():
                continue
                
            fsc_grp = np.arcsinh(df_all.loc[mask_grp, 'FSC - Area'].values / cofactor)
            ssc_grp = np.arcsinh(df_all.loc[mask_grp, 'SSC - Area'].values / cofactor)
            X_gate_grp = np.column_stack([fsc_grp, ssc_grp])
            
            gmm = GaussianMixture(n_components=3, random_state=seed)
            preds = gmm.fit_predict(X_gate_grp)
            main_comp = np.argmax(gmm.weights_)
            
            keep_idx = (preds == main_comp)
            temp_keep = np.zeros(mask_grp.sum(), dtype=bool)
            temp_keep[keep_idx] = True
            
            df_all.loc[mask_grp, 'gate_keep'] = temp_keep
            
        gate_mask = df_all['gate_keep'].values
        df_all = df_all[gate_mask].copy()
        df_all.drop(columns=['gate_keep'], inplace=True)

    # =================================================================
    # Step 3: PCA 前処理 & 計算
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 3: PCA 前処理 & 計算")
    print("=" * 60)

    feature_cols = [c for c in df_all.columns if c != 'label']
    X = df_all[feature_cols].values
    labels = df_all['label'].values

    # ArcSinh 変換 (散乱光以外) → StandardScaler
    X_arcsinh = np.zeros_like(X, dtype=float)
    for i, col in enumerate(feature_cols):
        if 'FSC' in col or 'SSC' in col:
            X_arcsinh[:, i] = X[:, i]  # 散乱光はリニアのまま
        else:
            X_arcsinh[:, i] = np.arcsinh(X[:, i] / cofactor)
            
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_arcsinh)

    # PCA
    if HAS_CUML:
        print("  Running PCA (GPU cuML)...")
        reducer = cuPCA(n_components=2)
    else:
        print("  Running PCA (CPU sklearn)...")
        reducer = skPCA(n_components=2)

    coords = reducer.fit_transform(X_scaled)
    var_ratio = reducer.explained_variance_ratio_
    
    pc1_label = f'PC1 ({var_ratio[0]*100:.1f}%)'
    pc2_label = f'PC2 ({var_ratio[1]*100:.1f}%)'
    
    print(f"  PCA 完了: {pc1_label}, {pc2_label}")

    df_all['PC1'] = coords[:, 0]
    df_all['PC2'] = coords[:, 1]
    csv_out_with_pca = os.path.join(results_dir, 'macrophage_combined_with_pca.csv')
    df_all.to_csv(csv_out_with_pca, index=False)

    # =================================================================
    # Step 4: PCA プロット
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 4: PCA プロット生成")
    print("=" * 60)

    apply_publication_style()

    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
    x_margin = (x_max - x_min) * 0.05
    y_margin = (y_max - y_min) * 0.05
    xlims = (x_min - x_margin, x_max + x_margin)
    ylims = (y_min - y_margin, y_max + y_margin)

    # --- 4a: 無色 PCA ---
    fig1 = plt.figure(figsize=(8, 7), dpi=200)
    ax1 = fig1.add_axes([0.1, 0.1, 0.75, 0.8])
    ax1.scatter(coords[:, 0], coords[:, 1], c='#808080', s=2, alpha=0.4)
    ax1.set_xlim(xlims); ax1.set_ylim(ylims)
    ax1.set_xlabel(pc1_label, fontsize=11); ax1.set_ylabel(pc2_label, fontsize=11)
    ax1.set_title('Macrophage Autofluorescence PCA', fontsize=13, fontweight='bold')
    plain_path = os.path.join(results_dir, 'macrophage_pca_plain.png')
    fig1.savefig(plain_path)
    plt.close(fig1)

    # --- 4b: ラベルカラー PCA ---
    fig2 = plt.figure(figsize=(8, 7), dpi=200)
    ax2 = fig2.add_axes([0.1, 0.1, 0.75, 0.8])
    for grp in groups:
        mask = labels == grp
        if mask.any():
            ax2.scatter(coords[mask, 0], coords[mask, 1],
                        c=LABEL_COLORS.get(grp, '#888888'), s=2, alpha=0.4, label=grp)
    ax2.set_xlim(xlims); ax2.set_ylim(ylims)
    ax2.set_xlabel(pc1_label, fontsize=11); ax2.set_ylabel(pc2_label, fontsize=11)
    ax2.set_title('Macrophage Autofluorescence PCA (M0 / M2)', fontsize=13, fontweight='bold')
    ax2.legend(markerscale=5, fontsize=11, loc='best')
    labeled_path = os.path.join(results_dir, 'macrophage_pca_labeled.png')
    fig2.savefig(labeled_path)
    plt.close(fig2)

    # --- 4c: FSC-A カラー PCA ---
    if 'FSC - Area' in df_all.columns:
        fig3 = plt.figure(figsize=(8, 7), dpi=200)
        ax3 = fig3.add_axes([0.1, 0.1, 0.75, 0.8])
        fsc_a = df_all['FSC - Area'].values
        vmin, vmax = np.percentile(fsc_a, [1, 99])
        sc3 = ax3.scatter(coords[:, 0], coords[:, 1], c=fsc_a, cmap='inferno', s=2, alpha=0.4, vmin=vmin, vmax=vmax)
        ax3.set_xlim(xlims); ax3.set_ylim(ylims)
        ax3.set_xlabel(pc1_label, fontsize=11); ax3.set_ylabel(pc2_label, fontsize=11)
        ax3.set_title('Macrophage PCA (colored by FSC-A)', fontsize=13, fontweight='bold')
        cax3 = fig3.add_axes([0.87, 0.1, 0.03, 0.8])
        fig3.colorbar(sc3, cax=cax3, label='FSC-A (Linear)')
        fsc_path = os.path.join(results_dir, 'macrophage_pca_fsca.png')
        fig3.savefig(fsc_path)
        plt.close(fig3)

    # --- 4d: SSC-A カラー PCA ---
    if 'SSC - Area' in df_all.columns:
        fig4 = plt.figure(figsize=(8, 7), dpi=200)
        ax4 = fig4.add_axes([0.1, 0.1, 0.75, 0.8])
        ssc_a = df_all['SSC - Area'].values
        vmin, vmax = np.percentile(ssc_a, [1, 99])
        sc4 = ax4.scatter(coords[:, 0], coords[:, 1], c=ssc_a, cmap='inferno', s=2, alpha=0.4, vmin=vmin, vmax=vmax)
        ax4.set_xlim(xlims); ax4.set_ylim(ylims)
        ax4.set_xlabel(pc1_label, fontsize=11); ax4.set_ylabel(pc2_label, fontsize=11)
        ax4.set_title('Macrophage PCA (colored by SSC-A)', fontsize=13, fontweight='bold')
        cax4 = fig4.add_axes([0.87, 0.1, 0.03, 0.8])
        fig4.colorbar(sc4, cax=cax4, label='SSC-A (Linear)')
        ssc_path = os.path.join(results_dir, 'macrophage_pca_ssca.png')
        fig4.savefig(ssc_path)
        plt.close(fig4)

    print("\nDone!")


def main():
    parser = argparse.ArgumentParser(description='PCA パイプライン')
    parser.add_argument('--experiment', type=str, required=True)
    parser.add_argument('--rack', type=str, required=True)
    parser.add_argument('--groups', type=str, nargs='+', default=None)
    parser.add_argument('--cofactor', type=float, default=None)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    run_macrophage_pca(
        experiment_folder=args.experiment,
        rack_name=args.rack,
        groups=args.groups,
        cofactor=args.cofactor,
        seed=args.seed,
    )

if __name__ == '__main__':
    main()
