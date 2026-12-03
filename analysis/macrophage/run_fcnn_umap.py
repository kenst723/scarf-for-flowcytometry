"""
FCNN特徴量ベースのUMAP生成スクリプト

学習済みFCNNモデル、スケーラー、ラベルエンコーダーを読み込み、
任意のデータ（ダブレット/デブリゲーティング後）に対して
FCNNによる特徴量抽出を行い、UMAPと各蛍光波長での色付けプロットを作成します。

Usage:
    python analysis/macrophage/run_fcnn_umap.py --experiment 'Experiment 2026!06!23 10!55' --rack '24 Tube Rack (5mL) - 1'
"""

import os
import sys
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
from sklearn.mixture import GaussianMixture
import fcsparser

# GPU UMAP チェック
try:
    from cuml.manifold import UMAP as cuUMAP
    HAS_CUML = True
except ImportError:
    import umap
    HAS_CUML = False

# プロジェクトルート追加
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from config import (
    COFACTOR, EXPERIMENTS, RESULTS_DIR,
    get_experiment_data_dir, apply_publication_style
)
# 学習スクリプトからモデルアーキテクチャをインポート
from analysis.macrophage.run_macrophage_fcnn import MacrophageFCNN
from src.macrophage_io import SCATTER_COLS, load_and_merge_wavelength as load_and_merge_data

LABEL_COLORS = {'M0': '#2ca02c', 'M1': '#d62728', 'M2': '#1f77b4'}


def run_fcnn_umap(experiment_folder, rack_name, groups, cofactor, seed=42):
    # 再現性
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n★ Device: {device}")

    date_str = EXPERIMENTS.get(experiment_folder, experiment_folder)
    results_dir = os.path.join(RESULTS_DIR, date_str, 'FCNN')
    umap_dir = os.path.join(results_dir, 'UMAP_Inference')
    os.makedirs(umap_dir, exist_ok=True)
    
    temp_dir = os.path.join(umap_dir, '_temp_umap')
    os.makedirs(temp_dir, exist_ok=True)

    # 必要なモデルファイルのチェック
    model_path = os.path.join(results_dir, 'fcnn_model.pth')
    scaler_path = os.path.join(results_dir, 'fcnn_scaler.pkl')
    le_path = os.path.join(results_dir, 'fcnn_label_encoder.pkl')
    
    for p in [model_path, scaler_path, le_path]:
        if not os.path.exists(p):
            print(f"Error: 必要な学習済みファイルが見つかりません -> {p}")
            print("先に run_macrophage_fcnn.py を実行してモデルを学習させてください。")
            return

    # =================================================================
    # Step 1: データ読み込み
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 1: データの読み込み")
    print("=" * 60)
    
    all_frames = []
    wl_cols = None

    for grp in groups:
        grp_dir = os.path.join(get_experiment_data_dir(experiment_folder), rack_name, grp)
        if not os.path.isdir(grp_dir):
            print(f"  Warning: {grp_dir} が見つかりません。スキップします。")
            continue
        df, wc = load_and_merge_data(grp, grp_dir, temp_dir)
        if df is not None:
            all_frames.append(df)
            if wl_cols is None:
                wl_cols = wc

    if not all_frames:
        print("Error: 有効なデータが見つかりませんでした。")
        return

    df_all = pd.concat(all_frames, ignore_index=True)
    
    try:
        os.rmdir(temp_dir)
    except OSError:
        pass

    # =================================================================
    # Step 1.5: 自動ゲーティング (Singlet & GMM)
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 1.5: 自動ゲーティング (Singlet & GMM)")
    print("=" * 60)
    
    # 1. Singlet Gating
    if 'FSC - Area' in df_all.columns and 'FSC - Height' in df_all.columns:
        print("  Running Singlet Gating on FSC-A / FSC-H ...")
        df_all['singlet_keep'] = False

        for grp in groups:
            mask_grp = df_all['label'] == grp
            if not mask_grp.any(): continue
            fsc_a = df_all.loc[mask_grp, 'FSC - Area'].values
            fsc_h = df_all.loc[mask_grp, 'FSC - Height'].values
            valid_mask = fsc_h > 0
            ratio = np.zeros_like(fsc_a)
            ratio[valid_mask] = fsc_a[valid_mask] / fsc_h[valid_mask]
            
            q25, q75 = np.percentile(ratio[valid_mask], [25, 75])
            iqr = q75 - q25
            lower_bound = q25 - 1.5 * iqr
            upper_bound = q75 + 1.5 * iqr

            singlet_idx = valid_mask & (ratio >= lower_bound) & (ratio <= upper_bound)
            temp_keep = np.zeros(mask_grp.sum(), dtype=bool)
            temp_keep[singlet_idx] = True
            df_all.loc[mask_grp, 'singlet_keep'] = temp_keep
        
        df_all = df_all[df_all['singlet_keep']].copy()
        df_all.drop(columns=['singlet_keep'], inplace=True)

    # 2. Main Population Gating (FSC-A vs SSC-A GMM)
    if 'FSC - Area' in df_all.columns and 'SSC - Area' in df_all.columns:
        print("  Running GMM on FSC-A / SSC-A ...")
        df_all['gate_keep'] = False
        
        for grp in groups:
            mask_grp = df_all['label'] == grp
            if not mask_grp.any(): continue
            fsc_grp = np.arcsinh(df_all.loc[mask_grp, 'FSC - Area'].values / cofactor)
            ssc_grp = np.arcsinh(df_all.loc[mask_grp, 'SSC - Area'].values / cofactor)
            X_gate_grp = np.column_stack([fsc_grp, ssc_grp])
            
            gmm = GaussianMixture(n_components=2, random_state=seed)
            preds = gmm.fit_predict(X_gate_grp)
            main_comp = np.argmax(gmm.weights_)
            
            center = gmm.means_[main_comp]
            covar = gmm.covariances_[main_comp]
            diff = X_gate_grp - center
            inv_covar = np.linalg.inv(covar)
            mahalanobis_sq = np.sum(np.dot(diff, inv_covar) * diff, axis=1)
            
            threshold_sq = 1.5 if grp == 'M1' else (1.8 if grp == 'M0' else 2.5)
            keep_idx = (preds == main_comp) & (mahalanobis_sq < threshold_sq)
            
            temp_keep = np.zeros(mask_grp.sum(), dtype=bool)
            temp_keep[keep_idx] = True
            df_all.loc[mask_grp, 'gate_keep'] = temp_keep
            
        df_all = df_all[df_all['gate_keep']].copy()
        df_all.drop(columns=['gate_keep'], inplace=True)

    print(f"  ゲーティング後データ Shape: {df_all.shape}")

    # =================================================================
    # Step 2: モデル・スケーラー読み込みと特徴量抽出
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 2: モデル読み込みと特徴抽出")
    print("=" * 60)
    
    # 読み込み
    scaler = joblib.load(scaler_path)
    le = joblib.load(le_path)
    print("  Loaded Scaler and LabelEncoder.")
    
    feature_cols = [c for c in df_all.columns if c != 'label']
    X = df_all[feature_cols].values.astype(np.float32)
    y_labels = df_all['label'].values
    
    X_trans = np.arcsinh(X / cofactor).astype(np.float32)
    X_scaled = scaler.transform(X_trans).astype(np.float32)  # fit_transform ではなく transform

    # モデル構築と重み読み込み
    input_dim = X_scaled.shape[1]
    num_classes = len(le.classes_)
    model = MacrophageFCNN(input_dim=input_dim, num_classes=num_classes).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("  Loaded FCNN Model.")

    # 特徴量抽出
    X_tensor = torch.from_numpy(X_scaled).to(device)
    with torch.no_grad():
        features = model.extract_features(X_tensor).cpu().numpy()
    
    print(f"  抽出された特徴量の次元: {features.shape}")

    # =================================================================
    # Step 3: UMAP 実行とプロット
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 3: UMAP 実行と各種プロット生成")
    print("=" * 60)
    
    apply_publication_style()
    
    print("  Running UMAP on FCNN features...")
    if HAS_CUML:
        reducer = cuUMAP(n_components=2, n_neighbors=60, min_dist=0.5, random_state=seed)
    else:
        reducer = umap.UMAP(n_components=2, n_neighbors=120, min_dist=0.5, n_jobs=-1, random_state=seed)
    
    coords = reducer.fit_transform(features)
    
    # 全プロットで軸を統一するための min/max + margin 計算
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
    x_margin = (x_max - x_min) * 0.05
    y_margin = (y_max - y_min) * 0.05
    xlim = (x_min - x_margin, x_max + x_margin)
    ylim = (y_min - y_margin, y_max + y_margin)

    # 3-1. クラス（表現型）ごとのプロット
    fig, ax = plt.subplots(figsize=(8, 7), dpi=200)
    for grp in le.classes_:
        mask = y_labels == grp
        c = LABEL_COLORS.get(grp, 'gray')
        ax.scatter(coords[mask, 0], coords[mask, 1], c=c, s=5, alpha=0.5, label=grp)
    
    ax.set_xlabel('UMAP 1', fontsize=12)
    ax.set_ylabel('UMAP 2', fontsize=12)
    ax.set_title('UMAP of FCNN Learned Features', fontsize=14, fontweight='bold')
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.legend(markerscale=3, fontsize=11)
    plt.tight_layout()
    out_path = os.path.join(umap_dir, 'fcnn_umap_phenotype.png')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved Phenotype UMAP: {out_path}")
    
    # 3-2. 各波長（蛍光強度）ごとのプロット
    # 蛍光強度としてArcSinh変換済みの値 (X_trans) を用いる
    print(f"  Generating intensity plots for {len(wl_cols)} channels...")
    
    indiv_dir = os.path.join(umap_dir, 'Individual_Intensities')
    os.makedirs(indiv_dir, exist_ok=True)
    
    num_cols = 4
    num_rows = int(np.ceil(len(wl_cols) / num_cols))
    fig_wl, axes = plt.subplots(num_rows, num_cols, figsize=(5 * num_cols, 4.5 * num_rows), dpi=150)
    axes = axes.flatten()
    
    for i, wl in enumerate(wl_cols):
        ax = axes[i]
        col_idx = feature_cols.index(wl)
        # 色付けには正規化前（ArcSinh変換後）の強度を使用
        intensity = X_trans[:, col_idx]
        
        # 外れ値の影響を防ぐため、1%~99%パーセンタイルでクリップして色付け
        vmin, vmax = np.percentile(intensity, [1, 99])
        
        # --- 結合画像 (一覧) 用のプロット ---
        scatter = ax.scatter(coords[:, 0], coords[:, 1], c=intensity, cmap='viridis',
                             s=0.5, alpha=0.6, vmin=vmin, vmax=vmax)
        
        ax.set_title(wl, fontsize=12, fontweight='bold')
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel('UMAP 1', fontsize=10)
        ax.set_ylabel('UMAP 2', fontsize=10)
        fig_wl.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)

        # --- 個別画像としてのプロット保存 ---
        fig_single, ax_single = plt.subplots(figsize=(6, 5), dpi=150)
        scatter_single = ax_single.scatter(coords[:, 0], coords[:, 1], c=intensity, cmap='viridis',
                                           s=1, alpha=0.6, vmin=vmin, vmax=vmax)
        ax_single.set_title(f'FCNN UMAP - {wl}', fontsize=14, fontweight='bold')
        ax_single.set_xlim(xlim)
        ax_single.set_ylim(ylim)
        ax_single.set_xlabel('UMAP 1', fontsize=12)
        ax_single.set_ylabel('UMAP 2', fontsize=12)
        fig_single.colorbar(scatter_single, ax=ax_single, fraction=0.046, pad=0.04)
        
        safe_wl = wl.replace(' - ', '_').replace(' ', '_')
        single_out_path = os.path.join(indiv_dir, f'fcnn_umap_{safe_wl}.png')
        fig_single.savefig(single_out_path, bbox_inches='tight')
        plt.close(fig_single)

    # 余った subplot を非表示にする
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
        
    fig_wl.suptitle('FCNN-UMAP colored by Fluorescence Intensity (ArcSinh)', 
                    fontsize=20, fontweight='bold', y=1.02)
    plt.tight_layout()
    wl_path = os.path.join(umap_dir, 'fcnn_umap_intensities.png')
    fig_wl.savefig(wl_path, bbox_inches='tight')
    plt.close(fig_wl)
    print(f"  Saved Intensity UMAPs: {wl_path}")
    
    print(f"\n{'=' * 60}")
    print(f"All inference UMAP results saved to: {umap_dir}")
    print("Done!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FCNN特徴量ベースのUMAP生成スクリプト')
    parser.add_argument('--experiment', type=str, required=True, help='実験フォルダ名')
    parser.add_argument('--rack', type=str, required=True, help='ラック名')
    parser.add_argument('--groups', type=str, nargs='+', default=['M0', 'M1', 'M2'], help='分類グループ名')
    parser.add_argument('--cofactor', type=float, default=COFACTOR, help='ArcSinh変換のcofactor')
    parser.add_argument('--seed', type=int, default=42, help='乱数シード')

    args = parser.parse_args()
    run_fcnn_umap(
        experiment_folder=args.experiment,
        rack_name=args.rack,
        groups=args.groups,
        cofactor=args.cofactor,
        seed=args.seed
    )
