"""
マクロファージ自家蛍光 UMAP パイプライン

M0 / M2 マクロファージの自家蛍光スペクトルデータを読み込み、
UMAP で 2D 投影して細胞集団の分布を比較する。

出力:
    - macrophage_combined.csv   : 結合テーブル (38特徴量 + label)
    - macrophage_umap_plain.png : 無色 UMAP
    - macrophage_umap_labeled.png : M0/M2 ラベルカラー UMAP
    - macrophage_spectral_M0.png  : M0 スペクトル密度ヒートマップ
    - macrophage_spectral_M2.png  : M2 スペクトル密度ヒートマップ

Usage:
    python analysis/run_macrophage_umap.py --experiment 'Experiment 2026!06!23 10!55' --rack '24 Tube Rack (5mL) - 1'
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

# GPU UMAP チェック
# ssh接続をして，cudaを有効にしてから使うこと．
try:
    from cuml.manifold import UMAP as cuUMAP
    HAS_CUML = True
except ImportError:
    import umap
    HAS_CUML = False

from config import (
    COFACTOR, EXPERIMENTS, RESULTS_DIR,
    get_experiment_data_dir, apply_publication_style,
)
from src.convert import convert_sraw_to_csv
from src.run_umap_autofluor import find_sraw_fcs_pairs


# =====================================================================
# 定数
# =====================================================================
# FCS から取得する散乱光カラム
SCATTER_COLS = ['FSC - Area', 'FSC - Height', 'SSC - Area', 'SSC - Height']

# M0/M1/M2 のプロット色
LABEL_COLORS = {
    'M0': 'mediumseagreen',# 緑 (見やすさ重視)
    'M1': 'lightcoral',    # パステルレッド
    'M2': 'lightskyblue',  # パステルブルー
}


# =====================================================================
# Step 1-2 : データ読み込み & CSV 結合
# =====================================================================
def load_and_merge(group_name, data_dir, temp_dir):
    """
    指定グループ (M0 / M2) のフォルダから sraw+fcs ペアを読み込み、
    散乱光 + 波長Area の DataFrame を返す。

    Returns
    -------
    df : pd.DataFrame
        38 特徴量 + 'label' 列
    wl_cols : list[str]
        波長カラム名のリスト
    """
    pairs = find_sraw_fcs_pairs(data_dir)
    if not pairs:
        print(f"  Warning: {data_dir} に .sraw/.fcs ペアが見つかりません。")
        return None, None

    frames_wl = []
    frames_ch = []
    wl_cols = None
    ch_cols = None

    for sraw_path, fcs_path in pairs:
        print(f"  Loading {os.path.basename(sraw_path)} ...")

        # sraw → CSV 変換 (波長正規化済み)
        csv_path_ch, csv_path_wl, df_ch, df_wl = convert_sraw_to_csv(sraw_path, output_dir=temp_dir)

        # FCS からスキャッター取得
        _, df_fcs = fcsparser.parse(fcs_path, reformat_meta=True)
        assert len(df_wl) == len(df_fcs), \
            f"Event count mismatch: sraw={len(df_wl)}, fcs={len(df_fcs)}"

        # 波長 Area カラムを抽出
        area_wl = [c for c in df_wl.columns if (c.startswith('Area_') and c.endswith('nm')) or (c.startswith("Height_") and c.endswith('nm'))]
        if wl_cols is None:
            wl_cols = area_wl

        # チャンネル Area/Height カラムを抽出
        area_ch = [c for c in df_ch.columns if (c.startswith('Area_') and 'nm' not in c) or (c.startswith("Height_") and 'nm' not in c)]
        if ch_cols is None:
            ch_cols = area_ch

        # 散乱光カラムを抽出
        scatter_available = [c for c in SCATTER_COLS if c in df_fcs.columns]
        df_scatter = df_fcs[scatter_available].reset_index(drop=True)

        # 波長データ
        df_spectral = df_wl[area_wl].reset_index(drop=True)

        # 結合 (散乱光 + 波長)
        df_combined_wl = pd.concat([df_scatter, df_spectral], axis=1)
        df_combined_wl['label'] = group_name
        frames_wl.append(df_combined_wl)

        # 結合 (散乱光 + チャンネル)
        df_channel = df_ch[area_ch].reset_index(drop=True)
        df_combined_ch = pd.concat([df_scatter, df_channel], axis=1)
        df_combined_ch['label'] = group_name
        frames_ch.append(df_combined_ch)

        # 一時ファイル削除
        try:
            os.remove(csv_path_wl)
            csv_path_ch = csv_path_wl.replace('_wavelength.csv', '_channel.csv')
            if os.path.exists(csv_path_ch):
                os.remove(csv_path_ch)
        except OSError:
            pass

    df_wl_all = pd.concat(frames_wl, ignore_index=True)
    df_ch_all = pd.concat(frames_ch, ignore_index=True)
    print(f"  {group_name}: {len(df_wl_all)} events ({len(pairs)} files)")
    return df_wl_all, df_ch_all, wl_cols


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
def run_macrophage_umap(experiment_folder, rack_name,
                        groups=None, cofactor=None, seed=42):
    """
    Parameters
    ----------
    experiment_folder : str
    rack_name : str
    groups : list[str] or None
        解析するグループ名 (デフォルト: ['M0', 'M1', 'M2'])
    cofactor : float or None
    seed : int
    """
    if cofactor is None:
        cofactor = COFACTOR
    if groups is None:
        groups = ['M1', 'M0', 'M2']

    date_str = EXPERIMENTS.get(experiment_folder, experiment_folder)
    results_dir = os.path.join(RESULTS_DIR, date_str, 'UMAP')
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
            threshold_sq = 0.6
                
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
    # Step 3: UMAP 前処理 & 計算
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 3: UMAP 前処理 & 計算 (波長Area/Heightのみ、散乱光は除外)")
    print("=" * 60)

    # UMAP計算には散乱光 (FSC/SSC) および label を除外したすべての特徴量を使用する
    # さらに冗長なノイズを減らすため、Area特徴量（Area_***nm）のみを使用します
    feature_cols = [c for c in df_all.columns if c != 'label' and c.startswith('Area_') and c.endswith('nm')]
    X = df_all[feature_cols].values
    labels = df_all['label'].values

    print(f"  特徴量次元数: {X.shape[1]}")
    print(f"  総イベント数: {X.shape[0]}")

    # ArcSinh変換 (cofactor=150)
    print(f"  Applying ArcSinh transformation (cofactor={cofactor}) ...")
    X_trans = np.arcsinh(X / cofactor)
    
    # UMAP
    if HAS_CUML:
        print("  Running UMAP (GPU cuML)...")
        reducer = cuUMAP(
            n_components=2, n_neighbors=10, min_dist=0.1,
            random_state=seed, metric='euclidean'
        )
    else:
        print("  Running UMAP (CPU)...")
        reducer = umap.UMAP(
            n_components=2, n_neighbors=10, min_dist=0.1,
            metric='euclidean', n_jobs=-1, low_memory=False,
        )

    coords = reducer.fit_transform(X_trans)
    print(f"  UMAP 完了: shape={coords.shape}")

    # UMAP座標をdf_allに保存してからCSVを再出力 (以後の解析に使えるように)
    df_all['UMAP1'] = coords[:, 0]
    df_all['UMAP2'] = coords[:, 1]
    csv_out_with_umap = os.path.join(results_dir, 'macrophage_combined_with_umap.csv')
    df_all.to_csv(csv_out_with_umap, index=False)
    print(f"  UMAP座標付きCSV 保存: {csv_out_with_umap}")

    # =================================================================
    # Step 4: UMAP プロット (2 枚)
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 4: UMAP プロット生成")
    print("=" * 60)

    apply_publication_style()

    # 全プロットで軸スケールを統一するための設定
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
    x_margin = (x_max - x_min) * 0.05
    y_margin = (y_max - y_min) * 0.05
    xlims = (x_min - x_margin, x_max + x_margin)
    ylims = (y_min - y_margin, y_max + y_margin)

    # --- 4a: 無色 UMAP ---
    fig1 = plt.figure(figsize=(8, 7), dpi=200)
    ax1 = fig1.add_axes([0.1, 0.1, 0.75, 0.8])
    ax1.scatter(
        coords[:, 0], coords[:, 1],
        c='#808080', s=2, alpha=0.4,
    )
    ax1.set_xlim(xlims)
    ax1.set_ylim(ylims)
    ax1.set_xlabel('UMAP 1', fontsize=11)
    ax1.set_ylabel('UMAP 2', fontsize=11)
    ax1.set_title('UMAP', fontsize=13, fontweight='bold')
    plain_path = os.path.join(results_dir, 'macrophage_umap_plain.png')
    fig1.savefig(plain_path)
    plt.close(fig1)
    print(f"  Saved: {plain_path}")

    # --- 4b: ラベルカラー UMAP ---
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
    ax2.set_xlabel('UMAP 1', fontsize=11)
    ax2.set_ylabel('UMAP 2', fontsize=11)
    ax2.set_title('UMAP (M0 / M1 / M2)',
                   fontsize=13, fontweight='bold')
    ax2.legend(markerscale=5, fontsize=11, loc='best')
    labeled_path = os.path.join(results_dir, 'macrophage_umap_labeled.png')
    fig2.savefig(labeled_path)
    plt.close(fig2)
    print(f"  Saved: {labeled_path}")

    # --- 4b-1: 単独ラベルカラー UMAP (Highlighted) ---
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
        ax_single.set_xlabel('UMAP 1', fontsize=11)
        ax_single.set_ylabel('UMAP 2', fontsize=11)
        ax_single.set_title(f'UMAP (Highlighted: {target_grp})',
                       fontsize=13, fontweight='bold')
        ax_single.legend(markerscale=5, fontsize=11, loc='best')
        single_path = os.path.join(results_dir, f'macrophage_umap_highlight_{target_grp}.png')
        fig_single.savefig(single_path)
        plt.close(fig_single)
        print(f"  Saved: {single_path}")

    # --- 4c: FSC-A カラー UMAP ---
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
        ax3.set_xlabel('UMAP 1', fontsize=11)
        ax3.set_ylabel('UMAP 2', fontsize=11)
        ax3.set_title('Macrophage Autofluorescence UMAP (colored by FSC-A)', fontsize=13, fontweight='bold')
        
        cax3 = fig3.add_axes([0.87, 0.1, 0.03, 0.8])
        fig3.colorbar(sc3, cax=cax3, label='FSC-A (Linear)')
        
        fsc_path = os.path.join(results_dir, 'macrophage_umap_fsca.png')
        fig3.savefig(fsc_path)
        plt.close(fig3)
        print(f"  Saved: {fsc_path}")

    # --- 4d: SSC-A カラー UMAP ---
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
        ax4.set_xlabel('UMAP 1', fontsize=11)
        ax4.set_ylabel('UMAP 2', fontsize=11)
        ax4.set_title('Macrophage Autofluorescence UMAP (colored by SSC-A)', fontsize=13, fontweight='bold')
        
        cax4 = fig4.add_axes([0.87, 0.1, 0.03, 0.8])
        fig4.colorbar(sc4, cax=cax4, label='SSC-A (Linear)')
        
        ssc_path = os.path.join(results_dir, 'macrophage_umap_ssca.png')
        fig4.savefig(ssc_path)
        plt.close(fig4)
        print(f"  Saved: {ssc_path}")

    # --- 4e: FSC-A vs SSC-A 散布図 ---
    if 'FSC - Area' in df_all.columns and 'SSC - Area' in df_all.columns:
        fig5, ax5 = plt.subplots(figsize=(8, 7), dpi=200)
        fsc = df_all['FSC - Area'].values
        ssc = df_all['SSC - Area'].values
        
        for target_grp in groups:
            mask = labels == target_grp
            if mask.any():
                color = LABEL_COLORS.get(target_grp, '#888888')
                ax5.scatter(
                    fsc[mask], ssc[mask],
                    c=color, s=2, alpha=0.3, label=target_grp
                )
        
        ax5.set_xlabel('FSC-A (Linear)', fontsize=12)
        ax5.set_ylabel('SSC-A (Linear)', fontsize=12)
        ax5.set_xlim(0, 1.0e6)
        ax5.set_ylim(0, 1.0e6)
        ax5.set_title('FSC-A vs SSC-A Scatter Plot', fontsize=14, fontweight='bold')
        ax5.legend(markerscale=5, loc='best')
        plt.tight_layout()
        fsc_ssc_path = os.path.join(results_dir, 'macrophage_fsc_ssc.png')
        fig5.savefig(fsc_ssc_path, bbox_inches='tight')
        plt.close(fig5)
        print(f"  Saved: {fsc_ssc_path}")

    # --- 4g: 特定ラベルの SSC-A カラー UMAP (背景は全体) ---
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
            ax_sg.set_xlabel('UMAP 1', fontsize=11)
            ax_sg.set_ylabel('UMAP 2', fontsize=11)
            ax_sg.set_title(f'Macrophage UMAP: {target_grp} colored by SSC-A\n(Scale from All Groups)', fontsize=12, fontweight='bold')
            
            if mask.any():
                cax_sg = fig_sg.add_axes([0.87, 0.1, 0.03, 0.8])
                fig_sg.colorbar(sc_sg, cax=cax_sg, label='SSC-A (Linear, All Groups Scale)')
            
            sg_path = os.path.join(results_dir, f'macrophage_umap_ssca_only_{target_grp}.png')
            fig_sg.savefig(sg_path)
            plt.close(fig_sg)
            print(f"  Saved: {sg_path}")

    # --- 4h: 特定ラベルの FSC-A カラー UMAP (背景は全体) ---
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
            ax_fg.set_xlabel('UMAP 1', fontsize=11)
            ax_fg.set_ylabel('UMAP 2', fontsize=11)
            ax_fg.set_title(f'Macrophage UMAP: {target_grp} colored by FSC-A\n(Scale from All Groups)', fontsize=12, fontweight='bold')
            
            if mask.any():
                cax_fg = fig_fg.add_axes([0.87, 0.1, 0.03, 0.8])
                fig_fg.colorbar(sc_fg, cax=cax_fg, label='FSC-A (Linear, All Groups Scale)')
            
            fg_path = os.path.join(results_dir, f'macrophage_umap_fsca_only_{target_grp}.png')
            fig_fg.savefig(fg_path)
            plt.close(fig_fg)
            print(f"  Saved: {fg_path}")

    # =================================================================
    # --- 4f: 特定波長ごとのカラー UMAP (すべての波長) ---
    target_wls = wl_cols
    for wl in target_wls:
        fig_wl = plt.figure(figsize=(8, 7), dpi=200)
        ax_wl = fig_wl.add_axes([0.1, 0.1, 0.75, 0.8])
        # リニアスケールで色付け
        wl_vals = np.maximum(df_all[wl].values, 0)
        vmin, vmax = np.percentile(wl_vals, [1, 99])
        sc_wl = ax_wl.scatter(
            coords[:, 0], coords[:, 1],
            c=wl_vals, cmap='inferno', s=2, alpha=0.4,
            vmin=vmin, vmax=vmax
        )
        ax_wl.set_xlim(xlims)
        ax_wl.set_ylim(ylims)
        ax_wl.set_xlabel('UMAP 1', fontsize=11)
        ax_wl.set_ylabel('UMAP 2', fontsize=11)
        ax_wl.set_title(f'UMAP (colored by {wl}, Linear)', fontsize=13, fontweight='bold')
        
        cax_wl = fig_wl.add_axes([0.87, 0.1, 0.03, 0.8])
        fig_wl.colorbar(sc_wl, cax=cax_wl, label=f'{wl} (Linear)')
        
        wl_safe = wl.replace('.', '_').replace(' ', '_')
        wl_path = os.path.join(results_dir, f'macrophage_umap_{wl_safe}.png')
        fig_wl.savefig(wl_path)
        plt.close(fig_wl)
        print(f"  Saved: {wl_path}")

    # =================================================================
    # --- 4i: Custom Ratio UMAPs (細胞サイズ補正 & 酸化還元比) ---
    if 'FSC - Area' in df_all.columns and 'SSC - Area' in df_all.columns and 'Area_450.0nm' in df_all.columns and 'Area_524.2nm' in df_all.columns:
        fsc_pos = np.clip(df_all['FSC - Area'].values, 1.0, None)
        ssc_pos = np.clip(df_all['SSC - Area'].values, 1.0, None)
        fad_pos = np.clip(df_all['Area_524.2nm'].values, 1.0, None)
        nadh_pos = np.clip(df_all['Area_450.0nm'].values, 0.0, None)
        
        custom_features = {
            '450nm_/_FSC_Area': nadh_pos / fsc_pos,
            '450nm_/_SSC_Area': nadh_pos / ssc_pos,
            '450nm_/_524nm_Area': nadh_pos / fad_pos
        }
        
        for feature_name, vals in custom_features.items():
            fig_cf = plt.figure(figsize=(8, 7), dpi=200)
            ax_cf = fig_cf.add_axes([0.1, 0.1, 0.75, 0.8])
            
            # Ratio は外れ値が大きくなりやすいため 5% - 95% などを利用
            vmin, vmax = np.percentile(vals, [2, 98])
            sc_cf = ax_cf.scatter(
                coords[:, 0], coords[:, 1],
                c=vals, cmap='inferno', s=2, alpha=0.5,
                vmin=vmin, vmax=vmax
            )
            ax_cf.set_xlim(xlims)
            ax_cf.set_ylim(ylims)
            ax_cf.set_xlabel('UMAP 1', fontsize=11)
            ax_cf.set_ylabel('UMAP 2', fontsize=11)
            ax_cf.set_title(f'Macrophage UMAP: {feature_name}', fontsize=12, fontweight='bold')
            
            cax_cf = fig_cf.add_axes([0.87, 0.1, 0.03, 0.8])
            fig_cf.colorbar(sc_cf, cax=cax_cf, label=feature_name)
            
            feature_safe = feature_name.replace('/', 'div').replace(' ', '_').replace('.', '_')
            cf_path = os.path.join(results_dir, f'macrophage_umap_custom_{feature_safe}.png')
            fig_cf.savefig(cf_path)
            plt.close(fig_cf)
            print(f"  Saved: {cf_path}")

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
    # terminalに出力する
    print(f"\n{'=' * 60}")
    print("Step 6: 平均スペクトル波形のオーバーラッププロット生成")
    print("=" * 60)
    
    # プロットの枠を決定
    fig_mean, ax_mean = plt.subplots(figsize=(10, 6), dpi=200)
    
    # M0 M1 M2のそれぞれをプロットするループ
    # groups変数にある表現型の数だけループする
    for grp in groups:
        # ゲートされた生細胞を使用
        # 表現型ごとにラベルを付与する．はじめはラベルなし状態．
        mask_gated = df_all['label'] == grp
        if mask_gated.any():
            # ゲートされており，かつ列名は_Areaで始まるもののみを使用
            data_wl_gated = df_all.loc[mask_gated, area_wl_cols].values
            # ラベル付けした生細胞の数千行に対し，各波長ごとの平均値を算出する
            mean_spectrum = np.mean(data_wl_gated, axis=0)
            # M0,M1,M2ごとに色分け
            color = LABEL_COLORS.get(grp, 'black')
            # 表現型ごとに色分けしてプロット
            ax_mean.plot(wl_values, mean_spectrum, label=f'{grp} (n={mask_gated.sum()})', 
                         color=color, linewidth=2.5, alpha=0.9)
    
    # 軸ラベルやタイトル，凡例の設定
    ax_mean.set_xlabel('Wavelength (nm)', fontsize=12)
    ax_mean.set_ylabel('Mean Fluorescence Intensity (a.u.)', fontsize=12)
    ax_mean.set_title('Average Autofluorescence Spectral (Gated Cells)', fontsize=14, fontweight='bold')
    ax_mean.legend(loc='best', fontsize=11)
    
    # 平均スペクトル波形のオーバーラッププロットを保存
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

    args = parser.parse_args()
    run_macrophage_umap(
        experiment_folder=args.experiment,
        rack_name=args.rack,
        groups=args.groups,
        cofactor=args.cofactor,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
