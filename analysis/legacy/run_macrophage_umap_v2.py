"""
マクロファージ自家蛍光 UMAP パイプライン (v2: 先行研究2段階正規化方式)

先行研究と同じ前処理を適用:
  ステップ3: 蛍光総和正規化 — 各チャンネル値を全チャンネル総和で割る
  ステップ4: M0基準正規化   — (x - mean_M0) / mean_M0 で変化率に変換

特徴量: Height_*nm (34チャンネル) のみ使用
散乱光: ゲーティング専用 (UMAP特徴量には含めない)

出力:
    - macrophage_combined_v2.csv            : 結合テーブル (正規化済み + label)
    - macrophage_combined_with_umap_v2.csv  : UMAP 座標付き
    - macrophage_umap_v2_plain.png          : 無色 UMAP
    - macrophage_umap_v2_labeled.png        : M0/M2 ラベルカラー UMAP
    - macrophage_umap_v2_highlight_*.png    : 各グループハイライト UMAP
    - macrophage_spectral_v2_*.png          : スペクトル密度ヒートマップ
    - macrophage_normalization_diagnostic.png: 正規化診断プロット

Usage:
    python analysis/run_macrophage_umap_v2.py \\
        --experiment 'Experiment 2026!06!18 9!05' \\
        --rack '24 Tube Rack (5mL) - 1'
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

# GPU UMAP チェック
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
# FCS から取得する散乱光カラム (ゲーティング専用)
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
    散乱光 + 波長 Height の DataFrame を返す。

    Returns
    -------
    df : pd.DataFrame
        散乱光 + Height_*nm + 'label' 列
    height_wl_cols : list[str]
        Height 波長カラム名のリスト (34チャンネル)
    """
    pairs = find_sraw_fcs_pairs(data_dir)
    if not pairs:
        print(f"  Warning: {data_dir} に .sraw/.fcs ペアが見つかりません。")
        return None, None

    frames = []
    height_wl_cols = None

    for sraw_path, fcs_path in pairs:
        print(f"  Loading {os.path.basename(sraw_path)} ...")

        # sraw → CSV 変換 (波長帯域幅補正済み)
        _, csv_path_wl, _, df_wl = convert_sraw_to_csv(sraw_path, output_dir=temp_dir)

        # FCS からスキャッター取得
        _, df_fcs = fcsparser.parse(fcs_path, reformat_meta=True)
        assert len(df_wl) == len(df_fcs), \
            f"Event count mismatch: sraw={len(df_wl)}, fcs={len(df_fcs)}"

        # Height 波長カラムのみ抽出 (先行研究に倣い Height データのみ使用)
        h_wl = [c for c in df_wl.columns
                if c.startswith('Height_') and c.endswith('nm')]
        if height_wl_cols is None:
            height_wl_cols = h_wl

        # 散乱光カラムを抽出 (ゲーティング専用)
        scatter_available = [c for c in SCATTER_COLS if c in df_fcs.columns]
        df_scatter = df_fcs[scatter_available].reset_index(drop=True)

        # 波長 Height データ
        df_spectral = df_wl[h_wl].reset_index(drop=True)

        # 結合 (散乱光 + Height波長)
        df_combined = pd.concat([df_scatter, df_spectral], axis=1)
        df_combined['label'] = group_name
        frames.append(df_combined)

        # 一時ファイル削除
        try:
            os.remove(csv_path_wl)
            csv_path_ch = csv_path_wl.replace('_wavelength.csv', '_channel.csv')
            if os.path.exists(csv_path_ch):
                os.remove(csv_path_ch)
        except OSError:
            pass

    df = pd.concat(frames, ignore_index=True)
    print(f"  {group_name}: {len(df)} events ({len(pairs)} files)")
    return df, height_wl_cols


# =====================================================================
# 2段階正規化 (先行研究方式)
# =====================================================================
def normalize_two_stage(X, labels, reference_label='M0'):
    """
    先行研究と同じ2段階正規化を適用する。

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_channels)
        生の蛍光 Height データ (帯域幅補正済み)
    labels : np.ndarray, shape (n_samples,)
        各細胞のグループラベル
    reference_label : str
        基準とするグループ (デフォルト: 'M0')

    Returns
    -------
    X_normalized : np.ndarray, shape (n_samples, n_channels)
        2段階正規化済みデータ
    valid_mask : np.ndarray, shape (n_samples,), dtype=bool
        有効な細胞のマスク (総和が0の細胞は False)
    diagnostics : dict
        正規化の診断情報
    """
    n_samples, n_channels = X.shape

    # -----------------------------------------------------------------
    # ステップ3: 蛍光総和正規化
    #   x_norm_i = x_i / Σ(x_1 ... x_34)
    #   各細胞のスペクトルを「形状」に変換（ブロードバンド強度差を除去）
    # -----------------------------------------------------------------
    total_intensity = X.sum(axis=1)  # shape (n_samples,)

    # 総和が0以下の細胞は除外 (全チャンネルが0 = 有効なシグナルなし)
    valid_mask = total_intensity > 0
    n_invalid = np.sum(~valid_mask)
    if n_invalid > 0:
        print(f"  Warning: {n_invalid} cells with zero total intensity will be excluded.")

    X_step3 = np.zeros_like(X, dtype=np.float64)
    X_step3[valid_mask] = X[valid_mask] / total_intensity[valid_mask, np.newaxis]

    print(f"  Step 3 (total-sum normalization): done")
    print(f"    Valid cells: {np.sum(valid_mask)} / {n_samples}")
    print(f"    X_step3 range: [{X_step3[valid_mask].min():.6f}, {X_step3[valid_mask].max():.6f}]")
    print(f"    X_step3 sum per cell (should be ~1.0): {X_step3[valid_mask].sum(axis=1).mean():.6f}")

    # -----------------------------------------------------------------
    # ステップ4: M0基準の相対変化率
    #   x_final_i = (x_norm_i - mean_M0_i) / mean_M0_i
    #   M0からの各波長の変化率（指紋データ）に変換
    # -----------------------------------------------------------------
    ref_mask = (labels == reference_label) & valid_mask
    n_ref = np.sum(ref_mask)
    if n_ref == 0:
        raise ValueError(f"No valid cells found for reference label '{reference_label}'.")

    mean_M0 = X_step3[ref_mask].mean(axis=0)  # shape (n_channels,)

    print(f"  Step 4 (M0-baseline normalization): reference={reference_label}, n={n_ref}")
    print(f"    mean_M0 range: [{mean_M0.min():.6f}, {mean_M0.max():.6f}]")

    # ゼロ除算防止: mean_M0 が極端に小さいチャンネルは小さな定数で置換
    epsilon = 1e-10
    mean_M0_safe = mean_M0.copy()
    zero_channels = mean_M0_safe < epsilon
    n_zero_ch = np.sum(zero_channels)
    if n_zero_ch > 0:
        print(f"    Warning: {n_zero_ch} channels with near-zero M0 mean. "
              f"Using epsilon={epsilon} to avoid division by zero.")
        mean_M0_safe[zero_channels] = epsilon

    X_step4 = np.zeros_like(X_step3)
    X_step4[valid_mask] = (X_step3[valid_mask] - mean_M0[np.newaxis, :]) / mean_M0_safe[np.newaxis, :]

    print(f"    X_final range: [{X_step4[valid_mask].min():.4f}, {X_step4[valid_mask].max():.4f}]")

    # M0 の変化率は ~0 付近に集中しているはず
    ref_final = X_step4[ref_mask]
    print(f"    M0 final mean (should be ~0): {ref_final.mean():.6f}")
    print(f"    M0 final std: {ref_final.std():.6f}")

    # 非M0グループの統計
    for lbl in np.unique(labels):
        if lbl == reference_label:
            continue
        grp_mask = (labels == lbl) & valid_mask
        if grp_mask.any():
            grp_final = X_step4[grp_mask]
            print(f"    {lbl} final mean: {grp_final.mean():.6f}, std: {grp_final.std():.6f}")

    diagnostics = {
        'mean_M0': mean_M0,
        'mean_M0_safe': mean_M0_safe,
        'n_ref': n_ref,
        'n_invalid': n_invalid,
        'zero_channels': zero_channels,
    }

    return X_step4, valid_mask, diagnostics


# =====================================================================
# 正規化診断プロット
# =====================================================================
def plot_normalization_diagnostics(X_raw, X_step3, X_step4, labels, groups,
                                  wl_values, diagnostics, output_path):
    """
    正規化の各ステップの結果を可視化する診断プロット。
    """
    apply_publication_style()
    fig, axes = plt.subplots(2, 3, figsize=(20, 12), dpi=200)

    colors_map = LABEL_COLORS

    # --- (0,0): 生データのスペクトル (各グループの平均 ± std) ---
    ax = axes[0, 0]
    for grp in groups:
        mask = labels == grp
        if not mask.any():
            continue
        mean_spec = X_raw[mask].mean(axis=0)
        std_spec = X_raw[mask].std(axis=0)
        color = colors_map.get(grp, '#888888')
        ax.plot(wl_values, mean_spec, color=color, linewidth=2, label=grp)
        ax.fill_between(wl_values, mean_spec - std_spec, mean_spec + std_spec,
                        color=color, alpha=0.15)
    ax.set_xlabel('Wavelength (nm)', fontsize=11)
    ax.set_ylabel('Raw Height Intensity', fontsize=11)
    ax.set_title('Raw Spectra (Mean ± Std)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- (0,1): ステップ3後のスペクトル (形状正規化) ---
    ax = axes[0, 1]
    for grp in groups:
        mask = labels == grp
        if not mask.any():
            continue
        mean_spec = X_step3[mask].mean(axis=0)
        std_spec = X_step3[mask].std(axis=0)
        color = colors_map.get(grp, '#888888')
        ax.plot(wl_values, mean_spec, color=color, linewidth=2, label=grp)
        ax.fill_between(wl_values, mean_spec - std_spec, mean_spec + std_spec,
                        color=color, alpha=0.15)
    ax.set_xlabel('Wavelength (nm)', fontsize=11)
    ax.set_ylabel('Normalized Intensity (fraction)', fontsize=11)
    ax.set_title('Step 3: Total-Sum Normalized (Mean ± Std)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- (0,2): ステップ4後のスペクトル (M0基準変化率) ---
    ax = axes[0, 2]
    for grp in groups:
        mask = labels == grp
        if not mask.any():
            continue
        mean_spec = X_step4[mask].mean(axis=0)
        std_spec = X_step4[mask].std(axis=0)
        color = colors_map.get(grp, '#888888')
        ax.plot(wl_values, mean_spec, color=color, linewidth=2, label=grp)
        ax.fill_between(wl_values, mean_spec - std_spec, mean_spec + std_spec,
                        color=color, alpha=0.15)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.set_xlabel('Wavelength (nm)', fontsize=11)
    ax.set_ylabel('Relative Change from M0', fontsize=11)
    ax.set_title('Step 4: M0-Baseline Normalized (Mean ± Std)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- (1,0): M0基準スペクトル（mean_M0ベクトル） ---
    ax = axes[1, 0]
    mean_M0 = diagnostics['mean_M0']
    ax.plot(wl_values, mean_M0, color='#2196F3', linewidth=2, marker='o', markersize=3)
    ax.set_xlabel('Wavelength (nm)', fontsize=11)
    ax.set_ylabel('M0 Mean (Step 3 output)', fontsize=11)
    ax.set_title('M0 Reference Spectrum (Baseline)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # --- (1,1): ステップ4の値分布（全チャンネル集約ヒストグラム） ---
    ax = axes[1, 1]
    for grp in groups:
        mask = labels == grp
        if not mask.any():
            continue
        vals = X_step4[mask].ravel()
        color = colors_map.get(grp, '#888888')
        ax.hist(vals, bins=200, density=True, alpha=0.5,
                color=color, label=grp, edgecolor='none')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.set_xlabel('Relative Change from M0', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Step 4 Value Distribution (All Channels)', fontsize=12, fontweight='bold')
    ax.set_xlim(-2, 2)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- (1,2): チャンネルごとの M0 vs M2 の変化率ヒートマップ ---
    ax = axes[1, 2]
    change_matrix = []
    group_labels_for_heatmap = []
    for grp in groups:
        mask = labels == grp
        if not mask.any():
            continue
        mean_change = X_step4[mask].mean(axis=0)
        change_matrix.append(mean_change)
        group_labels_for_heatmap.append(grp)
    if change_matrix:
        change_matrix = np.array(change_matrix)
        im = ax.imshow(change_matrix, aspect='auto', cmap='RdBu_r',
                       vmin=-0.5, vmax=0.5)
        ax.set_yticks(range(len(group_labels_for_heatmap)))
        ax.set_yticklabels(group_labels_for_heatmap, fontsize=11)
        # x 軸はチャンネルインデックス
        tick_positions = np.arange(0, len(wl_values), max(1, len(wl_values) // 8))
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([f'{wl_values[i]:.0f}' for i in tick_positions],
                           fontsize=9, rotation=45)
        ax.set_xlabel('Wavelength (nm)', fontsize=11)
        ax.set_title('Mean Relative Change per Channel', fontsize=12, fontweight='bold')
        fig.colorbar(im, ax=ax, label='Relative Change', shrink=0.8)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# =====================================================================
# スペクトル密度プロット
# =====================================================================
def plot_spectral_density_from_array(data, wl_values, title, output_path):
    """
    2D numpy 配列からスペクトル密度ヒートマップを生成する。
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
def run_macrophage_umap_v2(experiment_folder, rack_name,
                           groups=None, seed=42):
    """
    Parameters
    ----------
    experiment_folder : str
    rack_name : str
    groups : list[str] or None
        解析するグループ名 (デフォルト: ['M0', 'M2'])
    seed : int
    """
    if groups is None:
        groups = ['M1', 'M0', 'M2']

    # cofactor はゲーティングの ArcSinh のみに使用
    cofactor = COFACTOR

    date_str = EXPERIMENTS.get(experiment_folder, experiment_folder)
    results_dir = os.path.join(RESULTS_DIR, date_str, 'UMAP_v2')
    os.makedirs(results_dir, exist_ok=True)

    temp_dir = os.path.join(results_dir, '_temp_macrophage_v2')
    os.makedirs(temp_dir, exist_ok=True)

    # =================================================================
    # Step 1-2: データ読み込み & CSV 結合
    # =================================================================
    print("=" * 60)
    print("Step 1-2: データ読み込み & CSV 結合テーブル作成 (Height のみ)")
    print("=" * 60)

    all_frames = []
    height_wl_cols = None

    for grp in groups:
        grp_dir = os.path.join(
            get_experiment_data_dir(experiment_folder), rack_name, grp
        )
        if not os.path.isdir(grp_dir):
            print(f"  Warning: {grp_dir} が見つかりません。スキップします。")
            continue
        df, hwc = load_and_merge(grp, grp_dir, temp_dir)
        if df is not None:
            all_frames.append(df)
            if height_wl_cols is None:
                height_wl_cols = hwc

    if not all_frames:
        print("Error: 有効なデータが見つかりませんでした。")
        return

    df_all = pd.concat(all_frames, ignore_index=True)
    csv_out = os.path.join(results_dir, 'macrophage_combined_v2.csv')
    df_all.to_csv(csv_out, index=False)
    print(f"\n  結合 CSV 保存: {csv_out}")
    print(f"  Shape: {df_all.shape}  (列: {list(df_all.columns)})")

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
        singlet_path = os.path.join(results_dir, 'macrophage_gating_singlet_v2.png')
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
        apply_publication_style()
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
            threshold_sq = 1.0
                
            keep_idx = (preds == main_comp) & (mahalanobis_sq < threshold_sq)
            
            temp_keep = np.zeros(mask_grp.sum(), dtype=bool)
            temp_keep[keep_idx] = True
            
            df_all.loc[mask_grp, 'gate_keep'] = temp_keep
            
            print(f"  [{grp}] Gated out {np.sum(~temp_keep)} events. "
                  f"Keeping {np.sum(temp_keep)} events.")
            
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
            density_path = os.path.join(results_dir, f'macrophage_gating_density_v2_{grp}.png')
            fig_d.savefig(density_path)
            plt.close(fig_d)
            print(f"  Saved density gating plot: {density_path}")

            # ゲーティング結果のプロット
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
        ax_gate.set_title('Auto-Gating Result (Per-Group GMM n=3)',
                          fontsize=14, fontweight='bold')
        ax_gate.legend(markerscale=5)
        plt.tight_layout()
        gate_path = os.path.join(results_dir, 'macrophage_gating_fsc_ssc_v2.png')
        fig_gate.savefig(gate_path)
        plt.close(fig_gate)
        print(f"  Saved gating plot: {gate_path}")

        # フィルタリング適用
        df_all = df_all[gate_mask].copy()
        df_all.drop(columns=['gate_keep'], inplace=True)

    # =================================================================
    # Step 3-4: 先行研究2段階正規化
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 3-4: 先行研究2段階正規化 (Height_*nm 34チャンネル)")
    print("=" * 60)

    labels = df_all['label'].values

    # Height 波長カラムのみ抽出
    feature_cols = [c for c in height_wl_cols if c in df_all.columns]
    X_raw = df_all[feature_cols].values.astype(np.float64)

    print(f"  特徴量次元数: {X_raw.shape[1]} (Height channels)")
    print(f"  総イベント数: {X_raw.shape[0]}")

    # 2段階正規化を適用
    X_normalized, valid_mask, diagnostics = normalize_two_stage(
        X_raw, labels, reference_label='M0'
    )

    # 無効な細胞を除外
    if not np.all(valid_mask):
        print(f"\n  Removing {np.sum(~valid_mask)} invalid cells ...")
        df_all = df_all[valid_mask].copy()
        X_raw = X_raw[valid_mask]
        X_normalized = X_normalized[valid_mask]
        labels = labels[valid_mask]
        print(f"  Remaining cells: {len(df_all)}")

    # 波長値を抽出
    wl_values = [float(c.replace('Height_', '').replace('nm', ''))
                 for c in feature_cols]

    # ステップ3のデータ (診断プロット用に計算)
    total_intensity = X_raw.sum(axis=1)
    X_step3 = X_raw / total_intensity[:, np.newaxis]

    # =================================================================
    # Step 3.5: 正規化診断プロット
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 3.5: 正規化診断プロット生成")
    print("=" * 60)

    plot_normalization_diagnostics(
        X_raw, X_step3, X_normalized, labels, groups,
        wl_values, diagnostics,
        os.path.join(results_dir, 'macrophage_normalization_diagnostic.png')
    )

    # =================================================================
    # Step 5: UMAP 計算 (正規化済みデータを直接入力)
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 5: UMAP 計算 (2段階正規化済みデータ、追加スケーリングなし)")
    print("=" * 60)

    if HAS_CUML:
        print("  Running UMAP (GPU cuML)...")
        reducer = cuUMAP(
            n_components=2, n_neighbors=15, min_dist=0.01,
            random_state=seed, metric='euclidean'
        )
    else:
        print("  Running UMAP (CPU)...")
        reducer = umap.UMAP(
            n_components=2, n_neighbors=15, min_dist=0.05,
            metric='euclidean', n_jobs=-1, low_memory=False,
        )

    coords = reducer.fit_transform(X_normalized)
    print(f"  UMAP 完了: shape={coords.shape}")

    # 正規化済みデータを DataFrame に反映
    for i, col in enumerate(feature_cols):
        df_all[col] = X_normalized[:, i]

    # UMAP 座標を保存
    df_all['UMAP1'] = coords[:, 0]
    df_all['UMAP2'] = coords[:, 1]
    csv_out_with_umap = os.path.join(results_dir, 'macrophage_combined_with_umap_v2.csv')
    df_all.to_csv(csv_out_with_umap, index=False)
    print(f"  UMAP座標付きCSV 保存: {csv_out_with_umap}")

    # =================================================================
    # Step 6: UMAP プロット生成
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 6: UMAP プロット生成")
    print("=" * 60)

    apply_publication_style()

    # 全プロットで軸スケールを統一するための設定
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
    x_margin = (x_max - x_min) * 0.05
    y_margin = (y_max - y_min) * 0.05
    xlims = (x_min - x_margin, x_max + x_margin)
    ylims = (y_min - y_margin, y_max + y_margin)

    # --- 6a: 無色 UMAP ---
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
    ax1.set_title('Macrophage AF UMAP (v2: 2-Stage Norm)', fontsize=13, fontweight='bold')
    plain_path = os.path.join(results_dir, 'macrophage_umap_v2_plain.png')
    fig1.savefig(plain_path)
    plt.close(fig1)
    print(f"  Saved: {plain_path}")

    # --- 6b: ラベルカラー UMAP ---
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
    ax2.set_title('Macrophage AF UMAP (v2: M0 / M2)',
                   fontsize=13, fontweight='bold')
    ax2.legend(markerscale=5, fontsize=11, loc='best')
    labeled_path = os.path.join(results_dir, 'macrophage_umap_v2_labeled.png')
    fig2.savefig(labeled_path)
    plt.close(fig2)
    print(f"  Saved: {labeled_path}")

    # --- 6c: 単独ラベルカラー UMAP (Highlighted) ---
    for target_grp in groups:
        fig_single = plt.figure(figsize=(8, 7), dpi=200)
        ax_single = fig_single.add_axes([0.1, 0.1, 0.75, 0.8])

        # 全データを灰色で背景
        ax_single.scatter(
            coords[:, 0], coords[:, 1],
            c='#A0A0A0', s=2, alpha=0.5,
        )

        # ターゲットグループのみ色付き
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
        ax_single.set_title(f'Macrophage AF UMAP v2 (Highlighted: {target_grp})',
                       fontsize=13, fontweight='bold')
        ax_single.legend(markerscale=5, fontsize=11, loc='best')
        single_path = os.path.join(results_dir, f'macrophage_umap_v2_highlight_{target_grp}.png')
        fig_single.savefig(single_path)
        plt.close(fig_single)
        print(f"  Saved: {single_path}")

    # --- 6d: FSC-A カラー UMAP ---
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
        ax3.set_title('Macrophage AF UMAP v2 (colored by FSC-A)',
                       fontsize=13, fontweight='bold')

        cax3 = fig3.add_axes([0.87, 0.1, 0.03, 0.8])
        fig3.colorbar(sc3, cax=cax3, label='FSC-A (Linear)')

        fsc_path = os.path.join(results_dir, 'macrophage_umap_v2_fsca.png')
        fig3.savefig(fsc_path)
        plt.close(fig3)
        print(f"  Saved: {fsc_path}")

    # --- 6e: SSC-A カラー UMAP ---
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
        ax4.set_title('Macrophage AF UMAP v2 (colored by SSC-A)',
                       fontsize=13, fontweight='bold')

        cax4 = fig4.add_axes([0.87, 0.1, 0.03, 0.8])
        fig4.colorbar(sc4, cax=cax4, label='SSC-A (Linear)')

        ssc_path = os.path.join(results_dir, 'macrophage_umap_v2_ssca.png')
        fig4.savefig(ssc_path)
        plt.close(fig4)
        print(f"  Saved: {ssc_path}")

    # --- 6f: FSC-A vs SSC-A 散布図 ---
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
        fsc_ssc_path = os.path.join(results_dir, 'macrophage_fsc_ssc_v2.png')
        fig5.savefig(fsc_ssc_path, bbox_inches='tight')
        plt.close(fig5)
        print(f"  Saved: {fsc_ssc_path}")

    # --- 6g: 特定ラベルの SSC-A カラー UMAP (背景は全体) ---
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
            ax_sg.set_title(f'Macrophage UMAP v2: {target_grp} colored by SSC-A\n(Scale from All Groups)', fontsize=12, fontweight='bold')
            
            if mask.any():
                cax_sg = fig_sg.add_axes([0.87, 0.1, 0.03, 0.8])
                fig_sg.colorbar(sc_sg, cax=cax_sg, label='SSC-A (Linear, All Groups Scale)')
            
            sg_path = os.path.join(results_dir, f'macrophage_umap_v2_ssca_only_{target_grp}.png')
            fig_sg.savefig(sg_path)
            plt.close(fig_sg)
            print(f"  Saved: {sg_path}")

    # --- 6h: 特定ラベルの FSC-A カラー UMAP (背景は全体) ---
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
            ax_fg.set_title(f'Macrophage UMAP v2: {target_grp} colored by FSC-A\n(Scale from All Groups)', fontsize=12, fontweight='bold')
            
            if mask.any():
                cax_fg = fig_fg.add_axes([0.87, 0.1, 0.03, 0.8])
                fig_fg.colorbar(sc_fg, cax=cax_fg, label='FSC-A (Linear, All Groups Scale)')
            
            fg_path = os.path.join(results_dir, f'macrophage_umap_v2_fsca_only_{target_grp}.png')
            fig_fg.savefig(fg_path)
            plt.close(fig_fg)
            print(f"  Saved: {fg_path}")

    # --- 6f: 特定波長ごとのカラー UMAP (すべての波長) ---
    for wl in feature_cols:
        fig_wl = plt.figure(figsize=(8, 7), dpi=200)
        ax_wl = fig_wl.add_axes([0.1, 0.1, 0.75, 0.8])
        # v2では元の Height を使用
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
        ax_wl.set_title(f'UMAP v2 (colored by {wl}, Linear)', fontsize=13, fontweight='bold')
        
        cax_wl = fig_wl.add_axes([0.87, 0.1, 0.03, 0.8])
        fig_wl.colorbar(sc_wl, cax=cax_wl, label=f'{wl} (Linear)')
        
        wl_safe = wl.replace('.', '_').replace(' ', '_')
        wl_path = os.path.join(results_dir, f'macrophage_umap_v2_{wl_safe}.png')
        fig_wl.savefig(wl_path)
        plt.close(fig_wl)
        print(f"  Saved: {wl_path}")

    # --- 6i: Custom Ratio UMAPs (細胞サイズ補正 & 酸化還元比) ---
    if 'FSC - Area' in df_all.columns and 'SSC - Area' in df_all.columns and 'Height_450.0nm' in df_all.columns and 'Height_524.2nm' in df_all.columns:
        fsc_pos = np.clip(df_all['FSC - Area'].values, 1.0, None)
        ssc_pos = np.clip(df_all['SSC - Area'].values, 1.0, None)
        fad_pos = np.clip(df_all['Height_524.2nm'].values, 1.0, None)
        nadh_pos = np.clip(df_all['Height_450.0nm'].values, 0.0, None)
        
        custom_features = {
            '450nm_/_FSC_Area': nadh_pos / fsc_pos,
            '450nm_/_SSC_Area': nadh_pos / ssc_pos,
            '450nm_/_524nm_Height': nadh_pos / fad_pos
        }
        
        for feature_name, vals in custom_features.items():
            fig_cf = plt.figure(figsize=(8, 7), dpi=200)
            ax_cf = fig_cf.add_axes([0.1, 0.1, 0.75, 0.8])
            
            # Ratio は外れ値が大きくなりやすいため 2% - 98% などを利用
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
            ax_cf.set_title(f'Macrophage UMAP v2: {feature_name}', fontsize=12, fontweight='bold')
            
            cax_cf = fig_cf.add_axes([0.87, 0.1, 0.03, 0.8])
            fig_cf.colorbar(sc_cf, cax=cax_cf, label=feature_name)
            
            feature_safe = feature_name.replace('/', 'div').replace(' ', '_').replace('.', '_')
            cf_path = os.path.join(results_dir, f'macrophage_umap_v2_custom_{feature_safe}.png')
            fig_cf.savefig(cf_path)
            plt.close(fig_cf)
            print(f"  Saved: {cf_path}")

    # =================================================================
    # Step 7: スペクトル密度プロット (生データ, M0, M2 各1枚)
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 7: スペクトル密度プロット生成 (生データ)")
    print("=" * 60)

    for grp in groups:
        mask = labels == grp
        if not mask.any():
            continue
        data_wl = X_raw[mask]
        out_path = os.path.join(results_dir, f'macrophage_spectral_v2_{grp}.png')
        plot_spectral_density_from_array(
            data_wl, wl_values,
            title=f'Spectral Density — {grp} (Raw Height)',
            output_path=out_path,
        )

    print("\nDone!")


# =====================================================================
# CLI
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description='マクロファージ (M0/M2) 自家蛍光 UMAP パイプライン '
                    '(v2: 先行研究2段階正規化方式)'
    )
    parser.add_argument('--experiment', type=str, required=True,
                        help='実験フォルダ名 (例: "Experiment 2026!06!18 9!05")')
    parser.add_argument('--rack', type=str, required=True,
                        help='ラック名 (例: "24 Tube Rack (5mL) - 1")')
    parser.add_argument('--groups', type=str, nargs='+', default=None,
                        help='解析グループ名 (デフォルト: M1 M0 M2)')
    parser.add_argument('--seed', type=int, default=42,
                        help='UMAP 乱数シード')

    args = parser.parse_args()
    run_macrophage_umap_v2(
        experiment_folder=args.experiment,
        rack_name=args.rack,
        groups=args.groups,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
