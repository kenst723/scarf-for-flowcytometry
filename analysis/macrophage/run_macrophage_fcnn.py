"""
マクロファージ M0/M1/M2 分類 — Fully Connected Neural Network (FCNN)

自家蛍光スペクトル + 散乱光データから M0 / M1 / M2 マクロファージを
FCNN (PyTorch, GPU) で分類するパイプライン。

手順:
    1. data ディレクトリから sraw + fcs ペアを読み込み CSV 化
       (run_macrophage_umap.py の load_and_merge と同等)
    2. ArcSinh 変換 + StandardScaler で前処理
    3. データ分割 (Train 60% / Val 20% / Test 20%, stratified)
    4. PyTorch FCNN をGPUで学習
    5. 結果可視化
       - 学習曲線 (Loss / Accuracy)
       - Confusion Matrix (正規化 + 非正規化)
       - Classification Report
       - ROC 曲線 (One-vs-Rest)
       - 学習済み特徴空間の t-SNE

Usage:
    python analysis/macrophage/run_macrophage_fcnn.py --experiment 'Experiment 2026!06!23 10!55' --rack '24 Tube Rack (5mL) - 1'
"""

import os
import sys
import argparse
import time
import joblib

# プロジェクトルートを path に追加
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, ConfusionMatrixDisplay,
)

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
from src.macrophage_io import SCATTER_COLS, load_and_merge_wavelength as load_and_merge


# =====================================================================
# 定数
# =====================================================================
LABEL_COLORS = {
    'M0': '#2ca02c',   # 緑
    'M1': '#d62728',   # 赤
    'M2': '#1f77b4',   # 青
}


# =====================================================================
# FCNN モデル定義
# =====================================================================
class MacrophageFCNN(nn.Module):
    """
    Fully Connected Neural Network for M0/M1/M2 classification.

    Architecture:
        Input → [FC → BN → ReLU → Dropout] × 4 → FC → Softmax
    """
    def __init__(self, input_dim, num_classes=3, dropout_rate=0.3):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            # Block 1
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            # Block 2
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            # Block 3
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            # Block 4
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        features = self.feature_extractor(x)
        logits = self.classifier(features)
        return logits

    def extract_features(self, x):
        """分類前の最終隠れ層の特徴を取得 (t-SNE 可視化用)"""
        return self.feature_extractor(x)


# =====================================================================
# 学習ループ
# =====================================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * X_batch.size(0)
        _, preds = torch.max(logits, 1)
        correct += (preds == y_batch).sum().item()
        total += X_batch.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        running_loss += loss.item() * X_batch.size(0)
        _, preds = torch.max(logits, 1)
        correct += (preds == y_batch).sum().item()
        total += X_batch.size(0)

    return running_loss / total, correct / total


# =====================================================================
# 可視化関数
# =====================================================================
def plot_training_history(history, results_dir):
    """学習曲線 (Loss + Accuracy) を出力"""
    apply_publication_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=200)

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss
    ax1.plot(epochs, history['train_loss'], 'o-', color='#d62728',
             markersize=2, linewidth=1.5, label='Train Loss')
    ax1.plot(epochs, history['val_loss'], 's-', color='#1f77b4',
             markersize=2, linewidth=1.5, label='Val Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.4)

    # Accuracy
    ax2.plot(epochs, history['train_acc'], 'o-', color='#d62728',
             markersize=2, linewidth=1.5, label='Train Acc')
    ax2.plot(epochs, history['val_acc'], 's-', color='#1f77b4',
             markersize=2, linewidth=1.5, label='Val Acc')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    path = os.path.join(results_dir, 'fcnn_training_history.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_confusion_matrices(y_true, y_pred, class_names, results_dir):
    """正規化 & 非正規化 Confusion Matrix を出力"""
    apply_publication_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=200)

    # 非正規化
    cm = confusion_matrix(y_true, y_pred)
    disp1 = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp1.plot(ax=ax1, cmap='Blues', values_format='d', colorbar=False)
    ax1.set_title('Confusion Matrix (Counts)', fontsize=13, fontweight='bold')

    # 正規化
    cm_norm = confusion_matrix(y_true, y_pred, normalize='true')
    disp2 = ConfusionMatrixDisplay(cm_norm, display_labels=class_names)
    disp2.plot(ax=ax2, cmap='Blues', values_format='.2%', colorbar=False)
    ax2.set_title('Confusion Matrix (Normalized)', fontsize=13, fontweight='bold')

    plt.tight_layout()
    path = os.path.join(results_dir, 'fcnn_confusion_matrix.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_roc_curves(y_true, y_score, class_names, results_dir):
    """One-vs-Rest ROC 曲線"""
    apply_publication_style()
    n_classes = len(class_names)

    fig, ax = plt.subplots(figsize=(8, 7), dpi=200)
    colors = ['#2ca02c', '#d62728', '#1f77b4']

    for i in range(n_classes):
        y_bin = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, y_score[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=2,
                label=f'{class_names[i]} (AUC = {roc_auc:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, linewidth=1)
    ax.set_xlim([-0.02, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves (One-vs-Rest)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    path = os.path.join(results_dir, 'fcnn_roc_curves.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_feature_umap(model, X_test_tensor, y_test, class_names, device, results_dir, seed=42):
    """学習済みモデルの最終隠れ層特徴を UMAP で可視化"""
    apply_publication_style()
    model.eval()
    with torch.no_grad():
        features = model.extract_features(X_test_tensor.to(device)).cpu().numpy()

    # UMAP
    if HAS_CUML:
        reducer = cuUMAP(n_components=2, n_neighbors=60, min_dist=0.5, random_state=seed)
    else:
        reducer = umap.UMAP(n_components=2, n_neighbors=120, min_dist=0.5, n_jobs=-1, random_state=seed)
    coords = reducer.fit_transform(features)

    fig, ax = plt.subplots(figsize=(8, 7), dpi=200)
    colors = ['#2ca02c', '#d62728', '#1f77b4']

    for i, name in enumerate(class_names):
        mask = y_test == i
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=colors[i % len(colors)], s=8, alpha=0.5, label=name)

    ax.set_xlabel('UMAP 1', fontsize=12)
    ax.set_ylabel('UMAP 2', fontsize=12)
    ax.set_title('UMAP of Learned Features (Test Set)',
                 fontsize=14, fontweight='bold')
    ax.legend(markerscale=3, fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, 'fcnn_feature_umap.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_per_class_metrics(report_dict, class_names, results_dir):
    """クラスごとの Precision / Recall / F1 を棒グラフで表示"""
    apply_publication_style()
    metrics = ['precision', 'recall', 'f1-score']
    x = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5), dpi=200)
    colors = ['#2ca02c', '#d62728', '#1f77b4']

    for i, metric in enumerate(metrics):
        values = [report_dict[name][metric] for name in class_names]
        ax.bar(x + i * width, values, width, label=metric.capitalize(),
               color=colors[i], alpha=0.85)

    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Per-Class Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(class_names, fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=11)
    ax.grid(True, axis='y', linestyle='--', alpha=0.4)

    # 数値をバーの上に表示
    for i, metric in enumerate(metrics):
        values = [report_dict[name][metric] for name in class_names]
        for j, v in enumerate(values):
            ax.text(x[j] + i * width, v + 0.02, f'{v:.2f}',
                    ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    path = os.path.join(results_dir, 'fcnn_per_class_metrics.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


# =====================================================================
# メインパイプライン
# =====================================================================
def run_macrophage_fcnn(experiment_folder, rack_name,
                        groups=None, cofactor=None, seed=42,
                        epochs=100, batch_size=256, lr=1e-3,
                        patience=15):
    """
    Parameters
    ----------
    experiment_folder : str
    rack_name : str
    groups : list[str] or None
    cofactor : float or None
    seed : int
    epochs : int
    batch_size : int
    lr : float
    patience : int
        Early stopping patience
    """
    if cofactor is None:
        cofactor = COFACTOR
    if groups is None:
        groups = ['M0', 'M1', 'M2']

    # 再現性
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

    # デバイス設定
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n★ Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    date_str = EXPERIMENTS.get(experiment_folder, experiment_folder)
    results_dir = os.path.join(RESULTS_DIR, date_str, 'FCNN')
    os.makedirs(results_dir, exist_ok=True)

    temp_dir = os.path.join(results_dir, '_temp_fcnn')
    os.makedirs(temp_dir, exist_ok=True)

    # =================================================================
    # Step 1: データ読み込み & CSV 結合
    # =================================================================
    print("=" * 60)
    print("Step 1: データ読み込み & CSV 結合テーブル作成")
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
    csv_out = os.path.join(results_dir, 'fcnn_input_data.csv')
    df_all.to_csv(csv_out, index=False)
    print(f"\n  結合 CSV 保存: {csv_out}")
    print(f"  Shape: {df_all.shape}")

    # 一時ディレクトリ削除
    try:
        os.rmdir(temp_dir)
    except OSError:
        pass

    # =================================================================
    # Step 1.5: 自動ゲーティング (Singlet Gating & FSC/SSC GMM)
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 1.5: 自動ゲーティング (Singlet & GMM)")
    print("=" * 60)
    
    LABEL_COLORS = {'M0': '#2ca02c', 'M1': '#d62728', 'M2': '#1f77b4'}
    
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
        singlet_path = os.path.join(results_dir, 'fcnn_gating_singlet.png')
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
            
            if grp == 'M1':
                threshold_sq = 1.5 
            elif grp == 'M0':
                threshold_sq = 1.8
            else:
                threshold_sq = 2.5
                
            keep_idx = (preds == main_comp) & (mahalanobis_sq < threshold_sq)
            
            temp_keep = np.zeros(mask_grp.sum(), dtype=bool)
            temp_keep[keep_idx] = True
            
            df_all.loc[mask_grp, 'gate_keep'] = temp_keep
            print(f"  [{grp}] Gated out {np.sum(~temp_keep)} events. Keeping {np.sum(temp_keep)} events.")
            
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
        gate_path = os.path.join(results_dir, 'fcnn_gating_fsc_ssc.png')
        fig_gate.savefig(gate_path)
        plt.close(fig_gate)
        print(f"  Saved gating plot: {gate_path}")
        
        # フィルタリング適用
        df_all = df_all[gate_mask].copy()
        df_all.drop(columns=['gate_keep'], inplace=True)
        
    print(f"\n  ゲーティング後データ Shape: {df_all.shape}")

    # =================================================================
    # Step 2: 前処理
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 2: 前処理 (ArcSinh + StandardScaler)")
    print("=" * 60)

    feature_cols = [c for c in df_all.columns if c != 'label']
    X = df_all[feature_cols].values.astype(np.float32)
    y_labels = df_all['label'].values

    # ラベルエンコード
    le = LabelEncoder()
    y = le.fit_transform(y_labels)
    class_names = list(le.classes_)
    num_classes = len(class_names)
    print(f"  クラス: {class_names}")
    print(f"  クラス分布: {dict(zip(*np.unique(y, return_counts=True)))}")

    # ArcSinh 変換
    X_trans = np.arcsinh(X / cofactor).astype(np.float32)

    # StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_trans).astype(np.float32)

    # Save scaler and label encoder
    scaler_path = os.path.join(results_dir, 'fcnn_scaler.pkl')
    le_path = os.path.join(results_dir, 'fcnn_label_encoder.pkl')
    joblib.dump(scaler, scaler_path)
    joblib.dump(le, le_path)
    print(f"  Saved Scaler to: {scaler_path}")
    print(f"  Saved LabelEncoder to: {le_path}")

    print(f"  特徴量次元数: {X_scaled.shape[1]}")
    print(f"  総イベント数: {X_scaled.shape[0]}")

    # =================================================================
    # Step 3: データ分割 (6:2:2 stratified)
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 3: データ分割 (Train 60% / Val 20% / Test 20%)")
    print("=" * 60)

    # まず Train(60%) と Temp(40%) に分割
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y, test_size=0.4, random_state=seed, stratify=y
    )
    # Temp を Val(50%) と Test(50%) に分割 → 全体の 20% ずつ
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed, stratify=y_temp
    )

    print(f"  Train: {X_train.shape[0]} events")
    print(f"  Val:   {X_val.shape[0]} events")
    print(f"  Test:  {X_test.shape[0]} events")
    for i, name in enumerate(class_names):
        print(f"    {name}: train={np.sum(y_train==i)}, "
              f"val={np.sum(y_val==i)}, test={np.sum(y_test==i)}")

    # PyTorch Tensor & DataLoader
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
    val_ds   = TensorDataset(torch.from_numpy(X_val),   torch.from_numpy(y_val).long())
    test_ds  = TensorDataset(torch.from_numpy(X_test),  torch.from_numpy(y_test).long())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)

    # =================================================================
    # Step 4: モデル構築 & GPU 学習
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 4: FCNN モデル学習 (GPU)")
    print("=" * 60)

    input_dim = X_scaled.shape[1]
    model = MacrophageFCNN(input_dim, num_classes=num_classes, dropout_rate=0.3)
    model = model.to(device)
    print(f"\n  Model Architecture:")
    print(f"  {model}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Total parameters: {total_params:,}")

    # クラスの不均衡に対応する重み
    class_counts = np.bincount(y_train, minlength=num_classes)
    class_weights = 1.0 / class_counts.astype(np.float32)
    class_weights = class_weights / class_weights.sum() * num_classes
    weight_tensor = torch.from_numpy(class_weights).to(device)
    print(f"  Class weights: {dict(zip(class_names, class_weights.tolist()))}")

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # 学習ループ
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0

    t_start = time.time()
    print(f"\n  Training for up to {epochs} epochs (patience={patience})...\n")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        if epoch % 10 == 0 or epoch == 1:
            lr_current = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch:3d}/{epochs}  |  "
                  f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}  |  "
                  f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  |  "
                  f"LR: {lr_current:.2e}")

        # Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n  ★ Early stopping at epoch {epoch} "
                      f"(best val_loss = {best_val_loss:.4f})")
                break

    elapsed = time.time() - t_start
    print(f"\n  Training completed in {elapsed:.1f}s")

    # ベストモデル復元
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"  Restored best model (val_loss = {best_val_loss:.4f})")

    # モデル保存
    model_path = os.path.join(results_dir, 'fcnn_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'input_dim': input_dim,
        'scaler_mean': scaler.mean_,
        'scaler_scale': scaler.scale_,
        'cofactor': cofactor,
        'feature_cols': feature_cols,
    }, model_path)
    print(f"  Model saved: {model_path}")

    # =================================================================
    # Step 5: テストセット評価 & 可視化
    # =================================================================
    print(f"\n{'=' * 60}")
    print("Step 5: テストセット評価 & 可視化")
    print("=" * 60)

    # --- テスト評価 ---
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\n  ★ Test Loss: {test_loss:.4f}")
    print(f"  ★ Test Accuracy: {test_acc:.4f}")

    # --- 予測取得 ---
    model.eval()
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for X_batch, _ in test_loader:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            probs = torch.softmax(logits, dim=1)
            _, preds = torch.max(logits, 1)
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_score = np.concatenate(all_probs)

    # --- Classification Report ---
    report_str = classification_report(y_test, y_pred, target_names=class_names, digits=4)
    print(f"\n  Classification Report:\n{report_str}")

    report_path = os.path.join(results_dir, 'fcnn_classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(f"FCNN M0/M1/M2 Classification Report\n")
        f.write(f"{'=' * 50}\n")
        f.write(f"Experiment: {experiment_folder}\n")
        f.write(f"Device: {device}\n")
        f.write(f"Test Accuracy: {test_acc:.4f}\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Training Time: {elapsed:.1f}s\n")
        f.write(f"Total Parameters: {total_params:,}\n")
        f.write(f"Best Val Loss: {best_val_loss:.4f}\n\n")
        f.write(f"Data Split:\n")
        f.write(f"  Train: {X_train.shape[0]}\n")
        f.write(f"  Val:   {X_val.shape[0]}\n")
        f.write(f"  Test:  {X_test.shape[0]}\n\n")
        f.write(report_str)
    print(f"  Report saved: {report_path}")

    # --- 可視化 ---
    print(f"\n  Generating plots...")

    # 5-1: 学習曲線
    plot_training_history(history, results_dir)

    # 5-2: Confusion Matrix
    plot_confusion_matrices(y_test, y_pred, class_names, results_dir)

    # 5-3: ROC 曲線
    plot_roc_curves(y_test, y_score, class_names, results_dir)

    # 5-4: Per-class metrics bar chart
    report_dict = classification_report(y_test, y_pred, target_names=class_names,
                                        output_dict=True)
    plot_per_class_metrics(report_dict, class_names, results_dir)

    # 5-5: 特徴空間 UMAP
    X_test_tensor = torch.from_numpy(X_test)
    plot_feature_umap(model, X_test_tensor, y_test, class_names, device, results_dir, seed)

    print(f"\n{'=' * 60}")
    print(f"All results saved to: {results_dir}")
    print("Done!")


# =====================================================================
# CLI
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description='マクロファージ M0/M1/M2 FCNN 分類パイプライン'
    )
    parser.add_argument('--experiment', type=str, required=True,
                        help='実験フォルダ名 (例: "Experiment 2026!06!23 10!55")')
    parser.add_argument('--rack', type=str, required=True,
                        help='ラック名 (例: "24 Tube Rack (5mL) - 1")')
    parser.add_argument('--groups', type=str, nargs='+', default=None,
                        help='分類グループ名 (デフォルト: M0 M1 M2)')
    parser.add_argument('--cofactor', type=float, default=None,
                        help='ArcSinh cofactor (デフォルト: 150)')
    parser.add_argument('--seed', type=int, default=42,
                        help='乱数シード')
    parser.add_argument('--epochs', type=int, default=100,
                        help='最大エポック数')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='バッチサイズ')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='学習率')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience')

    args = parser.parse_args()
    run_macrophage_fcnn(
        experiment_folder=args.experiment,
        rack_name=args.rack,
        groups=args.groups,
        cofactor=args.cofactor,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
    )


if __name__ == '__main__':
    main()
