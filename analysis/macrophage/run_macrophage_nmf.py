"""
自家蛍光スペクトルの NMF 分解 (成分スペクトル W と、細胞ごとの再構成誤差)

目的
----
24h の M0/M1/M2 のスペクトル x (30 チャネル) を、少数の非負の成分スペクトル W の足し合わせ
    x ≈ Σ_k h_k · w_k      (w_k ≥ 0, h_k ≥ 0, Σ_λ w_k(λ) = 1)
として分解する。h_k は「成分 k の総蛍光量」と解釈できる。
W は参照データで 1 回だけ求めて保存し、後から時系列の細胞を同じ W に投影できるようにする。

設計
----
- 表現型ラベルは分解に使わない (図の色付けと、事後の参考値にだけ使う)
- 負の値は 0 に切り詰める。細胞ごとの正規化はしない (強度の違いは h の大きさに残す)
- ゲート: シングレット (FSC-A/FSC-H 比の IQR) と、ゆるい範囲ゲート (FSC-A, SSC-A の上下 1% を除外)
  を全参照データで 1 回だけ決め、しきい値を数値で保存する
- NMF は解が一意でないため、乱数初期化で学習し直して同じ成分が出るか (安定性) を確認する
- h は、学習用・評価用とも W を固定した非負最小二乗 (NNLS) で求める (後から投影するときと同じ手順)

Usage
-----
    python analysis/macrophage/run_macrophage_nmf.py \
        --experiment 'Experiment 2026!06!23 10!55' --rack '24 Tube Rack (5mL) - 1' --ks 2 3 4

    # 合成データでの動作確認 (既知の 2 成分を復元できるか)
    python analysis/macrophage/run_macrophage_nmf.py --smoke-test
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

from scipy.optimize import nnls, linear_sum_assignment
from sklearn.decomposition import NMF
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score

from config import EXPERIMENTS, RESULTS_DIR, apply_publication_style
from src.macrophage_io import (
    SSC_COL, FSC_COL, FSC_H_COL, LABEL_COLORS,
    parse_wavelength as _parse_wavelength, load_dataset, clean_dataset, balance_groups,
)

EPS = 1e-12


# =====================================================================
# 1. ゲート (シングレット + ゆるい範囲ゲート)
# =====================================================================
class LooseGate:
    """
    全参照データで 1 回だけしきい値を決め、全サンプルに同じしきい値を適用する。
      1) シングレット: FSC-A / FSC-H 比が [Q1 - 1.5 IQR, Q3 + 1.5 IQR] に入る
      2) 範囲       : FSC-A と SSC-A がそれぞれ [pct, 100 - pct] パーセンタイルに入る
                      (シングレットを通過した細胞で計算する)
    GMM による主集団ゲートは、日をまたぐと破綻した (06-18) ため使わない。
    """

    def __init__(self, range_pct=1.0):
        self.range_pct = float(range_pct)
        self.params = None

    @staticmethod
    def _ratio(df):
        h = df[FSC_H_COL].values.astype(float)
        ratio = np.full(len(df), np.nan)
        ok = h > 0
        ratio[ok] = df[FSC_COL].values[ok] / h[ok]
        return ratio

    def fit(self, df):
        p = {'range_pct': self.range_pct, 'use_singlet': FSC_H_COL in df.columns}
        singlet = np.ones(len(df), dtype=bool)
        if p['use_singlet']:
            ratio = self._ratio(df)
            q25, q75 = np.nanpercentile(ratio, [25, 75])
            iqr = q75 - q25
            p['ratio_lo'], p['ratio_hi'] = float(q25 - 1.5 * iqr), float(q75 + 1.5 * iqr)
            singlet = (ratio >= p['ratio_lo']) & (ratio <= p['ratio_hi'])
        for key, col in (('fsc', FSC_COL), ('ssc', SSC_COL)):
            lo, hi = np.percentile(df.loc[singlet, col].values, [self.range_pct, 100 - self.range_pct])
            p[f'{key}_lo'], p[f'{key}_hi'] = float(lo), float(hi)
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
        for key, col in (('fsc', FSC_COL), ('ssc', SSC_COL)):
            v = df[col].values
            keep &= (v >= p[f'{key}_lo']) & (v <= p[f'{key}_hi'])
        return keep

    def apply(self, df, name_col='label'):
        keep = self.mask(df)
        for g in pd.unique(df[name_col]):
            m = (df[name_col] == g).values
            print(f"  [{g}] ゲート通過: {keep[m].sum()} / {m.sum()}")
        return df[keep].reset_index(drop=True)


# =====================================================================
# 2. 前処理・NMF・投影
# =====================================================================
def preprocess(df, spec_cols, scale):
    """負の値を 0 に切り詰め、全体の定数 scale で割る (細胞ごとの正規化はしない)"""
    return np.clip(df[spec_cols].values.astype(float), 0, None) / scale


def normalize_components(W):
    """各成分スペクトルの合計を 1 にする (h が「その成分の総蛍光量」になる)"""
    return W / (W.sum(axis=1, keepdims=True) + EPS)


def fit_components(X, K, init='nndsvda', seed=0):
    """
    X ≈ H W を Frobenius ノルムで解き、正規化した成分スペクトル W (K × n_channel) を返す。
    sklearn の表記では X ≈ (fit_transform の戻り値) @ components_ だが、
    ここでは細胞側を H、成分側を W と呼ぶ。
    """
    model = NMF(n_components=K, init=init, solver='cd', beta_loss='frobenius',
                max_iter=3000, tol=1e-6, random_state=seed)
    model.fit(X)
    return normalize_components(model.components_)


def project(X, W):
    """
    W を固定し、細胞ごとに非負最小二乗 min_h ||x - W^T h||, h >= 0 を解く。
    この問題は凸なので解は一意 (W の列が一次独立なら)。後から時系列の細胞を投影するときも同じ関数を使う。
    """
    A = W.T                                     # (n_channel, K)
    H = np.empty((len(X), W.shape[0]))
    for i, x in enumerate(X):
        H[i], _ = nnls(A, x)
    return H


def order_components(W):
    """成分をピーク波長の短い順に並べる (K を変えても成分番号の意味をそろえやすくするため)"""
    return W[np.argsort(W.argmax(axis=1))]


def match_components(W_ref, W_other):
    """コサイン類似度が最大になるように W_other の成分を W_ref に対応づける (ハンガリアン法)"""
    a = W_ref / np.linalg.norm(W_ref, axis=1, keepdims=True)
    b = W_other / np.linalg.norm(W_other, axis=1, keepdims=True)
    cos = a @ b.T
    r, c = linear_sum_assignment(-cos)
    return W_other[c], cos[r, c]


def stability_runs(X, K, W_ref, n_restarts, seed):
    """乱数初期化で学習し直し、各成分のコサイン類似度 (基準解との対応づけ後) を返す"""
    Ws, coss = [], []
    for s in range(n_restarts):
        W = fit_components(X, K, init='random', seed=seed + 1 + s)
        W, cos = match_components(W_ref, W)
        Ws.append(W)
        coss.append(cos)
    return np.stack(Ws), np.stack(coss)          # (n_restarts, K, C), (n_restarts, K)


def recon_stats(X, H, W):
    R = X - H @ W                                 # 残差
    rel_cell = np.linalg.norm(R, axis=1) / (np.linalg.norm(X, axis=1) + EPS)
    rel_global = float(np.linalg.norm(R) / (np.linalg.norm(X) + EPS))
    return R, rel_cell, rel_global


# =====================================================================
# 3. 合成データ (既知の 2 成分)
# =====================================================================
SMOKE_WAVELENGTHS = [420.0, 450.0, 500.1, 503.5, 507.2, 511.0, 515.2, 519.5, 524.2, 529.1, 534.4,
                     540.0, 546.0, 552.3, 558.9, 565.9, 573.4, 581.2, 589.4, 598.2, 607.4, 662.4,
                     675.2, 688.5, 702.4, 716.8, 731.9, 747.8, 764.3, 781.8]


def make_nmf_synthetic(n_per_class=1500, seed=0):
    """
    450nm 型と 510nm 型の 2 成分を、グループごとに違う比率と量で混ぜたデータ。
    長波長側には 0 付近のノイズ (負の値を含む) を入れて、実データに近づける。
    """
    rng = np.random.default_rng(seed)
    wl = np.array(SMOKE_WAVELENGTHS)
    comp_a = np.exp(-0.5 * ((wl - 450) / 25) ** 2) + 0.15 * np.exp(-0.5 * ((wl - 520) / 60) ** 2)
    comp_b = np.exp(-0.5 * ((wl - 510) / 45) ** 2) + 0.3 * np.exp(-((wl - 510).clip(0)) / 120)
    W_true = normalize_components(np.stack([comp_a, comp_b]))

    frames = []
    for k, lab in enumerate(['M0', 'M1', 'M2']):
        size = rng.normal(0, 0.3, n_per_class)
        total = np.exp(10.0 + 0.3 * k + 0.6 * size + rng.normal(0, 0.2, n_per_class))
        frac_a = np.clip(rng.normal(0.25 + 0.1 * k, 0.08, n_per_class), 0.02, 0.98)
        H = total[:, None] * np.column_stack([frac_a, 1 - frac_a])
        X = H @ W_true
        X = X * (1 + rng.normal(0, 0.03, X.shape)) + rng.normal(0, 30, X.shape)
        df = pd.DataFrame(X, columns=[f'Area_{w}nm' for w in wl])
        fsc = np.exp(12.0 + size + rng.normal(0, 0.1, n_per_class))
        df[FSC_COL] = fsc
        df[FSC_H_COL] = fsc / rng.normal(1.3, 0.05, n_per_class)
        df[SSC_COL] = np.exp(11.5 + 0.8 * size + rng.normal(0, 0.2, n_per_class))
        df['label'] = lab
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    return df, [f'Area_{w}nm' for w in wl], W_true


# =====================================================================
# 4. 描画
# =====================================================================
COMP_COLORS = ['#3b5bdb', '#e8590c', '#2b8a3e', '#ae3ec9', '#868e96', '#f08c00']


def _wl_axis(ax, wl):
    ax.axvspan(617, 651, color='0.9', zorder=0, label='excluded (617–651 nm)')
    ax.set_xlabel('Wavelength (nm)')
    ax.set_xlim(wl.min() - 10, wl.max() + 10)


def plot_components(ax, wl, W, W_runs, title):
    """成分スペクトル (実線) と、学習し直しによるばらつき (min–max の帯)"""
    for k in range(len(W)):
        c = COMP_COLORS[k % len(COMP_COLORS)]
        if W_runs is not None:
            ax.fill_between(wl, W_runs[:, k].min(0), W_runs[:, k].max(0), color=c, alpha=0.25, lw=0)
        ax.plot(wl, W[k], 'o-', ms=3, lw=1.5, color=c, label=f'C{k + 1} (peak {wl[W[k].argmax()]:.0f} nm)')
    _wl_axis(ax, wl)
    ax.set_ylabel('Normalized intensity (Σ = 1)')
    ax.set_title(title, fontweight='bold')
    ax.legend(fontsize=8)


def save_components_figure(wl, W, W_runs, K, out_path):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    plot_components(ax, wl, W, W_runs, f'NMF components (K={K})')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def save_components_compare(wl, results, out_path):
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 4.5), dpi=200, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (K, res) in zip(axes, results.items()):
        plot_components(ax, wl, res['W'], res['W_runs'], f'K={K}')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def save_error_hist(cells, groups, K, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=200, sharex=True)
    bins = np.linspace(0, np.percentile(cells['rel_err'], 99.5), 60)
    for ax, split in zip(axes, ['train', 'test']):
        sub = cells[cells['split'] == split]
        for g in groups:
            v = sub.loc[sub['label'] == g, 'rel_err']
            ax.hist(v, bins=bins, histtype='step', lw=1.5, density=True,
                    color=LABEL_COLORS.get(g, '#888888'), label=f'{g} (median {v.median():.3f})')
        ax.set_title(f'{split} (K={K})', fontweight='bold')
        ax.set_xlabel('Relative reconstruction error ||x − Wh|| / ||x||')
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Density')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def save_residual_by_wavelength(wl, X, R, labels, groups, K, out_path):
    """波長ごとの平均残差を、その波長の平均信号に対する割合 (%) で示す"""
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    for g in groups:
        m = labels == g
        rel = 100 * R[m].mean(0) / (X[m].mean(0) + EPS)
        ax.plot(wl, rel, 'o-', ms=3, color=LABEL_COLORS.get(g, '#888888'), label=g)
    ax.axhline(0, color='k', lw=0.8)
    _wl_axis(ax, wl)
    ax.set_ylabel('Mean residual / mean signal (%)')
    ax.set_title(f'Residual by wavelength (K={K}, all cells)', fontweight='bold')
    ax.legend(fontsize=8)
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


def save_error_vs_morph(cells, groups, K, out_path, max_n=4000, seed=0):
    rng = np.random.default_rng(seed)
    sub = cells.iloc[rng.permutation(len(cells))[:max_n]]
    cols = [('log_total', 'log total intensity (Σ h)'), ('log_SSC', 'log SSC-A'), ('log_FSC', 'log FSC-A')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=200, sharey=True)
    for ax, (c, name) in zip(axes, cols):
        for g in groups:
            m = sub['label'] == g
            ax.scatter(sub.loc[m, c], sub.loc[m, 'rel_err'], s=2, alpha=0.4,
                       c=[LABEL_COLORS.get(g, '#888888')], label=g)
        ax.set_xlabel(name)
    axes[0].set_ylabel('Relative reconstruction error')
    axes[0].legend(markerscale=5, fontsize=8)
    fig.suptitle(f'Reconstruction error vs intensity / morphology (K={K})', fontweight='bold')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")


# =====================================================================
# 5. モデルの保存・読み込み
# =====================================================================
def save_model(path, W, scale, spec_cols, gate, K):
    np.savez(path, W=W, scale=np.array(scale), spec_cols=np.array(spec_cols), K=np.array(K),
             gate=np.array(json.dumps(gate.params)))
    print(f"  Saved: {path}")


def load_model(path):
    """後から時系列サンプルを投影するときに使う (allow_pickle=False で文字列配列のみ読む)"""
    z = np.load(path, allow_pickle=False)
    gate = LooseGate()
    gate.params = json.loads(str(z['gate']))
    gate.range_pct = gate.params['range_pct']
    return {'W': z['W'], 'scale': float(z['scale']), 'spec_cols': [str(s) for s in z['spec_cols']],
            'K': int(z['K']), 'gate': gate}


# =====================================================================
# 6. メイン
# =====================================================================
def run(args):
    apply_publication_style()
    groups = args.groups or ['M0', 'M1', 'M2']

    print("=" * 60 + "\nStep 1: データの読み込みとゲート\n" + "=" * 60)
    W_true = None
    if args.smoke_test:
        df, spec_cols, W_true = make_nmf_synthetic(seed=args.seed)
        root = os.path.join(RESULTS_DIR, '_smoke_test', 'NMF')
    else:
        date_str = EXPERIMENTS.get(args.experiment, args.experiment)
        root = os.path.join(RESULTS_DIR, date_str, 'NMF')
        df, spec_cols = load_dataset(args.experiment, args.rack, groups, os.path.join(root, '_temp'))
    os.makedirs(root, exist_ok=True)

    gate = LooseGate(range_pct=args.range_pct).fit(df)
    print(f"  ゲートのしきい値: {json.dumps(gate.params)}")
    df = gate.apply(df)
    df = clean_dataset(df, spec_cols)
    groups = [g for g in groups if (df['label'] == g).any()]
    df = balance_groups(df, args.seed)

    labels = df['label'].values                # 色付けと事後の参考値専用 (分解には使わない)
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=args.test_size,
                                      stratify=labels, random_state=args.seed)
    neg_frac = float((df[spec_cols].values < 0).mean())
    print(f"  負の値の割合 (0 に切り詰め): {neg_frac:.4f}")

    # スケール定数は学習用だけから決める (評価用・将来のサンプルには同じ値を使う)
    scale = float(np.clip(df.iloc[idx_tr][spec_cols].values, 0, None).mean())
    X = preprocess(df, spec_cols, scale)
    wl = np.array([_parse_wavelength(c) for c in spec_cols])
    log_ssc = np.log(np.clip(df[SSC_COL].values, 1, None))
    log_fsc = np.log(np.clip(df[FSC_COL].values, 1, None))
    split = np.where(np.isin(np.arange(len(df)), idx_te), 'test', 'train')

    results, rows = {}, []
    for K in args.ks:
        print("=" * 60 + f"\nStep 2: NMF (K={K})\n" + "=" * 60)
        out_dir = os.path.join(root, f'K{K}')
        os.makedirs(out_dir, exist_ok=True)

        W = order_components(fit_components(X[idx_tr], K, init='nndsvda', seed=args.seed))
        W_runs, coss = stability_runs(X[idx_tr], K, W, args.n_restarts, args.seed)
        min_cos = coss.min(axis=0)
        print(f"  成分のピーク: {[f'{wl[i]:.1f}nm' for i in W.argmax(1)]}")
        print(f"  安定性 (学習し直し {args.n_restarts} 回での最小コサイン類似度): {np.round(min_cos, 4).tolist()}")

        H = project(X, W)                       # 学習用・評価用とも W 固定の NNLS
        R, rel_cell, _ = recon_stats(X, H, W)
        rel_tr = recon_stats(X[idx_tr], H[idx_tr], W)[2]
        rel_te = recon_stats(X[idx_te], H[idx_te], W)[2]
        print(f"  相対再構成誤差 (全体): 学習用 {rel_tr:.4f} / 評価用 {rel_te:.4f}")
        print(f"  細胞ごとの相対誤差の中央値: 学習用 {np.median(rel_cell[idx_tr]):.4f}"
              f" / 評価用 {np.median(rel_cell[idx_te]):.4f}")

        total = H.sum(1)
        frac = H / (total[:, None] + EPS)
        cells = pd.DataFrame({'split': split, 'label': labels})
        for k in range(K):
            cells[f'h{k + 1}'] = H[:, k] * scale        # 元の強度の単位に戻す
        for k in range(K):
            cells[f'frac{k + 1}'] = frac[:, k]
        cells['log_total'] = np.log(total * scale + 1.0)
        cells['rel_err'] = rel_cell
        cells['log_SSC'] = log_ssc
        cells['log_FSC'] = log_fsc

        # 参考値: 成分比 + log 総量で、表現型をどの程度区別できるか (事後評価のみ)
        feats = np.column_stack([frac, cells['log_total'].values])
        knn = KNeighborsClassifier(n_neighbors=15).fit(feats[idx_tr], labels[idx_tr])
        bacc = balanced_accuracy_score(labels[idx_te], knn.predict(feats[idx_te]))
        print(f"  [参考] kNN bacc (成分比 + log 総量, 評価用): {bacc:.3f}")

        # 保存
        pd.DataFrame(W, columns=spec_cols, index=[f'C{k + 1}' for k in range(K)]).to_csv(
            os.path.join(out_dir, 'components.csv'))
        cells.to_csv(os.path.join(out_dir, 'cells.csv'), index=False)
        model_path = os.path.join(out_dir, f'nmf_K{K}.npz')
        save_model(model_path, W, scale, spec_cols, gate, K)

        # 読み込み直しの確認: 同じ手順で評価用の細胞を投影し、h が一致するか
        m = load_model(model_path)
        X_re = preprocess(df.iloc[idx_te], m['spec_cols'], m['scale'])
        diff = float(np.abs(project(X_re, m['W']) - H[idx_te]).max())
        print(f"  読み込み直しの確認: h の最大差 = {diff:.2e}")

        save_components_figure(wl, W, W_runs, K, os.path.join(out_dir, 'components.png'))
        save_error_hist(cells, groups, K, os.path.join(out_dir, 'recon_error_hist.png'))
        save_residual_by_wavelength(wl, X, R, labels, groups, K,
                                    os.path.join(out_dir, 'residual_by_wavelength.png'))
        save_error_vs_morph(cells, groups, K, os.path.join(out_dir, 'recon_error_vs_morph.png'),
                            seed=args.seed)

        row = {'K': K, 'rel_err_train': rel_tr, 'rel_err_test': rel_te,
               'median_cell_err_train': float(np.median(rel_cell[idx_tr])),
               'median_cell_err_test': float(np.median(rel_cell[idx_te])),
               'stability_min_cos': float(min_cos.min()),
               'peaks_nm': ' '.join(f'{wl[i]:.1f}' for i in W.argmax(1)),
               'ref_knn_bacc': bacc, 'reload_max_diff': diff}
        if W_true is not None:
            _, cos_true = match_components(W_true, W) if K == len(W_true) else (None, np.array([np.nan]))
            row['true_min_cos'] = float(np.min(cos_true))
            if K == len(W_true):
                print(f"  [合成データ] 真の成分とのコサイン類似度: {np.round(cos_true, 4).tolist()}"
                      f" → {'PASS' if cos_true.min() > 0.95 else 'FAIL'} (基準 > 0.95)")
        rows.append(row)
        results[K] = {'W': W, 'W_runs': W_runs}

    print("=" * 60 + "\nStep 3: まとめ\n" + "=" * 60)
    if len(results) > 1:
        save_components_compare(wl, results, os.path.join(root, 'components_compare.png'))
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(root, 'summary.csv'), index=False)
    print(summary.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description='自家蛍光スペクトルの NMF 分解')
    p.add_argument('--experiment', default='Experiment 2026!06!23 10!55')
    p.add_argument('--rack', default='24 Tube Rack (5mL) - 1')
    p.add_argument('--groups', nargs='+', default=None)
    p.add_argument('--ks', nargs='+', type=int, default=[2, 3, 4])
    p.add_argument('--n-restarts', type=int, default=5, help='安定性確認のための学習し直しの回数')
    p.add_argument('--range-pct', type=float, default=1.0, help='範囲ゲートで上下それぞれ除外する割合 (%%)')
    p.add_argument('--test-size', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--smoke-test', action='store_true', help='合成データで動作確認する')
    run(p.parse_args())


if __name__ == '__main__':
    main()
