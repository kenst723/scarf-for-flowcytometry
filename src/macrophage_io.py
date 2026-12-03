"""
マクロファージ解析向け 共通データ読込・前処理モジュール

各解析スクリプト間で重複していた .sraw + .fcs の読み込み、
波長フィルタリング、欠損値・ゼロ強度セル除去、グループ間リサンプリングを集約する。
"""

import os
import fcsparser
import numpy as np
import pandas as pd

from config import get_experiment_data_dir
from src.convert import convert_sraw_to_csv
from src.run_umap_autofluor import find_sraw_fcs_pairs

# =====================================================================
# 定数
# =====================================================================
SCATTER_COLS = ['FSC - Area', 'FSC - Height', 'SSC - Area', 'SSC - Height']
SSC_COL = 'SSC - Area'
FSC_COL = 'FSC - Area'
FSC_H_COL = 'FSC - Height'

# フィルターにより信号が 0 になる波長帯 (nm)
SPEC_EXCLUDE_RANGE = (617.0, 651.0)

# M0 / M1 / M2 のプロット色
LABEL_COLORS = {
    'M0': 'mediumseagreen',
    'M1': 'lightcoral',
    'M2': 'lightskyblue',
}


def parse_wavelength(col: str) -> float:
    """'Area_512.5nm', 'Area_512_5nm', 'Height_512.5nm' 等から波長 (nm) を返す。"""
    s = col
    for prefix in ('Area_', 'Height_'):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    if s.endswith('nm'):
        s = s[:-2]
    return float(s.replace('_', '.'))


def load_and_merge(group_name: str, data_dir: str, temp_dir: str = None):
    """
    指定グループのフォルダから .sraw + .fcs ペアをインメモリで読み込み、
    散乱光 + 波長 / チャネル特徴量 + label 列の DataFrame を返す。

    Parameters
    ----------
    group_name : str
        グループ名 (例: 'M0', 'M1', 'M2')
    data_dir : str
        対象ディレクトリのパス
    temp_dir : str, optional
        後方互換性のために残している引数 (インメモリ読込のため未使用)

    Returns
    -------
    tuple[pd.DataFrame | None, pd.DataFrame | None, list[str] | None]
        (df_wl_all, df_ch_all, wl_cols)。ペアが無い場合は (None, None, None)。
    """
    del temp_dir  # インメモリ変換のため未使用
    pairs = find_sraw_fcs_pairs(data_dir)
    if not pairs:
        print(f"  Warning: {data_dir} に .sraw/.fcs ペアが見つかりません。")
        return None, None, None

    frames_wl = []
    frames_ch = []
    wl_cols = None

    for sraw_path, fcs_path in pairs:
        print(f"  Loading {os.path.basename(sraw_path)} ...")

        # インメモリで sraw を展開 (一時 CSV は出力しない)
        _, _, df_ch, df_wl = convert_sraw_to_csv(sraw_path, save_csv=False)

        # FCS からスキャッター取得
        _, df_fcs = fcsparser.parse(fcs_path, reformat_meta=True)
        assert len(df_wl) == len(df_fcs), \
            f"Event count mismatch: sraw={len(df_wl)}, fcs={len(df_fcs)}"

        # 波長 Area / Height カラムを抽出
        area_wl = [
            c for c in df_wl.columns
            if (c.startswith('Area_') and c.endswith('nm'))
            or (c.startswith('Height_') and c.endswith('nm'))
        ]
        if wl_cols is None:
            wl_cols = area_wl

        # チャネル Area / Height カラムを抽出
        area_ch = [
            c for c in df_ch.columns
            if (c.startswith('Area_') and 'nm' not in c)
            or (c.startswith('Height_') and 'nm' not in c)
        ]

        # 散乱光カラムを抽出
        scatter_available = [c for c in SCATTER_COLS if c in df_fcs.columns]
        df_scatter = df_fcs[scatter_available].reset_index(drop=True)

        # 波長データ結合
        df_spectral = df_wl[area_wl].reset_index(drop=True)
        df_combined_wl = pd.concat([df_scatter, df_spectral], axis=1)
        df_combined_wl['label'] = group_name
        frames_wl.append(df_combined_wl)

        # チャネルデータ結合
        df_channel = df_ch[area_ch].reset_index(drop=True)
        df_combined_ch = pd.concat([df_scatter, df_channel], axis=1)
        df_combined_ch['label'] = group_name
        frames_ch.append(df_combined_ch)

    df_wl_all = pd.concat(frames_wl, ignore_index=True)
    df_ch_all = pd.concat(frames_ch, ignore_index=True)
    print(f"  {group_name}: {len(df_wl_all)} events ({len(pairs)} files)")
    return df_wl_all, df_ch_all, wl_cols


def load_and_merge_wavelength(group_name: str, data_dir: str, temp_dir: str = None):
    """
    2値タプル (df_wl, wl_cols) を期待するスクリプト向けのラッパー。
    ペアが無い場合は (None, None) を返す。
    """
    df_wl, _, wl_cols = load_and_merge(group_name, data_dir, temp_dir=temp_dir)
    if df_wl is None:
        return None, None
    return df_wl, wl_cols


def load_dataset(experiment_folder: str, rack_name: str, groups: list,
                 temp_dir: str = None, exclude_range=SPEC_EXCLUDE_RANGE):
    """
    指定実験・ラックから複数グループの波長データと散乱光を読み込んで結合する。

    Returns
    -------
    df : pd.DataFrame
        スペクトル + 散乱光 + 'label'
    spec_cols : list[str]
        使用するスペクトル列 (Area_*nm, exclude_range を除外)
    """
    frames = []
    for grp in groups:
        grp_dir = os.path.join(get_experiment_data_dir(experiment_folder), rack_name, grp)
        if not os.path.isdir(grp_dir):
            print(f"  Warning: {grp_dir} が見つかりません。スキップします。")
            continue
        df_wl, _ = load_and_merge_wavelength(grp, grp_dir, temp_dir=temp_dir)
        if df_wl is None:
            continue
        frames.append(df_wl)

    if temp_dir:
        try:
            os.rmdir(temp_dir)
        except OSError:
            pass

    if not frames:
        raise RuntimeError("有効なデータが見つかりませんでした。")

    df = pd.concat(frames, ignore_index=True)
    spec_cols = [
        c for c in df.columns
        if c.startswith('Area_') and c.endswith('nm')
        and (exclude_range is None or not (exclude_range[0] <= parse_wavelength(c) <= exclude_range[1]))
    ]
    for col in (SSC_COL, FSC_COL):
        if col not in df.columns:
            raise RuntimeError(f"散乱光カラム '{col}' がデータにありません。")
    print(f"  読み込み完了: {len(df)} events, スペクトル {len(spec_cols)} 波長")
    return df, spec_cols


def clean_dataset(df: pd.DataFrame, spec_cols: list):
    """欠損値と、スペクトル総強度が 0 以下の細胞 (正規化波形 v が定義できない) を除外する。"""
    used = spec_cols + [SSC_COL, FSC_COL, 'label']
    n0 = len(df)
    na_mask = df[used].isna().any(axis=1).values
    print(f"  欠損値を含む行: {na_mask.sum()} / {n0}  → 除外")
    df = df[~na_mask].reset_index(drop=True)

    r = np.clip(df[spec_cols].values, 0, None).sum(axis=1)
    zero_mask = r <= 0
    print(f"  スペクトル総強度 r <= 0 の行: {zero_mask.sum()} / {len(df)}  → 除外 (v が定義できないため)")
    return df[~zero_mask].reset_index(drop=True)


def balance_groups(df: pd.DataFrame, seed: int, name_col: str = 'label'):
    """グループごとに一番少ないグループの細胞数までランダムに間引く (1 グループが地図を支配しないように)"""
    n_min = df[name_col].value_counts().min()
    out = (df.groupby(name_col, group_keys=False)
             .apply(lambda g: g.sample(n=n_min, random_state=seed)))
    print(f"  グループごとに {n_min} 細胞にそろえました (合計 {len(out)})")
    return out.reset_index(drop=True)
