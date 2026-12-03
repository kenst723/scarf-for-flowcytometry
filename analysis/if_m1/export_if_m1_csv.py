"""
if-m1 データ (.sraw + .fcs) から蛍光情報・形態情報・スペクトル情報を統合した CSV を作成するスクリプト。

既存の src.convert.convert_sraw_to_csv と src.run_umap_autofluor.find_sraw_fcs_pairs を利用し、
ウェル別 CSV および全ウェル結合 CSV を出力する。

Usage:
    ./venv/bin/python analysis/if_m1/export_if_m1_csv.py
"""

import argparse
import os
import sys

import fcsparser
import pandas as pd

# プロジェクトルートを path に追加
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from config import DATA_DIR, RESULTS_DIR
from src.convert import convert_sraw_to_csv
from src.run_umap_autofluor import find_sraw_fcs_pairs

DEFAULT_DATA_DIR = os.path.join(
    DATA_DIR,
    "if-m1",
    "M1条件検討結果",
    "96 Well Plate (standard) - 1",
    "PE anti iNOS",
    "Unmixing",
)
DEFAULT_OUTPUT_DIR = os.path.join(RESULTS_DIR, "if-m1", "csv")


def parse_sample_metadata(sraw_path: str) -> dict:
    """ファイル名 (例: 'A01 M1 CTRL WLSM.sraw') からメタデータを抽出する。"""
    base_name = os.path.splitext(os.path.basename(sraw_path))[0]
    tokens = base_name.split()
    if len(tokens) >= 3:
        well, group, condition = tokens[0], tokens[1], tokens[2]
        sample_name = f"{well}_{group}_{condition}"
    else:
        well = tokens[0] if tokens else base_name
        group = tokens[1] if len(tokens) > 1 else "Unknown"
        condition = "Unknown"
        sample_name = base_name.replace(" ", "_")
    return {
        "well": well,
        "group": group,
        "condition": condition,
        "sample_name": sample_name,
    }


def export_if_m1_csv(data_dir: str, output_dir: str) -> str:
    """
    指定ディレクトリ内の .sraw/.fcs ペアを変換・結合し、
    ウェル別 CSV と全ウェル結合 CSV を出力する。
    """
    pairs = find_sraw_fcs_pairs(data_dir)
    if not pairs:
        raise FileNotFoundError(f".sraw/.fcs ペアが見つかりません: {data_dir}")

    wells_dir = os.path.join(output_dir, "wells")
    temp_dir = os.path.join(output_dir, "_temp_convert")
    os.makedirs(wells_dir, exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)

    frames = []
    print(f"Found {len(pairs)} .sraw/.fcs pair(s) in: {data_dir}\n")

    try:
        for sraw_path, fcs_path in pairs:
            meta_info = parse_sample_metadata(sraw_path)
            sample_name = meta_info["sample_name"]
            print(f"Processing {os.path.basename(sraw_path)} -> {sample_name} ...")

            # 既存の convert_sraw_to_csv を利用して波長正規化済みスペクトルを取得
            csv_path_ch, csv_path_wl, _, df_wl = convert_sraw_to_csv(
                sraw_path, output_dir=temp_dir
            )

            # 一時 CSV は即座に削除
            for tmp_path in (csv_path_ch, csv_path_wl):
                try:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except OSError:
                    pass

            # FCS から形態情報 + PE 蛍光情報 (Time Stamp 以外) を取得
            _, df_fcs = fcsparser.parse(fcs_path, reformat_meta=True)
            assert len(df_wl) == len(df_fcs), (
                f"Event count mismatch for {sample_name}: "
                f"sraw={len(df_wl)}, fcs={len(df_fcs)}"
            )

            fcs_cols = [c for c in df_fcs.columns if c != "Time Stamp"]
            spectral_cols = [
                c
                for c in df_wl.columns
                if (c.startswith("Area_") or c.startswith("Height_"))
                and c.endswith("nm")
            ]

            df_meta = pd.DataFrame(
                {
                    "event_id": df_wl["event_id"].values,
                    "well": meta_info["well"],
                    "group": meta_info["group"],
                    "condition": meta_info["condition"],
                    "sample_name": sample_name,
                }
            )
            df_merged = pd.concat(
                [
                    df_meta.reset_index(drop=True),
                    df_fcs[fcs_cols].reset_index(drop=True),
                    df_wl[spectral_cols].reset_index(drop=True),
                ],
                axis=1,
            )

            # 列重複チェック
            if df_merged.columns.duplicated().any():
                dups = df_merged.columns[df_merged.columns.duplicated()].tolist()
                raise ValueError(f"Duplicate columns detected in {sample_name}: {dups}")

            well_csv_path = os.path.join(wells_dir, f"{sample_name}.csv")
            df_merged.to_csv(well_csv_path, index=False)

            pe_med = df_merged["PE - Area"].median() if "PE - Area" in df_merged.columns else float("nan")
            print(
                f"  Saved well CSV: {well_csv_path} "
                f"(events={len(df_merged)}, cols={df_merged.shape[1]}, PE-A median={pe_med:.1f})"
            )
            frames.append(df_merged)
    finally:
        try:
            os.rmdir(temp_dir)
        except OSError:
            pass

    df_combined = pd.concat(frames, ignore_index=True)
    combined_csv_path = os.path.join(output_dir, "if_m1_combined.csv")
    df_combined.to_csv(combined_csv_path, index=False)

    print("\n" + "=" * 60)
    print(f"Combined CSV saved: {combined_csv_path}")
    print(f"Total rows: {len(df_combined)}, Total columns: {df_combined.shape[1]}")
    print(f"FCS columns ({len(fcs_cols)}): {fcs_cols}")
    print(f"Spectral columns ({len(spectral_cols)}): {spectral_cols[:3]} ... {spectral_cols[-3:]}")
    print("=" * 60)

    return combined_csv_path


def main():
    parser = argparse.ArgumentParser(
        description="if-m1 (.sraw + .fcs) から蛍光・形態・スペクトル結合 CSV を生成"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="Unmixing (.sraw/.fcs) ディレクトリのパス",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="CSV の出力先ディレクトリ",
    )
    args = parser.parse_args()
    export_if_m1_csv(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
