"""
J774A.1_IF_M0_M1_M2 データ (.sraw + .fcs) から Unmix前・Unmix後それぞれの
蛍光情報・形態情報・スペクトル情報を統合した CSV を作成するスクリプト。

Usage:
    ./venv/bin/python analysis/if_m0_m1_m2/export_if_m0_m1_m2_csv.py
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
from src.gating import apply_gate_mask, describe_gate, find_gate_json_in_dir, load_gate_json, save_gate_json
from src.run_umap_autofluor import find_sraw_fcs_pairs

DEFAULT_BEFORE_DIR = os.path.join(
    DATA_DIR,
    "J774A.1_IF_M0_M1_M2",
    "96 Well Plate (standard) - 1",
    "J774A.1",
)
DEFAULT_AFTER_DIR = os.path.join(DEFAULT_BEFORE_DIR, "Unmixing")
DEFAULT_OUTPUT_DIR = os.path.join(RESULTS_DIR, "J774A.1_IF_M0_M1_M2", "csv")

STAGE_DIR_NAMES = {
    "before": "before_unmixing",
    "after": "after_unmixing",
}


def parse_sample_metadata(sraw_path: str) -> dict:
    """ファイル名 (例: 'A04 M0_co..sraw', 'A04 M0_co. WLSM.sraw') からメタデータを抽出する。"""
    base_name = os.path.splitext(os.path.basename(sraw_path))[0]
    tokens = [t for t in base_name.split() if t != "WLSM"]

    well = tokens[0] if tokens else base_name
    rest = "_".join(tokens[1:]) if len(tokens) > 1 else ""
    if "_" in rest:
        group, condition = rest.split("_", 1)
    else:
        group = rest if rest else "Unknown"
        condition = "Unknown"

    condition = condition.rstrip(".")
    if condition.lower() in ("co", "costained", "co_stained"):
        condition = "co"
    sample_name = f"{well}_{group}_{condition}"
    return {
        "well": well,
        "group": group,
        "condition": condition,
        "sample_name": sample_name,
    }


def export_stage_csv(
    data_dir: str,
    output_dir: str,
    stage: str,
    min_fsc: float = None,
    min_ssc: float = None,
    gate_dict: dict = None,
) -> str:
    """
    指定ディレクトリ内の .sraw/.fcs ペアを変換・結合し、
    散乱光ゲート（閾値または 2D ゲート JSON）を適用したウェル別 CSV と全ウェル結合 CSV を出力する。
    """
    pairs = find_sraw_fcs_pairs(data_dir)
    if not pairs:
        raise FileNotFoundError(f".sraw/.fcs ペアが見つかりません: {data_dir}")

    has_gate = gate_dict is not None or min_fsc is not None or min_ssc is not None
    gated_suffix = "_gated" if has_gate else ""
    stage_dir_name = f"{STAGE_DIR_NAMES[stage]}{gated_suffix}"
    stage_out_dir = os.path.join(output_dir, stage_dir_name)
    wells_dir = os.path.join(stage_out_dir, "wells")
    os.makedirs(wells_dir, exist_ok=True)

    frames = []
    fcs_cols = []
    spectral_cols = []
    print(f"[{stage_dir_name}] Found {len(pairs)} .sraw/.fcs pair(s) in: {data_dir}")
    if gate_dict is not None:
        print(f"  Applying 2D gate: {describe_gate(gate_dict)}\n")
    else:
        print(f"  Applying threshold gate: min_fsc={min_fsc}, min_ssc={min_ssc}\n")

    for sraw_path, fcs_path in pairs:
        meta_info = parse_sample_metadata(sraw_path)
        sample_name = meta_info["sample_name"]
        print(f"Processing {os.path.basename(sraw_path)} -> {sample_name} ...")

        # インメモリで波長正規化済みスペクトルを取得
        _, _, _, df_wl = convert_sraw_to_csv(sraw_path, save_csv=False)

        # FCS から形態情報 + 蛍光情報 (Time Stamp 以外) を取得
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

        if df_merged.columns.duplicated().any():
            dups = df_merged.columns[df_merged.columns.duplicated()].tolist()
            raise ValueError(f"Duplicate columns detected in {sample_name}: {dups}")

        total_n = len(df_merged)
        if gate_dict is not None:
            mask = apply_gate_mask(df_merged, gate_dict)
        else:
            mask = pd.Series(True, index=df_merged.index)
            if min_fsc is not None:
                mask &= df_merged["FSC - Area"] > min_fsc
            if min_ssc is not None:
                mask &= df_merged["SSC - Area"] > min_ssc
        df_merged = df_merged[mask].reset_index(drop=True)

        well_csv_path = os.path.join(wells_dir, f"{sample_name}.csv")
        df_merged.to_csv(well_csv_path, index=False)

        cd86_med = df_merged["PE-Cy7 - Area"].median() if "PE-Cy7 - Area" in df_merged.columns else float("nan")
        cd206_med = (
            df_merged["Alexa Fluor 488 - Area"].median()
            if "Alexa Fluor 488 - Area" in df_merged.columns
            else float("nan")
        )
        print(
            f"  Saved well CSV: {well_csv_path} "
            f"(events={len(df_merged)}/{total_n}, cols={df_merged.shape[1]}, "
            f"PE-Cy7 med={cd86_med:.1f}, AF488 med={cd206_med:.1f})"
        )
        frames.append(df_merged)

    df_combined = pd.concat(frames, ignore_index=True)
    combined_csv_path = os.path.join(stage_out_dir, f"combined_{stage_dir_name}.csv")
    df_combined.to_csv(combined_csv_path, index=False)
    if gate_dict is not None:
        save_gate_json(gate_dict, os.path.join(stage_out_dir, "fsc_ssc_gate.json"))

    print("\n" + "=" * 60)
    print(f"[{stage_dir_name}] Combined CSV saved: {combined_csv_path}")
    print(f"Total rows: {len(df_combined)}, Total columns: {df_combined.shape[1]}")
    print(f"FCS columns ({len(fcs_cols)}): {fcs_cols}")
    print(f"Spectral columns ({len(spectral_cols)}): {spectral_cols[:3]} ... {spectral_cols[-3:]}")
    print("=" * 60 + "\n")

    return combined_csv_path


def main():
    parser = argparse.ArgumentParser(
        description="J774A.1_IF_M0_M1_M2 (.sraw + .fcs) から gated & after_unmixing 統合 CSV を生成"
    )
    parser.add_argument(
        "--stage",
        choices=["before", "after", "both"],
        default="after",
        help="エクスポート対象 (before / after / both)",
    )
    parser.add_argument(
        "--min-fsc",
        type=float,
        default=200000.0,
        help="FSC - Area 下限閾値 (None で無効化する場合は --no-gate)",
    )
    parser.add_argument(
        "--min-ssc",
        type=float,
        default=200000.0,
        help="SSC - Area 下限閾値",
    )
    parser.add_argument(
        "--no-gate",
        action="store_true",
        help="散乱光ゲートを適用しない",
    )
    parser.add_argument(
        "--gate-json",
        type=str,
        default=None,
        help="GUI等で作成した2Dゲート JSON ファイルパス ('auto' でデータフォルダ内を自動検出)",
    )
    parser.add_argument(
        "--before-dir",
        type=str,
        default=DEFAULT_BEFORE_DIR,
        help="Unmix前 (.sraw/.fcs) ディレクトリのパス",
    )
    parser.add_argument(
        "--after-dir",
        type=str,
        default=DEFAULT_AFTER_DIR,
        help="Unmix後 WLSM (.sraw/.fcs) ディレクトリのパス",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="CSV の出力先ルートディレクトリ",
    )
    args = parser.parse_args()

    fsc_th = None if args.no_gate else args.min_fsc
    ssc_th = None if args.no_gate else args.min_ssc

    def _resolve_gate(target_dir: str):
        if args.no_gate or not args.gate_json:
            return None
        if args.gate_json == "auto":
            found = find_gate_json_in_dir(target_dir)
            return load_gate_json(found) if found else None
        return load_gate_json(args.gate_json)

    if args.stage in ("before", "both"):
        export_stage_csv(
            args.before_dir,
            args.output_dir,
            stage="before",
            min_fsc=fsc_th,
            min_ssc=ssc_th,
            gate_dict=_resolve_gate(args.before_dir),
        )
    if args.stage in ("after", "both"):
        export_stage_csv(
            args.after_dir,
            args.output_dir,
            stage="after",
            min_fsc=fsc_th,
            min_ssc=ssc_th,
            gate_dict=_resolve_gate(args.after_dir),
        )


if __name__ == "__main__":
    main()
