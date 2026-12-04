"""
FSC-A / SSC-A インタラクティブ・ゲーティング Web GUI バックエンドサーバ。

セキュリティ設計上の注意 (local single-user analytical tool):
- 必ず 127.0.0.1 / localhost のみにバインドし、0.0.0.0 での公開を禁止する。
- 全 POST リクエストで X-CSRF-Token および Origin / Host のローカル一致を検証する。
- 厳格な CSP (script-src 'self', unsafe-inline なし) と X-Frame-Options: DENY を付与する。
- 入出力パスはすべて realpath() 後に DATA_DIR / RESULTS_DIR 境界チェックを行う。

Usage:
    ./venv/bin/python -m src.gating_gui.server --port 8765
"""

import argparse
from collections import deque
from datetime import datetime, timezone
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
import os
import re
import secrets
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse

import fcsparser
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.if_m0_m1_m2.export_if_m0_m1_m2_csv import (
    export_stage_csv,
    parse_sample_metadata,
)
from analysis.if_m0_m1_m2.run_gate_pipeline import run_full_pipeline_for_gate
from config import DATA_DIR, RESULTS_DIR
from src.gating import (
    DEFAULT_X_COL,
    DEFAULT_Y_COL,
    GATE_FILENAME,
    apply_gate_mask,
    apply_gate_values,
    find_gate_json_in_dir,
    load_gate_json,
    save_gate_json,
    validate_gate_dict,
)
from src.run_umap_autofluor import find_sraw_fcs_pairs

# TODO(security): 本アプリは単一ユーザーによるローカル解析 (127.0.0.1 専用) のため、
# OAuth2/MFA ログインおよび外部ウイルススキャン連携は実装していない。
# ネットワーク越しに共有する場合はリバースプロキシ側で TLS 終端と認証を追加すること。

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
ALLOWED_STATIC_FILES = {
    "styles.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
}

REAL_DATA_DIR = os.path.realpath(DATA_DIR)
REAL_RESULTS_DIR = os.path.realpath(RESULTS_DIR)

ALLOWED_HOSTS = ("127.0.0.1", "localhost")
MAX_BODY_BYTES = 65536
RATE_LIMIT_WINDOW_SEC = 1.0
RATE_LIMIT_MAX_REQS = 80
POOLED_SAMPLE_NAME = "__POOLED__"
MAX_POOLED_POINTS = 24000

_SAFE_OUTPUT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")

logger = logging.getLogger("gating_gui")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")


def sanitize_output_name(name: str) -> str:
    """出力サブディレクトリ名を厳格に検証して返す。"""
    if not isinstance(name, str):
        raise ValueError("output_name は文字列である必要があります。")
    cleaned = name.strip()
    if not cleaned or cleaned in (".", "..") or not _SAFE_OUTPUT_NAME_RE.match(cleaned):
        raise ValueError(
            "output_name は英数字・アンダースコア・ハイフン・ドット（1〜80文字）のみ使用できます。"
        )
    resolved = os.path.realpath(os.path.join(REAL_RESULTS_DIR, cleaned))
    if not resolved.startswith(REAL_RESULTS_DIR + os.sep):
        raise ValueError("不正な出力ディレクトリパスです。")
    return cleaned


def _verify_within_dir(path: str, base_real_dir: str) -> str:
    """パスが許可されたルートディレクトリ配下に厳密に収まっていることを検証する。"""
    resolved = os.path.realpath(path)
    if resolved != base_real_dir and not resolved.startswith(base_real_dir + os.sep):
        raise PermissionError(f"許可ディレクトリ外へのアクセスが拒否されました: {resolved}")
    return resolved


def _derive_suggested_output_name(rel_dir: str) -> str:
    """data/ からの相対パスからデフォルトの出力フォルダ名を決定する。"""
    top = rel_dir.split(os.sep)[0] if rel_dir else "dataset"
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", top).strip("._-")
    return (safe or "dataset")[:80]


def discover_datasets(data_root: str = None) -> list:
    """DATA_DIR 配下で .fcs ファイルを含むディレクトリを探索してメタ情報リストを返す。"""
    root_real = os.path.realpath(data_root or REAL_DATA_DIR)
    if not os.path.isdir(root_real):
        return []

    datasets = []
    for dirpath, dirnames, filenames in os.walk(root_real):
        dirnames.sort()
        fcs_files = sorted(f for f in filenames if f.lower().endswith(".fcs"))
        if not fcs_files:
            continue

        dir_real = _verify_within_dir(dirpath, root_real)
        rel_path = os.path.relpath(dir_real, root_real)
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", rel_path).strip("_") or "root"
        sraw_pairs = find_sraw_fcs_pairs(dir_real)
        is_unmixing = os.path.basename(dir_real).lower() == "unmixing"
        existing_gate = find_gate_json_in_dir(dir_real)
        suggested_out = _derive_suggested_output_name(rel_path)

        datasets.append(
            {
                "id": slug,
                "label": rel_path.replace(os.sep, " / "),
                "dir_path": dir_real,
                "fcs_files": fcs_files,
                "n_wells": len(fcs_files),
                "has_sraw_pairs": len(sraw_pairs) > 0,
                "stage": "after" if is_unmixing else "before",
                "suggested_output_name": suggested_out,
                "has_dir_gate_json": existing_gate is not None,
                "dir_gate_json_path": existing_gate,
            }
        )

    # 新しい J774A.1_IF_CD86_CD206 / Unmixing を優先表示順の先頭付近へ並べる
    def _sort_key(d: dict):
        lbl = d["label"]
        return (
            0 if ("J774A.1_IF_CD86_CD206" in lbl and d["stage"] == "after") else
            1 if ("J774A.1_IF_M0_M1_M2" in lbl and d["stage"] == "after") else
            2 if d["stage"] == "after" else 3,
            lbl,
        )

    datasets.sort(key=_sort_key)
    return datasets


def _export_fcs_only_gated_csv(data_dir: str, output_dir: str, gate_dict: dict) -> str:
    """`.sraw` ペアが存在しない `.fcs` 専用ディレクトリ向けのゲート済み CSV 一括出力。"""
    stage_dir = os.path.join(output_dir, "fcs_gated")
    wells_dir = os.path.join(stage_dir, "wells")
    os.makedirs(wells_dir, exist_ok=True)

    fcs_files = sorted(f for f in os.listdir(data_dir) if f.lower().endswith(".fcs"))
    if not fcs_files:
        raise FileNotFoundError(f".fcs ファイルが見つかりません: {data_dir}")

    frames = []
    for fname in fcs_files:
        fpath = os.path.join(data_dir, fname)
        meta_info = parse_sample_metadata(fpath)
        _, df_fcs = fcsparser.parse(fpath, reformat_meta=True)
        mask = apply_gate_mask(df_fcs, gate_dict)
        df_gated = df_fcs[mask].copy().reset_index(drop=True)
        df_gated.insert(0, "sample_name", meta_info["sample_name"])
        df_gated.insert(0, "condition", meta_info["condition"])
        df_gated.insert(0, "group", meta_info["group"])
        df_gated.insert(0, "well", meta_info["well"])
        well_csv = os.path.join(wells_dir, f"{meta_info['sample_name']}.csv")
        df_gated.to_csv(well_csv, index=False)
        frames.append(df_gated)

    df_combined = pd.concat(frames, ignore_index=True)
    combined_path = os.path.join(stage_dir, "combined_fcs_gated.csv")
    df_combined.to_csv(combined_path, index=False)
    save_gate_json(gate_dict, os.path.join(stage_dir, GATE_FILENAME))
    return combined_path


class GatingAppState:
    """データセット一覧・FCS キャッシュ・CSRF・レート制御を管理するアプリ状態。"""

    def __init__(self, data_root: str = None, results_root: str = None):
        self.data_root = os.path.realpath(data_root or REAL_DATA_DIR)
        self.results_root = os.path.realpath(results_root or REAL_RESULTS_DIR)
        self.csrf_token = secrets.token_hex(32)
        self.session_id = secrets.token_hex(24)
        self._lock = threading.Lock()
        self._fcs_cache = {}
        self._rate_buckets = {}
        self.refresh_datasets()

    def refresh_datasets(self) -> list:
        datasets = discover_datasets(self.data_root)
        with self._lock:
            self._datasets = datasets
            self._datasets_by_id = {d["id"]: d for d in datasets}
        return datasets

    def get_dataset(self, dataset_id: str) -> dict:
        with self._lock:
            ds = self._datasets_by_id.get(dataset_id)
        if ds is None:
            raise KeyError(f"不明な dataset_id です: {dataset_id!r}")
        _verify_within_dir(ds["dir_path"], self.data_root)
        return ds

    def list_datasets_public(self) -> list:
        self.refresh_datasets()
        with self._lock:
            return [
                {
                    "id": d["id"],
                    "label": d["label"],
                    "fcs_files": d["fcs_files"],
                    "n_wells": d["n_wells"],
                    "has_sraw_pairs": d["has_sraw_pairs"],
                    "stage": d["stage"],
                    "suggested_output_name": d["suggested_output_name"],
                    "has_dir_gate_json": d["has_dir_gate_json"],
                }
                for d in self._datasets
            ]

    def load_fcs_arrays(self, dataset_id: str, filename: str) -> dict:
        """指定 FCS ファイルから散乱光および主要蛍光カラム配列をキャッシュ付きで取得する。"""
        ds = self.get_dataset(dataset_id)
        if filename not in ds["fcs_files"]:
            raise FileNotFoundError(f"データセット内にファイルが存在しません: {filename!r}")

        fpath = _verify_within_dir(os.path.join(ds["dir_path"], filename), self.data_root)
        mtime = os.path.getmtime(fpath)
        cache_key = (fpath, mtime)
        with self._lock:
            cached = self._fcs_cache.get(cache_key)
        if cached is not None:
            return cached

        _, df_fcs = fcsparser.parse(fpath, reformat_meta=True)
        if DEFAULT_X_COL not in df_fcs.columns or DEFAULT_Y_COL not in df_fcs.columns:
            raise KeyError(f"{filename} に '{DEFAULT_X_COL}' または '{DEFAULT_Y_COL}' がありません。")

        fsc = np.asarray(df_fcs[DEFAULT_X_COL].to_numpy(), dtype=float)
        ssc = np.asarray(df_fcs[DEFAULT_Y_COL].to_numpy(), dtype=float)
        cd86 = (
            np.asarray(df_fcs["PE-Cy7 - Area"].to_numpy(), dtype=float)
            if "PE-Cy7 - Area" in df_fcs.columns
            else None
        )
        cd206 = (
            np.asarray(df_fcs["Alexa Fluor 488 - Area"].to_numpy(), dtype=float)
            if "Alexa Fluor 488 - Area" in df_fcs.columns
            else None
        )
        payload = {
            "fsc": fsc,
            "ssc": ssc,
            "cd86": cd86,
            "cd206": cd206,
            "n_events": int(len(df_fcs)),
        }
        with self._lock:
            if len(self._fcs_cache) > 64:
                self._fcs_cache.clear()
            self._fcs_cache[cache_key] = payload
        return payload

    def get_sample_payload(self, dataset_id: str, sample: str) -> dict:
        """単一ウェルまたは全ウェル統合 (__POOLED__) の散布図用データを返す。"""
        ds = self.get_dataset(dataset_id)
        if sample == POOLED_SAMPLE_NAME:
            per_well_cap = max(200, MAX_POOLED_POINTS // max(len(ds["fcs_files"]), 1))
            fsc_parts, ssc_parts = [], []
            cd86_parts, cd206_parts = [], []
            has_fl = True
            total_raw = 0
            for fn in ds["fcs_files"]:
                arr = self.load_fcs_arrays(dataset_id, fn)
                total_raw += arr["n_events"]
                n = arr["n_events"]
                if n > per_well_cap:
                    idx = np.linspace(0, n - 1, per_well_cap, dtype=int)
                else:
                    idx = np.arange(n, dtype=int)
                fsc_parts.append(arr["fsc"][idx])
                ssc_parts.append(arr["ssc"][idx])
                if arr["cd86"] is not None and arr["cd206"] is not None:
                    cd86_parts.append(arr["cd86"][idx])
                    cd206_parts.append(arr["cd206"][idx])
                else:
                    has_fl = False
            fsc = np.concatenate(fsc_parts) if fsc_parts else np.empty(0)
            ssc = np.concatenate(ssc_parts) if ssc_parts else np.empty(0)
            cd86 = np.concatenate(cd86_parts) if (has_fl and cd86_parts) else None
            cd206 = np.concatenate(cd206_parts) if (has_fl and cd206_parts) else None
            n_displayed = int(len(fsc))
        else:
            arr = self.load_fcs_arrays(dataset_id, sample)
            fsc, ssc = arr["fsc"], arr["ssc"]
            cd86, cd206 = arr["cd86"], arr["cd206"]
            total_raw = arr["n_events"]
            n_displayed = arr["n_events"]

        valid = np.isfinite(fsc) & np.isfinite(ssc)
        fsc_v = fsc[valid]
        ssc_v = ssc[valid]
        x_p998 = float(np.percentile(fsc_v, 99.8)) if len(fsc_v) else 2_000_000.0
        y_p998 = float(np.percentile(ssc_v, 99.8)) if len(ssc_v) else 2_000_000.0
        x_max_suggest = float(max(500_000.0, np.ceil((x_p998 * 1.12) / 100_000.0) * 100_000.0))
        y_max_suggest = float(max(500_000.0, np.ceil((y_p998 * 1.12) / 100_000.0) * 100_000.0))

        # 既存ゲートJSON探索（データディレクトリ優先 → results/output_name 配下）
        existing_gate = None
        if ds["dir_gate_json_path"] and os.path.isfile(ds["dir_gate_json_path"]):
            try:
                existing_gate = load_gate_json(ds["dir_gate_json_path"])
            except Exception:
                existing_gate = None
        if existing_gate is None:
            res_gate = os.path.join(self.results_root, ds["suggested_output_name"], GATE_FILENAME)
            if os.path.isfile(res_gate):
                try:
                    existing_gate = load_gate_json(res_gate)
                except Exception:
                    existing_gate = None

        return {
            "dataset_id": dataset_id,
            "sample": sample,
            "is_pooled": sample == POOLED_SAMPLE_NAME,
            "total_raw_events": total_raw,
            "n_events": n_displayed,
            "x_col": DEFAULT_X_COL,
            "y_col": DEFAULT_Y_COL,
            "fsc": [round(float(v), 1) for v in fsc_v],
            "ssc": [round(float(v), 1) for v in ssc_v],
            "has_fluorescence": cd86 is not None and cd206 is not None,
            "cd86": [round(float(v), 1) for v in cd86[valid]] if (cd86 is not None and cd206 is not None) else [],
            "cd206": [round(float(v), 1) for v in cd206[valid]] if (cd86 is not None and cd206 is not None) else [],
            "suggested_x_max": x_max_suggest,
            "suggested_y_max": y_max_suggest,
            "existing_gate": existing_gate,
        }

    def preview_all_wells(self, dataset_id: str, gate_dict: dict) -> dict:
        """全ウェルの .fcs に対してゲートを評価し、各ウェルの通過イベント数・割合を返す。"""
        gate = validate_gate_dict(gate_dict)
        ds = self.get_dataset(dataset_id)
        rows = []
        tot_all = 0
        gated_all = 0
        for fn in ds["fcs_files"]:
            arr = self.load_fcs_arrays(dataset_id, fn)
            mask = apply_gate_values(arr["fsc"], arr["ssc"], gate)
            n_tot = arr["n_events"]
            n_gate = int(np.sum(mask))
            tot_all += n_tot
            gated_all += n_gate
            rows.append(
                {
                    "sample": fn,
                    "total_events": n_tot,
                    "gated_events": n_gate,
                    "pct_gated": round(100.0 * n_gate / n_tot, 2) if n_tot > 0 else 0.0,
                }
            )
        return {
            "wells": rows,
            "total_events": tot_all,
            "gated_events": gated_all,
            "pct_gated": round(100.0 * gated_all / tot_all, 2) if tot_all > 0 else 0.0,
        }

    def _resolve_target_root(
        self, dataset_name: str = None, gate_name: str = None, legacy_output_name: str = None
    ) -> tuple:
        """
        (dataset_name, gate_name) が与えられた場合は
            results_root/<dataset_name>/gated/<gate_name>/
        を返し、legacy_output_name のみの場合は results_root/<legacy_output_name>/ を返す。
        """
        if dataset_name and gate_name:
            safe_ds = sanitize_output_name(dataset_name)
            safe_gate = sanitize_output_name(gate_name)
            target = _verify_within_dir(
                os.path.join(self.results_root, safe_ds, "gated", safe_gate),
                self.results_root,
            )
            return target, safe_ds, safe_gate

        fallback_name = legacy_output_name or dataset_name or ""
        safe_out = sanitize_output_name(fallback_name)
        target = _verify_within_dir(os.path.join(self.results_root, safe_out), self.results_root)
        return target, safe_out, None

    def save_gate(
        self,
        dataset_id: str,
        save_to_data_dir: bool,
        gate_dict: dict,
        dataset_name: str = None,
        gate_name: str = None,
        output_name: str = None,
    ) -> dict:
        """ゲート JSON を結果ディレクトリ（および任意で元データディレクトリ）に保存する。"""
        gate = validate_gate_dict(gate_dict)
        ds = self.get_dataset(dataset_id)
        res_out_dir, safe_ds, safe_gate = self._resolve_target_root(dataset_name, gate_name, output_name)
        res_gate_path = save_gate_json(gate, os.path.join(res_out_dir, GATE_FILENAME))
        saved_paths = [res_gate_path]

        if save_to_data_dir:
            data_gate_path = _verify_within_dir(os.path.join(ds["dir_path"], GATE_FILENAME), self.data_root)
            saved_paths.append(save_gate_json(gate, data_gate_path))
            self.refresh_datasets()

        return {
            "ok": True,
            "gate": gate,
            "target_root": res_out_dir,
            "dataset_name": safe_ds,
            "gate_name": safe_gate,
            "saved_paths": saved_paths,
        }

    def export_gated_csv(
        self,
        dataset_id: str,
        save_to_data_dir: bool,
        gate_dict: dict,
        dataset_name: str = None,
        gate_name: str = None,
        output_name: str = None,
    ) -> dict:
        """ゲート JSON を保存した上で、データセット内の全ウェルをゲート済み CSV として一括出力する。"""
        save_res = self.save_gate(
            dataset_id=dataset_id,
            save_to_data_dir=save_to_data_dir,
            gate_dict=gate_dict,
            dataset_name=dataset_name,
            gate_name=gate_name,
            output_name=output_name,
        )
        gate = save_res["gate"]
        ds = self.get_dataset(dataset_id)
        res_out_dir = save_res["target_root"]
        csv_root = _verify_within_dir(os.path.join(res_out_dir, "csv"), self.results_root)

        if ds["has_sraw_pairs"]:
            combined_csv_path = export_stage_csv(
                ds["dir_path"],
                csv_root,
                stage=ds["stage"],
                gate_dict=gate,
            )
        else:
            combined_csv_path = _export_fcs_only_gated_csv(ds["dir_path"], csv_root, gate_dict=gate)

        preview = self.preview_all_wells(dataset_id, gate)
        return {
            "ok": True,
            "target_root": res_out_dir,
            "saved_paths": save_res["saved_paths"],
            "combined_csv_path": combined_csv_path,
            "csv_root": csv_root,
            "summary": preview,
        }

    def run_full_analysis(
        self,
        dataset_id: str,
        dataset_name: str,
        gate_name: str,
        save_to_data_dir: bool,
        include_ungated: bool,
        gate_dict: dict,
    ) -> dict:
        """ゲート保存＋CSV＋FSC/SSC概要図＋ヒストグラム＋散布図＋分極統計を一括生成する。"""
        save_res = self.save_gate(
            dataset_id=dataset_id,
            save_to_data_dir=save_to_data_dir,
            gate_dict=gate_dict,
            dataset_name=dataset_name,
            gate_name=gate_name,
        )
        safe_ds = save_res["dataset_name"]
        safe_gate = save_res["gate_name"]
        gate = save_res["gate"]
        ds = self.get_dataset(dataset_id)

        gated_out = run_full_pipeline_for_gate(
            data_dir=ds["dir_path"],
            dataset_name=safe_ds,
            mode="gated",
            gate_name=safe_gate,
            gate_dict=gate,
            stage=ds["stage"],
            results_root=self.results_root,
            has_sraw_pairs=ds["has_sraw_pairs"],
        )

        ungated_out = None
        if include_ungated:
            ungated_root = _verify_within_dir(
                os.path.join(self.results_root, safe_ds, "ungated"), self.results_root
            )
            ungated_ready = os.path.isfile(os.path.join(ungated_root, "histogram_summary.csv"))
            if not ungated_ready:
                ungated_out = run_full_pipeline_for_gate(
                    data_dir=ds["dir_path"],
                    dataset_name=safe_ds,
                    mode="ungated",
                    stage=ds["stage"],
                    results_root=self.results_root,
                    has_sraw_pairs=ds["has_sraw_pairs"],
                )
            else:
                ungated_out = {"target_root": ungated_root, "reused_existing": True}

        preview = self.preview_all_wells(dataset_id, gate)
        return {
            "ok": True,
            "saved_paths": save_res["saved_paths"],
            "gated_result": gated_out,
            "ungated_result": ungated_out,
            "summary": preview,
        }

    def check_rate_limit(self, client_ip: str) -> bool:
        """シンプルなスライディングウィンドウ式レート制限。"""
        now = time.monotonic()
        with self._lock:
            dq = self._rate_buckets.setdefault(client_ip, deque())
            while dq and now - dq[0] > RATE_LIMIT_WINDOW_SEC:
                dq.popleft()
            if len(dq) >= RATE_LIMIT_MAX_REQS:
                return False
            dq.append(now)
            return True


def make_handler_class(app_state: GatingAppState):
    """app_state を束縛した BaseHTTPRequestHandler サブクラスを生成する。"""

    class GatingRequestHandler(BaseHTTPRequestHandler):
        server_version = "ScarfGatingGUI/1.0"

        def log_message(self, fmt, *args):
            logger.info("%s - %s", self.address_string(), fmt % args)

        def _send_security_headers(self):
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
                "frame-ancestors 'none'; base-uri 'self'",
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
            self.send_header("Cache-Control", "no-store")

        def _send_json(self, status: int, payload: dict, extra_headers: list = None):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_security_headers()
            if extra_headers:
                for k, v in extra_headers:
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, content_type: str, data: bytes, extra_headers: list = None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self._send_security_headers()
            if extra_headers:
                for k, v in extra_headers:
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _check_rate_and_host(self) -> bool:
            client_ip = self.client_address[0] if self.client_address else "unknown"
            if not app_state.check_rate_limit(client_ip):
                self._send_json(429, {"error": "リクエストが多すぎます。少し待ってから再試行してください。"})
                return False
            host_header = (self.headers.get("Host") or "").split(":")[0].lower()
            if host_header and host_header not in ALLOWED_HOSTS:
                self._send_json(403, {"error": "不正な Host ヘッダです。"})
                return False
            return True

        def _verify_csrf_and_origin(self) -> bool:
            origin = self.headers.get("Origin")
            if origin:
                parsed_origin = urlparse(origin)
                if (parsed_origin.hostname or "").lower() not in ALLOWED_HOSTS:
                    self._send_json(403, {"error": "不正な Origin からのリクエストです。"})
                    return False

            req_token = self.headers.get("X-CSRF-Token") or ""
            if not secrets.compare_digest(req_token, app_state.csrf_token):
                self._send_json(403, {"error": "CSRF トークン検証に失敗しました。ページを再読み込みしてください。"})
                return False

            cookie_hdr = self.headers.get("Cookie")
            if cookie_hdr:
                c = cookies.SimpleCookie()
                c.load(cookie_hdr)
                if "gating_sid" in c:
                    if not secrets.compare_digest(c["gating_sid"].value, app_state.session_id):
                        self._send_json(403, {"error": "セッションクッキーが無効です。"})
                        return False
            return True

        def _read_json_body(self) -> dict:
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("Content-Length が不正です。") from exc
            if content_len <= 0:
                raise ValueError("リクエストボディが空です。")
            if content_len > MAX_BODY_BYTES:
                raise OverflowError("リクエストサイズが上限 (64 KB) を超えています。")
            raw = self.rfile.read(content_len)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON ルートはオブジェクトである必要があります。")
            return data

        def do_GET(self):
            if not self._check_rate_and_host():
                return

            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            try:
                if path == "/":
                    index_path = _verify_within_dir(os.path.join(STATIC_DIR, "index.html"), STATIC_DIR)
                    with open(index_path, "r", encoding="utf-8") as f:
                        html_text = f.read()
                    # csrf_token は 16進英数字のみであり、厳格な CSP を損なわないよう meta 属性へ埋め込む
                    html_text = html_text.replace("__CSRF_TOKEN__", app_state.csrf_token)
                    cookie_val = f"gating_sid={app_state.session_id}; HttpOnly; SameSite=Strict; Path=/"
                    self._send_bytes(
                        200,
                        "text/html; charset=utf-8",
                        html_text.encode("utf-8"),
                        extra_headers=[("Set-Cookie", cookie_val)],
                    )
                    return

                if path.startswith("/static/"):
                    fname = path[len("/static/"):]
                    if fname not in ALLOWED_STATIC_FILES:
                        self._send_json(404, {"error": "リソースが見つかりません。"})
                        return
                    asset_path = _verify_within_dir(os.path.join(STATIC_DIR, fname), STATIC_DIR)
                    with open(asset_path, "rb") as f:
                        data = f.read()
                    ctype = ALLOWED_STATIC_FILES[fname] or mimetypes.guess_type(asset_path)[0] or "application/octet-stream"
                    self._send_bytes(200, ctype, data)
                    return

                if path == "/api/datasets":
                    self._send_json(200, {"datasets": app_state.list_datasets_public()})
                    return

                if path == "/api/sample":
                    dataset_id = (qs.get("dataset_id") or [""])[0]
                    sample = (qs.get("sample") or [POOLED_SAMPLE_NAME])[0]
                    if not dataset_id:
                        self._send_json(400, {"error": "dataset_id を指定してください。"})
                        return
                    payload = app_state.get_sample_payload(dataset_id, sample)
                    self._send_json(200, payload)
                    return

                self._send_json(404, {"error": "エンドポイントが見つかりません。"})
            except (KeyError, FileNotFoundError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})
            except PermissionError as exc:
                self._send_json(403, {"error": str(exc)})
            except Exception:
                logger.exception("GET %s で予期しないエラーが発生しました", path)
                self._send_json(500, {"error": "サーバー内部エラーが発生しました。"})

        def do_POST(self):
            if not self._check_rate_and_host():
                return
            if not self._verify_csrf_and_origin():
                return

            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()
                dataset_id = body.get("dataset_id", "")
                gate = body.get("gate")

                if path == "/api/preview-all-wells":
                    result = app_state.preview_all_wells(dataset_id, gate)
                    self._send_json(200, result)
                    return

                if path == "/api/save-gate":
                    result = app_state.save_gate(
                        dataset_id=dataset_id,
                        save_to_data_dir=bool(body.get("save_to_data_dir", True)),
                        gate_dict=gate,
                        dataset_name=body.get("dataset_name"),
                        gate_name=body.get("gate_name"),
                        output_name=body.get("output_name"),
                    )
                    self._send_json(200, result)
                    return

                if path == "/api/export-gated-csv":
                    result = app_state.export_gated_csv(
                        dataset_id=dataset_id,
                        save_to_data_dir=bool(body.get("save_to_data_dir", True)),
                        gate_dict=gate,
                        dataset_name=body.get("dataset_name"),
                        gate_name=body.get("gate_name"),
                        output_name=body.get("output_name"),
                    )
                    self._send_json(200, result)
                    return

                if path == "/api/run-full-analysis":
                    result = app_state.run_full_analysis(
                        dataset_id=dataset_id,
                        dataset_name=body.get("dataset_name", ""),
                        gate_name=body.get("gate_name", ""),
                        save_to_data_dir=bool(body.get("save_to_data_dir", True)),
                        include_ungated=bool(body.get("include_ungated", True)),
                        gate_dict=gate,
                    )
                    self._send_json(200, result)
                    return

                self._send_json(404, {"error": "エンドポイントが見つかりません。"})
            except OverflowError as exc:
                self._send_json(413, {"error": str(exc)})
            except (KeyError, FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
            except PermissionError as exc:
                self._send_json(403, {"error": str(exc)})
            except Exception:
                logger.exception("POST %s で予期しないエラーが発生しました", path)
                self._send_json(500, {"error": "サーバー内部エラーが発生しました。"})

        def _method_not_allowed(self):
            self._send_json(405, {"error": "許可されていない HTTP メソッドです。"})

        do_PUT = _method_not_allowed
        do_DELETE = _method_not_allowed
        do_PATCH = _method_not_allowed
        do_TRACE = _method_not_allowed
        do_OPTIONS = _method_not_allowed

    return GatingRequestHandler


def create_server(host: str = "127.0.0.1", port: int = 8765, data_root: str = None, results_root: str = None):
    """ローカルホスト限定の ThreadingHTTPServer と app_state を生成して返す。"""
    if host not in ALLOWED_HOSTS:
        raise ValueError(f"セキュリティ上、バインド先 host は {ALLOWED_HOSTS} のみ許可されています: {host!r}")
    app_state = GatingAppState(data_root=data_root, results_root=results_root)
    handler_cls = make_handler_class(app_state)
    httpd = ThreadingHTTPServer((host, port), handler_cls)
    return httpd, app_state


def main():
    parser = argparse.ArgumentParser(description="FSC-A / SSC-A FlowJo風ゲーティング GUI サーバ")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="待受ホスト (127.0.0.1 または localhost のみ)")
    parser.add_argument("--port", type=int, default=8765, help="待受ポート番号 (デフォルト: 8765)")
    args = parser.parse_args()

    httpd, _ = create_server(host=args.host, port=args.port)
    actual_port = httpd.server_address[1]
    print(f"FSC/SSC Gating GUI running at: http://{args.host}:{actual_port}/", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Gating GUI server...")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
