"""
FSC-A / SSC-A 2D ゲート（長方形・自由回転楕円）の定義・検証・適用・JSON入出力モジュール。
"""

from datetime import datetime, timezone
import json
import math
import os
import re
from typing import Optional

import numpy as np
import pandas as pd

GATE_SCHEMA_VERSION = 1
GATE_FILENAME = "fsc_ssc_gate.json"
DEFAULT_X_COL = "FSC - Area"
DEFAULT_Y_COL = "SSC - Area"
VALID_GATE_TYPES = ("rectangle", "ellipse")

_SAFE_COL_RE = re.compile(r"^[^\x00-\x1f\x7f]{1,128}$")


def _require_finite_float(val, name: str) -> float:
    """値を有限な float として検証して返す。"""
    if isinstance(val, bool):
        raise ValueError(f"'{name}' に bool 値は指定できません。")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' は数値である必要があります: {val!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"'{name}' は有限値である必要があります: {val!r}")
    return fval


def _validate_col_name(val, default_name: str, field_name: str) -> str:
    """カラム名を安全な文字列として検証する。"""
    if val is None:
        return default_name
    if not isinstance(val, str) or not _SAFE_COL_RE.match(val):
        raise ValueError(f"不正なカラム名 '{field_name}': {val!r}")
    return val


def validate_gate_dict(gate: dict) -> dict:
    """
    ゲート定義辞書を allow-list 方式で厳密検証し、正規化した辞書を返す。

    Parameters
    ----------
    gate : dict
        "rectangle" または "ellipse" のゲート定義。

    Returns
    -------
    dict
        正規化済みのゲート定義辞書。
    """
    if not isinstance(gate, dict):
        raise ValueError("ゲート定義は JSON オブジェクト（dict）である必要があります。")

    gate_type = gate.get("gate_type")
    if gate_type not in VALID_GATE_TYPES:
        raise ValueError(f"未対応の gate_type です: {gate_type!r} (許可: {VALID_GATE_TYPES})")

    x_col = _validate_col_name(gate.get("x_col"), DEFAULT_X_COL, "x_col")
    y_col = _validate_col_name(gate.get("y_col"), DEFAULT_Y_COL, "y_col")

    created_at = gate.get("created_at")
    if not isinstance(created_at, str) or not _SAFE_COL_RE.match(created_at):
        created_at = datetime.now(timezone.utc).isoformat()

    normalized = {
        "version": GATE_SCHEMA_VERSION,
        "gate_type": gate_type,
        "x_col": x_col,
        "y_col": y_col,
        "created_at": created_at,
    }

    if gate_type == "rectangle":
        x_min = _require_finite_float(gate.get("x_min"), "x_min")
        x_max = _require_finite_float(gate.get("x_max"), "x_max")
        y_min = _require_finite_float(gate.get("y_min"), "y_min")
        y_max = _require_finite_float(gate.get("y_max"), "y_max")
        if x_min >= x_max:
            raise ValueError(f"rectangle ゲートは x_min < x_max である必要があります ({x_min} >= {x_max})")
        if y_min >= y_max:
            raise ValueError(f"rectangle ゲートは y_min < y_max である必要があります ({y_min} >= {y_max})")
        normalized.update(
            {
                "x_min": x_min,
                "x_max": x_max,
                "y_min": y_min,
                "y_max": y_max,
            }
        )
    else:
        cx = _require_finite_float(gate.get("cx"), "cx")
        cy = _require_finite_float(gate.get("cy"), "cy")
        rx = _require_finite_float(gate.get("rx"), "rx")
        ry = _require_finite_float(gate.get("ry"), "ry")
        angle_deg = _require_finite_float(gate.get("angle_deg", 0.0), "angle_deg")
        if rx <= 0.0:
            raise ValueError(f"ellipse ゲートの rx は正の値である必要があります: {rx}")
        if ry <= 0.0:
            raise ValueError(f"ellipse ゲートの ry は正の値である必要があります: {ry}")
        if angle_deg < -360.0 or angle_deg > 360.0:
            raise ValueError(f"ellipse ゲートの angle_deg は -360〜360 の範囲である必要があります: {angle_deg}")
        normalized.update(
            {
                "cx": cx,
                "cy": cy,
                "rx": rx,
                "ry": ry,
                "angle_deg": angle_deg,
            }
        )

    return normalized


def apply_gate_values(x: np.ndarray, y: np.ndarray, gate: dict) -> np.ndarray:
    """
    1次元 NumPy 配列 (x, y) に対して長方形または回転楕円ゲートを適用し、bool 配列を返す。
    NaN / Inf を含むイベントは False となる。
    """
    g = validate_gate_dict(gate)
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != y_arr.shape:
        raise ValueError(f"x と y の形状が一致しません: {x_arr.shape} vs {y_arr.shape}")

    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    mask = np.zeros(x_arr.shape, dtype=bool)
    if not np.any(valid):
        return mask

    xv = x_arr[valid]
    yv = y_arr[valid]
    if g["gate_type"] == "rectangle":
        inside = (
            (xv >= g["x_min"])
            & (xv <= g["x_max"])
            & (yv >= g["y_min"])
            & (yv <= g["y_max"])
        )
    else:
        theta = np.deg2rad(g["angle_deg"])
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        dx = xv - g["cx"]
        dy = yv - g["cy"]
        u = dx * cos_t + dy * sin_t
        v = -dx * sin_t + dy * cos_t
        inside = (u / g["rx"]) ** 2 + (v / g["ry"]) ** 2 <= 1.0

    mask[valid] = inside
    return mask


def apply_gate_mask(df: pd.DataFrame, gate: dict) -> pd.Series:
    """DataFrame にゲートを適用し、index を保持した bool Series を返す。"""
    g = validate_gate_dict(gate)
    x_col = g["x_col"]
    y_col = g["y_col"]
    for col in (x_col, y_col):
        if col not in df.columns:
            raise KeyError(f"ゲート適用に必要なカラム '{col}' が DataFrame に存在しません。")
    mask = apply_gate_values(df[x_col].to_numpy(), df[y_col].to_numpy(), g)
    return pd.Series(mask, index=df.index, dtype=bool)


def describe_gate(gate: dict) -> str:
    """ゲート設定の人間可読サマリー文字列を返す。"""
    g = validate_gate_dict(gate)
    if g["gate_type"] == "rectangle":
        return (
            f"Rectangle ({g['x_col']} in [{g['x_min']:,.0f}, {g['x_max']:,.0f}], "
            f"{g['y_col']} in [{g['y_min']:,.0f}, {g['y_max']:,.0f}])"
        )
    return (
        f"Ellipse (center=({g['cx']:,.0f}, {g['cy']:,.0f}), "
        f"r=({g['rx']:,.0f}, {g['ry']:,.0f}), angle={g['angle_deg']:.1f} deg)"
    )


def save_gate_json(gate: dict, path: str) -> str:
    """ゲート定義を検証し、UTF-8 JSON ファイルへ保存する。"""
    g = validate_gate_dict(gate)
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, "w", encoding="utf-8") as f:
        json.dump(g, f, ensure_ascii=False, indent=2)
    return abs_path


def load_gate_json(path: str) -> dict:
    """JSON ファイルからゲート定義を読み込み、検証して返す。"""
    abs_path = os.path.abspath(path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"ゲート JSON が見つかりません: {abs_path}")
    with open(abs_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return validate_gate_dict(raw)


def find_gate_json_in_dir(data_dir: str) -> Optional[str]:
    """指定データディレクトリまたはその親ディレクトリ内の fsc_ssc_gate.json を探索して返す。"""
    abs_dir = os.path.abspath(data_dir)
    for candidate in (
        os.path.join(abs_dir, GATE_FILENAME),
        os.path.join(os.path.dirname(abs_dir), GATE_FILENAME),
    ):
        if os.path.isfile(candidate):
            return candidate
    return None
