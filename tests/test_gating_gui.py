"""
FSC-A / SSC-A インタラクティブ・ゲーティング GUI およびゲート判定モジュールのテスト。
"""

from http.client import HTTPConnection
import json
import math
import os
import re
import sys
import tempfile
import threading
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import DATA_DIR
from src.gating import (
    apply_gate_mask,
    apply_gate_values,
    load_gate_json,
    save_gate_json,
    validate_gate_dict,
)
from src.gating_gui.server import create_server


class TestGatingMath(unittest.TestCase):
    """長方形・回転楕円ゲートの数式・バリデーション・JSON 保存テスト。"""

    def test_rectangle_gate_and_nonfinite(self):
        gate = {
            "gate_type": "rectangle",
            "x_min": 100_000.0,
            "x_max": 500_000.0,
            "y_min": 50_000.0,
            "y_max": 300_000.0,
        }
        x = np.array([100_000.0, 300_000.0, 99_999.0, 300_000.0, np.nan])
        y = np.array([50_000.0, 200_000.0, 200_000.0, 300_001.0, 200_000.0])
        mask = apply_gate_values(x, y, gate)
        np.testing.assert_array_equal(mask, np.array([True, True, False, False, False]))

    def test_rotated_ellipse_gate(self):
        # 中心 (500, 300), 半長軸 rx=200, 半短軸 ry=50, 回転角 45度
        gate = {
            "gate_type": "ellipse",
            "cx": 500.0,
            "cy": 300.0,
            "rx": 200.0,
            "ry": 50.0,
            "angle_deg": 45.0,
        }
        rad = math.radians(45.0)
        # 長軸方向へ 180 進んだ点 -> 内側
        x_in = 500.0 + 180.0 * math.cos(rad)
        y_in = 300.0 + 180.0 * math.sin(rad)
        # 短軸方向へ 80 進んだ点 -> 外側 (ry=50 < 80)
        x_out_short = 500.0 - 80.0 * math.sin(rad)
        y_out_short = 300.0 + 80.0 * math.cos(rad)
        # 中心点 -> 内側
        mask = apply_gate_values(
            np.array([500.0, x_in, x_out_short]),
            np.array([300.0, y_in, y_out_short]),
            gate,
        )
        np.testing.assert_array_equal(mask, np.array([True, True, False]))

    def test_validation_rejects_invalid_shapes(self):
        with self.assertRaises(ValueError):
            validate_gate_dict({"gate_type": "polygon"})
        with self.assertRaises(ValueError):
            validate_gate_dict(
                {"gate_type": "rectangle", "x_min": 500, "x_max": 100, "y_min": 0, "y_max": 100}
            )
        with self.assertRaises(ValueError):
            validate_gate_dict(
                {"gate_type": "ellipse", "cx": 1, "cy": 1, "rx": -10, "ry": 20, "angle_deg": 0}
            )

    def test_json_roundtrip(self):
        gate = {
            "gate_type": "ellipse",
            "cx": 620_000.0,
            "cy": 410_000.0,
            "rx": 350_000.0,
            "ry": 190_000.0,
            "angle_deg": -22.5,
            "unexpected_key": "must_be_stripped",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fsc_ssc_gate.json")
            save_gate_json(gate, path)
            loaded = load_gate_json(path)
            self.assertNotIn("unexpected_key", loaded)
            self.assertEqual(loaded["gate_type"], "ellipse")
            self.assertAlmostEqual(loaded["angle_deg"], -22.5)


class TestGatingGUIServer(unittest.TestCase):
    """Web GUI バックエンド API・セキュリティ制御・実データ一括CSV出力テスト。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp_results = tempfile.TemporaryDirectory()
        cls.httpd, cls.app_state = create_server(
            host="127.0.0.1",
            port=0,
            data_root=DATA_DIR,
            results_root=cls.tmp_results.name,
        )
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp_results.cleanup()

    def _request(self, method: str, path: str, body: dict = None, headers: dict = None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=30)
        hdrs = dict(headers or {})
        raw_body = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        conn.close()
        return resp.status, resp_headers, data

    def test_host_binding_rejects_wildcard(self):
        with self.assertRaises(ValueError):
            create_server(host="0.0.0.0", port=0)

    def test_security_headers_csrf_and_path_traversal(self):
        status, hdrs, raw = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("script-src 'self'", hdrs.get("content-security-policy", ""))
        self.assertEqual(hdrs.get("x-frame-options"), "DENY")
        self.assertEqual(hdrs.get("x-content-type-options"), "nosniff")
        self.assertEqual(hdrs.get("cache-control"), "no-store")

        html = raw.decode("utf-8")
        m = re.search(r'<meta name="csrf-token" content="([a-f0-9]+)"', html)
        self.assertIsNotNone(m)
        csrf_token = m.group(1)

        # 静的ファイルのトラバーサル拒否
        st_static, _, _ = self._request("GET", "/static/../server.py")
        self.assertEqual(st_static, 404)

        # 許可されていない HTTP メソッド拒否
        st_put, _, _ = self._request("PUT", "/api/save-gate", body={})
        self.assertEqual(st_put, 405)

        # CSRF トークン無し POST 拒否
        st_nocsrf, _, _ = self._request("POST", "/api/preview-all-wells", body={})
        self.assertEqual(st_nocsrf, 403)

        # パストラバーサル出力名拒否
        st_ds, _, ds_raw = self._request("GET", "/api/datasets")
        self.assertEqual(st_ds, 200)
        datasets = json.loads(ds_raw.decode("utf-8"))["datasets"]
        self.assertGreater(len(datasets), 0)
        ds_id = datasets[0]["id"]

        st_trav, _, _ = self._request(
            "POST",
            "/api/save-gate",
            body={
                "dataset_id": ds_id,
                "output_name": "../outside_escape",
                "save_to_data_dir": False,
                "gate": {
                    "gate_type": "rectangle",
                    "x_min": 100000,
                    "x_max": 900000,
                    "y_min": 100000,
                    "y_max": 900000,
                },
            },
            headers={"X-CSRF-Token": csrf_token, "Origin": f"http://127.0.0.1:{self.port}"},
        )
        self.assertEqual(st_trav, 400)

    def test_real_dataset_sample_preview_and_batch_export(self):
        _, _, raw = self._request("GET", "/")
        csrf_token = re.search(r'<meta name="csrf-token" content="([a-f0-9]+)"', raw.decode("utf-8")).group(1)
        post_headers = {"X-CSRF-Token": csrf_token, "Origin": f"http://127.0.0.1:{self.port}"}

        st_ds, _, ds_raw = self._request("GET", "/api/datasets")
        self.assertEqual(st_ds, 200)
        datasets = json.loads(ds_raw.decode("utf-8"))["datasets"]
        target_ds = next(
            (d for d in datasets if "J774A.1_IF_CD86_CD206" in d["label"] and d["stage"] == "after"),
            datasets[0],
        )

        # __POOLED__ サンプル取得
        st_sp, _, sp_raw = self._request(
            "GET", f"/api/sample?dataset_id={target_ds['id']}&sample=__POOLED__"
        )
        self.assertEqual(st_sp, 200)
        sp_json = json.loads(sp_raw.decode("utf-8"))
        self.assertGreater(len(sp_json["fsc"]), 1000)
        self.assertEqual(len(sp_json["fsc"]), len(sp_json["ssc"]))

        # 回転楕円ゲートで全ウェルプレビュー & CSV一括出力
        ellipse_gate = {
            "gate_type": "ellipse",
            "cx": 620_000.0,
            "cy": 450_000.0,
            "rx": 420_000.0,
            "ry": 280_000.0,
            "angle_deg": 25.0,
        }
        st_prev, _, prev_raw = self._request(
            "POST",
            "/api/preview-all-wells",
            body={"dataset_id": target_ds["id"], "gate": ellipse_gate},
            headers=post_headers,
        )
        self.assertEqual(st_prev, 200)
        prev_json = json.loads(prev_raw.decode("utf-8"))
        self.assertEqual(len(prev_json["wells"]), target_ds["n_wells"])
        self.assertGreater(prev_json["gated_events"], 0)

        st_exp, _, exp_raw = self._request(
            "POST",
            "/api/export-gated-csv",
            body={
                "dataset_id": target_ds["id"],
                "dataset_name": "unit_test_ds",
                "gate_name": "ellipse_test",
                "save_to_data_dir": False,
                "gate": ellipse_gate,
            },
            headers=post_headers,
        )
        self.assertEqual(st_exp, 200)
        exp_json = json.loads(exp_raw.decode("utf-8"))
        self.assertIn(os.path.join("unit_test_ds", "gated", "ellipse_test"), exp_json["target_root"])
        combined_csv = exp_json["combined_csv_path"]
        self.assertTrue(os.path.isfile(combined_csv))
        df_out = pd.read_csv(combined_csv)
        self.assertEqual(len(df_out), exp_json["summary"]["gated_events"])
        self.assertTrue(bool(apply_gate_mask(df_out, ellipse_gate).all()))


if __name__ == "__main__":
    unittest.main()
