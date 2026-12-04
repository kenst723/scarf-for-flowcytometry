# 実装計画：FSC-A / SSC-A インタラクティブ・ゲーティング GUI（楕円・長方形対応）

## 目的
FlowJo のように `FSC - Area` vs `SSC - Area` の 2D 密度散布図上で、**長方形（Rectangle）** および **自由変形・自由回転可能な楕円（Ellipse）** ゲートをマウスドラッグで直感的に作成・調整し、作成したゲート座標の JSON 保存および全ウェル一括のゲート済み CSV 出力までを行えるブラウザ型ローカル Web GUI を構築する。

## 確定した設計仕様
| 項目 | 決定内容 |
| :--- | :--- |
| **GUI 形式** | ローカルブラウザ型 Web アプリ（`http://127.0.0.1:8765`、外部 CDN・新規 pip パッケージ不要、SSH 環境下でもローカルポートフォワード等ですぐ利用可能） |
| **対応ゲート形状** | 1. **長方形 (`rectangle`)**: 4頂点・4辺ハンドルによる自由リサイズ + 内部ドラッグ移動 + 新規描画<br>2. **楕円 (`ellipse`)**: 主軸・副軸ハンドル (`±rx, ±ry`) と外接コーナーハンドルによる自由縦横変形 + **回転ハンドル (`θ°`) による自由回転** + 内部ドラッグ移動 + 新規描画 |
| **データ表示・補助機能** | Log 密度ヒートマップ散布図、全ウェル統合 (`__POOLED__`) / 個別ウェル切替、ゲート外イベントのグレーアウト表示、下流蛍光（`CD86` vs `CD206` ArcSinh）リアルタイムプレビュー、全ウェル通過率プレビュー表 |
| **保存・出力・既存連携** | `fsc_ssc_gate.json` 保存（`analysis/results/<output_name>/` および任意で元データフォルダ内）+ 全ウェル一括ゲート済み CSV 出力。既存スクリプトにも `--gate-json` オプションを追加 |
| **ドキュメント保存先** | `docs/fsc_ssc_gating_gui/` 配下に `implementation_plan.md`, `task.md`, `walkthrough.md` を日本語で保存 |

---

## ゲートの数式定義と JSON スキーマ
### 1. 長方形ゲート (`gate_type = "rectangle"`)
$$x_{\min} \le \mathrm{FSC\text{-}A} \le x_{\max} \quad \land \quad y_{\min} \le \mathrm{SSC\text{-}A} \le y_{\max}$$

### 2. 回転楕円ゲート (`gate_type = "ellipse"`)
中心 $(c_x, c_y)$、半軸長 $(r_x, r_y)$、反時計回り回転角 $\theta$（度）に対し、局所座標 $(u, v)$ を次式で定義する。
$$u = (x - c_x)\cos\theta + (y - c_y)\sin\theta, \qquad v = -(x - c_x)\sin\theta + (y - c_y)\cos\theta$$
$$\left(\frac{u}{r_x}\right)^2 + \left(\frac{v}{r_y}\right)^2 \le 1$$
描画時もこのパラメトリック方程式上の 128 点をデータ座標からスクリーン座標へ射影するため、X 軸と Y 軸の表示スケールが異なっていても、画面上の楕円境界と数値判定が 100% 一致する。

---

## 新規作成・変更ファイル一覧

### 新規作成ファイル
1. [`src/gating.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/src/gating.py)
   - 長方形・回転楕円ゲートの厳密なバリデーション (`validate_gate_dict`)、マスク判定 (`apply_gate_values`, `apply_gate_mask`)、JSON 読み書き (`save_gate_json`, `load_gate_json`, `find_gate_json_in_dir`)。
2. [`src/gating_gui/__init__.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/src/gating_gui/__init__.py)
3. [`src/gating_gui/server.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/src/gating_gui/server.py)
   - Python 標準ライブラリ `ThreadingHTTPServer` ベースのローカルバックエンド API（データセット自動検出、`.fcs` 読み込み＆全ウェル統合サンプリング、全ウェル通過率プレビュー、JSON 保存、全ウェル一括 CSV エクスポート）。
4. [`src/gating_gui/static/index.html`](file:///home/naoko/bn23239/scarf-for-flowcytometry/src/gating_gui/static/index.html)
5. [`src/gating_gui/static/styles.css`](file:///home/naoko/bn23239/scarf-for-flowcytometry/src/gating_gui/static/styles.css)
6. [`src/gating_gui/static/app.js`](file:///home/naoko/bn23239/scarf-for-flowcytometry/src/gating_gui/static/app.js)
   - 2 層 `<canvas>`（密度散布図レイヤー + 60fps ゲート操作オーバーレイ）および双方向数値入力パネル・下流蛍光ミニ散布図・バッチ出力 UI。
7. [`tests/test_gating_gui.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/tests/test_gating_gui.py)
   - ゲート数学ロジック、JSON 入出力、HTTP セキュリティヘッダ / CSRF / パストラバーサル防御、および実データ `.fcs` を用いた API エンドポイント統合テスト。

### 既存ファイルの拡張（後方互換性を完全に維持）
- [`analysis/if_m0_m1_m2/export_if_m0_m1_m2_csv.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/if_m0_m1_m2/export_if_m0_m1_m2_csv.py): `--gate-json` オプションおよび `gate_dict` 引数を追加（`.sraw`+`.fcs` ペアだけでなく `.fcs` のみのフォルダ出力補助も整理）。
- [`analysis/if_m0_m1_m2/run_if_m0_m1_m2_plots.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/if_m0_m1_m2/run_if_m0_m1_m2_plots.py): `--gate-json` オプションを追加。
- [`analysis/if_m0_m1_m2/analyze_costain_polarization.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/if_m0_m1_m2/analyze_costain_polarization.py): `--gate-json` オプションを追加。

---

## Verification Plan（機能検証・セキュリティ検証計画）

### 1. 機能検証
- **単体・統合テスト (`tests/test_gating_gui.py`)**:
  - `./venv/bin/python -m unittest discover -s tests -p "test_gating_gui.py" -v` を実行し、全テストケースのパスを確認する。
  - 長方形・回転楕円（0° / 45° / -30°）の境界内外判定精度を確認する。
  - 実データ `data/J774A.1_IF_CD86_CD206/.../Unmixing` に対する `/api/datasets`, `/api/sample`, `/api/preview-all-wells`, `/api/save-gate`, `/api/export-gated-csv` の正常動作を検証する（テスト出力は一時ディレクトリを使用し終了時に削除）。
- **ライブ動作確認**:
  - `--port 8765` で `127.0.0.1` にサーバを起動し、`GET /` および `GET /api/datasets` が正常応答することを確認する（可能であればブラウザでの描画確認も行う）。

### 2. Automated Security Check（セキュリティ検証計画）
- **ローカルバインド制限**: サーバは `127.0.0.1` / `localhost` のみにバインドし、`0.0.0.0` での待ち受けを明示的に禁止する。
- **CSRF・メソッド制限・リクエストサイズ制限**: すべての `POST` API で `X-CSRF-Token` ヘッダおよび `Origin`/`Host` 一致を検証し、不正トークンには `403 Forbidden` を返す。許可メソッドは `GET` / `POST` のみ、ボディ上限は 64 KB とする。
- **CSP・HTTP セキュリティヘッダ**: `Content-Security-Policy`（`default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'`、`unsafe-inline` / `unsafe-eval` 不使用）、`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`、`Cache-Control: no-store` を全レスポンスに付与する。
- **XSS 対策（DOM 操作安全性）**: フロントエンド `app.js` では `innerHTML` / `outerHTML` / `insertAdjacentHTML` / `document.write` / `alert()` / `confirm()` / `prompt()` を一切使用せず、`document.createElement` と `textContent`・`replaceChildren` のみで DOM を構築する。
- **パストラバーサル対策**: 出力ディレクトリ名および入力データセット解決では、`os.path.realpath()` 後に末尾セパレータ付き境界検査（`resolved.startswith(REAL_DATA_DIR + os.sep)` および `REAL_RESULTS_DIR + os.sep`）を行い、ディレクトリ外の読み書きを完全に遮断する。
- **Security Scanner & Audit**: 新規作成ファイルすべてに対して Security Scanner（利用可能な場合）およびセキュリティ原則監査を実施し、結果を `docs/fsc_ssc_gating_gui/walkthrough.md` のセキュリティ監査セクションに記録する。
