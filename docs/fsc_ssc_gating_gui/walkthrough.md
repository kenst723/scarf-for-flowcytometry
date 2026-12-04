# Walkthrough：FSC-A / SSC-A インタラクティブ・ゲーティング GUI（楕円・長方形対応）

FlowJo のように `FSC - Area` vs `SSC - Area` の 2D 密度散布図上で、**長方形** および **自由変形・自由回転可能な楕円** ゲートをブラウザ上で作成し、ゲート JSON 保存と全ウェル一括のゲート済み CSV 出力まで行えるローカル Web アプリケーションを実装しました。

---

## 1. 実装したファイル構成
- [`src/gating.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/src/gating.py)
  - 長方形・回転楕円ゲートのバリデーション (`validate_gate_dict`)、NumPy マスク判定 (`apply_gate_values` / `apply_gate_mask`)、JSON 読み書き (`save_gate_json` / `load_gate_json` / `find_gate_json_in_dir`)。
- [`src/gating_gui/server.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/src/gating_gui/server.py)
  - Python 標準ライブラリベースのローカル HTTP サーバ (`127.0.0.1` 限定)。`data/` 配下のデータセット自動検出、全ウェル均等サンプリング (`__POOLED__`)、全ウェル通過率プレビュー、JSON 保存、一括 CSV 出力 API を提供。
- [`src/gating_gui/static/index.html`](file:///home/naoko/bn23239/scarf-for-flowcytometry/src/gating_gui/static/index.html) / [`styles.css`](file:///home/naoko/bn23239/scarf-for-flowcytometry/src/gating_gui/static/styles.css) / [`app.js`](file:///home/naoko/bn23239/scarf-for-flowcytometry/src/gating_gui/static/app.js)
  - 2層 `<canvas>`（Log 密度ヒートマップ散布図 + 60fps ゲート操作オーバーレイ）によるインタラクティブ UI。
- 既存パイプラインとの `--gate-json` 連携:
  - [`export_if_m0_m1_m2_csv.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/if_m0_m1_m2/export_if_m0_m1_m2_csv.py)
  - [`run_if_m0_m1_m2_plots.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/if_m0_m1_m2/run_if_m0_m1_m2_plots.py)
  - [`analyze_costain_polarization.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/if_m0_m1_m2/analyze_costain_polarization.py)
- [`tests/test_gating_gui.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/tests/test_gating_gui.py)
  - ゲート数学・JSON 往復・セキュリティ制御・実データ一括出力テスト（全 7 件パス）。

---

## 2. GUI の起動方法と基本操作

### 起動コマンド
```bash
./venv/bin/python -m src.gating_gui.server --host 127.0.0.1 --port 8765
```
現在ポート `8765` で常駐起動済みです（URL: `http://127.0.0.1:8765/`）。SSH 接続環境の場合はローカル PC のブラウザからポートフォワード経由でアクセスしてください（VS Code / Cursor 等をお使いの場合はポート `8765` が自動フォワードされます）。

### FlowJo 風ゲート操作
1. **データセット・サンプル選択**:
   - ヘッダから解析対象ディレクトリ（例: `J774A.1_IF_CD86_CD206 / ... / Unmixing`）を選択します。
   - 初期状態では全ウェルを均等サンプリングした **`__POOLED__`** が表示されるため、プレート全体を見ながら 1 つのゲートを設計できます。個別ウェルを選択しての微調整も可能です。
2. **長方形 (`rectangle`) と楕円 (`ellipse`) の切替・変形・回転**:
   - **長方形**: 内部ドラッグで移動、4隅・4辺の白い四角ハンドルで幅・高さを自由に変更、空き領域ドラッグ（または「新規ドラッグ描画」）で新規作成できます。
   - **楕円**:
     - 内部ドラッグで平行移動。
     - **上下左右の白丸ハンドル**で長軸・短軸（`rx`, `ry`）を独立に伸縮、**4隅の四角ハンドル**で縦横を同時に伸縮。
     - 上側の **緑の丸ハンドル（回転ハンドル）** をドラッグするか、右パネルの回転スライダー・数値欄を動かすと **任意の角度（-180°〜+180°）に自由回転** できます。
   - 長方形 ⇄ 楕円のボタンを切り替えても現在の中心位置・サイズを引き継ぎます。
3. **ライブ確認・ゲート名別フォルダ整理・一括フル解析出力**:
   - 右パネル上部に表示サンプルのゲート内イベント数・通過率・FSC/SSC 中央値、中段に **ゲート内細胞のみの `CD86 vs CD206` (ArcSinh) 散布図** がリアルタイム描画されます。
   - 出力先として **「データセット名」** と **「ゲート名」** を指定でき、`analysis/results/<データセット名>/gated/<ゲート名>/` 配下にゲートごとに整理して保存されます（あわせて「ゲート無し (`ungated/`) が未作成なら同時に生成する」オプションも用意）。
   - 「**全ウェルの通過率をプレビュー**」で事前確認でき、「**ゲート保存 ＋ CSV・ヒストグラム・統計を一括生成**」ボタンを押すと、`fsc_ssc_gate.json`・`fsc_ssc_gate_overview.png`・`csv/`・`histograms/`・`scatter_by_phenotype/`・`polarization_stats/` (`fig1`〜`fig5`) をワンクリックで一括生成します。

#### 出力ディレクトリ構成（ゲート有り／無しの整理）
```text
analysis/results/<データセット名>/
  ├── ungated/                    # ゲート無し全イベントの解析結果
  │   ├── fsc_ssc_overview.png
  │   ├── csv/after_unmixing/
  │   ├── histograms/
  │   ├── scatter_by_phenotype/
  │   └── polarization_stats/     (fig1〜fig5)
  └── gated/
      ├── cutoff_0.1M/            # ゲート名ごとのフォルダ
      │   ├── fsc_ssc_gate_overview.png
      │   ├── csv/after_unmixing_gated/
      │   ├── histograms/
      │   ├── scatter_by_phenotype/
      │   └── polarization_stats/
      └── custom_gate/            # GUIで作成した楕円/長方形ゲート等
          ├── fsc_ssc_gate.json
          ├── fsc_ssc_gate_overview.png
          ├── csv/after_unmixing_gated/
          ├── histograms/
          ├── scatter_by_phenotype/
          └── polarization_stats/
```

### CLI からの再利用 (`--gate-json`)
GUI で保存した `fsc_ssc_gate.json` は既存スクリプトからもそのまま利用できます。
```bash
./venv/bin/python analysis/if_m0_m1_m2/export_if_m0_m1_m2_csv.py \
  --stage after \
  --gate-json "analysis/results/<出力フォルダ名>/fsc_ssc_gate.json" \
  --after-dir "data/J774A.1_IF_CD86_CD206/96 Well Plate (standard) - 1/Sample Group - 1/Unmixing" \
  --output-dir "analysis/results/<出力フォルダ名>/csv"

./venv/bin/python analysis/if_m0_m1_m2/run_if_m0_m1_m2_plots.py \
  --csv "analysis/results/<出力フォルダ名>/csv/after_unmixing_gated/combined_after_unmixing_gated.csv" \
  --output-dir "analysis/results/<出力フォルダ名>/gated_after_unmixing" \
  --gate-json "analysis/results/<出力フォルダ名>/fsc_ssc_gate.json"
```

---

## 3. 自動テスト・動作確認結果
- **単体・統合・セキュリティテスト**:
  - `./venv/bin/python -m unittest discover -s tests -p "test_gating_gui.py" -v`
  - 実行結果: **Ran 7 tests in 9.192s — OK**
    - 長方形および 45° 回転楕円の境界内外判定・NaN 除外・JSON 往復検証。
    - `0.0.0.0` バインド拒否、CSRF 未添付時の `403` 拒否、許可外 HTTP メソッド (`PUT`) の `405` 拒否、`../` 出力名によるパストラバーサルの `400` 拒否。
    - 実データ `J774A.1_IF_CD86_CD206/.../Unmixing`（12ウェル）での回転楕円ゲート全ウェル一括 CSV エクスポート（`51,329` イベント, 88列出力）および全出力行のゲート整合性検証。
- **常駐サーバ疎通確認**:
  - `http://127.0.0.1:8765/api/datasets` に対し `HTTP 200`（検出データセット数: `14`）を確認済み。

---

## 4. SecureCoder セキュリティ監査レポート（Security Audit）

**Status**: Completed
**Scanned Files**: 5 (`src/gating.py`, `src/gating_gui/server.py`, `src/gating_gui/static/index.html`, `src/gating_gui/static/styles.css`, `src/gating_gui/static/app.js`)
**Vulnerabilities Found**: 0 (Automated external scanner extension not active in this environment; full manual + static regex security audit performed against `mandatory-secure-web-skills`)
**Vulnerabilities Fixed**: 0

| チェック項目 | 実装状況・対策内容 | 検証結果 |
| :--- | :--- | :--- |
| **バインド制限** | `--host` は `127.0.0.1` / `localhost` のみ許可。`0.0.0.0` は `ValueError` で拒否 | Pass（自動テスト済） |
| **CSRF・Origin 検証** | `secrets.token_hex(32)` による起動時ランダムトークンを `<meta name="csrf-token">` で配信し、`POST` では `X-CSRF-Token`・`Origin`・`Host` を検証 | Pass（`403` 拒否テスト済） |
| **XSS 対策 / CSP** | `script-src 'self'`, `style-src 'self'`, `object-src 'none'`, `frame-ancestors 'none'`（`unsafe-inline`/`unsafe-eval` 不使用）。JS 内で `innerHTML` 等は 0 件（`createElement` + `textContent` のみ使用） | Pass（静的検索 0 件・HTTPヘッダ検証済） |
| **パストラバーサル対策** | `dataset_id` はサーバ側 `os.walk` 生成リストからの allow-list ルックアップ、`output_name` は正規表現制限＋`os.path.realpath()` 後の末尾スラッシュ付き境界チェックを実施 | Pass（`400`/`404` 拒否テスト済） |
| **HTTP メソッド / 入力制限** | `GET` / `POST` のみ許可（他は `405`）、ボディ上限 `64 KB`（`413`）、数値パラメータは有限 float 検証、`# TODO(security)` でローカル単一ユーザー運用前提を明記 | Pass（自動テスト済） |
