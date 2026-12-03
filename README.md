# Sony SA3800 スペクトラルフローサイトメトリー解析プロジェクト

Sony SA3800 スペクトラルフローサイトメーターから取得した `.sraw`（34チャネル生スペクトル波形）および `.fcs`（散乱光・蛍光強度）データを統合し、以下の3テーマを扱う解析プロジェクトです。

1. **スペクトルアンミキシング検証**（`analysis/unmixing/`）: Negative 対照と単染色サンプル（Calcein, PI）を用いた蛍光色素分離と高次元 MMD / シルエット係数による検証
2. **マクロファージ M0/M1/M2 ラベルフリー自家蛍光解析**（`analysis/macrophage/`）: 無染色マクロファージ（J774A.1 等）の自家蛍光スペクトルと形態情報を用いた次元削減・直交化 Parametric UMAP・参照地図投影・NMF 分解・分類
3. **M1 免疫蛍光染色条件検討 (`if-m1`)**（`analysis/if_m1/`）: J774A.1 の PE anti-iNOS 染色における刺激濃度条件（CTRL / 500 / 1000 / 2000）の散乱光密度プロット・ゲーティング比較・陽性率定量

---

## ディレクトリ構成

```text
.
├── config.py                     # 共通パス・実験定義・WAVELENGTH_MULTIPLIERS・論文用プロットスタイル
├── requirements.txt              # Python 依存パッケージ一覧
├── src/                          # コアライブラリ群
│   ├── parse_sraw.py             # .sraw バイナリパーサー（Area/Height/Width インターリーブ構造）
│   ├── convert.py                # .sraw → CSV 変換 / インメモリ DataFrame 生成 + FCS マージ
│   ├── macrophage_io.py          # マクロファージ解析向けの共通 .sraw+.fcs 読込・波長除外・前処理
│   ├── unmix_spectral.py         # スペクトルアンミキシング（OLS/NNLS, Poisson GLM/IRLS）
│   ├── unmix_vae.py              # VAE ベースの非線形アンミキシング
│   ├── unmix_factory.py          # Unmixer インスタンス生成ファクトリー
│   ├── evaluate_mmd.py           # 高次元 MMD・シルエット係数によるアンミキシング評価
│   ├── run_umap_autofluor.py     # 自家蛍光 UMAP 投影・.sraw/.fcs ペアリング探索
│   ├── plot_spectral.py          # スペクトル密度ヒートマップ生成
│   ├── plot_histogram.py         # 蛍光強度ヒストグラム生成
│   └── plot_unmixing_comparison.py # アンミキシング前後比較プロット
├── analysis/                     # テーマ別解析スクリプト群
│   ├── unmixing/                 # テーマ1: アンミキシング・統計検証パイプライン
│   │   ├── run_pipeline.py
│   │   ├── run_umap_scatter.py
│   │   └── verify_af_statistics.py
│   ├── macrophage/               # テーマ2: マクロファージ自家蛍光解析
│   │   ├── run_macrophage_umap_v4.py       # 最新版 UMAP パイプライン
│   │   ├── run_macrophage_param_umap.py    # 直交化 + Contrastive Parametric UMAP
│   │   ├── run_macrophage_reference_map.py # ラベルなし参照地図 & 時系列サンプル投影
│   │   ├── run_macrophage_nmf.py           # NMF スペクトル分解 & 再構成誤差評価
│   │   ├── run_macrophage_ae.py            # AutoEncoder 系比較パイプライン
│   │   ├── run_macrophage_phasor.py        # Spectral Phasor 解析
│   │   ├── run_macrophage_pca.py           # PCA 解析
│   │   ├── run_macrophage_tsne.py          # t-SNE 解析
│   │   ├── run_macrophage_pseudotime.py    # Diffusion Pseudotime 解析
│   │   ├── run_macrophage_fcnn.py          # 教師あり M0/M1/M2 FCNN 分類
│   │   └── run_fcnn_umap.py                # FCNN 特徴量ベースの UMAP
│   ├── if_m1/                    # テーマ3: J774A.1 M1 免疫蛍光染色条件検討 (if-m1)
│   │   ├── export_if_m1_csv.py             # .sraw + .fcs 統合 CSV エクスポート
│   │   ├── plot_if_m1_histograms.py        # 全ウェル統一軸ヒストグラム・統計出力
│   │   ├── plot_if_m1_density.py           # FSC-A vs SSC-A 2D 密度プロット
│   │   ├── plot_if_m1_gating_compare.py    # ゲート前後の 2×2 比較ヒストグラム
│   │   ├── plot_if_m1_m0_gate.py           # M0 基準パーセンタイルゲート・% Positive 図
│   │   └── plot_if_m1_pos_neg.py           # CTRL 基準 Negative/Positive 領域オーバーレイ図
│   ├── legacy/                   # 過去の試行スクリプト・SCARF 関連の保管場所
│   │   ├── run_macrophage_umap.py          # 旧版 UMAP v1
│   │   ├── run_macrophage_umap_v2.py       # 旧版 UMAP v2（2段階正規化）
│   │   ├── run_macrophage_umap_v3.py       # 旧版 UMAP v3
│   │   ├── run_scarf_umap.py               # SCARF 特徴量 UMAP
│   │   ├── learning/                       # 初期ハイパーパラメータ探索
│   │   └── pytorch-scarf/                  # 初期導入された SCARF 実装
│   └── results/                  # 解析結果出力ディレクトリ（Git 管理外）
├── data/                         # 生データ（.sraw / .fcs、Git 管理外）
└── docs/                         # 設計計画・タスクリスト・結果まとめドキュメント
```

---

## 実験データ一覧 (`data/`)

| ディレクトリ | 取得日時 | サンプル内容 | 主な用途 |
|---|---|---|---|
| `data/Experiment 2026!06!02 12!39` | 2026-06-02 | `Negative` (A02), `Calcein` (C02) | アンミキシング・散乱光検証 |
| `data/Experiment 2026!06!10 10!57` | 2026-06-10 | `Negative` (A02), `PI` (A01) | アンミキシング・MMD 評価 |
| `data/Experiment 2026!06!18 9!05` | 2026-06-18 | `M0` (D01, D02), `M2` (B01, B02) | マクロファージ M0/M2 初期解析 |
| `data/Experiment 2026!06!23 10!55` | 2026-06-23 | `M0` (A04, A05), `M1` (B04, B05), `M2` (C04, C05) | M0/M1/M2 分離・ParamUMAP・ReferenceMap・NMF |
| `data/if-m1/M1条件検討結果` | 2026-11-24 頃 | 96 Well Plate `PE anti iNOS` (CTRL / 500 / 1000 / 2000) | J774A.1 M1 染色条件検討 |

---

## 主な実行コマンド例

環境はリポジトリ内の仮想環境 `./venv/bin/python` を使用します。

### 1. スペクトルアンミキシングパイプライン
```bash
./venv/bin/python analysis/unmixing/run_pipeline.py \
  --experiment 'Experiment 2026!06!02 12!39' \
  --rack '24 Tube Rack (5mL) - 1' \
  --method ols
```

### 2. マクロファージ自家蛍光解析
```bash
# UMAP v4
./venv/bin/python analysis/macrophage/run_macrophage_umap_v4.py \
  --experiment 'Experiment 2026!06!23 10!55' \
  --rack '24 Tube Rack (5mL) - 1' --include-scatter

# 直交化 + Contrastive Parametric UMAP（推奨: within_class モード）
./venv/bin/python analysis/macrophage/run_macrophage_param_umap.py \
  --experiment 'Experiment 2026!06!23 10!55' \
  --rack '24 Tube Rack (5mL) - 1' --epochs 100 --steps-per-epoch 50

# ラベルなし参照地図の学習（fit）と投影（project）
./venv/bin/python analysis/macrophage/run_macrophage_reference_map.py fit \
  --experiment 'Experiment 2026!06!23 10!55' \
  --rack '24 Tube Rack (5mL) - 1' --morph-weights 0 0.5 1 2

# NMF スペクトル分解
./venv/bin/python analysis/macrophage/run_macrophage_nmf.py \
  --experiment 'Experiment 2026!06!23 10!55' \
  --rack '24 Tube Rack (5mL) - 1' --ks 2 3 4
```

### 3. M1 免疫蛍光染色条件検討 (`if-m1`)
```bash
# 1) .sraw + .fcs を統合 CSV 化
./venv/bin/python analysis/if_m1/export_if_m1_csv.py

# 2) ヒストグラム・FSC/SSC 密度・ゲート比較・陽性率プロット生成
./venv/bin/python analysis/if_m1/plot_if_m1_histograms.py
./venv/bin/python analysis/if_m1/plot_if_m1_density.py --condition 2000
./venv/bin/python analysis/if_m1/plot_if_m1_gating_compare.py --column "PE - Area"
./venv/bin/python analysis/if_m1/plot_if_m1_m0_gate.py --min-fsc 200000 --min-ssc 200000 --suffix gated
./venv/bin/python analysis/if_m1/plot_if_m1_pos_neg.py --min-fsc 200000 --min-ssc 200000 --suffix gated
```

---

## これまでの開発・解析の経緯まとめ（2026年6月〜11月）

### フェーズ1（2026年6月前半〜中旬）: `.sraw` 変換とスペクトルアンミキシング基盤
- `src/parse_sraw.py` / `src/convert.py` による Sony `.sraw` から 4 系列 CSV（Area/Height × Channel/Wavelength）への変換と `.fcs` 散乱光マージを構築しました。
- `OLS/NNLS`・`Poisson GLM/IRLS`・`VAE` によるアンミキシングを比較検証し、高次元 MMD およびシルエット係数による評価（`src/evaluate_mmd.py`）と論文用プロット体裁（`config.apply_publication_style`）を整備しました。

### フェーズ2（2026年6月後半〜7月初旬）: `.sraw` バイナリ構造の厳密検証とマクロファージ多手法比較
- Sony `.sraw` 内の 34 float × 3 系列（Area/Height/Width）インターリーブ構造と `WAVELENGTH_MULTIPLIERS` の算出根拠をバイナリレベルで検証しました。
- 06-18（M0/M2）および 06-23（M0/M1/M2）の無染色データに対し、UMAP・PCA・t-SNE・Diffusion Pseudotime・教師あり FCNN・SCARF 自己教師あり学習など複数手法を試行し、実験と検証を進めました。

### フェーズ3（2026年9月〜10月）: 波形強調・形態直交化・参照地図・NMF 分解
- **波形パターン差の強調前処理（9月29日）**: 4種の前処理比較（Log2-Ratio・差分スペクトル・微分スペクトル・Standard Scaler・NMF）を検討しました（記録: [docs/umap_v4_waveform_preprocessing/walkthrough.md](docs/umap_v4_waveform_preprocessing/walkthrough.md)）。
  ※ なお、同ディレクトリの実験記録は 9月29日時点の 4 前処理比較実験に対応しており、現在の [`analysis/macrophage/run_macrophage_umap_v4.py`](analysis/macrophage/run_macrophage_umap_v4.py) は 10月23日に `v3` から他の次元削減手法を削除して UMAP 単体へ整理されたバージョンです。
- **直交化 + Contrastive Parametric UMAP（10月8日）**: 形態（FSC/SSC）が UMAP トポロジーを支配する課題に対し、`PhysicsInformedTransform`（`log r`, 正規化波形 `v`, `log SSC`, `log FSC`）とクラス内相関ペナルティ `within_class` による `L_corr` を導入しました（詳細: [docs/parametric_umap_orthogonal_contrastive/walkthrough.md](docs/parametric_umap_orthogonal_contrastive/walkthrough.md)）。
- **ラベルなし参照地図と時系列投影（10月8日）**: 分極 24h データで固定ゲート（`FixedGate`）とラベルなし Parametric UMAP 参照地図（`ReferenceMap`）を学習・凍結し、OOD 検出付きで時系列サンプルを投影する基盤を構築しました（計画: [docs/unsupervised_reference_map/task.md](docs/unsupervised_reference_map/task.md)）。
- **NMF スペクトル分解（10月8日）**: `LooseGate` と Frobenius ノルム NMF（`K=2` を中心に `K=2, 3, 4`）で成分スペクトル `W` の安定性・再構成誤差・長波長側（660nm 以降）の残差構造を評価しました（詳細: [docs/nmf_spectral_decomposition/walkthrough.md](docs/nmf_spectral_decomposition/walkthrough.md)）。

### フェーズ4（2026年11月後半）: J774A.1 M1 免疫蛍光染色条件検討 (`if-m1`)
- 96ウェルプレート（`PE anti iNOS`, CTRL / 500 / 1000 / 2000）の `.sraw` + `.fcs` ペアを統合 CSV 化し、統一ビン幅ヒストグラム、FSC-A/SSC-A 密度プロット、ゲート（`FSC-A >= 200,000` & `SSC-A >= 200,000`）前後比較、CTRL / M0 基準パーセンタイルゲートによる陽性率オーバーレイ図を整備しました。
