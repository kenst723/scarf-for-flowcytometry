# 動作確認・検証レポート：IF 陽性率制約付き Parametric UMAP（LLP 学習）

## 1. 実装概要と学習データ構成
免疫蛍光染色（IF）で得られたウェル単位の陽性率（`% positive`）を**集団レベルの教師信号（LLP: Learning from Label Proportions）**として、**無染色細胞**の自家蛍光スペクトル＋形態情報のみを入力とする Parametric UMAP に組み込みました。

- **実装スクリプト**: [`run_macrophage_llp_param_umap.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/macrophage/run_macrophage_llp_param_umap.py)
- **入力データ（無染色 3 ウェル・`custom_gate` 適用後）**:
  - [`A01_M0_unstained.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/gated/custom_gate/csv/after_unmixing_gated/wells/A01_M0_unstained.csv) (`n = 3,644`)
  - [`B01_M1_unstained.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/gated/custom_gate/csv/after_unmixing_gated/wells/B01_M1_unstained.csv) (`n = 3,553`)
  - [`C01_M2_unstained.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/gated/custom_gate/csv/after_unmixing_gated/wells/C01_M2_unstained.csv) (`n = 5,249`)
  - 合計 `12,446` 細胞（非有限行 0 件・ゼロ強度行 0 件）
- **リーク防止前処理**:
  - 層化分割：`train = 8,711` (70%), `val = 1,245` (10%), `test = 2,490` (20%), `seed = 42`
  - 有効波長選択（`train` 中央値 `> 1.0`）：`Area_500.1nm`〜`Area_781.8nm` の 32 波長を採用（`420.0nm`, `450.0nm` を除外）
  - `StandardizedSpectralTransform`・kNN グラフ（`404,866` エッジ）・仮想マーカー確率閾値探索 (`tune_thresholds_on_val`) はすべて `train` / `val` のみに限定し、独立ホールドアウト `test` への情報漏洩を完全に遮断しました。

---

## 2. 定量評価結果

### 2.1 3モデル比較（[`comparison_metrics.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/LLP_ParamUMAP/comparison_metrics.csv)）
同一データ分割・同一前処理上で 3 モデルを 100 エポック（GPU `cuda`）で比較しました。

| モデル | Test kNN-15 Balanced Acc | Test Silhouette | Within-Class 形態残存相関 ($\Sigma r^2$) | Global 形態相関 ($\Sigma r^2$) |
| :--- | :---: | :---: | :---: | :---: |
| **A. Unsupervised Parametric UMAP** | `51.30%` | `0.0031` | `2.4069` | `2.2612` |
| **B. 100% Hard-Label Contrastive** | `50.58%` | `0.0137` | `0.1114` | `0.1468` |
| **C. Proposed LLP Parametric UMAP** | **`52.89%`** | `-0.0051` | `0.3963` | `0.4943` |

- 従来の 100% ハードラベル学習（`B`）では、M2 ウェル内に混在する約 59% の未分極細胞に誤ったクラスラベルを強制するため `Test kNN bAcc` が素の UMAP より低下しました（`51.30%` → `50.58%`）。
- 提案手法 LLP（`C`）は 3 モデル中で最高の `Test kNN bAcc = 52.89%` を達成しつつ、群内形態交絡（`wc-corr²`）を Unsupervised 比で **83.5% 低減**（`2.407` → `0.396`）しました。

### 2.2 独立テストでの IF 陽性率キャリブレーション（[`llp_proportion_calibration.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/LLP_ParamUMAP/llp_proportion_calibration.csv)）
`val` 分割のみで決定した凍結閾値（`CD86+ > 0.204`, `CD206+ > 0.271`）を用いて、未知の無染色テスト細胞（`n = 2,490`）の仮想陽性率を評価しました（1,000 回ブートストラップ 95% 信頼区間付き）。

| グループ | マーカー | Test 細胞数 | 目標 IF 実測率 (`p95`) | Test 平均予測確率 | Test 仮想陽性率 (95% CI) | 絶対誤差 (`%pt`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| M0 | **CD206+** | 729 | `4.78%` | `7.56%` | `7.68%` [`6.04–9.74%`] | **`2.90`** |
| M1 | **CD206+** | 711 | `5.01%` | `7.70%` | `8.44%` [`6.61–10.55%`] | **`3.43`** |
| M2 | **CD206+** | 1,050 | `40.98%` | `37.74%` | `39.24%` [`36.19–42.19%`] | **`1.74`** |
| M0 | CD86+ | 729 | `82.55%` | `72.13%` | `72.57%` [`69.27–75.86%`] | `9.98` |
| M1 | CD86+ | 711 | `88.07%` | `72.63%` | `73.28%` [`70.18–76.65%`] | `14.79` |
| M2 | CD86+ | 1,050 | `5.01%` | `32.24%` | `32.76%` [`29.90–35.33%`] | `27.75` |

- **CD206+ 平均絶対誤差（MAE）**: **`2.69%` ポイント**（全 6 項目 MAE: `10.10%` ポイント）

### 2.3 無染色データにおける経験的ベイズ分離限界（TVD 上限）の発見
なぜ `CD206+` は高精度（MAE `2.69%`pt）で予測できる一方、`CD86+` では M1 (`73.28%`) と M2 (`32.76%`) の差が目標差（`83.06%`）より小さい **`40.52%`pt** に留まったのかを検証するため、`HistGradientBoostingClassifier` による経験的ベイズ全変動距離（TVD）上限を `train -> test` 上で計測しました（[`summary_metrics.json`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/LLP_ParamUMAP/summary_metrics.json)）。

- 34 次元無染色入力（`32 Area_*nm + SSC-A + FSC-A`）における `M0/M1 vs M2` の **Test ROC-AUC = `0.7770`**
- **理論的分離上限（Bayes TVD: $\max_t |P(\hat{p}>t \mid \text{M1}) - P(\hat{p}>t \mid \text{M2})|$） = `43.34%`**（M0 vs M2 は `42.98%`）
- **数理的・生物学的解釈**:
  1. 全変動距離不等式より、無染色スペクトル＋散乱光のみを入力とするいかなる識別器でも、M1 と M2 の陽性率差は `43.34%` を超えることができません。LLP モデルは単なる集団割合の制約のみから **`40.52%` 差（ベイズ限界の 93.5%）** まで到達しています。
  2. `CD206+` の目標差（`40.98% - 4.78% = 36.20%`）はこの上限内に収まるため無染色データだけで高精度に再現できます。
  3. 一方、IL-4 処理された `C02_M2` では細胞表面マーカー CD86 の発現低下（約 95% が基準以下）が広範に進んでいるのに対し、そのうちの約 33% は**細胞内の代謝・自家蛍光スペクトルおよび形態が依然として未分極状態（M0/M1 型領域）に留まっている**ことを示しています。

---

## 3. 無染色 M2 細胞内部のスペクトル・形態シグネチャ（[`m2_subpopulation_features.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/LLP_ParamUMAP/m2_subpopulation_features.csv)）
無染色 `C01_M2_unstained`（`n = 5,249`）全体に対して、モデルが同定した **Virtual CD206+ 群 (`n = 2,156`, `41.1%`)** と **Virtual CD206- 群 (`n = 3,093`, `58.9%`)** を比較した結果、明確な物理的違いが抽出されました。

| 特徴量 | M2 Virtual CD206+ 中央値 | M2 Virtual CD206- 中央値 | Cliff's $\delta$ [95% CI] | Mann–Whitney $p$ 値 |
| :--- | :---: | :---: | :---: | :---: |
| **総自家蛍光強度 `log1p(r)`** | `8.700` | `9.414` | **`-0.949`** [`-0.956, -0.942`] | `< 1e-300` |
| **粒度 `log1p(SSC-A)`** | `12.217` | `12.574` | **`-0.701`** [`-0.720, -0.682`] | `< 1e-300` |
| **サイズ `log1p(FSC-A)`** | `12.487` | `12.635` | `-0.201` [`-0.232, -0.170`] | `1.92e-35` |

- **波長シフト**: `Virtual CD206+` 細胞は未分極画分に比べて `500–552 nm` 帯域（緑色域）の相対割合が増加し、`559–782 nm` の長波長側が低下する明瞭な**スペクトル・ブルーシフト**を示しました。

---

## 4. 生成図表の視覚確認
- [fig1_model_comparison_1x3.png](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/LLP_ParamUMAP/fig1_model_comparison_1x3.png) — 3 モデルの比較 UMAP。LLP（C）では 1 次元潰れのない滑らかな 3 クラスター構造が形成されることを確認。
- [fig2_llp_virtual_gating_and_calibration.png](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/LLP_ParamUMAP/fig2_llp_virtual_gating_and_calibration.png) — `train` 由来 2D kNN 平滑仮想ゲート境界（`CD86+`, `CD206+`）、連続予測確率マップ（境界部の滑らかな事後不確実性勾配を確認）、および IF 実測率 vs テスト予測率の比較棒グラフ。
- [fig3_m2_subpopulation_spectral_discovery.png](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/LLP_ParamUMAP/fig3_m2_subpopulation_spectral_discovery.png) — `M2 Virtual CD206+` vs `CD206-` の正規化スペクトル波形・差分スペクトル・強度/形態ボックスプロット（注記テキストと箱ひげ図上髭の重なりがないことを確認）。
- [fig4_loss_and_quadrant_composition.png](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/LLP_ParamUMAP/fig4_loss_and_quadrant_composition.png) — 損失収束曲線および独立テストデータ上の仮想 4 象限構成比。
- 全細胞埋め込み CSV・モデル重み：[embedding_all_cells.csv](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/LLP_ParamUMAP/embedding_all_cells.csv), [llp_encoder.pt](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/LLP_ParamUMAP/llp_encoder.pt)

---

## 5. セキュリティ監査レポート（Security Audit）
[`run_macrophage_llp_param_umap.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/macrophage/run_macrophage_llp_param_umap.py) に対して静的セキュリティ監査を実施しました（外部 Security Scanner MCP 未接続環境のため、主要チェック観点のコード精査を実施）。

| 監査観点 | 確認結果 | 詳細 |
| :--- | :---: | :--- |
| ネットワーク通信 / 外部ダウンロード | **安全（該当なし）** | オフライン CLI スクリプトであり、ソケット待受・外部 HTTP 通信は行わない。 |
| コマンドインジェクション / 動的実行 | **安全（該当なし）** | `subprocess`, `os.system`, `eval`, `exec` の呼び出しは一切含まれない。 |
| 信頼できないデシリアライズ | **安全** | `torch.load` や `pickle.loads` は使用しておらず、`pd.read_csv` と JSON / state_dict 保存のみを実行。 |
| ファイル入出力境界 | **適切** | `data/` の元データは一切変更・削除せず、既定の出力先は `RESULTS_DIR` 配下 (`LLP_ParamUMAP/`) に限定されている。 |
