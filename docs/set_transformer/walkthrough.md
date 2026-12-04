# 動作確認・検証レポート：Macrophage Set Transformer（細胞集合アテンション＋擬似時系列トラッキング＋2D UMAP）

## 1. 実装概要
従来の 1 細胞ごとの分類・埋め込み解析では、M2 誘導後でも約 33% の細胞が M0 と同一の自家蛍光・形態領域に留まるため、単細胞レベルの理論上限（Bayes TVD `43.34%`、ROC-AUC `0.777`）が存在しました。
本実装 [`run_macrophage_set_transformer.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/macrophage/run_macrophage_set_transformer.py) では、**Set Transformer（2×`ISAB(m=16, heads=4)` ＋ 表現型シード `PMA(k=3, heads=4)` ＋ `seed_SAB` ＋ モーメント保存結合）** と **UMAP / LLP トランク** を 2 段階分離学習（Stage A: UMAP `100 epochs`, Stage B: Set Transformer `120 epochs`）で統合し、無染色細胞集合だけから以下を同時に出力できるようにしました。

1. **サンプルレベルの表現型混合比 $(w_{\text{M0}}, w_{\text{M1}}, w_{\text{M2}})$ および IF 陽性率 $(\hat{\pi}_{\text{CD86+}}, \hat{\pi}_{\text{CD206+}})$**
2. **擬似時系列トラッキング（`M0 → M1` / `M0 → M2` の連続分極度）と将来実験投影 (`project` CLI)**
3. **2D Parametric UMAP 座標と PMA Attention 重み（サンプル判定を駆動する細胞の可視化）**

---

## 2. 定量評価結果（独立ホールドアウト `test`: `n = 2,490` 細胞）

### 2.1 セットサイズ別 3 群識別精度（[`set_size_scaling.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/set_size_scaling.csv)）
| 観測細胞数 $N$ | Set Transformer (`ISAB+PMA`) | DeepSets (`MeanPool`) | 単細胞 15-NN 多数決 |
| :---: | :---: | :---: | :---: |
| **`N = 1`** | `57.84%` [56.0–59.8%] | `58.42%` [56.5–60.3%] | `52.89%` [51.0–54.9%] |
| **`N = 16`** | `93.78%` [91.7–96.3%] | `94.89%` [92.6–96.8%] | `83.56%` [80.4–86.8%] |
| **`N = 32`** | `99.56%` [98.9–100.0%] | `99.56%` [98.9–100.0%] | `87.56%` [84.2–90.3%] |
| **`N = 64`** | **`100.00%`** [100–100%] | `100.00%` [100–100%] | `94.89%` [92.9–96.8%] |
| **`N = 128`** | **`100.00%`** | `100.00%` | `99.78%` |
| **`N = 256 / 512`** | **`100.00%`** | `100.00%` | `100.00%` |

- 1 細胞（$N=1$）では約 `58%` だった表現型識別が、細胞集合としてわずか $N=32$ 細胞を見るだけで **`99.56%`**、$N \ge 64$ で **`100.00%`** に達し、単細胞 15-NN 多数決を明確に上回りました。

### 2.2 サンプルレベル IF 陽性率キャリブレーション（$N = 256$, [`set_proportion_calibration.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/set_proportion_calibration.csv)）
| グループ | マーカー | IF 実測 (`p95`) | 単細胞予測平均 | DeepSets (`MeanPool`) | **Set Transformer (`ISAB+PMA`)** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| M0 | CD86+ | `82.55%` | `72.19%` | `79.36%` | `76.58%` [`72.57–80.63%`] |
| M1 | CD86+ | `88.07%` | `72.63%` | `85.63%` | `81.76%` [`78.28–86.84%`] |
| **M2** | **CD86+** | **`5.01%`** | `32.46%` | `7.61%` | **`6.37%`** [`4.98–13.32%`] *(誤差 `1.36%`pt)* |
| M0 | CD206+ | `4.78%` | `7.49%` | `6.45%` | `7.70%` [`5.96–9.52%`] |
| M1 | CD206+ | `5.01%` | `7.70%` | `5.98%` | `7.37%` [`5.25–8.89%`] |
| **M2** | **CD206+** | **`40.98%`** | `37.26%` | `39.69%` | **`40.46%`** [`37.35–41.02%`] *(誤差 `0.52%`pt)* |
| **全群 MAE** | `CD86 / CD206` | — | `17.75% / 3.04%` | `2.74% / 1.31%` | **`4.55% / 1.93%`** *(いずれも `< 5%` pt)* |

- 単細胞確率平均では M2 の CD86+ が `32.46%` に留まっていたのに対し、Set Transformer は **`6.37%`（誤差 `1.36%`pt）**、M2 の CD206+ も **`40.46%`（誤差 `0.52%`pt）** と IF 実測値に極めて近く校正されました。
- なお、静的集合比率のみを平均プーリングする `DeepSets` も非常に高いキャリブレーション精度（`CD86 MAE=2.74%`, `CD206 MAE=1.31%`）を示しましたが、Set Transformer は `< 5%` pt の高精度を保ちながら、後述の **細胞単位 PMA Attention 可視化と 2D UMAP** を同時に得られる点が特長です。

### 2.3 擬似時系列トラッキング（[`pseudotime_trajectory_metrics.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/pseudotime_trajectory_metrics.csv)）
- **`M0 → M2` 軌跡**（$\alpha = 0.0 \sim 1.0$）: 混合比推定 **MAE = `4.66%` ポイント、Pearson $r = 0.999$**
- **`M0 → M1` 軌跡**（$\alpha = 0.0 \sim 1.0$）: 混合比推定 **MAE = `9.08%` ポイント、Pearson $r = 0.999$**
- 64 次元集合埋め込み `E_set` の PCA でも `M0 (0%)` から `M1 (100%)` と `M2 (100%)` へ滑らかに分岐する連続軌跡が確認されました（[`fig2_pseudotime_trajectory_tracking.png`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/fig2_pseudotime_trajectory_tracking.png)）。

---

## 3. Attention 重みの解釈と将来時系列投影 (`project` CLI)

### 3.1 PMA Attention が発見した M2 主役細胞
[`fig3_umap_and_attention_map.png`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/fig3_umap_and_attention_map.png) において、M2 集合内で表現型シード `PMA` が高い重み（`1.6〜2.0+`）を置いた細胞は、2D UMAP 左上の固有 M2 サブポピュレーション（`Virtual CD206+` 領域）に鋭く集中し、M0 と重なる右下領域の細胞には低い重み（`0.5〜0.7`）が付与されました。上位 25% 高 Attention 細胞は `500–565 nm` の緑波長域が高く赤波長域が低いスペクトルを示し、Set Transformer が生物学的に妥当な特徴細胞を自動選択していることが確認できました。

### 3.2 `project` サブコマンド End-to-End 検証結果（[`projected_timecourse_summary.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/project_demo/projected_timecourse_summary.csv)）
独立テスト細胞のみから作成した 4 時点疑似時系列 CSV（`0h_M0`, `8h_33pct_M2`, `16h_67pct_M2`, `24h_100pct_M2`、各 400 細胞）に対して `project` サブコマンドを実行しました：

| サンプル | 真の M2 混合比 | 予測 `w_M0` | 予測 `w_M1` | **予測 `w_M2`** | **予測 `CD86+ %`** | **予測 `CD206+ %`** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0h` | `0.0%` | `89.62%` | `1.10%` | **`9.27%`** | **`75.80%`** | **`8.04%`** |
| `8h` | `33.3%` | `55.57%` | `1.00%` | **`43.43%`** | **`49.33%`** | **`20.29%`** |
| `16h` | `66.7%` | `25.14%` | `1.33%` | **`73.53%`** | **`26.42%`** | **`30.98%`** |
| `24h` | `100.0%` | `0.73%` | `1.37%` | **`97.90%`** | **`6.51%`** | **`40.43%`** |

- 今後取得する実時系列 CSV に対して以下のコマンドでそのまま投影できます：
  ```bash
  ./venv/bin/python analysis/macrophage/run_macrophage_set_transformer.py project \
      --weights analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/set_transformer_weights.pt \
      --config analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/set_transformer_config.json \
      --inputs <0h.csv> <3h.csv> <6h.csv> ... \
      --labels 0h 3h 6h ... \
      --output-dir analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/my_timecourse
  ```

---

## 4. 生成ファイル一覧
- [fig1_set_size_scaling_and_model_comparison.png](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/fig1_set_size_scaling_and_model_comparison.png)
- [fig2_pseudotime_trajectory_tracking.png](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/fig2_pseudotime_trajectory_tracking.png)
- [fig3_umap_and_attention_map.png](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/fig3_umap_and_attention_map.png)
- [fig4_training_curves_and_ablation.png](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/fig4_training_curves_and_ablation.png)
- [fig_projected_timecourse.png](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/project_demo/fig_projected_timecourse.png)
- 重み・設定・全テスト細胞 Attention CSV：
  [set_transformer_weights.pt](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/set_transformer_weights.pt), [set_transformer_config.json](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/set_transformer_config.json), [embedding_test_cells_attention.csv](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/embedding_test_cells_attention.csv), [summary_metrics.json](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/SetTransformer/summary_metrics.json)

---

## 5. セキュリティ監査レポート（Security Audit）
[`run_macrophage_set_transformer.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/macrophage/run_macrophage_set_transformer.py) に対して AST 静的セキュリティ検査を実施した結果、脆弱性は検出されませんでした（外部 Security Scanner MCP 未接続環境のため静的 AST 精査で検証）。

| 監査項目 | 判定 | 詳細 |
| :--- | :---: | :--- |
| 安全な重みデシリアライズ | **合格** | 重みは `state_dict()` の純粋テンソルのみ保存し、`project` 時は `torch.load(..., weights_only=True)`＋JSON 設定読込のみを使用。 |
| パス検証・ファイル境界 | **合格** | `_validate_path()` により `os.path.realpath` でパス正規化・存在確認・許可拡張子検査（`.pt/.pth`, `.json`, `.csv`）を実施。`data/` 原データは非変更。 |
| 動的実行 / OS コマンド | **合格** | `eval`, `exec`, `os.system`, `subprocess` の呼び出しなし。 |
| ネットワーク通信 | **合格** | オフライン CLI であり、ソケット待受・HTTP 通信を行わない。 |
