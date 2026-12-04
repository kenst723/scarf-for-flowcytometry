# 実装計画：IF 陽性率制約付き Parametric UMAP（LLP 学習）による無染色マクロファージ分極表現

## 目的
1. 免疫蛍光染色（IF）データで判明した**「誘導ウェル内でも全細胞が 100% 分極しているわけではなく、CD206+ に誘導されたのは約 41%、CD86 高発現維持は M1 で約 88%・M2 で約 5% に抑えられる」**という集団レベルの陽性率情報（LLP: Learning from Label Proportions）を、無染色細胞（`A01`, `B01`, `C01`）の自家蛍光スペクトル＋形態情報のみを入力とする Parametric UMAP の学習に組み込む。
2. 色素の蛍光リークを完全に防ぎつつ、**未反応細胞に誤ったハードラベルを強いる矛盾を解消**し、① UMAP 空間上の自然な分極トポロジー構築と、② 無染色スペクトルだけからの「仮想 CD86+ / CD206+ 確率」および M2 内分極サブポピュレーションのスペクトル特徴抽出を同時に達成する。

---

## 確定した実験設計（ご回答より）
| 項目 | 内容 |
| :--- | :--- |
| **学習手法** | 案A：陽性率制約付き Parametric UMAP（LLP） |
| **学習データ（入力 $X$）** | `J774A.1_IF_CD86_CD206` の無染色 3 ウェル（[`A01_M0_unstained.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/gated/custom_gate/csv/after_unmixing_gated/wells/A01_M0_unstained.csv), [`B01_M1_unstained.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/gated/custom_gate/csv/after_unmixing_gated/wells/B01_M1_unstained.csv), [`C01_M2_unstained.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/gated/custom_gate/csv/after_unmixing_gated/wells/C01_M2_unstained.csv)、計 `12,446` 細胞：`custom_gate` 適用後） |
| **教師陽性率 ($\pi_{g,m}$)** | 単染色反対極 `p95` 陽性率（[`histogram_summary.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/gated/custom_gate/histogram_summary.csv) より自動読込）<br>・CD86+ (`Gate: C02_M2_CD86 p95`): M0 `82.55%`, M1 `88.07%`, M2 `5.01%`<br>・CD206+ (`Gate: B03_M1_CD206 p95`): M0 `4.78%`, M1 `5.01%`, M2 `40.98%` |
| **データ分割とリーク防止** | 層化分割（`train 70% / val 10% / test 20%`, `seed=42`）。有効波長選択（`train` 中央値 `> 1.0` の 32 波長）・`ReferenceTransform.fit`・ファジィグラフ構築はすべて **`train` のみ** で実施 |
| **比較モデル（アブレーション）** | 同一分割上で 3 モデルを比較：<br>1. `unsupervised`（素の Parametric UMAP）<br>2. `hard_label`（従来型 100% ハードラベル Contrastive + Within-Class 相関制約）<br>3. `llp_if_proportions`（提案手法：IF 陽性率制約付き Parametric UMAP） |

---

## モデルアーキテクチャと損失関数（[`run_macrophage_llp_param_umap.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/macrophage/run_macrophage_llp_param_umap.py)）
1. **標準化スペクトル＋形態変換 (`StandardizedSpectralTransform`)**:
   - `ReferenceTransform` を拡張し、全 3 モデルのエンコーダー入力 `forward(x_raw)` において正規化スペクトル波形 $v(\lambda)$ を `train` のみで推定したチャネル別平均・標準偏差で標準化した上 $1/\sqrt{n_{\text{spec}}}$ でスケーリングする。これによりスペクトル形状ブロック全体の分散和を 1.0 に揃え、総強度 `log r_z` や形態 `log SSC_z, log FSC_z` に埋もれていた微細な波長差分を対等に捉えられるようにする（kNN グラフ構造と `morph_features` は不変）。
2. **共有 128 次元バックボーン＋分離型 2 ブランチヘッド (`LLPParametricUMAPModel`)**:
   - **共有バックボーン**: `(256, 256, 128)` の MLP (`Linear -> LayerNorm -> SiLU`) で 128 次元表現 $H_i \in \mathbb{R}^{128}$ を抽出する。
   - **2D UMAP ヘッド (`z_head`)**: `Linear(128, 2)` により 2 次元座標 $Z_i \in \mathbb{R}^2$ へ写像する。
   - **非線形仮想マーカーヘッド (`marker_head`)**: 2D 座標上への直線ピンチ（1 次元潰れ）を防ぐため、128 次元特徴 $H_i$ 上に非線形 MLP (`Dropout(0.10) -> Linear(128, 64) -> LayerNorm -> SiLU -> Linear(64, 2)`) を配置し、$(\hat{p}_{i,\text{CD86+}}, \hat{p}_{i,\text{CD206+}})$ を推定する。
3. **ピンチフリー LLP ＋ソフト対照損失 (`LLPUMAPLoss`)**:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{UMAP}} + \gamma_{\text{llp}}\mathcal{L}_{\text{bag\_KL}} + \lambda_{\text{ent}}(t)\mathcal{L}_{\text{ent}} + \alpha_{\text{soft}}(t)\mathcal{L}_{\text{soft\_contrast}} + \beta \mathcal{L}_{\text{corr}}^{(\text{virtual\_quad})}$$
   - $\mathcal{L}_{\text{bag\_KL}}$ ($\gamma_{\text{llp}}=6.0$, `cell_batch=2048`): 2D 直線ピンチを起こしていた分位点損失を廃止し、各誘導グループ内の平均予測確率 $\bar{p}_{g,m}$ を目標 IF 陽性率 $\pi_{g,m}$ に合わせる Bernoulli KL 損失のみを用いる。
   - $\mathcal{L}_{\text{ent}}$ ($\lambda_{\text{ent}}=0.03$, エポック 10〜30 で線形ランプ): 過剰な `0/1` 二極化による連続不確実性情報の喪失を防ぎつつ、予測確率の分離度を高める。
   - $\mathcal{L}_{\text{soft\_contrast}}$ ($\alpha_{\text{soft}}=0.5$, エポック 15〜35 で線形ランプ, `margin=3.0`): 各バッチ最大 512 細胞のサブサンプル上で勾配遮断した仮想状態間距離 $w_{ij} = \|\hat{\mathbf{p}}_i - \hat{\mathbf{p}}_j\|_2 / \sqrt{2}$ を計算し、状態差が大きいペア ($w_{ij}>0.50$) へ滑らかなマージン斥力、同一状態ペア ($w_{ij}<0.15$) へ微弱な引力 (`0.06`) を与えて 1 次元潰れのない自然な 2D 多様体を形成する。
   - $\mathcal{L}_{\text{corr}}^{(\text{virtual\_quad})}$ ($\beta=0.15$): 予測された仮想 4 象限ごとに形態相関を抑えることで、同状態内の細胞サイズ依存ノイズのみを除去し、分極に伴う真の形態変化を保持する。
4. **リークなし Val 閾値校正 (`tune_thresholds_on_val`) と経験的ベイズ上限評価 (`compute_unstained_bayes_bound`)**:
   - `val` 分割 (10%) 上のみで各マーカー閾値 $t_m \in [0.20, 0.80]$ を探索してグループ平均絶対誤差を最小化し、凍結した閾値で独立ホールドアウト `test` (20%) を評価する。
   - `train -> test` 上で勾配ブースティング木（`HistGradientBoostingClassifier`）による経験的ベイズ全変動距離（TVD）上限 $\max_t |P(\hat{p} > t \mid \text{M1}) - P(\hat{p} > t \mid \text{M2})|$ と ROC-AUC を計測し、無染色特徴量のみから理論的に到達可能な分離限界を評価する。

---

## Verification Plan（機能検証・セキュリティ検証計画）

### 1. 機能・機械学習検証
- **欠損値・ゼロ強度セル検査**: 学習前に全特徴量の `NaN/Inf` および総強度 $r \le 0$ の件数をログ確認する。
- **独立ホールドアウト (`test` 20%) での陽性率キャリブレーション**:
  - 1,000 回ブートストラップ 95% CI を算出し、各グループ×マーカー（6通り）の目標 IF 陽性率とテスト予測陽性率の平均絶対誤差（MAE）が実用精度（`< 5%` ポイント）に収まるか検証する。
- **3モデル比較 (`comparison_metrics.csv`)**:
  - Test kNN-15 balanced accuracy、Silhouette score、within-class $\Sigma r^2$（形態との残存相関）を比較する。
- **図表の視覚検証**: `fig1`〜`fig4` を画像確認し、軸ラベル・文字重なり・凡例視認性に問題がないことを確かめる。

### 2. Automated Security Check（セキュリティ検証計画）
- 本スクリプトはオフラインの PyTorch 学習・可視化 CLI でありネットワーク待受は行わない。
- 入力パス（`--wells-dir`, `--hist-summary-csv`）および出力パスは正規化・境界確認の上で既存 `DATA_DIR`/`RESULTS_DIR` 配下に限定して読み書きし、安全でないシリアライズ形式の任意ダウンロード等を行わない。
- 新規作成ファイルに対し Security Scanner（稼働中の場合）および静的セキュリティ監査を実施し、結果を [`walkthrough.md`](file:///home/naoko/bn23239/scarf-for-flowcytometry/docs/llp_parametric_umap/walkthrough.md) に記録する。
