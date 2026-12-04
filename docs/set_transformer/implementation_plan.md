# 実装計画：Macrophage Set Transformer（細胞集合アテンションによる表現型・陽性率・擬似時系列＋2D UMAP 同時推定）

## 1. 目的と背景
1 細胞単位の無染色解析（[`run_macrophage_llp_param_umap.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/macrophage/run_macrophage_llp_param_umap.py)）では、IL-4 誘導下でも自家蛍光・形態が `M0` と重なる初期 M2 細胞（約 33%）が存在するため、1 細胞だけを見た場合の理論限界（ベイズ全変動距離 TVD 上限 `43.34%`、ROC-AUC `0.777`）が障壁となっていました。
本計画では **Set Transformer（Lee et al., ICML 2019: `ISAB` ＋ `PMA` ＋ `SAB`）** を別スクリプト [`run_macrophage_set_transformer.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/macrophage/run_macrophage_set_transformer.py) として新規実装し、**複数細胞（細胞集合：Set）を同時に観測して細胞間の分布・相関に Attention をかける**ことで以下を達成します：

1. **サンプルレベルの表現型混合比 $(w_{\text{M0}}, w_{\text{M1}}, w_{\text{M2}})$ および IF 陽性率 $(\hat{\pi}_{\text{CD86+}}, \hat{\pi}_{\text{CD206+}})$ の高精度推定**
   - 単細胞では重なる分布も $N$ 細胞の積分布（経験分布）として観測することで、`CD86+`（`M0/M1 ≈ 82–88%` vs `M2 ≈ 5%`）および `CD206+`（`≈ 5%` vs `41%`）の両方をサンプル単位で高精度に分離・校正します。
2. **擬似時系列トラッキング（`M0 → M1`, `M0 → M2` 進行度 $\alpha \in [0, 1]$）と将来サンプル投影 (`project` CLI)**
   - 将来取得される分極誘導時間ごとの無染色 CSV（`0h, 3h, 6h...`）を入力するだけで、分極進行度・予測 IF 陽性率・UMAP 投影・細胞 Attention 重みを出力できる `project` サブコマンドを提供します。
3. **1 細胞レベル 2D UMAP と PMA Attention 重要度の同時出力**
   - 共有細胞表現から決定論的 2D Parametric UMAP 座標 `(Z1, Z2)` と仮想マーカー確率を出力しつつ、`PMA` の Attention 重み $N \cdot a_i$ により「サンプルの表現型判定を駆動している主役細胞」を可視化します。

---

## 2. データ分割とリーク防止セット生成プロトコル
- **入力データ**: `J774A.1_IF_CD86_CD206` の `custom_gate` 適用後・無染色 3 ウェル（[`A01_M0_unstained.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/gated/custom_gate/csv/after_unmixing_gated/wells/A01_M0_unstained.csv), [`B01_M1_unstained.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/gated/custom_gate/csv/after_unmixing_gated/wells/B01_M1_unstained.csv), [`C01_M2_unstained.csv`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/results/J774A.1_IF_CD86_CD206/gated/custom_gate/csv/after_unmixing_gated/wells/C01_M2_unstained.csv)、計 `12,446` 細胞）。
- **層化分割**: 既存 [`run_macrophage_llp_param_umap.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/macrophage/run_macrophage_llp_param_umap.py) と完全同一の分割（`train 70% = 8,711`, `val 10% = 1,245`, `test 20% = 2,490`, `seed = 42`）を使用します。有効波長選択（`train` 中央値 `> 1.0` の 32 波長）・`StandardizedSpectralTransform.fit`・ファジィグラフ構築は `train` のみで実施します。
- **リークゼロの集合サンプリング (`sample_cell_sets`)**:
  - 学習時は `train` プールのみ、検証時は `val` プールのみ、最終評価時は `test` プールのみから集合（サイズ $N=256$ 等）を抽出します。
  - 混合比プロトコル：`35%` 純粋群 `(M0, M1, M2)`、`20%` 擬似時系列 `M0 → M1` (`(1-α, α, 0)`)、`20%` 擬似時系列 `M0 → M2` (`(1-α, 0, α)`)、`25%` 3群混合 `Dirichlet(0.7, 0.7, 0.7)`。各集合内の実現比率 $w_{\text{realized}} = \text{counts} / N$ および目標 IF 陽性率 $\pi_{\text{target}} = w_{\text{realized}} \Pi_{\text{IF}}$ を教師信号とします。

---

## 3. モデル設計とアブレーション比較（v2：UMAP / Set 分離トランク＋表現型シード PMA＋モーメント残差）
1. **提案モデル (`MacrophageSetTransformer`)**:
   - **UMAP / 単細胞ブランチ (`umap_trunk`)**: `StandardizedSpectralTransform` → MLP `(256, 256, 128)` → `z_head(128 -> 2)` ＋ `cell_marker_head(128 -> 64 -> 2)`。Stage A で `LLPUMAPLoss`（UMAP + KL + Soft Contrastive + 仮想象限相関制約）により 2D 多様体を学習。
   - **集合 Set Transformer ブランチ (`set_trunk` + 残差 `ISAB` + 表現型シード `PMA` + モーメント結合)**:
     - `set_trunk(256, 256, 128)` → 残差型 `ISAB(d=128, heads=4, m=16)` × 2（`dropout=0.0`）→ 3 群（M0, M1, M2）に対応する `PMA(k=3, heads=4)` ＋ `seed_SAB` ＋ `seed_cls`。
     - カーディナリティ情報の保存と高精度キャリブレーションのため、`[seeds (3*128), mean_pool(ctx), std_pool(ctx)]` を結合して `set_proj(64)` へ射影し、`comp_head(3)`（混合比 $\hat{w}$）および `prop_head(2)`（サンプル IF 陽性率 $\hat{\pi}$）を Stage B（`KL + L1` 集合損失）で学習。
     - `umap_trunk` と `set_trunk` を分離して 2 段階最適化を行うことで、UMAP 用形態相関制約（`L_corr`）と集合レベル識別との勾配競合を完全に解消。
2. **アブレーション比較ベースライン（同一分割・同一学習条件・同一損失）**:
   - **DeepSets ベースライン (`DeepSetsBaseline`)**: 同一の `set_trunk (256, 256, 128)` の後に自己注意機構なし・**単純平均プーリング (`mean`)** のみを行う集合モデル。`ISAB + PMA` Attention の純粋な寄与を定量比較します。
   - **単細胞多数決ベースライン (`Single-Cell 15-NN Vote`)**: `Z_tr -> Z_te` の 15-NN による単細胞予測の集合内多数決とセットサイズ $N \in \{1, 16, 32, 64, 128, 256, 512\}$ ごとの精度推移を比較します。

---

## 4. Verification Plan（検証計画）

### 機能・機械学習検証
1. **欠損・NaN/Inf 検査**: 入力特徴・Attention 重み・全損失・全評価指標に非有限値がないことを確認します。
2. **セットサイズ別スケーリング検証 (`set_size_scaling.csv`)**: 独立 `test` プールから抽出した純粋集合に対し、$N \in \{1, 16, 32, 64, 128, 256, 512\}$ で Set Transformer / DeepSets / Single-Cell 多数決の Balanced Accuracy と 95% ブートストラップ CI を算出し、$N=256$ で 3 クラス Balanced Accuracy `>= 85%` を達成することを確認します。
3. **サンプルレベル IF 陽性率キャリブレーション (`set_proportion_calibration.csv`)**: $N=256$ において `CD86+` および `CD206+` それぞれの Test MAE が `< 5.0%` ポイントに収まることを検証します。
4. **擬似時系列トラッキング検証 (`pseudotime_trajectory_metrics.csv`)**: `M0 → M2` および `M0 → M1` の $\alpha \in \{0.0, 0.2, 0.4, 0.6, 0.8, 1.0\}$ で予測 $\hat{\alpha}$ と IF 陽性率推移（MAE / RMSE / Pearson $r$）を検証します。
5. **細胞レベル UMAP & Attention 検証 (`comparison_set_models.csv`)**: Test kNN-15 bAcc、Silhouette、within-class $\Sigma r^2$ を計算し、さらに高 Attention M2 細胞と低 Attention M2 細胞のスペクトル差分を確認します。
6. **`project` サブコマンド E2E 検証**: `test` 分割から疑似時系列 CSV（`0h_M0`, `8h_33pct_M2`, `16h_67pct_M2`, `24h_100pct_M2`）を書き出し、`project` サブコマンドで安全に投影・推定・描画が完了することを確認します。
7. **図表の視覚検査**: 生成される `fig1`〜`fig4` および `fig_projected_timecourse.png` を画像確認し、文字重なり・軸見切れ・空間潰れがないことを確かめます。

### Automated Security Check（セキュリティ検証計画）
- **Security Scanner**: 新規作成ファイル [`run_macrophage_set_transformer.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/macrophage/run_macrophage_set_transformer.py) に対し Security Scanner（利用可能な場合）または同等以上の静的コード検査を実施します。
- **Security Audit**:
  - モデルの重みファイル（`set_transformer_weights.pt`）は `state_dict()` の純粋テンソルのみを保存し、`project` モードでは必ず `torch.load(..., map_location=device, weights_only=True)` と別途 `set_transformer_config.json` を併用して任意コード実行リスク（pickle deserialization）を排除します。
  - CLI 引数のファイル・ディレクトリパス（`--weights`, `--config`, `--inputs`, `--output-dir`）を `os.path.realpath` で正規化・検証し、拡張子や存在確認を行った上で安全な出力先のみに書き込みます。
  - `subprocess` / `os.system` / `eval` / `exec` / ネットワーク待受を行わないことを確認し、監査結果を [`walkthrough.md`](file:///home/naoko/bn23239/scarf-for-flowcytometry/docs/set_transformer/walkthrough.md) に記録します。
