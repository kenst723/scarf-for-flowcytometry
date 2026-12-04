# タスクリスト：IF 陽性率制約付き Parametric UMAP（LLP 学習）

- [x] データ構成・設計・ターゲット陽性率の確定（`custom_gate` 無染色 `A01/B01/C01` + 反対極 p95 陽性率）
- [x] 実装計画と検証計画の作成・更新 (`docs/llp_parametric_umap/implementation_plan.md` v2.1)
- [x] `analysis/macrophage/run_macrophage_llp_param_umap.py` の実装と改良
  - [x] リーク防止データ分割 (`train 70% / val 10% / test 20%`)・有効波長選択・`StandardizedSpectralTransform` 学習
  - [x] 128D 共有バックボーン＋非線形仮想マーカーヘッド (`LLPParametricUMAPModel`) とピンチフリー `LLPUMAPLoss`（KL + ランプ付き Entropy `0.03` + Soft Contrastive + 仮想4象限内相関）の実装
  - [x] `val` 専用閾値校正 (`tune_thresholds_on_val`)・経験的ベイズ TVD 上限計測 (`compute_unstained_bayes_bound`)・3モデル比較およびブートストラップ 95% CI 評価
  - [x] 図表 4 枚（シャッフル描画付き比較 UMAP、kNN 平滑等高線仮想ゲート＆キャリブレーション、M2 仮想陽性/陰性スペクトル比較、損失＆仮想4象限構成）の出力
- [x] 全モデルの学習・評価パイプラインの実行（GPU, 100 epochs）
- [x] 生成された図表（`fig1`〜`fig4`）・CSV 指標・キャリブレーション精度・視認性の検証
- [x] セキュリティ監査と `docs/llp_parametric_umap/walkthrough.md` の作成
