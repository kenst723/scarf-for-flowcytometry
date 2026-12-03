# タスクリスト: 直交化＋Contrastive 付き Parametric UMAP

- [x] 既存コード（v3）とプロジェクト環境の確認
- [x] 仕様の確認（Q1〜Q7）と実装計画の承認
- [x] `analysis/run_macrophage_param_umap.py` の作成
  - [x] データ読み込み（v3 の `load_and_merge` を再利用）・ゲーティング・欠損値の処理
  - [x] `PhysicsInformedTransform`（前処理レイヤー）
  - [x] `ParametricUMAPEncoder`
  - [x] ファジィ単体集合グラフの構築
  - [x] `OrthoContrastiveUMAPLoss`（L_UMAP / L_phenotype / L_corr）
  - [x] 学習ループ・評価・可視化・CLI
- [x] 合成データでのスモークテスト
- [x] 実データでの試験実行（30 エポック）→ L_corr と L_phenotype の競合が判明
- [x] walkthrough の作成
- [x] L_corr の定義の見直し → 表現型ごとの相関（`--corr-mode within_class`）を追加し、既定にする
- [x] 本番相当の比較実験（within_class / global / α=β=0）
- [x] walkthrough の更新
