# タスクリスト：Macrophage Set Transformer 実装・検証

- [x] `docs/set_transformer/implementation_plan.md` と `docs/set_transformer/task.md` の作成
- [x] [`analysis/macrophage/run_macrophage_set_transformer.py`](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/macrophage/run_macrophage_set_transformer.py) の新規実装
  - [x] Attention 重み返却付き `MAB`・`ISAB(m=16, heads=4)`・`PMA(k=3, heads=4)`・`SAB` モジュールの実装
  - [x] UMAP/Set 分離トランク `MacrophageSetTransformer`（2D UMAP ＋ 仮想マーカー ＋ 集合混合比/IF 陽性率同時推定）と `DeepSetsBaseline` の実装
  - [x] リークゼロの集合サンプリング (`sample_cell_sets`) と 2 段階最適化ループ（`train` サブコマンド / 既定実行）
  - [x] 独立テスト評価（セットサイズスケーリング `N=1..512`、サンプル IF `%` 校正、擬似時系列トラッキング `M0->M1/M2`、2D UMAP & PMA Attention 解析）と図表 4 枚＋CSV 保存
  - [x] 安全な重み読込 (`weights_only=True`) を用いた将来時系列データ向け `project` サブコマンドの実装
- [x] 学習パイプライン (`train`) の実行と定量指標確認（`N=256` bAcc `100.0%`, `CD86 MAE=4.55%`, `CD206 MAE=1.93%`）
- [x] 疑似時系列 CSV を用いた `project` サブコマンドの E2E 動作確認
- [x] 全図表（`fig1`〜`fig4`, `fig_projected_timecourse.png`）の視覚検証
- [x] セキュリティ監査と [`docs/set_transformer/walkthrough.md`](file:///home/naoko/bn23239/scarf-for-flowcytometry/docs/set_transformer/walkthrough.md) の作成
