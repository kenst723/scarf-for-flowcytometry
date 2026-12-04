# タスクリスト：FSC-A / SSC-A インタラクティブ・ゲーティング GUI

- [x] 要件・動作形式の確認（ブラウザ型ローカルWebアプリ、一括出力連携、ドキュメント作成）
- [x] 実装計画とセキュリティ検証計画の作成 (`docs/fsc_ssc_gating_gui/implementation_plan.md`)
- [x] コアゲート判定・JSON 保存モジュール (`src/gating.py`) の実装
- [x] 既存パイプライン (`analysis/if_m0_m1_m2/*.py`) への `--gate-json` 連携追加
- [x] セキュアなローカル Web バックエンド (`src/gating_gui/server.py`) の実装
- [x] FlowJo 風インタラクティブ `<canvas>` フロントエンド (`index.html`, `styles.css`, `app.js`) の実装
  - [x] 長方形ゲート（移動・8方向リサイズ・新規ドラッグ描画）
  - [x] 自由回転楕円ゲート（移動・4軸+4隅の縦横リサイズ・自由角度回転ハンドル・新規描画）
  - [x] 双方向数値入力（`×10^6` 座標・角度）・下流蛍光ライブ散布図・全ウェル通過率プレビュー・一括CSV出力
- [x] 単体・API・セキュリティ自動テスト (`tests/test_gating_gui.py`) の実装と実行
- [x] セキュリティスキャン・監査の実施と確認
- [x] バックグラウンドでの Web GUI サーバ起動と動作検証
- [x] 確認手順・セキュリティ監査を含む `walkthrough.md` の作成
