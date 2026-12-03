# 実装計画: run_macrophage_umap_v4.py

## 目的
表現型（M0/M1/M2）間の **蛍光強度差ではなく、波形パターンの微細な違い**（ピーク比、肩、シフト）を UMAP で可視化する。

## 問題
v3 の前処理（ブロックスケーリング + arcsinh）は波長間の相対関係を保持するため、UMAP が「強度の高低」を主軸に分離してしまい、微妙な波形パターン差が埋もれる。

---

## 4つの前処理アプローチ

### Approach A: 差分/比率スペクトル（M0基準）
1. 全細胞を L1 正規化（面積正規化: 各細胞のスペクトルをその合計値で割る）
2. M0 群の **中央値スペクトル** を基準として計算
3. 差分スペクトル: `ΔI(λ) = I_norm(λ) - I_ref(λ)`
4. 対数比スペクトル: `log₂(I_norm(λ) / I_ref(λ))` （分母に ε=1e-10 加算）
5. **差分スペクトルを UMAP に入力**
6. 対数比スペクトルも別途 UMAP で評価

### Approach B: 1次・2次微分スペクトル（Savitzky-Golay）
1. 全細胞を L1 正規化
2. Savitzky-Golay フィルタによる 1 次微分 (`window_length=7, polyorder=3, deriv=1`)
3. Savitzky-Golay フィルタによる 2 次微分 (`window_length=7, polyorder=3, deriv=2`)
4. **1次微分スペクトルを UMAP に入力**
5. 2次微分スペクトルも別途 UMAP で評価

### Approach C: 波長ごとの Standard Scaler
1. L1 正規化後、各波長チャネル（列）ごとに独立に Z-score 標準化
2. 各波長で平均=0, 分散=1 に → 全体の山に引っ張られず、波長ごとの表現型差異を同列に評価
3. **Standard Scaled データを UMAP に入力**

### Approach D: NMF 分解（2成分: NAD(P)H + FAD）
1. 全細胞のスペクトルに NMF を適用（n_components=2）
2. 基底スペクトル（W）と係数（H）を取得
3. 光学レドックス比: `FAD / (NAD(P)H + FAD)` を計算
4. **NMF 係数（2次元）と レドックス比で可視化**

---

## 出力ファイル

### 各アプローチごと
- `macrophage_umap_approachA_diff.png` — 差分スペクトル UMAP
- `macrophage_umap_approachA_logratio.png` — 対数比スペクトル UMAP
- `macrophage_umap_approachB_deriv1.png` — 1次微分 UMAP
- `macrophage_umap_approachB_deriv2.png` — 2次微分 UMAP
- `macrophage_umap_approachC_stdscaler.png` — Standard Scaler UMAP
- `macrophage_umap_approachD_nmf.png` — NMF 係数散布図
- `macrophage_nmf_basis.png` — NMF 基底スペクトル
- `macrophage_redox_ratio.png` — NMF レドックス比の分布

### 診断用
- 各前処理後の平均スペクトル波形オーバーラップ
- PCA loadings 比較

### 比較サマリー
- `macrophage_umap_comparison_grid.png` — 全アプローチの UMAP を 2×3 グリッドで比較

---

## 技術的注意点
- **Savitzky-Golay**: `scipy.signal.savgol_filter` 使用。32波長（617-650nm除外後は約25-26ch）でwindow_length は奇数かつチャネル数以下
- **NMF**: `sklearn.decomposition.NMF` 使用。負値を含むデータには適用不可 → L1正規化後のデータを使用
- **M0 基準**: Approach A でのみ使用。M0 が存在しない場合は全データ平均を代用
- **L1 正規化**: 全アプローチ共通の第一ステップ（面積正規化でスケール差を排除）

## ファイル構成
- v3 は変更なし
- 新規: `analysis/run_macrophage_umap_v4.py`
