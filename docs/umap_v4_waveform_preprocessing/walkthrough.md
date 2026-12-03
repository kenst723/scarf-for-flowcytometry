# Walkthrough: UMAP v4 — 波形パターン差強調前処理の結果

## 概要

4つの前処理アプローチ + v3 リファレンスの計7種類の UMAP を生成し、表現型（M0/M1/M2）間の波形パターン差の可視化を比較しました。

---

## 比較グリッド

![UMAP比較グリッド](/home/naoko/.gemini/antigravity-ide/brain/8093a0a3-716e-4847-be29-9af0e625b2d5/comparison_umap_grid.png)

---

## 各アプローチの結果と考察

### 🏆 Approach A: Log₂-Ratio Spectrum — **最も明瞭な表現型分離**

**Log₂-Ratio UMAP が最も効果的でした。** M0/M1/M2 が明確に離散的なクラスタとして分離しています。

- **M0** (緑): 独立したクラスタを形成
- **M1** (赤): M0 から離れた位置に集中
- **M2** (青): さらに別の領域に明確に分離

これは、M0 の中央値スペクトルを基準とした倍率変化 (log₂ fold change) が、各表現型の代謝状態の違い（NAD(P)H/FAD比の微妙なシフト）を最も効果的に浮き彫りにしたためです。

### Approach A: Difference Spectrum

差分スペクトルでも一定の分離は見られますが、Log-Ratio ほど明瞭ではありません。M1/M2 の分布が重なり気味です。

![差分スペクトル平均波形](/home/naoko/.gemini/antigravity-ide/brain/8093a0a3-716e-4847-be29-9af0e625b2d5/approachA_mean_diff_spectrum.png)

> [!IMPORTANT]
> 差分スペクトルから、M1 は M0 に対し短波長側（~420-460nm）で増加、500nm 付近で減少。M2 は逆に短波長側で大幅増加、550-600nm で大幅減少というパターンが読み取れます。

### Approach B: 微分スペクトル (Savitzky-Golay)

- **1次微分**: ある程度の分離は出ていますが、ノイズの影響でクラスタが拡散しています
- **2次微分**: さらにノイズが増幅され、明確な分離は困難

> [!TIP]
> 32ch の分光器データではチャネル数が少なく、SG フィルタの窓幅に制約があるため、微分アプローチの効果が限定的です。より高分解能の分光器データ（128ch以上）では効果的になります。

### Approach C: Standard Scaler (per-wavelength Z-score)

連続的なグラデーションとして分布しており、明確なクラスタ分離には至っていません。ただし、レドックス比でカラーマッピングすると、滑らかな代謝勾配が見えます：

![UMAP レドックス比カラー](/home/naoko/.gemini/antigravity-ide/brain/8093a0a3-716e-4847-be29-9af0e625b2d5/approachC_umap_redox_color.png)

### Approach D: NMF 分解

![NMF基底スペクトル](/home/naoko/.gemini/antigravity-ide/brain/8093a0a3-716e-4847-be29-9af0e625b2d5/approachD_nmf_basis.png)

NMF は 2 つの基底成分を抽出しましたが：

- **Component 0 (NAD(P)H-like)**: ~460nm にピーク、長波長側にテールを持つブロードな成分
- **Component 1 (FAD-like)**: ~510nm にシャープなピーク

> [!WARNING]
> NMF が収束しませんでした（`ConvergenceWarning: max_iter=500`）。これは 2 成分だけでは自家蛍光スペクトルの変動を十分に表現できない可能性を示唆しています。`max_iter=2000` や `n_components=3` への調整を検討してください。

レドックス比の分布は M2 が M0/M1 より高い方にシフトしており、代謝状態の違いが確認できます：

![レドックス比分布](/home/naoko/.gemini/antigravity-ide/brain/8093a0a3-716e-4847-be29-9af0e625b2d5/approachD_redox_ratio.png)

---

## PCA Loadings 比較

![PCA Loadings](/home/naoko/.gemini/antigravity-ide/brain/8093a0a3-716e-4847-be29-9af0e625b2d5/comparison_pca_loadings.png)

| アプローチ | PC1 寄与率 | PC2 寄与率 | PC1 が捉えるもの |
|---|---|---|---|
| L1-Normalized | 13.3% | 9.5% | ~510nm の変動（FAD?） |
| Difference (vs M0) | 13.3% | 9.5% | 同上 |
| Standard Scaler | 12.3% | 6.1% | 500-600nm vs 650-750nm のトレードオフ |
| 1st Derivative | 47.2% | 10.6% | ~420-500nm の傾き変化 |

> [!NOTE]
> Standard Scaler の PCA Loadings が最も興味深く、PC1 が短波長域（NAD(P)H）vs 長波長域（FAD以降）のトレードオフを捉えています。これは代謝レドックス状態の変動に対応する可能性が高いです。

---

## 結論と推奨

1. **論文用の表現型分離図**: **Approach A: Log₂-Ratio Spectrum** を推奨。最も明瞭に M0/M1/M2 が分離
2. **代謝勾配の連続的可視化**: **Approach C: Standard Scaler + レドックス比カラー** の組み合わせが有用
3. **定量的比較**: NMF レドックス比のグループ間統計検定（Mann-Whitney U 検定など）を追加するとさらに説得力が増す

---

## 出力ファイル一覧

結果ディレクトリ: `analysis/results/Experiment 2026!06!23 10!55/UMAP_v4/`

| ファイル | 内容 |
|---|---|
| `comparison_umap_grid.png` | 全7アプローチの UMAP 比較グリッド |
| `approachA_umap_logratio.png` | 🏆 Log₂-Ratio UMAP (最良) |
| `approachA_umap_diff.png` | 差分 UMAP |
| `approachB_umap_deriv1.png` | 1次微分 UMAP |
| `approachB_umap_deriv2.png` | 2次微分 UMAP |
| `approachC_umap_stdscaler.png` | Standard Scaler UMAP |
| `approachC_umap_redox_color.png` | Standard Scaler UMAP + レドックス比カラー |
| `approachD_umap_nmf.png` | NMF 特徴量 UMAP |
| `approachD_nmf_basis.png` | NMF 基底スペクトル |
| `approachD_redox_ratio.png` | レドックス比分布 |
| `comparison_pca_loadings.png` | PCA Loadings 4アプローチ比較 |
| `macrophage_v4_results.csv` | 全結果 CSV (全UMAP座標 + NMF係数) |
