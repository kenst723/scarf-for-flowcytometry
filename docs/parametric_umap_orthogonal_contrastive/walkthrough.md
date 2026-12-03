# Walkthrough: 直交化＋Contrastive 付き Parametric UMAP

## 作成したもの
[run_macrophage_param_umap.py](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/run_macrophage_param_umap.py)（新規作成。v3 は変更していません）

| 要素 | 実装 |
|---|---|
| 1. 前処理レイヤー | `PhysicsInformedTransform`: x_raw → (log r, v, log SSC, log FSC)。グラフ用・L_corr 用の特徴量も出力 |
| 2. エンコーダー | `ParametricUMAPEncoder`: 前処理レイヤー＋MLP（LayerNorm＋SiLU） |
| 3. 損失関数 | `OrthoContrastiveUMAPLoss`: `umap_loss` / `phenotype_loss` / `corr_loss`（数式の意図をコメントで説明） |
| 4. 学習ループ | `train_model`: エッジバッチ（L_UMAP）とセルバッチ（L_phenotype、L_corr）を同時に最適化 |

出力先は `analysis/results/<実験>/ParamUMAP/a{α}_b{β}/` です。
図（ラベル別・log r/SSC/FSC の色付け・損失曲線）、`metrics.json`、`embedding.csv`、`encoder.pt` を出力します。

## 検証結果

### 1. 合成データ（`--smoke-test`, 20 エポック）
強度だけが異なる 3 クラス（形態との相関あり）で、想定どおりに動作しました。

- test: kNN の balanced accuracy 0.96、シルエット係数 0.78、Σ相関² **0.002**（学習開始時は 0.57）

![合成データの埋め込み](/home/naoko/.gemini/antigravity-ide/brain/789646c3-02cf-420c-ba51-308f911cf19f/smoke_embedding_labels.png)

### 2. 実データ（`Experiment 2026!06!23 10!55`, 30 エポック）
- ゲーティング後の細胞数: 8,670（M0 2,492 / M1 3,655 / M2 2,523）
- **波長数は 30**（617–651nm を除外したため。入力は 32 次元）
- 交絡チェック: corr(log r, log SSC)=+0.66、corr(log r, log FSC)=+0.60
- test: kNN の balanced accuracy 0.92、シルエット係数 0.69、**Σ相関² 1.09（下がらずに約 1.1 で止まった）**
  - Z2 と log SSC の相関が 0.81、Z2 と log FSC の相関が 0.66 残っている

````carousel
![実データ: 表現型の色分け](/home/naoko/.gemini/antigravity-ide/brain/789646c3-02cf-420c-ba51-308f911cf19f/real_embedding_labels.png)
<!-- slide -->
![実データ: log r / SSC / FSC で色付け](/home/naoko/.gemini/antigravity-ide/brain/789646c3-02cf-420c-ba51-308f911cf19f/real_embedding_scalars.png)
````

> [!WARNING]
> **L_corr と L_phenotype が両立できていません。**
> M1 クラスター（Z2≈4）は SSC がはっきり高く（右の図で黄色）、
> **表現型ラベルそのものが SSC と交絡しています**。
> 全細胞で Z と SSC の相関を 0 にすると M1 を分離できないため、
> 2 つの損失が綱引きになり、L_corr が約 1.1 で止まりました。
> これは計画の (B) で懸念していた状況が、r だけでなくラベルにも及んでいるケースです。

> [!NOTE]
> 1 エポックの更新回数は ⌊6936/1024⌋ = 6 ステップで、30 エポックでも合計 180 ステップと少なめです。
> 損失はほぼ横ばいなので、上記の結果の主な原因は学習不足ではなく損失どうしの競合と考えられますが、
> 本番ではエポック数を増やすか `--steps-per-epoch` を指定することを推奨します。

## 未決事項（ユーザーの判断が必要）
L_corr の定義を次のどれにするか:
1. 今の定義のまま（全体の相関）で β を調整する
2. **クラス内相関**にする: 各表現型の中でだけ Z と SSC/FSC の相関を 0 にする
   （表現型の間の形態の差は許し、表現型の中の形態のばらつきだけを忘れさせる）
3. 形態を、表現型と無関係な成分だけにする（SSC/FSC からラベルの効果を回帰で除いた残差を使う）

→ **ユーザーの判断: 2（表現型ごとの相関）を採用し、CLI で切り替えられるようにする**

---

## 追加変更: L_corr を表現型ごとの相関に変更

- `--corr-mode within_class`（既定）/ `global`（従来の全体相関）を追加
- `within_class`: $\mathcal{L}_{corr} = \sum_c \frac{n_c}{N} \sum_{kl} (C^{(c)}_{kl})^2$
  - 共分散を「クラス内の項」と「クラス間の項」に分けたうち、クラス内の項だけを罰する
  - バッチ内の細胞数が 16 未満のクラスは除外（相関の推定が不安定なため）
- 評価にクラス内の Σ相関²（全体とクラス別）を追加
- 出力フォルダ名: `a{α}_b{β}_{corr_mode}`

## 比較実験（実データ、100 エポック × 50 ステップ = 5,000 回更新、test で評価）

| 条件 | kNN 正解率（クラス平均） | シルエット係数 | **クラス内** Σ相関² | 全体 Σ相関² |
|---|---|---|---|---|
| **within_class（α=β=1）** | **0.923** | **0.701** | **0.035** | 2.21 |
| global（α=β=1） | 0.920 | 0.701 | 0.911 | 1.03 |
| α=β=0（素の Parametric UMAP） | 0.657 | 0.160 | 0.444 | 1.56 |

- **within_class**: 表現型の分離（kNN、シルエット係数）は global と同じ水準。
  そのうえで、表現型の中の形態との相関は 0.44（素の UMAP）→ **0.035** まで下がった。
  全体の相関が大きいのは、表現型の間の形態の差（M1 は SSC が高い）を残す設計どおりの結果
- **global**: 全体の相関を消しきれず（1.03）、表現型の中の相関はむしろ素の UMAP より大きい（0.91）
- **α=β=0**: 前処理だけでは、強度のグラデーションの中に表現型が混ざる（課題のとおり）

````carousel
![within_class: 表現型の色分け](/home/naoko/.gemini/antigravity-ide/brain/789646c3-02cf-420c-ba51-308f911cf19f/wc_labels.png)
<!-- slide -->
![within_class: log r / SSC / FSC で色付け](/home/naoko/.gemini/antigravity-ide/brain/789646c3-02cf-420c-ba51-308f911cf19f/wc_scalars.png)
<!-- slide -->
![global: 表現型の色分け](/home/naoko/.gemini/antigravity-ide/brain/789646c3-02cf-420c-ba51-308f911cf19f/global_labels.png)
<!-- slide -->
![α=β=0: 表現型の色分け](/home/naoko/.gemini/antigravity-ide/brain/789646c3-02cf-420c-ba51-308f911cf19f/a0b0_labels.png)
````

> [!NOTE]
> within_class では、M1 ははっきり分かれますが、M0 と M2 の間には細胞が連続する「橋」が残ります。
> 強度の分布が実際に重なっている細胞だと考えられます。

> [!WARNING]
> 細胞単位の分割なので、各表現型は同じウェル（各 2 ウェル）から train と test の両方に入っています。
> そのため、test での分離には「ウェルごとの測定差（バッチ効果）」も含まれている可能性があります。
> 生物学的な汎化を主張するには、ウェル単位の分割や別の日の実験での検証が必要です。

## 実行例
```bash
# 推奨設定
venv/bin/python analysis/run_macrophage_param_umap.py \
  --experiment 'Experiment 2026!06!23 10!55' --rack '24 Tube Rack (5mL) - 1' \
  --epochs 100 --steps-per-epoch 50
# 比較用: --corr-mode global / --alpha 0 --beta 0
```

