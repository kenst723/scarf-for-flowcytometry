# 実装計画: 直交化＋Contrastive 付き Parametric UMAP

## 目的
J774A1 の自家蛍光スペクトル＋SSC/FSC から、
**形態情報に支配されず、強度の違いで表現型が分かれる** 2D 埋め込みを作る。

## 確定した仕様（Q&A の回答）

| 項目 | 決定内容 |
|---|---|
| kNN グラフの特徴量 | (log r, v) のスペクトル由来の特徴量のみ |
| エンコーダー入力 | X_trans = (log r, v, log SSC, log FSC) |
| L_corr | Z と (SSC, FSC) のピアソン相関の 2 乗和 |
| L_phenotype | Hadsell 型のペアマージン損失 |
| データ分割 | 細胞単位、層化 8:2（前処理の fit は train のみ） |
| 前処理 | 負値→0、r・SSC・FSC は log1p＋標準化、v はそのまま |
| 置き場所 | 新規 `analysis/run_macrophage_param_umap.py` |

---

## 変更内容

### [NEW] `analysis/run_macrophage_param_umap.py`

#### 1. データ読み込み・ゲーティング
- v3 の [load_and_merge](file:///home/naoko/bn23239/scarf-for-flowcytometry/analysis/run_macrophage_umap_v3.py#L120-L201) を import して再利用
- ゲーティング（シングレット IQR → GMM のマハラノビス距離 < 0.5）は
  v3 にインライン実装されているため、同じロジックを関数 `gate_cells()` として移植（描画は省略）
- 617–651nm の列を除外し、`Area_*nm` 列の数から波長数を自動で決める
- `SSC - Area`, `FSC - Area` を使う

> [!NOTE]
> v3 の `load_and_merge` は、ペアが見つからないときに 2 値を返すため、
> 3 値で受け取ると例外になります。v3 は変更せず、呼び出し側で事前にチェックします。

#### 2. `PhysicsInformedTransform(nn.Module)` — 前処理レイヤー
- `fit(X_raw_train)`: log r・log SSC・log FSC の平均と標準偏差を buffer に保存
- `forward(x_raw)` → `X_trans = (log r_z, v, log SSC_z, log FSC_z)`
- `graph_features(x_raw)` → `(log r_z, w·v)`（kNN グラフ用）
- `morph_features(x_raw)` → `(log SSC_z, log FSC_z)`（L_corr 用）
- `nn.Module` にしておくと、学習後に「生の 34 次元 → Z」を 1 つのモデルで推論できます

#### 3. `ParametricUMAPEncoder(nn.Module)`
- MLP: `in → 256 → 256 → 128 → 2`（LayerNorm＋SiLU）
- 前処理レイヤーを内包し、`forward(x_raw)` で Z を返す

#### 4. UMAP グラフの構築
- `umap.umap_.fuzzy_simplicial_set` で、train のグラフ特徴量からファジィ単体集合 P を作る
- `find_ab_params(spread, min_dist)` で、低次元側のカーネル $q = (1 + a d^{2b})^{-1}$ の a, b を求める

#### 5. `OrthoContrastiveUMAPLoss(nn.Module)` — 3 項の損失
- **L_UMAP**: エッジを重み $p_{ij}$ に比例してサンプリング（正例）し、
  tail をシャッフルして負例を作る（negative_sample_rate=5）。
  損失は $-\log q_{ij}$（正例）と $-\log(1-q_{ij})$（負例）の交差エントロピー。
  umap-learn の ParametricUMAP と同じ定式化
- **L_phenotype**: セルバッチ内の全ペアについて、同じクラスなら $d^2$、
  異なるクラスなら $\max(0, m-d)^2$。
  正例ペアと負例ペアは**別々に平均してから足す**（ペア数の偏りを抑えるため）
- **L_corr**: バッチ内で Z の各次元と SSC/FSC の相関行列 $C \in \mathbb{R}^{2\times2}$ を計算し、
  $\sum C_{kl}^2$ を損失にする
- 各項を個別に返して記録する

#### 6. 学習ループ
- 1 ステップ = セルバッチ（1024 細胞、L_phenotype と L_corr 用）＋ エッジバッチ（4096 本、L_UMAP 用）
- AdamW、エポック数・α・β・margin などは CLI 引数にする
- 損失の各項の推移を記録する

#### 7. 評価・出力（`analysis/results/<実験>/ParamUMAP/`）
- train / test の埋め込みを表現型で色分けした図
- 埋め込みを log r・SSC・FSC で色付けした図（直交化の確認用）
- 損失曲線
- test の定量評価: |Pearson(Z, SSC/FSC)|、kNN 分類精度、シルエット係数
- `--alpha 0 --beta 0` で素の Parametric UMAP（アブレーション）を実行できる
- 埋め込み CSV とモデルの重み（`.pt`）

### [NEW] `docs/parametric_umap_orthogonal_contrastive/`
- `task.md` / `implementation_plan.md` / `walkthrough.md`

---

## ⚠ 実装前に確認したい点

> [!IMPORTANT]
> **(A) kNN グラフでの v のスケール**
> v は和が 1 なので、各成分は約 1/32 ≈ 0.03 と非常に小さくなります。
> 標準化済みの log r（標準偏差 1）とそのまま並べると、
> グラフの距離はほぼ r だけで決まり、波形の情報が消えます。
> 案: グラフ用には v ブロックに重み w を掛け、
> **v ブロックの総分散 = log r の分散** となるよう w を自動で決める（`--graph-v-weight` で上書き可）。
> X_trans（エンコーダー入力）の v はご指示どおりそのままにします。
> この方針でよいですか？

> [!WARNING]
> **(B) r と SSC/FSC の交絡**
> 大きな細胞ほど自家蛍光の総量 r も大きい傾向があるため、r と FSC/SSC はおそらく相関しています。
> その場合、L_corr で Z を SSC/FSC と直交させると、
> **表現型の手がかりである r の情報まで一緒に消える**おそれがあります（L_phenotype と綱引きになる）。
> 今回はご指定どおり実装し、学習前に corr(log r, SSC/FSC) をログに出して確認できるようにします。
> 相関が強い場合の対策（r を FSC/SSC に回帰した残差を使う、など）は、結果を見てから相談させてください。

> [!NOTE]
> **(C) デフォルトのハイパーパラメータ（案）**
> n_neighbors=30、min_dist=0.1、α=1.0、β=1.0、margin=5.0（埋め込み空間の距離の単位）、
> epochs=100、lr=1e-3。
> Hadsell の正例項 $d^2$ は同じクラスを 1 点に潰す力が強いため、
> UMAP のクラス内構造が見えにくくなる可能性があります。その場合は α を下げて調整してください。

## 検証計画
1. ダミーデータ（乱数）で、各損失の形状と逆伝播が通るかを確認するスモークテスト
2. 実データ（`Experiment 2026!06!23 10!55`）で少ないエポック数で実行し、出力図と評価指標を確認
3. α=β=0 との比較で、各損失項の効果を確認
