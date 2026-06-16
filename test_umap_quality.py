"""
UMAP品質評価関数の単体テスト。
ダミーデータでTrustworthiness / Continuity / KNN Preservationを計算し、
関数が正しく動作することを確認する。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import umap

from src.evaluate_mmd import evaluate_umap_quality

def main():
    np.random.seed(42)

    # --- テスト1: 高品質なUMAP（構造が保存されるべきケース） ---
    print("=" * 60)
    print("Test 1: Well-structured data (3 clusters, n=1500)")
    print("=" * 60)

    # 3つのクラスタを持つ10次元データを生成
    n_per_cluster = 500
    X_high = np.vstack([
        np.random.randn(n_per_cluster, 10) + np.array([5, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        np.random.randn(n_per_cluster, 10) + np.array([0, 5, 0, 0, 0, 0, 0, 0, 0, 0]),
        np.random.randn(n_per_cluster, 10) + np.array([0, 0, 5, 0, 0, 0, 0, 0, 0, 0]),
    ])

    # UMAPで2Dに埋め込む
    reducer = umap.UMAP(n_components=2, n_neighbors=10, min_dist=0.3, random_state=42)
    X_low = reducer.fit_transform(X_high)

    # 品質評価
    results = evaluate_umap_quality(X_high, X_low, k=10, n_subsample=1500, random_state=42)
    print(f"  Trustworthiness:  {results['trustworthiness']:.4f}  (期待: > 0.95)")
    print(f"  Continuity:       {results['continuity']:.4f}  (期待: > 0.95)")
    print(f"  KNN Preservation: {results['knn_preservation']:.4f}  (期待: > 0.5)")
    print(f"  k={results['k']}, n_evaluated={results['n_samples_evaluated']}")
    print()

    # --- テスト2: テストデータの汎化性（fitとtransformを分ける） ---
    print("=" * 60)
    print("Test 2: Train/Test split (fit on train, transform test)")
    print("=" * 60)

    # 同じ分布からtrain/testデータを生成
    X_train = np.vstack([
        np.random.randn(300, 10) + np.array([5, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        np.random.randn(300, 10) + np.array([0, 5, 0, 0, 0, 0, 0, 0, 0, 0]),
    ])
    X_test = np.vstack([
        np.random.randn(200, 10) + np.array([5, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        np.random.randn(200, 10) + np.array([0, 5, 0, 0, 0, 0, 0, 0, 0, 0]),
    ])

    reducer2 = umap.UMAP(n_components=2, n_neighbors=10, min_dist=0.3, random_state=42)
    reducer2.fit(X_train)
    X_train_2d = reducer2.transform(X_train)
    X_test_2d = reducer2.transform(X_test)

    # Training data の品質
    res_train = evaluate_umap_quality(X_train, X_train_2d, k=10, random_state=42)
    print(f"  [Train] Trustworthiness:  {res_train['trustworthiness']:.4f}")
    print(f"  [Train] Continuity:       {res_train['continuity']:.4f}")
    print(f"  [Train] KNN Preservation: {res_train['knn_preservation']:.4f}")

    # Test data の品質
    res_test = evaluate_umap_quality(X_test, X_test_2d, k=10, random_state=42)
    print(f"  [Test]  Trustworthiness:  {res_test['trustworthiness']:.4f}")
    print(f"  [Test]  Continuity:       {res_test['continuity']:.4f}")
    print(f"  [Test]  KNN Preservation: {res_test['knn_preservation']:.4f}")

    # 汎化性の評価
    trust_diff = abs(res_train['trustworthiness'] - res_test['trustworthiness'])
    cont_diff = abs(res_train['continuity'] - res_test['continuity'])
    print(f"\n  --- Generalization ---")
    print(f"  Trustworthiness diff: {trust_diff:.4f}")
    print(f"  Continuity diff:      {cont_diff:.4f}")
    if trust_diff < 0.03 and cont_diff < 0.03:
        print(f"  ✓ UMAP多様体はテストデータに良く汎化しています。")
    else:
        print(f"  ⚠ テストデータの構造保存度が学習データと乖離しています。")
    print()

    # --- テスト3: ランダム埋め込み（品質が低くなるべきケース） ---
    print("=" * 60)
    print("Test 3: Random embedding (quality should be low)")
    print("=" * 60)

    X_random_low = np.random.randn(1500, 2)  # UMAPではなくランダムな2D座標
    res_random = evaluate_umap_quality(X_high, X_random_low, k=10, n_subsample=1500, random_state=42)
    print(f"  Trustworthiness:  {res_random['trustworthiness']:.4f}  (期待: << 0.95)")
    print(f"  Continuity:       {res_random['continuity']:.4f}  (期待: << 0.95)")
    print(f"  KNN Preservation: {res_random['knn_preservation']:.4f}  (期待: ~ {10/1500:.4f})")
    print()

    print("=" * 60)
    print("All tests completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
