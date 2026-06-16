import re

file_path = "src/unmix_spectral.py"
with open(file_path, "r") as f:
    content = f.read()

# Replace the dispatch in predict_batch
content = content.replace("return self._unmix_ols_sequential(X, scatter_val=scatter_val)", "return self._unmix_ols_nnls(X, scatter_val=scatter_val)")

# Now extract the broken block from `def _unmix_ols_sequential` up to `def _unmix_poisson_irls`
start_marker = "    def _unmix_ols_sequential(self, X, scatter_val=None):"
end_marker = "    def _unmix_poisson_irls(self, X, scatter_val=None):"

start_idx = content.find(start_marker)
end_idx = content.find(end_marker)

new_block = """    def _unmix_ols_nnls(self, X, scatter_val=None):
        \"\"\"非負制約付き最小二乗法 (NNLS) によるアンミキシング.
        全波長を均等に評価(OLS)しつつ、マイナスの値を厳格に禁止する.
        \"\"\"
        from scipy.optimize import nnls
        from joblib import Parallel, delayed
        import numpy as np
        
        # 参照スペクトル行列を作成 (M: [73, 2])
        M = np.column_stack([self.S_AF, self.S_Stain])
        
        # 全細胞(N個)に対して個別にNNLSを適用 (並列処理で高速化)
        def fit_cell(y):
            c, _ = nnls(M, y)
            return c
            
        # n_jobs=-1 でCPUの全コアを使って一気に計算
        C = Parallel(n_jobs=-1)(delayed(fit_cell)(y) for y in X)
        return np.array(C)

"""

content = content[:start_idx] + new_block + content[end_idx:]

with open(file_path, "w") as f:
    f.write(content)

print("Fixed NNLS syntax!")
