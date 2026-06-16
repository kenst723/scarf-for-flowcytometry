import numpy as np
X_neg = np.random.rand(100, 73) * 1000
X_neg_norm = X_neg / (np.sum(X_neg, axis=1, keepdims=True) + 1e-9)
print(X_neg_norm.sum(axis=1)[:5])
