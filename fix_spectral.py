import re

file_path = "src/unmix_spectral.py"
with open(file_path, "r") as f:
    content = f.read()

# 1. Fix fit()
fit_old = """            # Normalize X_neg so the model learns the shape (distribution of photons) rather than just intensity.
            # This is critical because the unmixing algorithm fits the intensity (c_af) dynamically,
            # so the predictor only needs to provide the accurate cell-specific shape.
            X_neg_norm = np.maximum(X_neg, 0)
            X_neg_norm = X_neg_norm / (np.sum(X_neg_norm, axis=1, keepdims=True) + 1e-9)
            
            # Predict normalized X_neg spectra (shape)
            self.af_predictor = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
            self.af_predictor.fit(scatter_neg_scaled, X_neg_norm)"""

fit_new = """            # Predict raw X_neg spectra (both shape and intensity)
            # We will use this prediction as a FIXED background during unmixing
            self.af_predictor = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
            self.af_predictor.fit(scatter_neg_scaled, X_neg)"""

content = content.replace(fit_old, fit_new)

# 2. Fix _unmix_ols_sequential
ols_old = """        if dynamic_AF:
            S_AF_tail = S_AF_pred[:, tail_mask]  # (N, T)
            X_tail = X[:, tail_mask]
            # denom_af = sum_t (S_AF_tail[i, t]^2)
            denom_af = np.sum(S_AF_tail * S_AF_tail, axis=1) + 1e-9
            c_af = np.sum(X_tail * S_AF_tail, axis=1) / denom_af  # (N,)
            
            residual = X - c_af[:, None] * S_AF_pred  # (N, M)
        else:"""

ols_new = """        if dynamic_AF:
            # S_AF_pred is the raw predicted AF spectrum (intensity + shape)
            # We fix AF completely based on FSC/SSC and only estimate stain from residual
            c_af = np.sum(S_AF_pred, axis=1)
            residual = X - S_AF_pred  # (N, M)
        else:"""

content = content.replace(ols_old, ols_new)

# 3. Fix _unmix_poisson_irls
irls_old = """        if dynamic_AF:
            S_AF_tail = S_AF_pred[:, tail_mask]
            denom_af_init = np.sum(S_AF_tail * S_AF_tail, axis=1) + 1e-9
            c_af = np.sum(X_tail * S_AF_tail, axis=1) / denom_af_init  # (N,)
            
            for _ in range(self.irls_iter):
                predicted_tail = np.maximum(c_af[:, None] * S_AF_tail, eps)  # (N, T)
                W = 1.0 / predicted_tail  # (N, T)
                numerator = np.sum(W * X_tail * S_AF_tail, axis=1)    # (N,)
                denominator = np.sum(W * S_AF_tail ** 2, axis=1) + 1e-9  # (N,)
                c_af = numerator / denominator

            # まず残差を計算
            residual = X - c_af[:, None] * S_AF_pred  # (N, M)
        else:"""

irls_new = """        if dynamic_AF:
            c_af = np.sum(S_AF_pred, axis=1)
            residual = X - S_AF_pred
        else:"""

content = content.replace(irls_old, irls_new)

with open(file_path, "w") as f:
    f.write(content)

print("Simple replacements done. Now for the complex ones.")
