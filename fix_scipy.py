import re

file_path = "src/unmix_spectral.py"
with open(file_path, "r") as f:
    content = f.read()

scipy_old = """        def optimize_single_cell(i, r):
            if dynamic_AF:
                # Shape is normalized, we need to estimate c_af and c_stain
                S_AF_i = S_AF_pred[i]
                M_i = np.column_stack((S_AF_i, self.S_Stain))
            else:
                M_i = M_static
            
            try:
                alpha_0, _, _, _ = np.linalg.lstsq(M_i, r, rcond=None)
            except np.linalg.LinAlgError:
                alpha_0 = np.zeros(2)
                intensity_scale = np.maximum(r.sum(), 0) / np.maximum(M_i.sum(), 1.0)
                alpha_0[:] = intensity_scale
                
            alpha_0 = np.clip(alpha_0, 1e-3, None)

            def objective(alpha):
                r_safe = np.maximum(r, 0) + epsilon
                M_alpha = np.maximum(M_i @ alpha, 0) + epsilon
                deviance_term = np.sum(-r_safe * np.log(M_alpha) + M_alpha)
                return 2.0 * deviance_term

            res = minimize(objective, alpha_0, method='L-BFGS-B', bounds=[(0, None), (0, None)])
            return res.x"""

scipy_new = """        def optimize_single_cell(i, r):
            if dynamic_AF:
                S_AF_i = S_AF_pred[i]
                r_residual = r - S_AF_i
                denom = np.dot(self.S_Stain[self._peak_mask], self.S_Stain[self._peak_mask]) + 1e-9
                c_stain_init = np.clip(np.sum(r_residual[self._peak_mask] * self.S_Stain[self._peak_mask]) / denom, 1e-3, None)
                alpha_0 = np.array([c_stain_init])
                
                def objective(alpha):
                    r_safe = np.maximum(r, 0) + epsilon
                    M_alpha = np.maximum(S_AF_i + alpha[0] * self.S_Stain, 0) + epsilon
                    deviance_term = np.sum(-r_safe * np.log(M_alpha) + M_alpha)
                    return 2.0 * deviance_term
                    
                res = minimize(objective, alpha_0, method='L-BFGS-B', bounds=[(0, None)])
                return np.array([np.sum(S_AF_i), res.x[0]])
            else:
                M_i = M_static
                try:
                    alpha_0, _, _, _ = np.linalg.lstsq(M_i, r, rcond=None)
                except np.linalg.LinAlgError:
                    alpha_0 = np.zeros(2)
                    intensity_scale = np.maximum(r.sum(), 0) / np.maximum(M_i.sum(), 1.0)
                    alpha_0[:] = intensity_scale
                    
                alpha_0 = np.clip(alpha_0, 1e-3, None)
    
                def objective(alpha):
                    r_safe = np.maximum(r, 0) + epsilon
                    M_alpha = np.maximum(M_i @ alpha, 0) + epsilon
                    deviance_term = np.sum(-r_safe * np.log(M_alpha) + M_alpha)
                    return 2.0 * deviance_term
    
                res = minimize(objective, alpha_0, method='L-BFGS-B', bounds=[(0, None), (0, None)])
                return res.x"""

content = content.replace(scipy_old, scipy_new)

with open(file_path, "w") as f:
    f.write(content)

print("Scipy replacements done.")
