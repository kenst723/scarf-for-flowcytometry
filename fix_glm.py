import re

file_path = "src/unmix_spectral.py"
with open(file_path, "r") as f:
    content = f.read()

# 1. Fix S_AF_pred normalization in _unmix_poisson_glm_torch
torch_norm_old = """                # Normalize each cell's predicted AF spectrum
                S_AF_pred = np.maximum(S_AF_pred, 0)
                sums = np.sum(S_AF_pred, axis=1, keepdims=True) + 1e-9
                S_AF_pred = S_AF_pred / sums
                dynamic_AF = True"""

torch_norm_new = """                # Do NOT normalize. We want the exact raw predicted intensity & shape
                S_AF_pred = np.maximum(S_AF_pred, 0)
                dynamic_AF = True"""

content = content.replace(torch_norm_old, torch_norm_new)

# 2. Fix alpha_init and M_batch_t in _unmix_poisson_glm_torch
torch_m_old = """            # Prepare M matrix for this batch
            if dynamic_AF:
                # Shape of M_batch_np: (batch_size, 2, 73)
                batch_S_AF = S_AF_pred[i:i+batch_size]
                batch_S_Stain = np.tile(self.S_Stain, (len(batch_S_AF), 1))
                M_batch_np = np.stack((batch_S_AF, batch_S_Stain), axis=1)
                M_batch_t = torch.tensor(M_batch_np, dtype=torch.float64, device=device)
                
                # numpy lstsq expects (N, M) @ alpha = X. Not easily vectorizable for 3D M.
                # Use static M for initialization to avoid looping lstsq over thousands of cells
                M_init_np = M_np_static
            else:
                M_init_np = M_np_static
                M_batch_t = M_t_static
            
            # 初期値の決定: numpyのlstsqで近似 (SVDの収束エラー回避)
            try:
                alpha_init_np, _, _, _ = np.linalg.lstsq(M_init_np, X_batch_np.T, rcond=None)
                alpha_init_np = alpha_init_np.T
            except np.linalg.LinAlgError:
                # SVD convergence error fallback
                alpha_init_np = np.zeros((X_batch_np.shape[0], M_init_np.shape[1]))
                intensity_scale = np.maximum(X_batch_np.sum(axis=1), 0) / np.maximum(M_init_np.sum(), 1.0)
                for j in range(M_init_np.shape[1]):
                    alpha_init_np[:, j] = intensity_scale
                
            alpha_init_np = np.clip(alpha_init_np, 1e-3, None)
            alpha_init = torch.tensor(alpha_init_np, dtype=torch.float64, device=device)"""

torch_m_new = """            if dynamic_AF:
                batch_S_AF_pred = torch.tensor(S_AF_pred[i:i+batch_size], dtype=torch.float64, device=device)
                S_Stain_t = torch.tensor(self.S_Stain, dtype=torch.float64, device=device)
                
                # We fix AF completely. We only fit c_stain (alpha has 1 dimension)
                # Initial estimate for c_stain
                R_np = X_batch_np - S_AF_pred[i:i+batch_size]
                S_Stain_peak = self.S_Stain[self._peak_mask]
                R_peak = R_np[:, self._peak_mask]
                denom = np.dot(S_Stain_peak, S_Stain_peak) + 1e-9
                c_stain_init = R_peak @ S_Stain_peak / denom
                alpha_init_np = np.clip(c_stain_init, 1e-3, None)[:, None] # (batch, 1)
                alpha_init = torch.tensor(alpha_init_np, dtype=torch.float64, device=device)
            else:
                M_init_np = M_np_static
                M_batch_t = M_t_static
                
                # 初期値の決定: numpyのlstsqで近似 (SVDの収束エラー回避)
                try:
                    alpha_init_np, _, _, _ = np.linalg.lstsq(M_init_np, X_batch_np.T, rcond=None)
                    alpha_init_np = alpha_init_np.T
                except np.linalg.LinAlgError:
                    # SVD convergence error fallback
                    alpha_init_np = np.zeros((X_batch_np.shape[0], M_init_np.shape[1]))
                    intensity_scale = np.maximum(X_batch_np.sum(axis=1), 0) / np.maximum(M_init_np.sum(), 1.0)
                    for j in range(M_init_np.shape[1]):
                        alpha_init_np[:, j] = intensity_scale
                    
                alpha_init_np = np.clip(alpha_init_np, 1e-3, None)
                alpha_init = torch.tensor(alpha_init_np, dtype=torch.float64, device=device)"""

content = content.replace(torch_m_old, torch_m_new)

# 3. Fix M_alpha in loop
torch_alpha_old = """                if dynamic_AF:
                    # alpha shape: (batch, 2). Reshape to (batch, 1, 2)
                    alpha_unsqueeze = alpha.unsqueeze(1)
                    # M_batch_t shape: (batch, 2, 73)
                    # bmm( (batch, 1, 2), (batch, 2, 73) ) -> (batch, 1, 73)
                    M_alpha = torch.bmm(alpha_unsqueeze, M_batch_t).squeeze(1)
                else:
                    # M_alpha = alpha @ M.T
                    M_alpha = torch.matmul(alpha, M_batch_t.T)"""

torch_alpha_new = """                if dynamic_AF:
                    # alpha shape: (batch, 1)
                    # M_alpha = batch_S_AF_pred + alpha * S_Stain
                    M_alpha = batch_S_AF_pred + alpha * S_Stain_t
                else:
                    # M_alpha = alpha @ M.T
                    M_alpha = torch.matmul(alpha, M_batch_t.T)"""

content = content.replace(torch_alpha_old, torch_alpha_new)

# 4. Fix output of torch method
torch_out_old = """            alpha_batch_final = torch.nn.functional.softplus(w).detach().cpu().numpy()
            alpha_final_list.append(alpha_batch_final)"""

torch_out_new = """            if dynamic_AF:
                alpha_stain_final = torch.nn.functional.softplus(w).detach().cpu().numpy() # (batch, 1)
                c_af_final = np.sum(S_AF_pred[i:i+batch_size], axis=1, keepdims=True) # (batch, 1)
                alpha_batch_final = np.hstack([c_af_final, alpha_stain_final]) # (batch, 2)
            else:
                alpha_batch_final = torch.nn.functional.softplus(w).detach().cpu().numpy()
            alpha_final_list.append(alpha_batch_final)"""

content = content.replace(torch_out_old, torch_out_new)

with open(file_path, "w") as f:
    f.write(content)

print("Torch replacements done.")
