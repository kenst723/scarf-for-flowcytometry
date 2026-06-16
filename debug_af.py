import sys
import os
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.unmix_factory import get_unmixer
from src.unmix_spectral import get_spectral_features, get_scatter_features

neg_csv = "analysis/results/Experiment 2026!06!02 12!39/Negative_A02/A02 Well - A02_20260611_163341_wavelength.csv"
stain_csv = "analysis/results/Experiment 2026!06!02 12!39/Calcein_C02/C02 Well - C02_20260611_163346_wavelength.csv"

df_neg = pd.read_csv(neg_csv)
df_stain = pd.read_csv(stain_csv)

wl_features = get_spectral_features(df_neg)
scat_features = get_scatter_features(df_neg)

X_neg = df_neg[wl_features].values
X_stain = df_stain[wl_features].values
scatter_neg = df_neg[scat_features].values
scatter_stain = df_stain[scat_features].values

unmixer = get_unmixer('poisson_glm', X_neg, X_stain, scatter_neg=scatter_neg)

scatter_scaled = unmixer.scatter_scaler.transform(scatter_stain)
S_AF_pred = unmixer.af_predictor.predict(scatter_scaled)
S_AF_pred = np.maximum(S_AF_pred, 0)
S_AF_pred = S_AF_pred / (np.sum(S_AF_pred, axis=1, keepdims=True) + 1e-9)

print("Global S_AF shape:", unmixer.S_AF.shape)
print("S_AF_pred shape:", S_AF_pred.shape)

# Measure distance between global S_AF and predicted S_AF
diffs = np.linalg.norm(S_AF_pred - unmixer.S_AF[None, :], axis=1)
print(f"Mean norm diff between global S_AF and predicted S_AF: {diffs.mean():.6f}")
print(f"Max norm diff: {diffs.max():.6f}")
print(f"Min norm diff: {diffs.min():.6f}")

C_static = unmixer._unmix_poisson_glm(X_stain)
C_dynamic = unmixer._unmix_poisson_glm(X_stain, scatter_val=scatter_stain)

diff_c = np.linalg.norm(C_static - C_dynamic, axis=1)
print(f"Mean norm diff between static and dynamic C: {diff_c.mean():.6f}")
print(f"Max norm diff: {diff_c.max():.6f}")

