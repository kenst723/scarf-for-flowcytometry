import sys
import os
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.unmix_factory import get_unmixer
from src.unmix_spectral import get_spectral_features, get_scatter_features

neg_csv = "analysis/results/Experiment 2026!06!02 12!39/Negative_A02/A02 Well - A02_20260611_165941_wavelength.csv"
stain_csv = "analysis/results/Experiment 2026!06!02 12!39/Calcein_C02/C02 Well - C02_20260611_165944_wavelength.csv"

df_neg = pd.read_csv(neg_csv)
df_stain = pd.read_csv(stain_csv)

wl_features = get_spectral_features(df_neg)
scat_features = get_scatter_features(df_neg)

X_neg = df_neg[wl_features].values
X_stain = df_stain[wl_features].values
scatter_neg = df_neg[scat_features].values
scatter_stain = df_stain[scat_features].values

unmixer = get_unmixer('poisson_glm', X_neg, X_stain, scatter_neg=scatter_neg)

# 1. Static Unmixing
C_static = unmixer._unmix_poisson_glm(X_stain)

# 2. Dynamic Unmixing
C_dynamic = unmixer._unmix_poisson_glm(X_stain, scatter_val=scatter_stain)

diff = np.abs(C_static[:, 1] - C_dynamic[:, 1])
print(f"Mean C_stain diff: {diff.mean():.6f}")
print(f"Max C_stain diff: {diff.max():.6f}")

print("Static C_stain mean:", C_static[:, 1].mean())
print("Dynamic C_stain mean:", C_dynamic[:, 1].mean())

