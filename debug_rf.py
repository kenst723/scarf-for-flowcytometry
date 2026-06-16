import sys
import os
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.unmix_factory import get_unmixer
from src.unmix_spectral import get_spectral_features, get_scatter_features

neg_csv = "analysis/results/Experiment 2026!06!02 12!39/Negative_A02/A02 Well - A02_20260611_163341_wavelength.csv"

df_neg = pd.read_csv(neg_csv)
wl_features = get_spectral_features(df_neg)
scat_features = get_scatter_features(df_neg)

X_neg = df_neg[wl_features].values
scatter_neg = df_neg[scat_features].values

X_neg_norm = np.maximum(X_neg, 0)
X_neg_norm = X_neg_norm / (np.sum(X_neg_norm, axis=1, keepdims=True) + 1e-9)

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scatter = scaler.fit_transform(scatter_neg)
rf = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
rf.fit(X_scatter, X_neg_norm)
score = rf.score(X_scatter, X_neg_norm)
print("RF R^2 score on normalized shape:", score)

rf2 = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
rf2.fit(X_scatter, X_neg)
score2 = rf2.score(X_scatter, X_neg)
print("RF R^2 score on raw intensity:", score2)
