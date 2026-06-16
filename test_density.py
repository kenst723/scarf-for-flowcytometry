import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

csv_path = "analysis/results/Experiment 2026!06!02 12!39/Calcein_C02/C02 Well - C02_20260611_164002_wavelength.csv"
df = pd.read_csv(csv_path)

wl_features = [c for c in df.columns if 'Area' in c and 'nm' in c]
X_stain = df[wl_features].values
total_intensity = np.sum(X_stain, axis=1)

# Current method: top 5%
threshold_95 = np.percentile(total_intensity, 95)
print(f"Top 5% threshold: {threshold_95:.1f}")

# Density peak method
kde = gaussian_kde(total_intensity)
x_eval = np.linspace(np.min(total_intensity), np.max(total_intensity), 1000)
y_kde = kde(x_eval)
mode_val = x_eval[np.argmax(y_kde)]
print(f"Density peak (mode): {mode_val:.1f}")

# Cells within +/- 20% of mode
lower = mode_val * 0.8
upper = mode_val * 1.2
mask = (total_intensity >= lower) & (total_intensity <= upper)
print(f"Cells around mode: {np.sum(mask)} ({np.sum(mask)/len(total_intensity)*100:.1f}%)")

# Alternatively, percentiles: 50th to 90th
p50 = np.percentile(total_intensity, 50)
p90 = np.percentile(total_intensity, 90)
mask_perc = (total_intensity >= p50) & (total_intensity <= p90)
print(f"Cells between 50th-90th percentile: {np.sum(mask_perc)} ({np.sum(mask_perc)/len(total_intensity)*100:.1f}%)")
