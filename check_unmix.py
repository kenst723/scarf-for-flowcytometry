import pandas as pd
import numpy as np
import glob

# Load Negative result
neg_file = glob.glob('analysis/results/Experiment 2026!06!02 12!39/Negative_A02/*wavelength.csv')[0]
df_neg = pd.read_csv(neg_file)

# Load Calcein result
stain_file = glob.glob('analysis/results/Experiment 2026!06!02 12!39/Calcein_C02/*wavelength.csv')[0]
df_stain = pd.read_csv(stain_file)

# The unmixed column is likely 'Calcein' or similar. 
# Let's find the unmixed intensity column.
columns = df_neg.columns
unmix_col = [c for c in columns if 'Unmixed' in c or 'Calcein' in c or 'intensity' in c.lower()]

print("Columns:", columns)

if 'Unmixed_Calcein' in columns:
    c_neg = df_neg['Unmixed_Calcein'].values
    c_stain = df_stain['Unmixed_Calcein'].values
    print(f"Negative cells: mean={c_neg.mean():.2f}, std={c_neg.std():.2f}, max={c_neg.max():.2f}")
    print(f"Stained cells: mean={c_stain.mean():.2f}, std={c_stain.std():.2f}, max={c_stain.max():.2f}")
else:
    print("Could not find unmixed column.")
