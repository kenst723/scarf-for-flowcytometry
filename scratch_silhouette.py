import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
import glob
import os
from sklearn.preprocessing import StandardScaler
from scipy.signal import savgol_filter

def calculate_mixing_score():
    results_base = "/home/naoko/新規フォルダ/scarf-for-flowcytometry/analysis/results/Experiment 2026!06!02 12!39"
    neg_csv = glob.glob(f"{results_base}/Negative_*/*_wavelength.csv")[0]
    stain_csv = glob.glob(f"{results_base}/Calcein_C02/*_wavelength.csv")[0]
    
    df_neg = pd.read_csv(neg_csv)
    df_stain = pd.read_csv(stain_csv)
    
    X_neg = df_neg.filter(regex='^[A-Za-z0-9]+-[A-Za-z0-9]+-[A-Za-z0-9]+').values
    X_unmixed_af = df_stain['Unmixed_AF'].values
    
    # Needs some reconstruction. 
    # Since I don't have the slope and S_AF right here, I'll just use the already generated MMD data.
    pass

calculate_mixing_score()
