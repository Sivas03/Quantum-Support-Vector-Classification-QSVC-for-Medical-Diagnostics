# file: prepare_for_qsvc.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

print("=" * 70)
print("Preparing MIMIC-III data for QSVC (FINAL)")
print("=" * 70)

# -------------------------------------------------
# PATH CONFIG
# -------------------------------------------------
DATA_PATH = r"E:\QSVC\data\processed\mimic_heart_disease_raw.csv"
OUTPUT_PATH = r"E:\QSVC\data\processed\mimic_qsvc_ready.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Input file not found: {DATA_PATH}")

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
df = pd.read_csv(DATA_PATH)

print(f"\nLoaded dataset: {df.shape}")

# -------------------------------------------------
# SELECT FEATURES (FINAL)
# -------------------------------------------------
selected_features = [
    "TROPONIN",
    "LOS_DAYS",
    "HEART_RATE",
    "CREATININE",
    "AGE",
    "EMERGENCY_ADMIT"
]

print("\nSelected Features:")
for f in selected_features:
    print(f"  - {f}")

# -------------------------------------------------
# ENSURE FEATURES EXIST
# -------------------------------------------------
for col in selected_features:
    if col not in df.columns:
        print(f"⚠ WARNING: {col} not found → filling with NaN")
        df[col] = np.nan

# -------------------------------------------------
# BUILD FEATURE MATRIX
# -------------------------------------------------
X = df[selected_features].copy()
y = df["MORTALITY_30DAY"].copy()

# Convert to numeric
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

print("\nFeature completeness BEFORE imputation:")
for col in X.columns:
    print(f"  {col:<15} {X[col].notna().mean():.2%}")

# -------------------------------------------------
# HANDLE MISSING VALUES (MEDIAN IMPUTATION)
# -------------------------------------------------
print("\nHandling missing values...")

medians = X.median()
medians = medians.fillna(0)

X = X.fillna(medians)
X = X.fillna(0)

# -------------------------------------------------
# SCALE FEATURES
# -------------------------------------------------
print("Scaling features...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------------------------
# FINAL DATASET
# -------------------------------------------------
df_final = pd.DataFrame(X_scaled, columns=selected_features)
df_final["MORTALITY_30DAY"] = y.values

print(f"\nFinal dataset shape: {df_final.shape}")

print("\nTarget distribution:")
print(y.value_counts())

# -------------------------------------------------
# SAVE OUTPUT
# -------------------------------------------------
df_final.to_csv(OUTPUT_PATH, index=False)

print(f"\n✓ Saved successfully: {OUTPUT_PATH}")

print("\n" + "=" * 70)
print("QSVC dataset ready!")
print("=" * 70)