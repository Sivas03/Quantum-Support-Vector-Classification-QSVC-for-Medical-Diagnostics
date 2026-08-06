#!/usr/bin/env python3
"""
MIMIC-III AMI Cohort Extraction — admission-level, leak-free, overflow-safe

Fixes:
- AMI-only cohort: ICD-9 410–414
- Windows absolute path support
- Supports .csv and .csv.gz
- Safe age calculation (avoids int64 overflow)
- 30-day mortality label
- LOS_DAYS computed from ADMITTIME/DISCHTIME
- HADM_ID-based diagnosis/procedure counts
- Troponin, creatinine from LABEVENTS
- Heart rate from CHARTEVENTS
- No imputation or scaling here
- Saves raw cohort only for QSVC preprocessing
"""

import os
import pandas as pd
import numpy as np

# ----------------------------
# Configuration
# ----------------------------
MIMIC_DIR = r"E:\QSVC\data\mimic-iii-clinical-database-1.4"
OUTPUT_DIR = r"E:\QSVC\data\processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RAW_OUT_PATH = os.path.join(OUTPUT_DIR, "mimic_heart_disease_raw.csv")

print("=" * 72)
print("MIMIC-III AMI Cohort Extraction (admission-level, leak-free)")
print("=" * 72)


# ----------------------------
# Helpers
# ----------------------------
def load_table(name: str):
    """
    Load either <name>.csv.gz or <name>.csv from MIMIC_DIR.
    """
    path_gz = os.path.join(MIMIC_DIR, f"{name}.csv.gz")
    path_csv = os.path.join(MIMIC_DIR, f"{name}.csv")

    if os.path.exists(path_gz):
        print(f"  ✓ Loading {path_gz}")
        return pd.read_csv(path_gz, compression="gzip", low_memory=False)

    if os.path.exists(path_csv):
        print(f"  ✓ Loading {path_csv}")
        return pd.read_csv(path_csv, low_memory=False)

    print(f"  ✗ NOT FOUND: {path_gz} or {path_csv}")
    return None


def extract_first_24h_feature(events_path, item_ids, output_name):
    """
    Chunked extraction of the first value per HADM_ID within the first 24 hours after admission.
    """
    if not os.path.exists(events_path):
        return None

    chunks = []
    reader = pd.read_csv(
        events_path,
        compression="gzip",
        chunksize=1_000_000,
        usecols=["HADM_ID", "ITEMID", "VALUENUM", "CHARTTIME"],
        low_memory=False,
    )

    for chunk in reader:
        chunk["HADM_ID"] = pd.to_numeric(chunk["HADM_ID"], errors="coerce")
        chunk["ITEMID"] = pd.to_numeric(chunk["ITEMID"], errors="coerce")
        chunk["VALUENUM"] = pd.to_numeric(chunk["VALUENUM"], errors="coerce")
        chunk["CHARTTIME"] = pd.to_datetime(chunk["CHARTTIME"], errors="coerce")

        chunk = chunk[
            chunk["HADM_ID"].notna()
            & chunk["ITEMID"].notna()
            & chunk["VALUENUM"].notna()
            & chunk["CHARTTIME"].notna()
        ].copy()

        if chunk.empty:
            continue

        chunk["HADM_ID"] = chunk["HADM_ID"].astype(int)
        chunk["ITEMID"] = chunk["ITEMID"].astype(int)

        chunk = chunk[
            chunk["HADM_ID"].isin(relevant_hadm_ids)
            & chunk["ITEMID"].isin(item_ids)
        ]
        if chunk.empty:
            continue

        chunk["ADMITTIME"] = chunk["HADM_ID"].map(hadm_admit_map)
        chunk = chunk[chunk["ADMITTIME"].notna()].copy()
        if chunk.empty:
            continue

        chunk["HOURS_SINCE_ADMIT"] = (
            (chunk["CHARTTIME"] - chunk["ADMITTIME"]).dt.total_seconds() / 3600.0
        )

        chunk = chunk[
            (chunk["HOURS_SINCE_ADMIT"] >= 0)
            & (chunk["HOURS_SINCE_ADMIT"] <= 24)
        ]
        if chunk.empty:
            continue

        chunk = chunk.sort_values("CHARTTIME").drop_duplicates(
            subset=["HADM_ID", "ITEMID"], keep="first"
        )

        chunks.append(chunk[["HADM_ID", "ITEMID", "VALUENUM", "CHARTTIME"]])

    if not chunks:
        return None

    out = pd.concat(chunks, ignore_index=True)
    out = out.sort_values("CHARTTIME").drop_duplicates(
        subset=["HADM_ID", "ITEMID"], keep="first"
    )
    out = out.groupby("HADM_ID")["VALUENUM"].first().reset_index()
    out.rename(columns={"VALUENUM": output_name}, inplace=True)
    return out


# ----------------------------
# Step 1: Load core tables
# ----------------------------
print("\n[1/7] Loading MIMIC-III tables...")

patients = load_table("PATIENTS")
admissions = load_table("ADMISSIONS")
diagnoses = load_table("DIAGNOSES_ICD")
procedures = load_table("PROCEDURES_ICD")

if patients is None or admissions is None or diagnoses is None:
    raise FileNotFoundError("Core MIMIC tables missing. Check MIMIC_DIR path.")

print(f"  ✓ PATIENTS:      {patients.shape}")
print(f"  ✓ ADMISSIONS:    {admissions.shape}")
print(f"  ✓ DIAGNOSES_ICD: {diagnoses.shape}")
if procedures is not None:
    print(f"  ✓ PROCEDURES_ICD:{procedures.shape}")


# ----------------------------
# Step 2: Identify AMI admissions (ICD-9 410–414)
# ----------------------------
print("\n[2/7] Identifying AMI admissions (ICD-9 410–414)...")

AMI_CODES = {"410", "411", "412", "413", "414"}

diagnoses = diagnoses.copy()
diagnoses["ICD9_CODE"] = diagnoses["ICD9_CODE"].astype(str).str.strip()
diagnoses["ICD9_3"] = (
    diagnoses["ICD9_CODE"]
    .str.replace(r"\.0$", "", regex=True)
    .str.extract(r"(^\d{3})")[0]
)

ami_hadm_ids = (
    diagnoses.loc[diagnoses["ICD9_3"].isin(AMI_CODES), "HADM_ID"]
    .dropna()
    .astype(int)
    .unique()
)

print(f"  ✓ AMI admissions (HADM_ID): {len(ami_hadm_ids):,}")

ami_subtypes = {
    "410": "Acute myocardial infarction",
    "411": "Other acute/subacute ischemic heart disease",
    "412": "Old myocardial infarction",
    "413": "Angina pectoris",
    "414": "Chronic ischemic heart disease",
}

print("  AMI subtype breakdown (any diagnosis position):")
for code, desc in ami_subtypes.items():
    n = diagnoses.loc[diagnoses["ICD9_3"] == code, "HADM_ID"].nunique()
    print(f"    ICD-9 {code} ({desc}): {n:,} admissions")


# ----------------------------
# Step 3: Build admission-level cohort
# ----------------------------
print("\n[3/7] Preparing admissions and demographics...")

dataset = admissions[admissions["HADM_ID"].isin(ami_hadm_ids)].copy()

dataset["ADMITTIME"] = pd.to_datetime(dataset["ADMITTIME"], errors="coerce")
dataset["DISCHTIME"] = pd.to_datetime(dataset["DISCHTIME"], errors="coerce")

before = len(dataset)
dataset = dataset[dataset["ADMITTIME"].notna()].copy()
print(f"  ✓ Admissions with valid ADMITTIME: {len(dataset):,} (dropped {before - len(dataset):,})")

patients = patients.copy()
patients["DOB"] = pd.to_datetime(patients["DOB"], errors="coerce")
patients["DOD"] = pd.to_datetime(patients["DOD"], errors="coerce")

dataset = dataset.merge(
    patients[["SUBJECT_ID", "DOB", "GENDER", "DOD"]],
    on="SUBJECT_ID",
    how="left",
)

dataset["HADM_ID"] = pd.to_numeric(dataset["HADM_ID"], errors="coerce")
dataset = dataset[dataset["HADM_ID"].notna()].copy()
dataset["HADM_ID"] = dataset["HADM_ID"].astype(int)

print(f"  ✓ AMI cohort size: {len(dataset):,} admissions")


# ----------------------------
# Step 4: Safe age computation
# ----------------------------
print("\n[4/7] Computing age (safe)...")

dataset["AGE"] = np.nan
age_mask = dataset["ADMITTIME"].notna() & dataset["DOB"].notna()

if age_mask.any():
    admit_year = dataset.loc[age_mask, "ADMITTIME"].dt.year
    dob_year = dataset.loc[age_mask, "DOB"].dt.year
    age_years = admit_year - dob_year

    before_birthday = (
        (dataset.loc[age_mask, "ADMITTIME"].dt.month < dataset.loc[age_mask, "DOB"].dt.month)
        |
        (
            (dataset.loc[age_mask, "ADMITTIME"].dt.month == dataset.loc[age_mask, "DOB"].dt.month)
            &
            (dataset.loc[age_mask, "ADMITTIME"].dt.day < dataset.loc[age_mask, "DOB"].dt.day)
        )
    )

    age_years = age_years - before_birthday.astype(int)
    dataset.loc[age_mask, "AGE"] = age_years

dataset["AGE"] = dataset["AGE"].clip(lower=0, upper=90)
dataset = dataset[dataset["AGE"].notna()].copy()
dataset = dataset[dataset["AGE"] >= 18].copy()

print(f"  ✓ Patients after age filter: {len(dataset):,}")


# ----------------------------
# Step 5: 30-day mortality label
# ----------------------------
print("\n[5/7] Computing 30-day mortality...")

dataset["MORTALITY_30DAY"] = (
    ((dataset["DOD"] - dataset["ADMITTIME"]).dt.days <= 30)
    | (dataset["HOSPITAL_EXPIRE_FLAG"] == 1)
).astype(int)

print(f"  ✓ 30-day mortality rate: {dataset['MORTALITY_30DAY'].mean():.2%}")


# ----------------------------
# Step 6: Admission-level clinical features
# ----------------------------
print("\n[6/7] Computing admission-level features...")

dataset["EMERGENCY_ADMIT"] = (
    dataset["ADMISSION_TYPE"].astype(str).str.upper().str.contains("EMERG", na=False)
).astype(int)

dataset["GENDER"] = (dataset["GENDER"] == "M").astype(int)

dataset["LOS_DAYS"] = (
    (dataset["DISCHTIME"] - dataset["ADMITTIME"]).dt.total_seconds() / 86400.0
).clip(lower=0, upper=180)

print("  ✓ LOS_DAYS computed")

# HADM_ID-based diagnosis count
diag_count = (
    diagnoses[diagnoses["HADM_ID"].isin(dataset["HADM_ID"])]
    .groupby("HADM_ID")["ICD9_CODE"]
    .nunique()
    .rename("NUM_DIAGNOSES")
)
dataset = dataset.merge(diag_count, on="HADM_ID", how="left")
dataset["NUM_DIAGNOSES"] = dataset["NUM_DIAGNOSES"].fillna(0).astype(int)

# HADM_ID-based procedure count
if procedures is not None:
    proc_count = (
        procedures[procedures["HADM_ID"].isin(dataset["HADM_ID"])]
        .groupby("HADM_ID")
        .size()
        .rename("NUM_PROCEDURES")
    )
    dataset = dataset.merge(proc_count, on="HADM_ID", how="left")
    dataset["NUM_PROCEDURES"] = dataset["NUM_PROCEDURES"].fillna(0).astype(int)
else:
    dataset["NUM_PROCEDURES"] = 0

print("  ✓ NUM_DIAGNOSES and NUM_PROCEDURES populated")


# ----------------------------
# Step 7: Extract troponin, creatinine, and heart rate
# ----------------------------
print("\n[7/7] Extracting troponin, creatinine, and heart rate (first 24h)...")

hadm_admit_map = dataset.set_index("HADM_ID")["ADMITTIME"].to_dict()
relevant_hadm_ids = set(dataset["HADM_ID"].unique())

# MIMIC-III item IDs
# Troponin I: 51002
# Troponin T: 51003
# Creatinine: 50912
# Heart rate: 211, 220045
TROPONIN_IDS = [51002, 51003]
CREATININE_IDS = [50912]
HEART_RATE_IDS = [211, 220045]

lab_path = os.path.join(MIMIC_DIR, "LABEVENTS.csv.gz")
chart_path = os.path.join(MIMIC_DIR, "CHARTEVENTS.csv.gz")

troponin_df = extract_first_24h_feature(lab_path, TROPONIN_IDS, "TROPONIN")
creatinine_df = extract_first_24h_feature(lab_path, CREATININE_IDS, "CREATININE")
heart_rate_df = extract_first_24h_feature(chart_path, HEART_RATE_IDS, "HEART_RATE")

if troponin_df is not None:
    dataset = dataset.merge(troponin_df, on="HADM_ID", how="left")
    print(f"  ✓ TROPONIN merged for {troponin_df['HADM_ID'].nunique():,} admissions")
else:
    print("  ⚠ TROPONIN not found in first 24h window")

if creatinine_df is not None:
    dataset = dataset.merge(creatinine_df, on="HADM_ID", how="left")
    print(f"  ✓ CREATININE merged for {creatinine_df['HADM_ID'].nunique():,} admissions")
else:
    print("  ⚠ CREATININE not found in first 24h window")

if heart_rate_df is not None:
    dataset = dataset.merge(heart_rate_df, on="HADM_ID", how="left")
    print(f"  ✓ HEART_RATE merged for {heart_rate_df['HADM_ID'].nunique():,} admissions")
else:
    print("  ⚠ HEART_RATE not found in first 24h window")


# ----------------------------
# Final feature set
# ----------------------------
FEATURES = [
    "SUBJECT_ID",
    "HADM_ID",
    "AGE",
    "GENDER",
    "EMERGENCY_ADMIT",
    "LOS_DAYS",
    "NUM_DIAGNOSES",
    "NUM_PROCEDURES",
    "CREATININE",
    "TROPONIN",
    "HEART_RATE",
    "MORTALITY_30DAY",
]

dataset = dataset[FEATURES].copy()

print("\nFinal dataset:")
print(f"  ✓ Shape: {dataset.shape}")
print(f"  ✓ Mortality rate: {dataset['MORTALITY_30DAY'].mean():.2%}")
print(f"  ✓ Missing values per column:\n{dataset.isna().sum()}")

dataset.to_csv(RAW_OUT_PATH, index=False)
print(f"\n  ✓ Raw cohort saved: {RAW_OUT_PATH}")

print("\n" + "=" * 72)
print("Extraction complete — preprocessing should happen in the QSVC script.")
print("=" * 72)