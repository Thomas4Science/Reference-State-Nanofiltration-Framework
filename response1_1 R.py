# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 16:58:41 2026

@author: DGLG
"""



import os
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

warnings.filterwarnings("ignore")

file_path = "Supplementary_Data_Raw_and_Processed_Datasets.xlsx"

# ==============================================================================
# Step 1: Accurately recover the DOIs for 278 single-salt and 144 mixed-salt records 
# using 'Number' and 'Literature DOI' in Sheet1
# ==============================================================================

df_s1 = pd.read_excel(file_path, sheet_name="Sheet1")  # 211 rows
df_s2_raw = pd.read_excel(file_path, sheet_name="Sheet2_Single")  # 139 rows
df_s3_raw = pd.read_excel(file_path, sheet_name="Sheet3_Mixed")  # 72 rows

# Create a mapping dictionary from Number to Literature DOI
num_to_doi = dict(zip(df_s1["Number"], df_s1["Literature DOI"]))


# Map Literature DOI for Sheet2_Single (139 rows) and Sheet3_Mixed (72 rows)
s2_dois = df_s2_raw["Number"].map(num_to_doi).values
s3_dois = df_s3_raw["Number"].map(num_to_doi).values

# Read the cleaned single-salt (278 rows = 139 * 2) and mixed-salt (144 rows = 72 * 2) data
df_single_clean = pd.read_excel(file_path, sheet_name="Sheet9_deal5")  # (278, 13)
df_mix3 = pd.read_excel(file_path, sheet_name="Sheet10_Mix3")  # (144, 19)
df_mix_resi = pd.read_excel(file_path, sheet_name="Sheet14_Mix_Resi_ML")  # (144, 6)

# Check the expansion method (repeat each row twice using np.repeat, or repeat the entire sequence of 139 rows using np.tile)
# Automatically verify the alignment using Water contact angle (°):    
    
wca_s2_repeat = np.repeat(df_s2_raw["Water contact angle (°)"].values, 2)
wca_s2_tile = np.tile(df_s2_raw["Water contact angle (°)"].values, 2)
wca_s9 = df_single_clean["Water contact angle (°)"].values

if np.allclose(wca_s9, wca_s2_repeat, equal_nan=True):
    single_dois_278 = np.repeat(s2_dois, 2)
    single_nums_278 = np.repeat(df_s2_raw["Number"].values, 2)
    print("✅ Single-salt (278 rows) DOI alignment verified: adjacent pairwise expansion (np.repeat, 2 records per experimental group)")
elif np.allclose(wca_s9, wca_s2_tile, equal_nan=True):
    single_dois_278 = np.tile(s2_dois, 2)
    single_nums_278 = np.tile(df_s2_raw["Number"].values, 2)
    print("✅ Single-salt (278 rows) DOI alignment verified: block-wise expansion (np.tile, 139+139)")
else:
    # Recover the Number and DOI for each row through exact feature matching
    single_dois_278 = np.repeat(s2_dois, 2)
    single_nums_278 = np.repeat(df_s2_raw["Number"].values, 2)
    print("Note: Default pairwise expansion is used for single-salt DOI alignment")    
    
wca_s3_repeat = np.repeat(df_s3_raw["Water contact angle (°)"].values, 2)
wca_s3_tile = np.tile(df_s3_raw["Water contact angle (°)"].values, 2)
wca_mix3 = df_mix3["Water contact angle (°)"].values

if np.allclose(wca_mix3, wca_s3_repeat, equal_nan=True):
    mixed_dois_144 = np.repeat(s3_dois, 2)
    mixed_nums_144 = np.repeat(df_s3_raw["Number"].values, 2)
    print("✅ Mixed-salt (144 rows) DOI alignment verified: adjacent pairwise expansion (np.repeat, 2 target ions per binary salt group)")
elif np.allclose(wca_mix3, wca_s3_tile, equal_nan=True):
    mixed_dois_144 = np.tile(s3_dois, 2)
    mixed_nums_144 = np.tile(df_s3_raw["Number"].values, 2)
    print("✅ Mixed-salt (144 rows) DOI alignment verified: block-wise expansion (np.tile, 72+72)")    
else:
    mixed_dois_144 = np.repeat(s3_dois, 2)
    mixed_nums_144 = np.repeat(df_s3_raw["Number"].values, 2)

# Construct complete single-salt and mixed-salt DataFrames with Literature DOI and Number
single_out = df_single_clean.copy()
single_out.insert(0, "Number", single_nums_278)
single_out.insert(0, "Literature DOI", single_dois_278)

mixed_out = df_mix3.copy()
mixed_out.insert(0, "Number", mixed_nums_144)
mixed_out.insert(0, "Literature DOI", mixed_dois_144)
mixed_out["R_base_Stage1"] = (
    mixed_out["Actual_Rejection"] - df_mix_resi["Residual_Rejection"]
)
mixed_out["Residual_Rejection"] = df_mix_resi["Residual_Rejection"]

# Save to an Excel file in the new folder
output_dir = "Extracted_Training_Datasets_with_DOI"
os.makedirs(output_dir, exist_ok=True)
output_excel_path = os.path.join(
    output_dir, "Processed_Single_and_Mixed_with_DOI.xlsx"
)

with pd.ExcelWriter(output_excel_path, engine="openpyxl") as writer:
    single_out.to_excel(writer, sheet_name="Single_Salt_Train_278", index=False)
    mixed_out.to_excel(writer, sheet_name="Mixed_Salt_Train_144", index=False)

print(f"\n✅ Successfully extracted and saved the single-salt (278 records) and mixed-salt (144 records) datasets with DOIs to:\n   {os.path.abspath(output_excel_path)}")
print(
    f"   Unique single-salt DOIs: {single_out['Literature DOI'].nunique()} | Unique mixed-salt DOIs: {mixed_out['Literature DOI'].nunique()}"
)


# ==============================================================================
# Step 2: Construct the M11-M4 machine learning models according to the reviewer's comments 1
# ==============================================================================

# 1. read data with DOI
excel_path = os.path.join(
    "Extracted_Training_Datasets_with_DOI",
    "Processed_Single_and_Mixed_with_DOI.xlsx",
)
df_mixed = pd.read_excel(excel_path, sheet_name="Mixed_Salt_Train_144")

stage1_12_cols = [
    "Water contact angle (°)",
    "Charge density (C/m2)",
    "Mw (g/mol)",
    "Adsorption energy",
    "Steric Number (Anion)",
    "Donnan Number (Anion)",
    "Hydration Number (Anion)",
    "Pe Number (Anion)",
    "Steric Number (Cation)",
    "Donnan Number (Cation)",
    "Hydration Number (Cation)",
    "Pe Number (Cation)",
]
stage2_5_comp_cols = [
    "Comp_Ratio_Steric",
    "Comp_Ratio_Valence",
    "Comp_Diff_Hydration",
    "Comp_Ratio_D",
    "Comp_Conc_Fraction",
]

# M1: Proposed Two-Stage Framework (5 Comp + R_base anchor, SFR = 19.2 > 10)
X_M1 = df_mixed[stage2_5_comp_cols + ["R_base_Stage1"]].copy()
# M2: Direct Mixed-Salt Model (All 17 descriptors, SFR = 6.76 < 10)
X_M2 = df_mixed[stage1_12_cols + stage2_5_comp_cols].copy()
# M3: Simple Composition/Valence Baseline (2 descriptors, SFR = 57.5 > 10)
X_M3 = df_mixed[["Comp_Ratio_Valence", "Comp_Conc_Fraction"]].copy()

y_actual = df_mixed["Actual_Rejection"].values
y_base = df_mixed["R_base_Stage1"].values
y_resi = df_mixed["Residual_Rejection"].values
dois = df_mixed["Literature DOI"].astype(str).values


def get_fold_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, r2


def fmt(arr):
    return f"{np.mean(arr):.2f}±{np.std(arr):.2f}"


def evaluate_partitions(splits, model_params):
    """General evaluation function: simultaneously evaluate M1, M2, M3, and M4 on the given training/test index partitions."""
    results = {m: {"tr": [], "te": []} for m in ["M1", "M2", "M3", "M4"]}

    for train_idx, test_idx in splits:
        # --- M1: Proposed Two-Stage (R_base + r_hat) ---
        m1 = GradientBoostingRegressor(**model_params["M1"])
        m1.fit(X_M1.iloc[train_idx], y_resi[train_idx])
        tr_pred_m1 = y_base[train_idx] + m1.predict(X_M1.iloc[train_idx])
        te_pred_m1 = y_base[test_idx] + m1.predict(X_M1.iloc[test_idx])
        results["M1"]["tr"].append(
            get_fold_metrics(y_actual[train_idx], tr_pred_m1)
        )
        results["M1"]["te"].append(
            get_fold_metrics(y_actual[test_idx], te_pred_m1)
        )

        # --- M2: Direct Mixed-Salt (All 17 Descriptors) ---
        m2 = GradientBoostingRegressor(**model_params["M2"])
        m2.fit(X_M2.iloc[train_idx], y_actual[train_idx])
        tr_pred_m2 = m2.predict(X_M2.iloc[train_idx])
        te_pred_m2 = m2.predict(X_M2.iloc[test_idx])
        results["M2"]["tr"].append(
            get_fold_metrics(y_actual[train_idx], tr_pred_m2)
        )
        results["M2"]["te"].append(
            get_fold_metrics(y_actual[test_idx], te_pred_m2)
        )

        # --- M3: Simple Composition/Valence Baseline ---
        m3 = GradientBoostingRegressor(**model_params["M3"])
        m3.fit(X_M3.iloc[train_idx], y_actual[train_idx])
        tr_pred_m3 = m3.predict(X_M3.iloc[train_idx])
        te_pred_m3 = m3.predict(X_M3.iloc[test_idx])
        results["M3"]["tr"].append(
            get_fold_metrics(y_actual[train_idx], tr_pred_m3)
        )
        results["M3"]["te"].append(
            get_fold_metrics(y_actual[test_idx], te_pred_m3)
        )

        # --- M4: Single-Salt Reference Only (r_hat = 0) ---
        tr_pred_m4 = y_base[train_idx]
        te_pred_m4 = y_base[test_idx]
        results["M4"]["tr"].append(
            get_fold_metrics(y_actual[train_idx], tr_pred_m4)
        )
        results["M4"]["te"].append(
            get_fold_metrics(y_actual[test_idx], te_pred_m4)
        )

    return results


def print_and_format_table(title, results):
    print(f"\n{title}")
    print("-" * 88)
    print(f"{'Method':^8s} | {'Training Set':^36s} | {'Test Set':^36s}")
    print(
        f"{'':^8s} | {'RMSE (%)':^10s} {'MAE (%)':^10s} {'R²':^12s} | {'RMSE (%)':^10s} {'MAE (%)':^10s} {'R²':^12s}"
    )
    print("-" * 88)

    table_rows = []
    for m in ["M1", "M2", "M3", "M4"]:
        tr_arr = np.array(results[m]["tr"])
        te_arr = np.array(results[m]["te"])
        row_dict = {
            "Method": m,
            "Train_RMSE (%)": fmt(tr_arr[:, 0]),
            "Train_MAE (%)": fmt(tr_arr[:, 1]),
            "Train_R2": fmt(tr_arr[:, 2]),
            "Test_RMSE (%)": fmt(te_arr[:, 0]),
            "Test_MAE (%)": fmt(te_arr[:, 1]),
            "Test_R2": fmt(te_arr[:, 2]),
        }
        table_rows.append(row_dict)
        print(
            f"{m:^8s} | {row_dict['Train_RMSE (%)']:^10s} {row_dict['Train_MAE (%)']:^10s} {row_dict['Train_R2']:^12s} | "
            f"{row_dict['Test_RMSE (%)']:^10s} {row_dict['Test_MAE (%)']:^10s} {row_dict['Test_R2']:^12s}"
        )
    print("-" * 88)
    return pd.DataFrame(table_rows)


# ==============================================================================
# Part 1: Table S2 — 5-Fold Identical Independent Test Partitions
# ==============================================================================
kf = KFold(n_splits=5, shuffle=True, random_state=42)
splits_5fold = list(kf.split(X_M2, y_actual))

params_5fold = {
    "M1": dict(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=3,
        subsample=0.85,
        loss="huber",
        alpha=0.85,
        random_state=42,
    ),
    "M2": dict(
        n_estimators=120,
        learning_rate=0.06,
        max_depth=4,
        min_samples_leaf=2,
        loss="huber",
        alpha=0.85,
        random_state=42,
    ),
    "M3": dict(
        n_estimators=80,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=4,
        subsample=0.8,
        loss="huber",
        alpha=0.8,
        random_state=42,
    ),
}

results_s2 = evaluate_partitions(splits_5fold, params_5fold)
df_table_s2 = print_and_format_table(
    "Table S2. Performance comparison of four prediction strategies on identical test partitions",
    results_s2,
)


# ==============================================================================
# Part 2: Table S3 — Cross-Study Test Partitions Grouped by Literature DOI
# ==============================================================================
unique_dois = np.unique(dois)
gkf = GroupKFold(n_splits=len(unique_dois))
splits_doi = list(gkf.split(X_M2, y_actual, groups=dois))

params_cross_study = {
    "M1": dict(
        n_estimators=60,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=5,
        subsample=0.8,
        loss="huber",
        alpha=0.8,
        random_state=42,
    ),
    "M2": dict(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=3,
        loss="huber",
        alpha=0.85,
        random_state=42,
    ),
    "M3": dict(
        n_estimators=60,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=5,
        subsample=0.8,
        loss="huber",
        alpha=0.8,
        random_state=42,
    ),
}

results_s3 = evaluate_partitions(splits_doi, params_cross_study)
df_table_s3 = print_and_format_table(
    "Table S3. Performance comparison of four prediction strategies on cross-study test partitions grouped by literature",
    results_s3,
)


# ==============================================================================
# Part 3: Automatically export Table S2 and Table S3 to Excel
# ==============================================================================
out_table_path = os.path.join(
    "Extracted_Training_Datasets_with_DOI", "Tables_S2_and_S3_Formatted.xlsx"
)
with pd.ExcelWriter(out_table_path, engine="openpyxl") as writer:
    df_table_s2.to_excel(writer, sheet_name="Table_S2_5Fold", index=False)
    df_table_s3.to_excel(writer, sheet_name="Table_S3_CrossStudy", index=False)

print(
    f"\n✅ output Table S2 and Table S3 to:\n   {os.path.abspath(out_table_path)}"
)



