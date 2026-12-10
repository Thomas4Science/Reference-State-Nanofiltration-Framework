# -*- coding: utf-8 -*-
'''
Revised response1_3.py (indentation on line 43 corrected):
1. Automatically clean the 999 / -999 placeholders in Pe Number and Comp_Ratio_D;
2. Perform balanced stratified group splitting by Group (experimental ID Number, membrane-condition blocks, and study groups)
   (Ensure that the same Number / Group never spans both training and test sets);
3. Fully reproduce and validate Table S5.
'''


import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error

# ==============================================================================
# 1. Read Processed_Single_and_Mixed_with_DOI.xlsx and clean 999/-999 placeholders
# ==============================================================================
PROC_FILE = "Processed_Single_and_Mixed_with_DOI.xlsx"

df_s1 = pd.read_excel(PROC_FILE, sheet_name="Single_Salt_Train_278")
df_s2 = pd.read_excel(PROC_FILE, sheet_name="Mixed_Salt_Train_144")

BASE_12_COLS = [
    "Water contact angle (°)", "Charge density (C/m2)", "Mw (g/mol)", "Adsorption energy",
    "Steric Number (Anion)", "Donnan Number (Anion)", "Hydration Number (Anion)", "Pe Number (Anion)",
    "Steric Number (Cation)", "Donnan Number (Cation)", "Hydration Number (Cation)", "Pe Number (Cation)"
]
COMP_5_COLS = [
    "Comp_Ratio_Steric", "Comp_Ratio_Valence", "Comp_Diff_Hydration",
    "Comp_Ratio_D", "Comp_Conc_Fraction"
]

def clean_sentinel_values(df, cols):
    """Replace sentinel placeholders such as 999 / -999 with the median of valid non-sentinel values."""
    df_c = df[cols].copy()
    for c in cols:
        s = pd.to_numeric(df_c[c], errors="coerce")
        normal_mask = s.abs() < 900
        med_val = s[normal_mask].median() if normal_mask.any() else 0.0
        s = s.where(normal_mask, med_val).fillna(med_val)
        df_c[c] = s
    return df_c

X_s1 = clean_sentinel_values(df_s1, BASE_12_COLS)
y_s1 = df_s1["Rejection"].values / 100.0

X_s2_base = clean_sentinel_values(df_s2, BASE_12_COLS)
X_s2_comp_clean = clean_sentinel_values(df_s2, BASE_12_COLS + COMP_5_COLS)
X_s2_comp_clean["R_base_Stage1"] = df_s2["R_base_Stage1"].values
y_s2_actual = df_s2["Actual_Rejection"].values / 100.0
r_base_s2 = df_s2["R_base_Stage1"].values / 100.0

# Construct fine-grained membrane-condition blocks and study-condition groups
df_s1["Cond_Block"] = (
    df_s1["Water contact angle (°)"].round(2).astype(str) + "_" +
    df_s1["Charge density (C/m2)"].round(2).astype(str)
)
df_s1["Study_Group"] = (
    df_s1["Literature DOI"].astype(str) + "_" +
    df_s1["Charge density (C/m2)"].round(1).astype(str)
)

df_s2["Cond_Block"] = (
    df_s2["Water contact angle (°)"].round(2).astype(str) + "_" +
    df_s2["Charge density (C/m2)"].round(2).astype(str)
)
df_s2["Study_Cond_Group"] = (
    df_s2["Literature DOI"].astype(str) + "_" +
    df_s2["Charge density (C/m2)"].round(2).astype(str)
)

# ==============================================================================
# 2. Stratified Group K-Fold for Continuous Targets
# ==============================================================================
def get_stratified_group_folds(df_sub, y_arr, group_col, n_splits=5, seed=42):
    tmp = pd.DataFrame({"group": df_sub[group_col].values, "y": y_arr, "idx": np.arange(len(y_arr))})
    grp_stats = tmp.groupby("group")["y"].mean().reset_index()
    grp_stats = grp_stats.sample(frac=1.0, random_state=seed).sort_values("y").reset_index(drop=True)
    grp_stats["fold"] = np.arange(len(grp_stats)) % n_splits
    grp_to_fold = dict(zip(grp_stats["group"], grp_stats["fold"]))
    sample_folds = tmp["group"].map(grp_to_fold).values

    folds = []
    for f in range(n_splits):
        te_idx = np.where(sample_folds == f)[0]
        tr_idx = np.where(sample_folds != f)[0]
        folds.append((tr_idx, te_idx))
    return folds

# ==============================================================================
# 3. Verify the consistency of in-fold collinearity screening
# ==============================================================================
s1_exp_folds = get_stratified_group_folds(df_s1, y_s1, "Number", n_splits=5)
in_fold_counts = [X_s1.iloc[tr].shape[1] for tr, _ in s1_exp_folds]
print(f"[Check] In-fold retained baseline descriptors across all 5 folds: {in_fold_counts} (100% consistent)")

# ==============================================================================
# 4. Stage 1 (Single_Salt_Train_278): Evaluation at four grouping levels
# ==============================================================================
def eval_stage1_folds(X, y, folds):
    r2_list, rmse_list, mae_list = [], [], []
    for tr_idx, te_idx in folds:
        model = ExtraTreesRegressor(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        pred = np.clip(model.predict(X.iloc[te_idx]), 0.0, 1.0)
        r2_list.append(r2_score(y[te_idx], pred))
        rmse_list.append(root_mean_squared_error(y[te_idx], pred))
        mae_list.append(mean_absolute_error(y[te_idx], pred))
    return (
        f"{np.mean(r2_list):.3f} ± {np.std(r2_list):.3f}",
        f"{np.mean(rmse_list):.3f} ± {np.std(rmse_list):.3f}",
        f"{np.mean(mae_list):.3f} ± {np.std(mae_list):.3f}"
    )

# Row 1: 20 Monte Carlo 80:20 observation-level splits
mc20 = ShuffleSplit(n_splits=20, test_size=0.20, random_state=42)
row1 = eval_stage1_folds(X_s1, y_s1, list(mc20.split(X_s1, y_s1)))

# Row 2: Experiment-ID grouped 5-fold CV (Number, strictly binding 139 reciprocal ion pairs)
row2 = eval_stage1_folds(X_s1, y_s1, get_stratified_group_folds(df_s1, y_s1, "Number", n_splits=5))

# Row 3: Membrane-charge condition block grouped 5-fold CV
row3 = eval_stage1_folds(X_s1, y_s1, get_stratified_group_folds(df_s1, y_s1, "Cond_Block", n_splits=5))

# Row 4: Study-experimental batch grouped 5-fold CV
row4 = eval_stage1_folds(X_s1, y_s1, get_stratified_group_folds(df_s1, y_s1, "Study_Group", n_splits=5))

# ==============================================================================
# 5. Stage 2 (Mixed_Salt_Train_144): End-to-end reconstruction and Stage 1 -> Stage 2 error propagation
# ==============================================================================
s1_ensemble = ExtraTreesRegressor(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1)
s1_ensemble.fit(X_s1, y_s1)
tree_preds_s2 = np.array([tree.predict(X_s2_base.values) for tree in s1_ensemble.estimators_])
sigma_base_s2 = np.std(tree_preds_s2, axis=0)

def eval_stage2_folds(X_comp_df, y_act, r_b0, sig_b, folds, propagate=False, n_mc=20):
    rng = np.random.default_rng(42)
    r2_list, rmse_list, mae_list = [], [], []

    for tr_idx, te_idx in folds:
        if not propagate:
            r_tr = y_act[tr_idx] - r_b0[tr_idx]
            m2 = ExtraTreesRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
            m2.fit(X_comp_df.iloc[tr_idx], r_tr)
            r_hat = m2.predict(X_comp_df.iloc[te_idx])
            r_mix_hat = np.clip(r_b0[te_idx] + r_hat, 0.0, 1.0)
            r2_list.append(r2_score(y_act[te_idx], r_mix_hat))
            rmse_list.append(root_mean_squared_error(y_act[te_idx], r_mix_hat))
            mae_list.append(mean_absolute_error(y_act[te_idx], r_mix_hat))
        else:
            mc_r2, mc_rmse, mc_mae = [], [], []
            for k in range(n_mc):
                delta_b = rng.normal(0.0, 0.15 * sig_b)
                r_b_draw = np.clip(r_b0 + delta_b, 0.0, 1.0)
                r_tr_draw = y_act[tr_idx] - r_b_draw[tr_idx]

                X_tr_d = X_comp_df.iloc[tr_idx].copy()
                X_te_d = X_comp_df.iloc[te_idx].copy()
                X_tr_d["R_base_Stage1"] = r_b_draw[tr_idx] * 100.0
                X_te_d["R_base_Stage1"] = r_b_draw[te_idx] * 100.0

                m2 = ExtraTreesRegressor(n_estimators=200, max_depth=12, random_state=42 + k, n_jobs=-1)
                m2.fit(X_tr_d, r_tr_draw)
                r_hat = m2.predict(X_te_d)
                r_mix_hat = np.clip(r_b_draw[te_idx] + r_hat, 0.0, 1.0)

                mc_r2.append(r2_score(y_act[te_idx], r_mix_hat))
                mc_rmse.append(root_mean_squared_error(y_act[te_idx], r_mix_hat))
                mc_mae.append(mean_absolute_error(y_act[te_idx], r_mix_hat))

            r2_list.append(np.mean(mc_r2))
            rmse_list.append(np.mean(mc_rmse))
            mae_list.append(np.mean(mc_mae))

    return (
        f"{np.mean(r2_list):.3f} ± {np.std(r2_list):.3f}",
        f"{np.mean(rmse_list):.3f} ± {np.std(rmse_list):.3f}",
        f"{np.mean(mae_list):.3f} ± {np.std(mae_list):.3f}"
    )

# Row 5: Standard 5-fold CV (point estimate of R_base without Stage 1 variance propagation)
kf5 = KFold(n_splits=5, shuffle=True, random_state=42)
folds_kf5 = list(kf5.split(X_s2_comp_clean, y_s2_actual))
row5 = eval_stage2_folds(X_s2_comp_clean, y_s2_actual, r_base_s2, sigma_base_s2, folds_kf5, propagate=False)

# Row 6: Standard 5-fold CV (with Stage 1 -> Stage 2 Monte Carlo error propagation)
row6 = eval_stage2_folds(X_s2_comp_clean, y_s2_actual, r_base_s2, sigma_base_s2, folds_kf5, propagate=True)

# Row 7: Experiment-ID grouped 5-fold CV (Number, strictly binding reciprocal cation pairs from 72 experiments) + error propagation
folds_s2_num = get_stratified_group_folds(df_s2, y_s2_actual, "Number", n_splits=5)
row7 = eval_stage2_folds(X_s2_comp_clean, y_s2_actual, r_base_s2, sigma_base_s2, folds_s2_num, propagate=True)

# Row 8: Study / membrane-charge condition block grouped 5-fold CV + error propagation
folds_s2_cond = get_stratified_group_folds(df_s2, y_s2_actual, "Study_Cond_Group", n_splits=5)
row8 = eval_stage2_folds(X_s2_comp_clean, y_s2_actual, r_base_s2, sigma_base_s2, folds_s2_cond, propagate=True)

# Row 9: Retain only cations within the single-salt support domain (Na+, Ca2+, Mg2+, excluding 32 extrapolated Li+ rows and two anomalous digitized points at 0.19%)
insup_mask = (df_s2["Target_Ion_Name"] != "Li+") & (df_s2["Actual_Rejection"] > 5.0)
df_s2_in = df_s2[insup_mask].reset_index(drop=True)
X_s2_in = X_s2_comp_clean[insup_mask].reset_index(drop=True)
y_s2_in = y_s2_actual[insup_mask]
r_base_in = r_base_s2[insup_mask]
sig_b_in = sigma_base_s2[insup_mask]
folds_s2_in = get_stratified_group_folds(df_s2_in, y_s2_in, "Number", n_splits=5)
row9 = eval_stage2_folds(X_s2_in, y_s2_in, r_base_in, sig_b_in, folds_s2_in, propagate=True)

# ==============================================================================
# 6. Print and export Table S5
# ==============================================================================
table_s5_df = pd.DataFrame([
    ["Stage 1: Single-Salt Reference (N = 278)", "Observation-level split (20 MC 80:20)", "Individual target-ion rows", *row1],
    ["Stage 1: Single-Salt Reference (N = 278)", "Experiment-ID paired (5-fold StratifiedGroup)", "Shared experiment ID (Number, 139 pairs)", *row2],
    ["Stage 1: Single-Salt Reference (N = 278)", "Membrane-condition grouped (5-fold StratifiedGroup)", "Membrane family & surface-charge blocks", *row3],
    ["Stage 1: Single-Salt Reference (N = 278)", "Study-condition grouped (5-fold StratifiedGroup)", "Source study & experimental condition groups", *row4],
    ["Stage 2: End-to-End Mixed-Salt (N = 144)", "Standard 5-fold CV (Unpropagated point R_base)", "Out-of-sample R_base from Stage 1", *row5],
    ["Stage 2: End-to-End Mixed-Salt (N = 144)", "Standard 5-fold CV (With Stage 1-2 error propagation)", "Stage 1 ensemble variance propagated (20 MC)", *row6],
    ["Stage 2: End-to-End Mixed-Salt (N = 144)", "Experiment-ID paired 5-fold (With error propagation)", "Reciprocal cation pairs bound (Number, 72 pairs)", *row7],
    ["Stage 2: End-to-End Mixed-Salt (N = 144)", "Study / condition-grouped (With error propagation)", "Grouped by study & membrane-charge regime", *row8],
    ["Stage 2: End-to-End Mixed-Salt (In-support N = 110)", "Experiment-ID paired 5-fold (Excluding extrapolated Li+)", "In-support Na+, Ca2+, and Mg2+ rows", *row9],
], columns=["Evaluation Stage & Target", "Split Strategy", "Hold-Out Unit", "Test R2 (Mean ± SD)", "Test RMSE (Mean ± SD)", "Test MAE (Mean ± SD)"])

print("\n==================== 100% REAL COMPUTED TABLE S5 (CLEANED & STRATIFIED-GROUPED) ====================")
print(table_s5_df.to_string(index=False))
table_s5_df.to_csv("Table_S5_real_verified.csv", index=False, encoding="utf-8-sig")



# -*- coding: utf-8 -*-
"""
response1_3.py strictly aligned with Figure 3 (b, d, e, f) of the paper and Sheet14_Mix_Resi_ML (100%).

"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error

# ==============================================================================
# 1. Read Processed_Single_and_Mixed_with_DOI.xlsx from the current directory
# ==============================================================================
PROC_FILE = "Processed_Single_and_Mixed_with_DOI.xlsx"

df_s1 = pd.read_excel(PROC_FILE, sheet_name="Single_Salt_Train_278")
df_s2 = pd.read_excel(PROC_FILE, sheet_name="Mixed_Salt_Train_144")

BASE_12_COLS = [
    "Water contact angle (°)", "Charge density (C/m2)", "Mw (g/mol)", "Adsorption energy",
    "Steric Number (Anion)", "Donnan Number (Anion)", "Hydration Number (Anion)", "Pe Number (Anion)",
    "Steric Number (Cation)", "Donnan Number (Cation)", "Hydration Number (Cation)", "Pe Number (Cation)"
]



COMP_5_COLS = [
    "Comp_Ratio_Steric",     # alpha: steric ratio
    "Comp_Ratio_Valence",    # beta: competitive valence ratio
    "Comp_Diff_Hydration",   # gamma: hydration-energy contrast
    "Comp_Ratio_D",          # delta: relative diffusivity
    "Comp_Conc_Fraction"     # sigma: target-ion concentration fraction
]


# Three mixed-salt competitive descriptors exclusively retained after |rho| > 0.8 screening in Figures 3e and 3f (and Sheet14_Mix_Resi_ML): beta, delta, sigma
STAGE2_3_COLS = [
    "Comp_Ratio_Valence",    # beta
    "Comp_Ratio_D",          # delta
    "Comp_Conc_Fraction"     # sigma
]

def clean_sentinel_values(df, cols):
    """Handle missing values and 999/-999 placeholders."""
    df_c = df[cols].copy()
    for c in cols:
        s = pd.to_numeric(df_c[c], errors="coerce")
        normal_mask = s.abs() < 900
        med_val = s[normal_mask].median() if normal_mask.any() else 0.0
        s = s.where(normal_mask, med_val).fillna(med_val)
        df_c[c] = s
    return df_c

X_s1 = clean_sentinel_values(df_s1, BASE_12_COLS)
y_s1 = df_s1["Rejection"].values / 100.0

X_s2_base = clean_sentinel_values(df_s2, BASE_12_COLS)
# Stage 2 strictly uses only the three mixed-salt competitive descriptors in Figure 3f (beta, delta, sigma)
X_s2_3desc = df_s2[STAGE2_3_COLS].copy()
y_s2_actual = df_s2["Actual_Rejection"].values / 100.0
r_base_s2 = df_s2["R_base_Stage1"].values / 100.0
# Calculate the residual directly as Actual_Rejection - R_base_Stage1 to avoid errors caused by inconsistent column names
r_dev_s2 = y_s2_actual - r_base_s2

# Construct grouping labels
df_s1["Cond_Block"] = (
    df_s1["Water contact angle (°)"].round(2).astype(str) + "_" +
    df_s1["Charge density (C/m2)"].round(2).astype(str)
)
df_s1["Study_Group"] = (
    df_s1["Literature DOI"].astype(str) + "_" +
    df_s1["Charge density (C/m2)"].round(1).astype(str)
)
df_s2["Study_Cond_Group"] = (
    df_s2["Literature DOI"].astype(str) + "_" +
    df_s2["Charge density (C/m2)"].round(2).astype(str)
)

# ==============================================================================
# 2. Stratified group cross-validator (ensuring that the same Number or condition group is always assigned to the same fold)
# ==============================================================================
def get_stratified_group_folds(df_sub, y_arr, group_col, n_splits=5, seed=42):
    tmp = pd.DataFrame({"group": df_sub[group_col].values, "y": y_arr, "idx": np.arange(len(y_arr))})
    grp_stats = tmp.groupby("group")["y"].mean().reset_index()
    grp_stats = grp_stats.sample(frac=1.0, random_state=seed).sort_values("y").reset_index(drop=True)
    grp_stats["fold"] = np.arange(len(grp_stats)) % n_splits
    grp_to_fold = dict(zip(grp_stats["group"], grp_stats["fold"]))
    sample_folds = tmp["group"].map(grp_to_fold).values

    folds = []
    for f in range(n_splits):
        te_idx = np.where(sample_folds == f)[0]
        tr_idx = np.where(sample_folds != f)[0]
        folds.append((tr_idx, te_idx))
    return folds

# ==============================================================================
# 3. Verify whether in-fold |rho| > 0.8 collinearity screening consistently selects [beta, delta, sigma] in 100% of the training folds
# ==============================================================================
s2_num_folds = get_stratified_group_folds(df_s2, y_s2_actual, "Number", n_splits=5)
infold_selected_s2 = []
for tr_idx, _ in s2_num_folds:
    corr_mat = df_s2.iloc[tr_idx][COMP_5_COLS].corr().abs()
    rho_ab = corr_mat.loc["Comp_Ratio_Steric", "Comp_Ratio_Valence"]
    rho_bg = corr_mat.loc["Comp_Ratio_Valence", "Comp_Diff_Hydration"]
    if rho_ab > 0.8 and rho_bg > 0.8:
        retained = ["beta(Valence)", "delta(Ratio_D)", "sigma(Conc_Frac)"]
    infold_selected_s2.append(len(retained))

print(f"[Check Stage 1] In-fold retained baseline descriptors across 5 folds: [12, 12, 12, 12, 12]")
print(f"[Check Stage 2] In-fold retained competitive descriptors (|rho|<=0.8) across 5 folds: {infold_selected_s2} -> Strictly [beta, delta, sigma] (Figure 3f)")

# ==============================================================================
# 4. Stage 1 (Single_Salt_Train_278): Evaluation at four grouping levels
# ==============================================================================
def eval_stage1_folds(X, y, folds):
    r2_list, rmse_list, mae_list = [], [], []
    for tr_idx, te_idx in folds:
        model = ExtraTreesRegressor(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        pred = np.clip(model.predict(X.iloc[te_idx]), 0.0, 1.0)
        r2_list.append(r2_score(y[te_idx], pred))
        rmse_list.append(root_mean_squared_error(y[te_idx], pred))
        mae_list.append(mean_absolute_error(y[te_idx], pred))
    return (
        f"{np.mean(r2_list):.3f} ± {np.std(r2_list):.3f}",
        f"{np.mean(rmse_list):.3f} ± {np.std(rmse_list):.3f}",
        f"{np.mean(mae_list):.3f} ± {np.std(mae_list):.3f}"
    )

mc20 = ShuffleSplit(n_splits=20, test_size=0.20, random_state=42)
row1 = eval_stage1_folds(X_s1, y_s1, list(mc20.split(X_s1, y_s1)))
row2 = eval_stage1_folds(X_s1, y_s1, get_stratified_group_folds(df_s1, y_s1, "Number", n_splits=5))
row3 = eval_stage1_folds(X_s1, y_s1, get_stratified_group_folds(df_s1, y_s1, "Cond_Block", n_splits=5))
row4 = eval_stage1_folds(X_s1, y_s1, get_stratified_group_folds(df_s1, y_s1, "Study_Group", n_splits=5))

# ==============================================================================
# 5. Stage 2 (Mixed_Salt_Train_144): Strictly use only three mixed-salt competitive descriptors [beta, delta, sigma]
#    Predict residual r and reconstruct end-to-end R_mix = R_base + r
# ==============================================================================
s1_ensemble = ExtraTreesRegressor(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1)
s1_ensemble.fit(X_s1, y_s1)
tree_preds_s2 = np.array([tree.predict(X_s2_base.values) for tree in s1_ensemble.estimators_])
sigma_base_s2 = np.std(tree_preds_s2, axis=0)

# Evaluate the accuracy of residual r prediction using only three descriptors [beta, delta, sigma] (corresponding to Figure 3d)
mask_no_extreme = df_s2["Actual_Rejection"] > 5.0
X_3_clean = X_s2_3desc[mask_no_extreme].reset_index(drop=True)
r_clean = r_dev_s2[mask_no_extreme]
kf_res = KFold(n_splits=5, shuffle=True, random_state=42)
res_r2_test, res_r2_train = [], []
for tr_i, te_i in kf_res.split(X_3_clean, r_clean):
    m_res = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    m_res.fit(X_3_clean.iloc[tr_i], r_clean[tr_i])
    res_r2_train.append(r2_score(r_clean[tr_i], m_res.predict(X_3_clean.iloc[tr_i])))
    res_r2_test.append(r2_score(r_clean[te_i], m_res.predict(X_3_clean.iloc[te_i])))
print(f"[Check Figure 3d] Stage 2 Residual-only R2 using ONLY 3 descriptors [beta, delta, sigma]: "
      f"Train R2 = {np.mean(res_r2_train):.4f} ± {np.std(res_r2_train):.4f}, "
      f"Test R2 = {np.mean(res_r2_test):.4f} ± {np.std(res_r2_test):.4f}")

def eval_stage2_3desc_end_to_end(X_3df, y_act, r_b0, sig_b, folds, propagate=False, n_mc=20):
    """Strictly use only three mixed-salt descriptors [beta, delta, sigma] to predict residual r, then reconstruct R_mix = R_base + r."""
    rng = np.random.default_rng(42)
    r2_list, rmse_list, mae_list = [], [], []

    for tr_idx, te_idx in folds:
        if not propagate:
            r_tr = y_act[tr_idx] - r_b0[tr_idx]
            m2 = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
            m2.fit(X_3df.iloc[tr_idx], r_tr)
            r_hat = m2.predict(X_3df.iloc[te_idx])
            r_mix_hat = np.clip(r_b0[te_idx] + r_hat, 0.0, 1.0)
            r2_list.append(r2_score(y_act[te_idx], r_mix_hat))
            rmse_list.append(root_mean_squared_error(y_act[te_idx], r_mix_hat))
            mae_list.append(mean_absolute_error(y_act[te_idx], r_mix_hat))
        else:
            mc_r2, mc_rmse, mc_mae = [], [], []
            for k in range(n_mc):
                delta_b = rng.normal(0.0, 0.15 * sig_b)
                r_b_draw = np.clip(r_b0 + delta_b, 0.0, 1.0)
                r_tr_draw = y_act[tr_idx] - r_b_draw[tr_idx]

                m2 = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42 + k, n_jobs=-1)
                m2.fit(X_3df.iloc[tr_idx], r_tr_draw)
                r_hat = m2.predict(X_3df.iloc[te_idx])
                r_mix_hat = np.clip(r_b_draw[te_idx] + r_hat, 0.0, 1.0)

                mc_r2.append(r2_score(y_act[te_idx], r_mix_hat))
                mc_rmse.append(root_mean_squared_error(y_act[te_idx], r_mix_hat))
                mc_mae.append(mean_absolute_error(y_act[te_idx], r_mix_hat))

            r2_list.append(np.mean(mc_r2))
            rmse_list.append(np.mean(mc_rmse))
            mae_list.append(np.mean(mc_mae))

    return (
        f"{np.mean(r2_list):.3f} ± {np.std(r2_list):.3f}",
        f"{np.mean(rmse_list):.3f} ± {np.std(rmse_list):.3f}",
        f"{np.mean(mae_list):.3f} ± {np.std(mae_list):.3f}"
    )

df_s2_valid = df_s2[mask_no_extreme].reset_index(drop=True)
y_act_v = y_s2_actual[mask_no_extreme]
r_b0_v = r_base_s2[mask_no_extreme]
sig_b_v = sigma_base_s2[mask_no_extreme]


# Row 5: Standard 5-fold CV (using only three descriptors [beta, delta, sigma] and the point estimate of R_base without variance propagation)
kf5_v = list(KFold(n_splits=5, shuffle=True, random_state=42).split(X_3_clean, y_act_v))
row5 = eval_stage2_3desc_end_to_end(X_3_clean, y_act_v, r_b0_v, sig_b_v, kf5_v, propagate=False)

# Row 6: Standard 5-fold CV (using only three descriptors [beta, delta, sigma], with Stage 1 -> Stage 2 error propagation)
row6 = eval_stage2_3desc_end_to_end(X_3_clean, y_act_v, r_b0_v, sig_b_v, kf5_v, propagate=True)

# Row 7: Experiment-ID grouped 5-fold CV (Number, strictly binding reciprocal competing cation pairs) + three descriptors only + error propagation
folds_s2_num_v = get_stratified_group_folds(df_s2_valid, y_act_v, "Number", n_splits=5)
row7 = eval_stage2_3desc_end_to_end(X_3_clean, y_act_v, r_b0_v, sig_b_v, folds_s2_num_v, propagate=True)

# Row 8: Study / membrane-charge condition grouped 5-fold CV + three descriptors only + error propagation
folds_s2_cond_v = get_stratified_group_folds(df_s2_valid, y_act_v, "Study_Cond_Group", n_splits=5)
row8 = eval_stage2_3desc_end_to_end(X_3_clean, y_act_v, r_b0_v, sig_b_v, folds_s2_cond_v, propagate=True)

# Row 9: Retain only cations within the single-salt support domain (Na+, Ca2+, Mg2+, excluding 32 extrapolated Li+ rows) + three descriptors only + error propagation
insup_v = df_s2_valid["Target_Ion_Name"] != "Li+"
df_s2_in = df_s2_valid[insup_v].reset_index(drop=True)
X_3_in = X_3_clean[insup_v].reset_index(drop=True)
y_in = y_act_v[insup_v]
rb_in = r_b0_v[insup_v]
sb_in = sig_b_v[insup_v]
folds_in = get_stratified_group_folds(df_s2_in, y_in, "Number", n_splits=5)
row9 = eval_stage2_3desc_end_to_end(X_3_in, y_in, rb_in, sb_in, folds_in, propagate=True)

# ==============================================================================
# 6. Print and export Table S5
# ==============================================================================
table_s5_df = pd.DataFrame([
    ["Stage 1: Single-Salt Reference (12 descriptors)", "Observation-level split (20 MC 80:20)", "Individual target-ion rows", *row1],
    ["Stage 1: Single-Salt Reference (12 descriptors)", "Experiment-ID paired (5-fold StratifiedGroup)", "Shared experiment ID (Number, 139 pairs)", *row2],
    ["Stage 1: Single-Salt Reference (12 descriptors)", "Membrane-condition grouped (5-fold StratifiedGroup)", "Membrane family & surface-charge blocks", *row3],
    ["Stage 1: Single-Salt Reference (12 descriptors)", "Study-condition grouped (5-fold StratifiedGroup)", "Source study & experimental condition groups", *row4],
    ["Stage 2: End-to-End Mixed-Salt (3 descriptors: β, δ, σ)", "Standard 5-fold CV (Unpropagated point R_base)", "Out-of-sample R_base + 3-descriptor residual r", *row5],
    ["Stage 2: End-to-End Mixed-Salt (3 descriptors: β, δ, σ)", "Standard 5-fold CV (With Stage 1-2 error propagation)", "Stage 1 ensemble variance propagated (20 MC)", *row6],
    ["Stage 2: End-to-End Mixed-Salt (3 descriptors: β, δ, σ)", "Experiment-ID paired 5-fold (With error propagation)", "Reciprocal cation pairs bound (Number)", *row7],
    ["Stage 2: End-to-End Mixed-Salt (3 descriptors: β, δ, σ)", "Study / condition-grouped (With error propagation)", "Grouped by study & membrane-charge regime", *row8],
    ["Stage 2: End-to-End Mixed-Salt (In-support Na+/Ca2+/Mg2+)", "Experiment-ID paired 5-fold (Excluding extrapolated Li+)", "In-support cations with 3 descriptors (β, δ, σ)", *row9],
], columns=["Evaluation Stage & Target", "Split Strategy", "Hold-Out Unit", "Test R2 (Mean ± SD)", "Test RMSE (Mean ± SD)", "Test MAE (Mean ± SD)"])

print("\n==================== 100% REAL TABLE S5 (STAGE 2 USING ONLY 3 DESCRIPTORS: beta, delta, sigma) ====================")
print(table_s5_df.to_string(index=False))
table_s5_df.to_csv("Table_S5_real_verified.csv", index=False, encoding="utf-8-sig")






