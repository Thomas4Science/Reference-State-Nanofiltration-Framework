
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error



file_path =  "Supplementary_Data_Raw_and_Processed_Datasets.xlsx"



# Read the main modeling datasets
df_s1 = pd.read_excel(file_path, sheet_name="Sheet9_deal5")
df_m3 = pd.read_excel(file_path, sheet_name="Sheet10_Mix3")
df_r = pd.read_excel(file_path, sheet_name="Sheet14_Mix_Resi_ML")

# ================= 2. Define Equations (11) and (12) =================
def eq11_base_rejection(df):
    """Calculate R_base using the equation with Complexity=30 from the code_12 log."""
    CA = df["Water contact angle (°)"].values
    St_A = df["Steric Number (Anion)"].values
    Pe_A = df["Pe Number (Anion)"].values
    Hy_A = df["Hydration Number (Anion)"].values
    Hy_C = df["Hydration Number (Cation)"].values

    Z = (
        np.abs(
            -4.38865
            - (59.43861 / (Pe_A * (Hy_A / 0.07472434) + St_A))
            / (Hy_A * -0.08839885 - CA)
        )
        + ((Hy_A - Hy_C) / (59.29372 - CA)) / Hy_C
        - 0.14321166
    )
    return 100.0 / (1.0 + np.exp(-Z))


def eq12_residual(df, eps=0.0):
    """Use Equation (12) finalized in code_13 Script 2, with optional denominator protection eps."""
    D_ratio = df["Comp_Ratio_D"].values
    Z_ratio = df["Comp_Ratio_Valence"].values
    C_frac = df["Comp_Conc_Fraction"].values

    d1 = np.abs(C_frac + Z_ratio - 0.6892325)
    d2 = D_ratio - 0.093290076

    if eps > 0:
        d1 = np.maximum(d1, eps)
        # Preserve the sign of d2 while ensuring its absolute value is at least eps
        d2 = np.where(np.abs(d2) < eps, np.where(d2 >= 0, eps, -eps), d2)

    return (D_ratio * -0.0102546625) - (0.7042217 / d1) - (0.25014773 / d2)



# ================= 3. Full-dataset validation of single-salt Equation (11) =================
print("\n=== 2. Performance of Equation (11) on Sheet9_deal5 ===")

features_s1 = [
    "Steric Number (Anion)", "Pe Number (Anion)", "Hydration Number (Cation)",
    "Steric Number (Cation)", "Water contact angle (°)", "Donnan Number (Anion)",
    "Donnan Number (Cation)", "Hydration Number (Anion)"
]
df_s1_clean = df_s1.dropna(subset=features_s1 + ["Rejection"]).reset_index(drop=True)
y_s1 = df_s1_clean["Rejection"].values


# Determine whether Rejection is expressed on a 0-100 or 0-1 scale
if y_s1.max() <= 1.5:
    print("  [Note] Maximum Rejection in Sheet9_deal5 <= 1.5; automatically multiply by 100 to convert to percentages")
    y_s1 = y_s1 * 100.0

pred_s1 = eq11_base_rejection(df_s1_clean)
print(f"  Number of valid samples, N = {len(df_s1_clean)}")
print(f"  R2 = {r2_score(y_s1, pred_s1):.4f}")
print(f"  RMSE = {np.sqrt(mean_squared_error(y_s1, pred_s1)):.4f}%")
print(f"  MAE = {mean_absolute_error(y_s1, pred_s1):.4f}%")




# ================= 4. Range and distance to singularities of mixed-salt residual Equation (12) =================
print("\n=== 3. Distance to singularities and performance of Equation (12) on Sheet14_Mix_Resi_ML ===")

delta = df_r["Comp_Ratio_D"].values
beta = df_r["Comp_Ratio_Valence"].values
sigma = df_r["Comp_Conc_Fraction"].values
y_res = df_r["Residual_Rejection"].values

print(f"  Number of samples N = {len(df_r)}")
print(f"  Observed ranges:")
print(f"    delta (Comp_Ratio_D):      [{delta.min():.4f}, {delta.max():.4f}]")
print(f"    beta  (Comp_Ratio_Valence):[{beta.min():.4f}, {beta.max():.4f}] (Unique values: {np.unique(beta)})")
print(f"    sigma (Comp_Conc_Fraction):[{sigma.min():.4f}, {sigma.max():.4f}]")
print(f"    sigma + beta:              [{(sigma + beta).min():.4f}, {(sigma + beta).max():.4f}]")

dist_delta = np.abs(delta - 0.093290076)
dist_sb = np.abs(sigma + beta - 0.6892325)
print(f"   Minimum distance to singularity 1 (delta = 0.0933):        {dist_delta.min():.4f}")
print(f"  Minimum distance to singularity 2 (sigma + beta = 0.6892) : {dist_sb.min():.4f}")

pred_r_raw = eq12_residual(df_r, eps=0.0)
pred_r_guard = eq12_residual(df_r, eps=1e-4)
print(f"  Residual fitting R2 (without protection / eps=1e-4): {r2_score(y_res, pred_r_raw):.4f} / {r2_score(y_res, pred_r_guard):.4f}")
print(f"  Residual RMSE: {np.sqrt(mean_squared_error(y_res, pred_r_guard)):.4f}%")

# ================= 5. Reconstruct mixed-salt rejection by combining the two equations =================
print("\n=== 4. Final mixed-salt performance of combined Equations (11) + (12) on Sheet10_Mix3 ===")


y_mix_actual = df_m3["Actual_Rejection"].values
print(f" Original Actual_Rejection range: [{y_mix_actual.min():.4f}, {y_mix_actual.max():.4f}]")
if y_mix_actual.max() <= 1.5:

    
    print("  [Note] Maximum Actual_Rejection <= 1.5; automatically multiply by 100 to convert to percentages")
    y_mix_actual = y_mix_actual * 100.0

r_base_sym = eq11_base_rejection(df_m3)
r_resi_sym = eq12_residual(df_m3, eps=1e-4)
r_comb_raw = r_base_sym + r_resi_sym
r_comb_clip = np.clip(r_comb_raw, 0.0, 100.0)

n_total = len(y_mix_actual)
n_out_of_bounds = np.sum((r_comb_raw < 0.0) | (r_comb_raw > 100.0))

print(f"  Number of samples in Sheet10_Mix3, N = {n_total}")
print(f"  [Unclipped] Combined prediction range:  [{r_comb_raw.min():.2f}%, {r_comb_raw.max():.2f}%]")
print(f"  [Unclipped] Number of samples outside [0, 100%] : {n_out_of_bounds} / {n_total} ({100*n_out_of_bounds/n_total:.2f}%)")
print(f"  [Unclipped] R2 = {r2_score(y_mix_actual, r_comb_raw):.4f}, RMSE = {np.sqrt(mean_squared_error(y_mix_actual, r_comb_raw)):.4f}%, MAE = {mean_absolute_error(y_mix_actual, r_comb_raw):.4f}%")
print(f"  [Clipped using clip(0,100)] R2 = {r2_score(y_mix_actual, r_comb_clip):.4f}, RMSE = {np.sqrt(mean_squared_error(y_mix_actual, r_comb_clip)):.4f}%, MAE = {mean_absolute_error(y_mix_actual, r_comb_clip):.4f}%")





import itertools
import pandas as pd
import numpy as np
from scipy.optimize import least_squares
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

file_path =  "Supplementary_Data_Raw_and_Processed_Datasets.xlsx"

# 1. Read data and restore grouping labels
df_deal1 = pd.read_excel(file_path, sheet_name="Sheet4_deal1")
df_s1 = pd.read_excel(file_path, sheet_name="Sheet9_deal5")
df_m_raw = pd.read_excel(file_path, sheet_name="Sheet3_Mixed")
df_m3 = pd.read_excel(file_path, sheet_name="Sheet10_Mix3")
df_r = pd.read_excel(file_path, sheet_name="Sheet14_Mix_Resi_ML")

df_s1["Number"] = df_deal1["Number"].values
mix_numbers = np.repeat(df_m_raw["Number"].values, 2)
df_m3["Number"] = mix_numbers
df_r["Number"] = mix_numbers

# Clean the single-salt data
num_cols = [
    "Water contact angle (°)",
    "Steric Number (Anion)", "Donnan Number (Anion)", "Hydration Number (Anion)", "Pe Number (Anion)",
    "Steric Number (Cation)", "Donnan Number (Cation)", "Hydration Number (Cation)", "Pe Number (Cation)"
]
df_s1_clean = df_s1.dropna(subset=num_cols + ["Rejection"]).reset_index(drop=True)
y_s1 = df_s1_clean["Rejection"].values
if y_s1.max() <= 1.5:
    y_s1 = y_s1 * 100.0

# 2. Automatically verify the exact column names of H, J, K, L, and M in Eq.(11) of the paper (matching R2 ≈ 0.6587)
def calc_eq11_paper(df, cols_map, params=(4.71, 66.07, 0.0739)):
    c0, c1, c2 = params
    A = df["Water contact angle (°)"].values
    H = df[cols_map["H"]].values
    J = df[cols_map["J"]].values
    K = df[cols_map["K"]].values
    L = df[cols_map["L"]].values
    M = df[cols_map["M"]].values

    LM = np.where(np.abs(L * M) < 1e-12, 1e-12, L * M)
    denom_inner = c2 / np.where(np.abs(K) < 1e-12, 1e-12, K)
    inner = A * (H + np.abs(J / LM) / denom_inner) + (J / np.where(np.abs(A) < 1e-12, 1e-12, A))
    denom_outer = np.maximum(np.abs(inner), 1e-8)
    Z = c0 - c1 / denom_outer
    return 100.0 / (1.0 + np.exp(-np.clip(Z, -50, 50)))

anion_others = ["Donnan Number (Anion)", "Hydration Number (Anion)", "Pe Number (Anion)"]
cation_all = ["Steric Number (Cation)", "Donnan Number (Cation)", "Hydration Number (Cation)", "Pe Number (Cation)"]

best_r2 = -999
best_map = None
candidates = []

for j_col, k_col in itertools.permutations(anion_others, 2):
    for l_col, m_col in itertools.combinations(cation_all, 2):
        cmap = {"H": "Steric Number (Anion)", "J": j_col, "K": k_col, "L": l_col, "M": m_col}
        pred = calc_eq11_paper(df_s1_clean, cmap)
        r2 = r2_score(y_s1, pred)
        candidates.append((r2, cmap))
        if r2 > best_r2:
            best_r2 = r2
            best_map = cmap

candidates.sort(key=lambda x: x[0], reverse=True)

print("=== Top 3 matching variable mappings for Eq.(11) ===")
for r2_val, cmap in candidates[:3]:
    print(f"  R2 = {r2_val:.4f} | H={cmap['H']}, J={cmap['J']}, K={cmap['K']}, L={cmap['L']}, M={cmap['M']}")

# If H=Steric is not encountered in the permutations, also check the standard letter positions H,J,K,L,M in Sheet6/Sheet9
print(f"\n Selected best mapping: R2 = {best_r2:.4f} (Reported in the paper: 0.6587)")


# 3. Repeat all validation procedures using the finalized Eq.(11) and Eq.(12) from the paper
def eval_eq12(df, params=(-0.0103, 0.7042, 0.2501, 0.6892, 0.0933), eps=1e-4):
    a0, a1, a2, s1, s2 = params
    D_ratio = df["Comp_Ratio_D"].values
    Z_ratio = df["Comp_Ratio_Valence"].values
    C_frac = df["Comp_Conc_Fraction"].values

    d1 = np.maximum(np.abs(C_frac + Z_ratio - s1), eps)
    d2 = D_ratio - s2
    d2 = np.where(np.abs(d2) < eps, np.where(d2 >= 0, eps, -eps), d2)
    return (D_ratio * a0) - (a1 / d1) - (a2 / d2)

gkf = GroupKFold(n_splits=5)

# 3.1 Eq.(11) Held-out Grouped 5-fold CV
p11_init = np.array([4.71, 66.07, 0.0739])
s1_r2_fix, s1_rmse_fix, s1_r2_refit, s1_rmse_refit = [], [], [], []
oof_s1 = np.zeros(len(df_s1_clean))

for tr_idx, te_idx in gkf.split(df_s1_clean, groups=df_s1_clean["Number"]):
    df_tr, df_te = df_s1_clean.iloc[tr_idx], df_s1_clean.iloc[te_idx]
    y_tr, y_te = y_s1[tr_idx], y_s1[te_idx]

    p_fix = calc_eq11_paper(df_te, best_map, p11_init)
    s1_r2_fix.append(r2_score(y_te, p_fix))
    s1_rmse_fix.append(np.sqrt(mean_squared_error(y_te, p_fix)))

    res = least_squares(lambda p: calc_eq11_paper(df_tr, best_map, p) - y_tr, p11_init, max_nfev=500)
    p_refit = calc_eq11_paper(df_te, best_map, res.x)
    oof_s1[te_idx] = p_refit
    s1_r2_refit.append(r2_score(y_te, p_refit))
    s1_rmse_refit.append(np.sqrt(mean_squared_error(y_te, p_refit)))


print("\n=== Paper Eq.(11) Held-out Grouped 5-fold CV ===")
print(f"  [Full-dataset fitting]   R2 = {best_r2:.4f}, RMSE = {np.sqrt(mean_squared_error(y_s1, calc_eq11_paper(df_s1_clean, best_map))):.4f}%, MAE = {mean_absolute_error(y_s1, calc_eq11_paper(df_s1_clean, best_map)):.4f}%")
print(f"   [Within-fold refitting]    Fold-averaged Test R2 = {np.mean(s1_r2_refit):.4f} ± {np.std(s1_r2_refit):.4f}, RMSE = {np.mean(s1_rmse_refit):.4f}% ± {np.std(s1_rmse_refit):.4f}%")
print(f"   [Within-fold refitting]   Overall OOF  Test R2 = {r2_score(y_s1, oof_s1):.4f}, RMSE = {np.sqrt(mean_squared_error(y_s1, oof_s1)):.4f}%")
print(f"  [Fixed published constants] Fold-averaged Test R2 = {np.mean(s1_r2_fix):.4f} ± {np.std(s1_r2_fix):.4f}, RMSE = {np.mean(s1_rmse_fix):.4f}% ± {np.std(s1_rmse_fix):.4f}%")


# 3.2 Performance of combined Eq.(11) + Eq.(12) on the full Sheet10_Mix3 dataset
y_mix_actual = df_m3["Actual_Rejection"].values
if y_mix_actual.max() <= 1.5:
    y_mix_actual = y_mix_actual * 100.0

r_base_full = calc_eq11_paper(df_m3, best_map)
r_resi_full = eval_eq12(df_m3)
r_comb_raw = r_base_full + r_resi_full
r_comb_clip = np.clip(r_comb_raw, 0.0, 100.0)
n_oob = np.sum((r_comb_raw < 0.0) | (r_comb_raw > 100.0))

print("\n=== Mixed-salt performance of combined paper Eq.(11) + Eq.(12) on the full Sheet10_Mix3 dataset ===")
print(f"  [Unclipped] Prediction range: [{r_comb_raw.min():.2f}%, {r_comb_raw.max():.2f}%], Number of samples outside[0,100%]: {n_oob}/{len(y_mix_actual)} ({100*n_oob/len(y_mix_actual):.2f}%)")
print(f"  [Unclipped] R2 = {r2_score(y_mix_actual, r_comb_raw):.4f}, RMSE = {np.sqrt(mean_squared_error(y_mix_actual, r_comb_raw)):.4f}%, MAE = {mean_absolute_error(y_mix_actual, r_comb_raw):.4f}%")
print(f"  [Clipped] R2 = {r2_score(y_mix_actual, r_comb_clip):.4f}, RMSE = {np.sqrt(mean_squared_error(y_mix_actual, r_comb_clip)):.4f}%, MAE = {mean_absolute_error(y_mix_actual, r_comb_clip):.4f}%")


# 3.3 Held-out Grouped 5-fold CV for Eq.(12) and combined reconstruction
y_res = df_r["Residual_Rejection"].values
p12_init = [-0.0103, 0.7042, 0.2501, 0.6892, 0.0933]

s2_r2_fix, s2_rmse_fix, s2_r2_refit, s2_rmse_refit = [], [], [], []
comb_r2_refit, comb_rmse_refit, comb_mae_refit = [], [], []
comb_r2_fix, comb_rmse_fix, comb_mae_fix = [], [], []
oof_comb_refit = np.zeros(len(df_m3))
oof_comb_fix = np.zeros(len(df_m3))

for tr_idx, te_idx in gkf.split(df_r, groups=df_r["Number"]):
    df_r_tr, df_r_te = df_r.iloc[tr_idx], df_r.iloc[te_idx]
    df_m_te = df_m3.iloc[te_idx]
    y_r_tr, y_r_te = y_res[tr_idx], y_res[te_idx]
    y_m_te = y_mix_actual[te_idx]

    r_fix = eval_eq12(df_r_te, p12_init, eps=1e-4)
    s2_r2_fix.append(r2_score(y_r_te, r_fix))
    s2_rmse_fix.append(np.sqrt(mean_squared_error(y_r_te, r_fix)))

    res12 = least_squares(lambda a: eval_eq12(df_r_tr, [a[0], a[1], a[2], p12_init[3], p12_init[4]], eps=1e-4) - y_r_tr,
                          p12_init[:3], max_nfev=500)
    r_refit = eval_eq12(df_r_te, [res12.x[0], res12.x[1], res12.x[2], p12_init[3], p12_init[4]], eps=1e-4)
    s2_r2_refit.append(r2_score(y_r_te, r_refit))
    s2_rmse_refit.append(np.sqrt(mean_squared_error(y_r_te, r_refit)))

    base_te = calc_eq11_paper(df_m_te, best_map, p11_init)
    pred_m_refit = np.clip(base_te + r_refit, 0.0, 100.0)
    pred_m_fix = np.clip(base_te + r_fix, 0.0, 100.0)
    oof_comb_refit[te_idx] = pred_m_refit
    oof_comb_fix[te_idx] = pred_m_fix

    comb_r2_refit.append(r2_score(y_m_te, pred_m_refit))
    comb_rmse_refit.append(np.sqrt(mean_squared_error(y_m_te, pred_m_refit)))
    comb_mae_refit.append(mean_absolute_error(y_m_te, pred_m_refit))

    comb_r2_fix.append(r2_score(y_m_te, pred_m_fix))
    comb_rmse_fix.append(np.sqrt(mean_squared_error(y_m_te, pred_m_fix)))
    comb_mae_fix.append(mean_absolute_error(y_m_te, pred_m_fix))

print("\n=== Combined Eq.(11) + Eq.(12) Held-out Grouped 5-fold CV ===")
print(f"  [Eq.12 within-fold refitting] Fold-averaged Test R2 = {np.mean(comb_r2_refit):.4f} ± {np.std(comb_r2_refit):.4f}, RMSE = {np.mean(comb_rmse_refit):.4f}%, MAE = {np.mean(comb_mae_refit):.4f}%")
print(f"  [Eq.12 within-fold refitting] Overall OOF   Test R2 = {r2_score(y_mix_actual, oof_comb_refit):.4f}, RMSE = {np.sqrt(mean_squared_error(y_mix_actual, oof_comb_refit)):.4f}%, MAE = {mean_absolute_error(y_mix_actual, oof_comb_refit):.4f}%")
print(f"  [Eq.12 fixed constants]   Fold-averaged     Test R2 = {np.mean(comb_r2_fix):.4f} ± {np.std(comb_r2_fix):.4f}, RMSE = {np.mean(comb_rmse_fix):.4f}%, MAE = {np.mean(comb_mae_fix):.4f}%")








