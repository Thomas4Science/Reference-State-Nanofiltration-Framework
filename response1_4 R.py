# My name is Thomas Wu.
# Today is happy day, of course.
# I wish you can keep going with happiness and positive attitude.
# Clean:Ctrl + Alt + Shift + l


'''
import os
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ShuffleSplit, GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("[Warning] 'shap' library not installed. Falling back to RF Gini/permutation importance if needed.")

# ==============================================================================
# 1. Automatically locate the Excel file and read Single_Salt_Train_278
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXCEL_CANDIDATES = [
    os.path.join(BASE_DIR, "Processed_Single_and_Mixed_with_DOI.xlsx"),
    "Processed_Single_and_Mixed_with_DOI.xlsx",
]

excel_path = None
for p in EXCEL_CANDIDATES:
    if os.path.exists(p):
        excel_path = p
        break

if excel_path is None:
    raise FileNotFoundError("Processed_Single_and_Mixed_with_DOI.xlsx not found. Please ensure that the script and Excel file are in the same directory!")

xl = pd.ExcelFile(excel_path)
print("Available sheets:", xl.sheet_names)

sheet_name = "Single_Salt_Train_278" if "Single_Salt_Train_278" in xl.sheet_names else xl.sheet_names[0]
df = pd.read_excel(excel_path, sheet_name=sheet_name)
print(f"\nLoaded sheet '{sheet_name}' with shape: {df.shape}")
print("All columns:", list(df.columns))


# ==============================================================================
# 2. Automatically match the 12 baseline descriptors and target column in Figure 2d (supporting different column naming conventions)
# ==============================================================================
def find_col(df_cols, keywords, exclude=None):
    exclude = exclude or []
    for col in df_cols:
        c_low = str(col).lower()
        if all(k.lower() in c_low for k in keywords) and not any(e.lower() in c_low for e in exclude):
            return col
    return None


# Match the 12 baseline features by keywords (corresponding to Figure 2: A, B, F, G, H, I, J, K, L, M, N, O)
feature_specs = [
    ("A_ContactAngle", [["contact", "angle"], ["wca"], ["theta"]]),
    ("B_SurfCharge", [["surface", "charge"], ["charge", "density"], ["sigma"], ["zeta"]], ["volumetric", "volume"]),
    ("F_CatMolarMass", [["cation", "mass"], ["cat", "mw"], ["mw", "cat"], ["molar", "mass", "cat"], ["mw"]]),
    ("G_CatAdsEnergy", [["cation", "ads"], ["cat", "ads"], ["adsorption", "cat"], ["adsorption"]]),
    ("H_AnionSteric", [["anion", "steric"], ["anion", "confinement"], ["st_a"], ["steric_a"], ["lambda_a"], ["h_"]]),
    ("I_AnionDonnan", [["anion", "electro"], ["anion", "donnan"], ["do_a"], ["electro_a"], ["i_"]]),
    ("J_AnionHydr", [["anion", "hydr"], ["hy_a"], ["hydr_a"], ["j_"]]),
    ("K_AnionPeclet", [["anion", "peclet"], ["anion", "pe"], ["pe_a"], ["peclet_a"], ["k_"]]),
    ("L_CatSteric", [["cation", "steric"], ["cation", "confinement"], ["cat", "steric"], ["st_c"], ["steric_c"], ["lambda_c"], ["l_"]]),
    ("M_CatDonnan", [["cation", "electro"], ["cation", "donnan"], ["cat", "electro"], ["do_c"], ["electro_c"], ["m_"]]),
    ("N_CatHydr", [["cation", "hydr"], ["cat", "hydr"], ["hy_c"], ["hydr_c"], ["n_"]]),
    ("O_CatPeclet", [["cation", "peclet"], ["cation", "pe"], ["cat", "pe"], ["pe_c"], ["peclet_c"], ["o_"]]),
]

matched_features = {}
used_cols = set()

for label, kw_groups in [(s[0], s[1]) for s in feature_specs]:
    excl = next((s[2] for s in feature_specs if s[0] == label and len(s) > 2), [])
    found = None
    for kws in kw_groups:
        for col in df.columns:
            if col in used_cols:
                continue
            c_low = str(col).lower()
            if all(k.lower() in c_low for k in kws) and not any(e.lower() in c_low for e in excl):
                found = col
                break
        if found:
            break
    if found:
        matched_features[label] = found
        used_cols.add(found)

# Match the target rejection column R
target_col = None
for kws in [["rejection"], ["r_actual"], ["r_exp"], ["target_r"], ["rej"]]:
    c = find_col(df.columns, kws, exclude=["base", "pred", "resi"])
    if c and c not in used_cols:
        target_col = c
        break
if target_col is None and "R" in df.columns:
    target_col = "R"

# Match grouping and metadata columns (Number, Membrane, Salt/Anion/Cation, DOI)
id_col = find_col(df.columns, ["number"]) or find_col(df.columns, ["exp", "id"]) or find_col(df.columns, ["pair"])
mem_col = find_col(df.columns, ["membrane"], exclude=["charge", "pore", "thick"]) or find_col(df.columns, ["mem_name"]) or find_col(df.columns, ["nf"])
salt_col = find_col(df.columns, ["salt"]) or find_col(df.columns, ["electrolyte"])
anion_col = find_col(df.columns, ["anion"], exclude=["steric", "peclet", "pe", "hydr", "electro", "donnan", "mass", "mw", "ads", "rad", "val", "diff"])
cation_col = find_col(df.columns, ["cation"], exclude=["steric", "peclet", "pe", "hydr", "electro", "donnan", "mass", "mw", "ads", "rad", "val", "diff"])
target_ion_col = find_col(df.columns, ["target", "ion"]) or find_col(df.columns, ["ion"])
doi_col = find_col(df.columns, ["doi"]) or find_col(df.columns, ["study"]) or find_col(df.columns, ["ref"])

print("\n--- Matched Columns Check ---")
for k, v in matched_features.items():
    print(f"  {k:18s} -> {v}")
print(f"  Target Rejection   -> {target_col}")
print(f"  Experiment ID      -> {id_col}")
print(f"  Membrane Column    -> {mem_col}")
print(f"  Salt / Anion / Cat -> {salt_col} / {anion_col} / {cation_col} (Target ion: {target_ion_col})")

# If fewer than 12 features are matched by keywords, use |rho|<=0.8 collinearity screening of numeric columns as a fallback and print a notification
if len(matched_features) < 12:
    print(f"\n[Info] Keyword matcher found {len(matched_features)} columns. Running automatic numeric descriptor detection...")
    meta_exclude = {target_col, id_col, mem_col, salt_col, anion_col, cation_col, target_ion_col, doi_col, "pH", "Time"}
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in meta_exclude and "unnamed" not in str(c).lower()]
    print("  Candidate numeric columns:", num_cols)

X_cols = list(matched_features.values())
short_names = {v: k for k, v in matched_features.items()}

# Standardize target units (convert to 0-1 for RMSE/MAE calculations consistent with Table S5, and report percentages)
y_raw = df[target_col].astype(float).values
is_percent = np.nanmax(y_raw) > 1.5
y = y_raw / 100.0 if is_percent else y_raw.copy()

pe_a_col = matched_features["K_AnionPeclet"]
pe_c_col = matched_features["O_CatPeclet"]

# ==============================================================================
# 3. Determine the exact count and distribution of Pe = 999 (or near-zero diffusion sentinel values >= 990)
# ==============================================================================
pe_a_vals = df[pe_a_col].astype(float).values
pe_c_vals = df[pe_c_col].astype(float).values

mask_pe_a_999 = np.isclose(pe_a_vals, 999.0, atol=1.0) | (pe_a_vals >= 990.0)
mask_pe_c_999 = np.isclose(pe_c_vals, 999.0, atol=1.0) | (pe_c_vals >= 990.0)
mask_any_999 = mask_pe_a_999 | mask_pe_c_999
mask_both_999 = mask_pe_a_999 & mask_pe_c_999

finite_pe_a = pe_a_vals[~mask_pe_a_999]
finite_pe_c = pe_c_vals[~mask_pe_c_999]

print("\n" + "=" * 85)
print("PART 1: EXACT COUNT & DISTRIBUTION OF Pe = 999 SENTINEL CASES (N = 278)")
print("=" * 85)
print(f"Total single-salt rows: N = {len(df)}")
print(f"  Anion Pe = 999 ({pe_a_col})  : {mask_pe_a_999.sum()} / {len(df)} ({100.0 * mask_pe_a_999.mean():.2f}%)")
print(f"  Cation Pe = 999 ({pe_c_col}) : {mask_pe_c_999.sum()} / {len(df)} ({100.0 * mask_pe_c_999.mean():.2f}%)")
print(f"  Both Anion & Cation Pe = 999 : {mask_both_999.sum()} / {len(df)} ({100.0 * mask_both_999.mean():.2f}%)")
print(f"  Any Pe = 999 (Union)         : {mask_any_999.sum()} / {len(df)} ({100.0 * mask_any_999.mean():.2f}%)")
print(f"  Strictly finite Pe subset    : {(~mask_any_999).sum()} / {len(df)} ({100.0 * (~mask_any_999).mean():.2f}%)")
print(f"  Max finite Anion Pe (excluding 999)  : {np.nanmax(finite_pe_a):.4f} (95th pct: {np.nanpercentile(finite_pe_a, 95):.4f})")
print(f"  Max finite Cation Pe (excluding 999) : {np.nanmax(finite_pe_c):.4f} (95th pct: {np.nanpercentile(finite_pe_c, 95):.4f})")
print(f"  Mean Rejection when Anion Pe = 999   : {y[mask_pe_a_999].mean()*100:.2f}% ± {y[mask_pe_a_999].std()*100:.2f}%")
print(f"  Mean Rejection when Anion Pe < 999   : {y[~mask_pe_a_999].mean()*100:.2f}% ± {y[~mask_pe_a_999].std()*100:.2f}%")


# ==============================================================================
# 4. Evaluation function: 20 MC (80:20) + 5-Fold Experiment-ID Grouped + SHAP ranking
# ==============================================================================
def evaluate_rf_and_shap(X_df, y_vec, groups=None, n_trees=200, random_state=42):
    X_mat = X_df.values.astype(float)

    # 20 Monte Carlo 80:20 splits
    ss = ShuffleSplit(n_splits=20, test_size=0.20, random_state=random_state)
    mc_r2, mc_rmse, mc_mae = [], [], []
    for tr_idx, te_idx in ss.split(X_mat):
        rf = RandomForestRegressor(n_estimators=n_trees, random_state=random_state, n_jobs=-1)
        rf.fit(X_mat[tr_idx], y_vec[tr_idx])
        pred = rf.predict(X_mat[te_idx])
        mc_r2.append(r2_score(y_vec[te_idx], pred))
        mc_rmse.append(np.sqrt(mean_squared_error(y_vec[te_idx], pred)))
        mc_mae.append(mean_absolute_error(y_vec[te_idx], pred))

    # 5-fold Experiment-ID paired CV (if groups available)
    grp_r2, grp_rmse, grp_mae = [], [], []
    if groups is not None and len(np.unique(groups)) >= 5:
        gkf = GroupKFold(n_splits=5)
        for tr_idx, te_idx in gkf.split(X_mat, y_vec, groups):
            rf = RandomForestRegressor(n_estimators=n_trees, random_state=random_state, n_jobs=-1)
            rf.fit(X_mat[tr_idx], y_vec[tr_idx])
            pred = rf.predict(X_mat[te_idx])
            grp_r2.append(r2_score(y_vec[te_idx], pred))
            grp_rmse.append(np.sqrt(mean_squared_error(y_vec[te_idx], pred)))
            grp_mae.append(mean_absolute_error(y_vec[te_idx], pred))

    # Full-fit SHAP (in percent scale 0-100 to match Figure 2d MAS scale)
    rf_full = RandomForestRegressor(n_estimators=n_trees, random_state=random_state, n_jobs=-1)
    rf_full.fit(X_mat, y_vec * 100.0)
    if HAS_SHAP:
        explainer = shap.TreeExplainer(rf_full)
        shap_vals = explainer.shap_values(X_mat)
        mas = np.mean(np.abs(shap_vals), axis=0)
    else:
        mas = rf_full.feature_importances_ * 100.0

    mas_series = pd.Series(mas, index=[short_names.get(c, c) for c in X_df.columns]).sort_values(ascending=False)
    return {
        "mc_r2": (np.mean(mc_r2), np.std(mc_r2)),
        "mc_rmse": (np.mean(mc_rmse), np.std(mc_rmse)),
        "mc_mae": (np.mean(mc_mae), np.std(mc_mae)),
        "grp_r2": (np.mean(grp_r2), np.std(grp_r2)) if grp_r2 else (np.nan, np.nan),
        "grp_rmse": (np.mean(grp_rmse), np.std(grp_rmse)) if grp_rmse else (np.nan, np.nan),
        "mas": mas_series,
        "mas_raw": pd.Series(mas, index=[short_names.get(c, c) for c in X_df.columns]),
    }


groups_all = df[id_col].values if id_col else np.arange(len(df)) // 2
X_orig = df[X_cols].copy()

# Treatment 1: Original Pe = 999 encoding (Baseline)
res_orig = evaluate_rf_and_shap(X_orig, y, groups=groups_all)

# Treatment 2: Physically bounded convective fraction transformation phi_conv = Pe / (1 + Pe) in [0, 1] (smoothly approaches 1.0 as Pe -> inf, without artificial constants)
X_bounded = X_orig.copy()
for col, mask999 in [(pe_a_col, mask_pe_a_999), (pe_c_col, mask_pe_c_999)]:
    v = X_bounded[col].astype(float).values
    v_pos = np.clip(v, 0.0, None)
    phi = np.where(mask999, 1.0, v_pos / (1.0 + v_pos))
    X_bounded[col] = phi
res_bounded = evaluate_rf_and_shap(X_bounded, y, groups=groups_all)

# Treatment 3: Physically motivated asymptotic logarithmic transformation for hindered diffusion ln(1 + Pe_asymp), anchoring near-zero diffusion at a finite physical upper bound (2 * max_finite_Pe)
X_logpe = X_orig.copy()
max_fa = np.nanmax(finite_pe_a)
max_fc = np.nanmax(finite_pe_c)
X_logpe[pe_a_col] = np.log1p(np.where(mask_pe_a_999, 2.0 * max_fa, np.clip(pe_a_vals, 0.0, None)))
X_logpe[pe_c_col] = np.log1p(np.where(mask_pe_c_999, 2.0 * max_fc, np.clip(pe_c_vals, 0.0, None)))
res_logpe = evaluate_rf_and_shap(X_logpe, y, groups=groups_all)

# Treatment 4: Exclude all samples with Pe = 999 (Strictly finite-Pe subset)
mask_finite = ~mask_any_999
res_finite = evaluate_rf_and_shap(X_orig.loc[mask_finite], y[mask_finite], groups=groups_all[mask_finite])

# Treatment 5: Remove both Péclet descriptors (use only the remaining 10 features to test whether anion steric confinement remains the top-ranked descriptor without Pe)
X_no_pe = X_orig.drop(columns=[pe_a_col, pe_c_col])
res_no_pe = evaluate_rf_and_shap(X_no_pe, y, groups=groups_all)

print("\n" + "=" * 85)
print("PART 2: SENSITIVITY OF Pe = 999 ENCODING & ALTERNATIVE PHYSICAL TREATMENTS")
print("=" * 85)
summary_rows = []
for name, n_sub, res in [
    ("1. Baseline encoding (Pe = 999 sentinel)", len(df), res_orig),
    ("2. Bounded convective fraction Pe/(1+Pe) in [0,1]", len(df), res_bounded),
    ("3. Asymptotic log-Peclet ln(1 + Pe_asymp)", len(df), res_logpe),
    ("4. Strictly finite-Pe subset (exclude all Pe=999)", int(mask_finite.sum()), res_finite),
    ("5. Ablation removing both Peclet descriptors", len(df), res_no_pe),
]:
    top3 = ", ".join([f"{k} ({v:.2f})" for k, v in res["mas"].iloc[:3].items()])
    rho_sp = np.nan
    if len(res["mas_raw"]) == len(res_orig["mas_raw"]):
        rho_sp, _ = spearmanr(res_orig["mas_raw"].values, res["mas_raw"].values)
    summary_rows.append({
        "Treatment": name,
        "N": n_sub,
        "20-MC Test R2": f"{res['mc_r2'][0]:.3f} ± {res['mc_r2'][1]:.3f}",
        "20-MC RMSE": f"{res['mc_rmse'][0]:.3f} ± {res['mc_rmse'][1]:.3f}",
        "Exp-ID 5F R2": f"{res['grp_r2'][0]:.3f} ± {res['grp_r2'][1]:.3f}",
        "Spearman Rank rho": f"{rho_sp:.4f}" if not np.isnan(rho_sp) else "N/A",
        "Top-3 SHAP (MAS, %)": top3,
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))

print("\n--- Full 12-Descriptor SHAP Ranking Comparison (MAS in % points) ---")
rank_cmp = pd.DataFrame({
    "Baseline_MAS(Pe=999)": res_orig["mas_raw"],
    "Bounded_MAS(Pe/(1+Pe))": res_bounded["mas_raw"],
    "AsympLog_MAS(ln(1+Pe))": res_logpe["mas_raw"],
    "FiniteSubset_MAS(Pe<999)": res_finite["mas_raw"],
}).sort_values("Baseline_MAS(Pe=999)", ascending=False)
print(rank_cmp.round(3).to_string())


# ==============================================================================
# 5. Common-anion and common-membrane subsets and stratified mechanistic comparisons
# ==============================================================================
print("\n" + "=" * 85)
print("PART 3: COMMON-ANION, COMMON-MEMBRANE & PHYSICOCHEMICAL STRATIFICATIONS")
print("=" * 85)

# Automatically identify or reconstruct anion categories using anion hydration/molar mass (e.g., Cl- vs SO4^2- vs NO3-)
if anion_col and anion_col in df.columns:
    df["_Anion_Group"] = df[anion_col].astype(str)
elif salt_col and salt_col in df.columns:
    def parse_anion(s):
        s = str(s)
        for an in ["SO4", "Cl", "NO3", "CO3", "HCO3", "F", "Br", "PO4"]:
            if an in s:
                return an
        return s
    df["_Anion_Group"] = df[salt_col].apply(parse_anion)
else:
    # If string columns have been removed, reconstruct common-anion groups using discrete unique values of anion hydration descriptor J
    hydr_a = df[matched_features["J_AnionHydr"]].round(4)
    df["_Anion_Group"] = "AnionHydr_" + hydr_a.astype(str)

# Automatically identify or reconstruct membrane groups using contact angle A and surface charge B
if mem_col and mem_col in df.columns:
    df["_Mem_Group"] = df[mem_col].astype(str)
else:
    wca = df[matched_features["A_ContactAngle"]].round(1)
    df["_Mem_Group"] = "MemWCA_" + wca.astype(str)


# Automatically identify cation groups using the cation column or discrete values of cation molar mass F
if cation_col and cation_col in df.columns:
    df["_Cation_Group"] = df[cation_col].astype(str)
elif "F_CatMolarMass" in matched_features:
    mw_c = df[matched_features["F_CatMolarMass"]].round(2)
    df["_Cation_Group"] = "CatMW_" + mw_c.astype(str)
else:
    df["_Cation_Group"] = "UnknownCation"

print("\n[A] Stratification by Anion Identity (Group counts & Rejection stats):")
for grp, sub in df.groupby("_Anion_Group"):
    if len(sub) >= 6:
        r_vals = sub[target_col].astype(float)
        if not is_percent:
            r_vals = r_vals * 100.0
        pe999_cnt = (np.isclose(sub[pe_a_col], 999.0, atol=1.0) | (sub[pe_a_col] >= 990.0)).sum()
        print(f"  Anion = {str(grp):20s} | N = {len(sub):3d} | Pe_anion=999: {pe999_cnt:3d} | Rejection = {r_vals.mean():.2f}% ± {r_vals.std():.2f}% (range: {r_vals.min():.1f}% to {r_vals.max():.1f}%)")

print("\n[B] Within-Subset SHAP Hierarchy in Major COMMON-ANION Subsets (N >= 25):")
for grp, sub in df.groupby("_Anion_Group"):
    if len(sub) >= 25:
        X_sub = sub[X_cols]
        y_sub = sub[target_col].astype(float).values
        y_sub = y_sub / 100.0 if is_percent else y_sub
        rf_sub = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        rf_sub.fit(X_sub.values, y_sub * 100.0)
        if HAS_SHAP:
            sv = shap.TreeExplainer(rf_sub).shap_values(X_sub.values)
            mas_sub = pd.Series(np.mean(np.abs(sv), axis=0), index=[short_names[c] for c in X_cols]).sort_values(ascending=False)
        else:
            mas_sub = pd.Series(rf_sub.feature_importances_ * 100.0, index=[short_names[c] for c in X_cols]).sort_values(ascending=False)
        # Also calculate the within-subset Spearman correlation between anion steric confinement H and target rejection
        rho_h, p_h = spearmanr(sub[matched_features["H_AnionSteric"]], y_sub)
        rho_n, p_n = spearmanr(sub[matched_features["N_CatHydr"]], y_sub)
        rho_l, p_l = spearmanr(sub[matched_features["L_CatSteric"]], y_sub)
        top5_str = ", ".join([f"{k}:{v:.2f}" for k, v in mas_sub.iloc[:5].items()])
        print(f"  Common-Anion [{grp}] (N={len(sub)}):")
        print(f"    Top-5 SHAP (MAS %): {top5_str}")
        print(f"    Within-subset Spearman with R: H_AnionSteric={rho_h:+.3f} (p={p_h:.3g}), L_CatSteric={rho_l:+.3f} (p={p_l:.3g}), N_CatHydr={rho_n:+.3f} (p={p_n:.3g})")

print("\n[C] Within-Subset SHAP Hierarchy in Major COMMON-MEMBRANE Subsets (N >= 20):")
for grp, sub in df.groupby("_Mem_Group"):
    if len(sub) >= 20:
        X_sub = sub[X_cols]
        y_sub = sub[target_col].astype(float).values
        y_sub = y_sub / 100.0 if is_percent else y_sub
        rf_sub = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        rf_sub.fit(X_sub.values, y_sub * 100.0)
        if HAS_SHAP:
            sv = shap.TreeExplainer(rf_sub).shap_values(X_sub.values)
            mas_sub = pd.Series(np.mean(np.abs(sv), axis=0), index=[short_names[c] for c in X_cols]).sort_values(ascending=False)
        else:
            mas_sub = pd.Series(rf_sub.feature_importances_ * 100.0, index=[short_names[c] for c in X_cols]).sort_values(ascending=False)
        rho_h, p_h = spearmanr(sub[matched_features["H_AnionSteric"]], y_sub)
        rho_k, p_k = spearmanr(sub[pe_a_col], y_sub)
        top5_str = ", ".join([f"{k}:{v:.2f}" for k, v in mas_sub.iloc[:5].items()])
        print(f"  Common-Membrane [{grp}] (N={len(sub)}):")
        print(f"    Top-5 SHAP (MAS %): {top5_str}")
        print(f"    Within-subset Spearman with R: H_AnionSteric={rho_h:+.3f} (p={p_h:.3g}), K_AnionPeclet={rho_k:+.3f} (p={p_k:.3g})")

print("\n[D] Stratification by Cation Identity / Hydration & Surface Charge Regimes:")
for grp, sub in df.groupby("_Cation_Group"):
    if len(sub) >= 6:
        r_vals = sub[target_col].astype(float) * (1.0 if is_percent else 100.0)
        hydr_c = sub[matched_features["N_CatHydr"]].mean()
        print(f"  Cation = {str(grp):18s} | N = {len(sub):3d} | CatHydr(N) = {hydr_c:.3f} | Rejection = {r_vals.mean():.2f}% ± {r_vals.std():.2f}%")


# Stratify by membrane surface charge B quantiles or positive/negative charge regimes
surf_q = df[matched_features["B_SurfCharge"]].astype(float)
q_bins = pd.qcut(surf_q, q=3, duplicates="drop")
print("\n[E] Stratification by Membrane Surface Charge Tertiles (Zeta-derived wall charge):")
for b, sub in df.groupby(q_bins, observed=False):
    r_vals = sub[target_col].astype(float) * (1.0 if is_percent else 100.0)
    rho_h, _ = spearmanr(sub[matched_features["H_AnionSteric"]], r_vals)
    print(f"  Charge bin {str(b):24s} | N = {len(sub):3d} | Rejection = {r_vals.mean():.2f}% ± {r_vals.std():.2f}% | Spearman(H_AnionSteric, R) = {rho_h:+.3f}")

# Save the supplementary results table as a CSV file for direct inclusion in the Supplementary Material
out_csv = os.path.join(BASE_DIR, "Table_Comment4_Pe999_and_Stratification.csv")
summary_df.to_csv(out_csv, index=False)
print(f"\n[Saved] Sensitivity summary exported to: {out_csv}")
print("=" * 85)
'''




'''
# -*- coding: utf-8 -*-
"""
Plot Figure S9 for Comment 4:
Sensitivity analysis of Pe = 999 sentinel encoding and stratified SHAP hierarchy
across common-anion, common-membrane, cation, and surface-charge subsets (N = 278).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ================= Global scientific plotting style (Nature / ACS style) =================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.9
plt.rcParams['xtick.labelsize'] = 8.5
plt.rcParams['ytick.labelsize'] = 8.5
plt.rcParams['axes.labelsize'] = 9.5
plt.rcParams['axes.titlesize'] = 10.0
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 600

# Color definitions for three physical descriptor categories (Anion / Cation / Membrane)
COLOR_ANION = '#D55E00'     # Warm orange-red: anion descriptors (H, I, J, K)
COLOR_CATION = '#0072B2'    # Deep ocean blue: cation descriptors (F, G, L, M, N, O)
COLOR_MEMB = '#009E73'      # Emerald green: membrane surface descriptors (A, B)

DESC_CATEGORY = {
    'H_AnionSteric': 'Anion', 'K_AnionPeclet': 'Anion',
    'J_AnionHydr': 'Anion', 'I_AnionDonnan': 'Anion',
    'N_CatHydr': 'Cation', 'L_CatSteric': 'Cation',
    'M_CatDonnan': 'Cation', 'O_CatPeclet': 'Cation',
    'F_CatMolarMass': 'Cation', 'G_CatAdsEnergy': 'Cation',
    'A_ContactAngle': 'Membrane', 'B_SurfCharge': 'Membrane'
}

SHORT_LABELS = {
    'H_AnionSteric': 'H: Anion Steric',
    'K_AnionPeclet': 'K: Anion Péclet',
    'N_CatHydr': 'N: Cation Hydr.',
    'L_CatSteric': 'L: Cation Steric',
    'A_ContactAngle': 'A: Contact Angle',
    'M_CatDonnan': 'M: Cation Donnan',
    'B_SurfCharge': 'B: Surface Charge',
    'O_CatPeclet': 'O: Cation Péclet',
    'J_AnionHydr': 'J: Anion Hydr.',
    'F_CatMolarMass': 'F: Cation Mass',
    'I_AnionDonnan': 'I: Anion Donnan',
    'G_CatAdsEnergy': 'G: Cation Ads. E'
}

def get_desc_color(desc_name):
    cat = DESC_CATEGORY.get(desc_name, 'Cation')
    if cat == 'Anion':
        return COLOR_ANION
    elif cat == 'Membrane':
        return COLOR_MEMB
    return COLOR_CATION


def main():
    fig = plt.figure(figsize=(13.5, 9.2))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[1.05, 1.0],
                  wspace=0.26, hspace=0.34)

    # =========================================================================
    # Panel (a): 12-Descriptor SHAP Ranking Stability under Pe = 999 Treatments
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])

    descriptors = [
        'H_AnionSteric', 'K_AnionPeclet', 'N_CatHydr', 'L_CatSteric',
        'A_ContactAngle', 'M_CatDonnan', 'B_SurfCharge', 'O_CatPeclet',
        'J_AnionHydr', 'F_CatMolarMass', 'I_AnionDonnan', 'G_CatAdsEnergy'
    ][::-1]  # Reverse the order so that the largest value appears at the top

    mas_baseline = [16.335, 5.860, 1.456, 1.350, 1.164, 0.955, 0.941, 0.924, 0.544, 0.420, 0.365, 0.317][::-1]
    mas_bounded  = [16.250, 5.564, 1.662, 1.426, 1.088, 0.934, 1.134, 0.929, 0.690, 0.394, 0.354, 0.332][::-1]
    mas_log      = [16.250, 5.564, 1.662, 1.426, 1.088, 0.934, 1.134, 0.929, 0.689, 0.394, 0.354, 0.332][::-1]
    mas_finite   = [16.436, 6.086, 2.049, 1.226, 1.161, 1.130, 1.150, 0.915, 0.431, 0.357, 0.352, 0.351][::-1]

    y = np.arange(len(descriptors))
    h = 0.20

    ax_a.barh(y + 1.5*h, mas_baseline, height=h, color='#2B3A67', label='1. Baseline (Pe = 999 sentinel, N=278): R²=0.788')
    ax_a.barh(y + 0.5*h, mas_bounded,  height=h, color='#496A81', label='2. Bounded fraction Pe/(1+Pe) ∈ [0,1]: ρ=0.979, R²=0.769')
    ax_a.barh(y - 0.5*h, mas_log,      height=h, color='#66999B', label='3. Asymptotic ln(1+Pe): ρ=0.979, R²=0.769')
    ax_a.barh(y - 1.5*h, mas_finite,   height=h, color='#B3AF8F', label='4. Strictly finite subset (Pe < 999, N=247): ρ=0.993, R²=0.805')

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([SHORT_LABELS[d] for d in descriptors], fontweight='medium')
    # Color the y-axis labels by descriptor category
    for ticklabel, d in zip(ax_a.get_yticklabels(), descriptors):
        ticklabel.set_color(get_desc_color(d))

    ax_a.set_xlabel('Mean Absolute SHAP Value (MAS, % points of rejection)', fontweight='bold')
    ax_a.set_title('(a) Ranking Stability Under Alternative Treatments of Pe = 999',
                   loc='left', fontweight='bold', pad=8)
    ax_a.set_xlim(0, 19.2)
    ax_a.grid(axis='x', linestyle='--', alpha=0.35)
    ax_a.legend(loc='lower right', fontsize=7.6, frameon=True, facecolor='#FAFAFA', edgecolor='#CCCCCC')


    # Add an inset text box summarizing Pe = 999 counts and the ablation experiment
    info_text = (
        "Sentinel Pe = 999 Audit (N = 278):\n"
        "• Anion Pe = 999: 6 / 278 (2.16%)\n"
        "  (Rejection: 97.3±3.2% vs. 70.2±24.8%)\n"
        "• Cation Pe = 999: 30 / 278 (10.79%)\n"
        "• Strictly finite subset: 247 / 278 (88.85%)\n"
        "• Full Pe ablation: 5-fold R² drops to 0.671"
    )
    ax_a.text(0.43, 0.42, info_text, transform=ax_a.transAxes, fontsize=7.8,
              verticalalignment='center', bbox=dict(boxstyle='round,pad=0.45',
              facecolor='#FFF8EB', edgecolor='#D55E00', alpha=0.92, lw=0.8))

    # =========================================================================
    # Panel (b): Within-Subset Top-5 SHAP in Major COMMON-ANION Subsets
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])

    ca_groups = [
        ('Global Pooled\n(N = 278)', [
            ('H_AnionSteric', 16.34), ('K_AnionPeclet', 5.86),
            ('N_CatHydr', 1.46), ('L_CatSteric', 1.35), ('A_ContactAngle', 1.16)
        ]),
        ('Common-Anion I\nMonovalent (Cl⁻)\n(J=138.8, N = 96)', [
            ('A_ContactAngle', 9.65), ('B_SurfCharge', 2.60),
            ('M_CatDonnan', 2.57), ('O_CatPeclet', 2.25), ('K_AnionPeclet', 1.98)
        ]),
        ('Common-Anion II\nMonovalent (NO₃⁻/Cl⁻)\n(J=141.1, N = 72)', [
            ('M_CatDonnan', 5.76), ('B_SurfCharge', 3.22),
            ('F_CatMolarMass', 2.89), ('N_CatHydr', 2.83), ('H_AnionSteric', 2.69)
        ]),
        ('Common-Anion III\nDivalent (SO₄²⁻)\n(J=393.3, N = 92)', [
            ('K_AnionPeclet', 8.40), ('L_CatSteric', 1.07),
            ('O_CatPeclet', 1.06), ('F_CatMolarMass', 0.81), ('M_CatDonnan', 0.73)
        ])
    ]

    x_positions = np.arange(len(ca_groups))
    bar_w = 0.14
    offsets = [-2*bar_w, -1*bar_w, 0, 1*bar_w, 2*bar_w]

    for g_idx, (g_title, top5) in enumerate(ca_groups):
        for r_idx, (desc, val) in enumerate(top5):
            xpos = x_positions[g_idx] + offsets[r_idx]
            col = get_desc_color(desc)
            bar = ax_b.bar(xpos, val, width=bar_w*0.88, color=col, edgecolor='white', linewidth=0.5)
            short_code = desc.split('_')[0]
            ax_b.text(xpos, val + 0.28, f"{short_code}\n({val:.1f})",
                      ha='center', va='bottom', fontsize=6.8, fontweight='bold', color=col)

    ax_b.set_xticks(x_positions)
    ax_b.set_xticklabels([g[0] for g in ca_groups], fontsize=8.0, fontweight='medium')
    ax_b.set_ylabel('Within-Subset SHAP (MAS, % points)', fontweight='bold')
    ax_b.set_title('(b) Top-5 SHAP Shift Within Common-Anion Subsets',
                   loc='left', fontweight='bold', pad=8)
    ax_b.set_ylim(0, 19.0)
    ax_b.grid(axis='y', linestyle='--', alpha=0.35)

    # Legend explaining the three physical descriptor categories represented by colors
    legend_patches = [
        mpatches.Patch(color=COLOR_ANION, label='Paired-Anion Descriptors (H, I, J, K)'),
        mpatches.Patch(color=COLOR_CATION, label='Counter-Cation Descriptors (F, G, L, M, N, O)'),
        mpatches.Patch(color=COLOR_MEMB, label='Membrane Interfacial Descriptors (A, B)')
    ]
    ax_b.legend(handles=legend_patches, loc='upper right', fontsize=7.5, frameon=True, facecolor='#FAFAFA')

    # =========================================================================
    # Panel (c): Within-Subset Top-5 SHAP in Major COMMON-MEMBRANE Subsets
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])

    cm_groups = [
        ('Membrane Family 1\n(WCA = 32.0°, N = 30)\n[Cation-Varying]', [
            ('N_CatHydr', 3.49), ('F_CatMolarMass', 3.37),
            ('L_CatSteric', 2.79), ('O_CatPeclet', 2.52), ('M_CatDonnan', 0.41)
        ]),
        ('Membrane Family 2\n(WCA = 37.1°, N = 114)\n[Mixed Mono/Divalent Anions]', [
            ('H_AnionSteric', 10.62), ('J_AnionHydr', 8.24),
            ('K_AnionPeclet', 3.25), ('O_CatPeclet', 2.33), ('L_CatSteric', 0.87)
        ]),
        ('Membrane Family 3\n(WCA = 51.0°, N = 32)\n[Cation-Varying]', [
            ('M_CatDonnan', 5.58), ('F_CatMolarMass', 3.41),
            ('N_CatHydr', 3.41), ('I_AnionDonnan', 1.59), ('B_SurfCharge', 1.58)
        ]),
        ('Membrane Family 4\n(WCA = 60.1°, N = 46)\n[Flux & Cation-Varying]', [
            ('K_AnionPeclet', 8.53), ('L_CatSteric', 1.95),
            ('M_CatDonnan', 1.33), ('F_CatMolarMass', 1.26), ('N_CatHydr', 1.16)
        ])
    ]

    x_pos_c = np.arange(len(cm_groups))
    for g_idx, (g_title, top5) in enumerate(cm_groups):
        for r_idx, (desc, val) in enumerate(top5):
            xpos = x_pos_c[g_idx] + offsets[r_idx]
            col = get_desc_color(desc)
            ax_c.bar(xpos, val, width=bar_w*0.88, color=col, edgecolor='white', linewidth=0.5)
            short_code = desc.split('_')[0]
            ax_c.text(xpos, val + 0.22, f"{short_code}\n({val:.1f})",
                      ha='center', va='bottom', fontsize=6.8, fontweight='bold', color=col)

    ax_c.set_xticks(x_pos_c)
    ax_c.set_xticklabels([g[0] for g in cm_groups], fontsize=7.8, fontweight='medium')
    ax_c.set_ylabel('Within-Subset SHAP (MAS, % points)', fontweight='bold')
    ax_c.set_title('(c) Top-5 SHAP Shift Within Common-Membrane Subsets',
                   loc='left', fontweight='bold', pad=8)
    ax_c.set_ylim(0, 12.8)
    ax_c.grid(axis='y', linestyle='--', alpha=0.35)

    # =========================================================================
    # Panel (d): Stratification by Surface Charge Tertiles & Cation Hydration
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])

    strat_labels = [
        'Low Neg. Charge\n(-0.56 to -0.08 C/m²)\n[N = 92]',
        'Mid Neg. Charge\n(-1.08 to -0.56 C/m²)\n[N = 88]',
        'High Neg. Charge\n(-12.7 to -1.08 C/m²)\n[N = 98]',
        'Ca²⁺ Salts\n(Hydr = 622.5)\n[N = 46]',
        'Na⁺ Salts\n(Hydr = 155.2)\n[N = 125]',
        'Mg²⁺ Salts\n(Hydr = 744.3)\n[N = 107]'
    ]
    means = [58.70, 70.67, 82.27, 55.29, 72.83, 75.09]
    sds   = [23.40, 22.74, 22.66, 24.89, 23.41, 24.11]
    colors_d = ['#80B1D3', '#4EB3D3', '#0868AC', '#FDB462', '#FB8072', '#D95F02']

    x_d = np.arange(len(strat_labels))
    bars_d = ax_d.bar(x_d, means, yerr=sds, width=0.56, color=colors_d, alpha=0.88,
                      edgecolor='#333333', linewidth=0.8,
                      error_kw=dict(lw=1.1, capsize=3.5, capthick=1.1, ecolor='#333333'))

    for idx, (m, sd) in enumerate(zip(means, sds)):
        ax_d.text(x_d[idx], m + sd + 2.0, f"{m:.1f}%\n(±{sd:.1f})",
                  ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#222222')

 
    # Separator: surface charge tertiles on the left and cation hydration strata on the right
    ax_d.axvline(2.5, color='#666666', linestyle='--', linewidth=1.0)
    ax_d.text(1.0, 114, 'ζ-Derived Wall Charge Tertiles\n(Spearman ρ_H = +0.51 to +0.63)',
              ha='center', va='center', fontsize=8.0, fontweight='bold', color='#0868AC',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='#F0F8FF', edgecolor='#0868AC', lw=0.7))
    ax_d.text(4.0, 114, 'Counter-Cation Identity & Hydration\n(Stronger hydration Mg²⁺ > Ca²⁺)',
              ha='center', va='center', fontsize=8.0, fontweight='bold', color='#D95F02',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF5EE', edgecolor='#D95F02', lw=0.7))

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(strat_labels, fontsize=7.5, fontweight='medium')
    ax_d.set_ylabel('Salt Rejection (% ± SD)', fontweight='bold')
    ax_d.set_title('(d) Rejection Stratified by Wall Charge Tertiles & Cation Hydration',
                   loc='left', fontweight='bold', pad=8)
    ax_d.set_ylim(0, 125)
    ax_d.grid(axis='y', linestyle='--', alpha=0.35)

    plt.tight_layout()
    out_png = os.path.join(os.getcwd(), 'Figure_S9_Comment4.png')
    out_pdf = os.path.join(os.getcwd(), 'Figure_S9_Comment4.pdf')
    plt.savefig(out_png, dpi=600, bbox_inches='tight')
    plt.savefig(out_pdf, bbox_inches='tight')
    print(f"[Saved] High-resolution Figure S9 saved to:\n  {out_png}\n  {out_pdf}")
    plt.show()


if __name__ == '__main__':
    main()
'''


'''
# -*- coding: utf-8 -*-
"""
Generate Figure_S9_Comment4 (.png and .pdf) AND export all underlying panel data
to response4_4figures.xlsx (with 4 sheets corresponding to the 4 panels).
Zero font warnings & automatic file-lock protection on Windows.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ================= Global scientific plotting style  =================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Arial'
plt.rcParams['mathtext.it'] = 'Arial:italic'
plt.rcParams['mathtext.bf'] = 'Arial:bold'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.9
plt.rcParams['xtick.labelsize'] = 8.5
plt.rcParams['ytick.labelsize'] = 8.5
plt.rcParams['axes.labelsize'] = 9.5
plt.rcParams['axes.titlesize'] = 10.0
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 600

COLOR_ANION = '#D55E00'     # Warm orange-red: paired-anion descriptors (H, I, J, K)
COLOR_CATION = '#0072B2'    # Deep ocean blue: counter-cation descriptors (F, G, L, M, N, O)
COLOR_MEMB = '#009E73'      # Emerald green: membrane surface property descriptors (A, B)

DESC_CATEGORY = {
    'H_AnionSteric': 'Anion', 'K_AnionPeclet': 'Anion',
    'J_AnionHydr': 'Anion', 'I_AnionDonnan': 'Anion',
    'N_CatHydr': 'Cation', 'L_CatSteric': 'Cation',
    'M_CatDonnan': 'Cation', 'O_CatPeclet': 'Cation',
    'F_CatMolarMass': 'Cation', 'G_CatAdsEnergy': 'Cation',
    'A_ContactAngle': 'Membrane', 'B_SurfCharge': 'Membrane'
}

SHORT_LABELS = {
    'H_AnionSteric': 'H: Anion Steric',
    'K_AnionPeclet': 'K: Anion Péclet',
    'N_CatHydr': 'N: Cation Hydr.',
    'L_CatSteric': 'L: Cation Steric',
    'A_ContactAngle': 'A: Contact Angle',
    'M_CatDonnan': 'M: Cation Donnan',
    'B_SurfCharge': 'B: Surface Charge',
    'O_CatPeclet': 'O: Cation Péclet',
    'J_AnionHydr': 'J: Anion Hydr.',
    'F_CatMolarMass': 'F: Cation Mass',
    'I_AnionDonnan': 'I: Anion Donnan',
    'G_CatAdsEnergy': 'G: Cation Ads. E'
}


def get_desc_color(desc_name):
    cat = DESC_CATEGORY.get(desc_name, 'Cation')
    if cat == 'Anion':
        return COLOR_ANION
    elif cat == 'Membrane':
        return COLOR_MEMB
    return COLOR_CATION


def export_excel_and_plot():
    # =========================================================================
    # 1. Construct data tables (DataFrames) for the four panels
    # =========================================================================
    descriptors_ordered = [
        'H_AnionSteric', 'K_AnionPeclet', 'N_CatHydr', 'L_CatSteric',
        'A_ContactAngle', 'M_CatDonnan', 'B_SurfCharge', 'O_CatPeclet',
        'J_AnionHydr', 'F_CatMolarMass', 'I_AnionDonnan', 'G_CatAdsEnergy'
    ]

    mas_baseline = [16.335, 5.860, 1.456, 1.350, 1.164, 0.955, 0.941, 0.924, 0.544, 0.420, 0.365, 0.317]
    mas_bounded  = [16.250, 5.564, 1.662, 1.426, 1.088, 0.934, 1.134, 0.929, 0.690, 0.394, 0.354, 0.332]
    mas_log      = [16.250, 5.564, 1.662, 1.426, 1.088, 0.934, 1.134, 0.929, 0.689, 0.394, 0.354, 0.332]
    mas_finite   = [16.436, 6.086, 2.049, 1.226, 1.161, 1.130, 1.150, 0.915, 0.431, 0.357, 0.352, 0.351]
    mas_ablation = [16.070, np.nan, 1.471, 1.500, 1.385, 1.475, 2.650, np.nan, 2.000, 0.671, 0.531, 0.440]

    df_fig_a = pd.DataFrame({
        'Descriptor_Code': descriptors_ordered,
        'Descriptor_Label': [SHORT_LABELS[d] for d in descriptors_ordered],
        'Descriptor_Category': [DESC_CATEGORY[d] for d in descriptors_ordered],
        '1_Baseline_Pe999_MAS (N=278, R2=0.788)': mas_baseline,
        '2_Bounded_Pe_over_1plusPe_MAS (N=278, rho=0.979, R2=0.769)': mas_bounded,
        '3_Asymptotic_ln1plusPe_MAS (N=278, rho=0.979, R2=0.769)': mas_log,
        '4_Strictly_Finite_Pe_Subset_MAS (N=247, rho=0.993, R2=0.805)': mas_finite,
        '5_Full_Pe_Ablation_MAS (N=278, R2=0.671)': mas_ablation
    })


    # Panel (b) data 
    ca_groups = [
        ('Global Pooled\n(N = 278)', 'Global Pooled (N = 278)', 278, 6, 70.79, 24.71, [
            ('H_AnionSteric', 16.34), ('K_AnionPeclet', 5.86),
            ('N_CatHydr', 1.46), ('L_CatSteric', 1.35), ('A_ContactAngle', 1.16)
        ]),
        ('Common-Anion I\nMonovalent ($\\mathrm{Cl^{-}}$)\n(J=138.8, N = 96)',
         'Common-Anion I Monovalent Cl- (J=138.8, N = 96)', 96, 2, 67.94, 20.98, [
            ('A_ContactAngle', 9.65), ('B_SurfCharge', 2.60),
            ('M_CatDonnan', 2.57), ('O_CatPeclet', 2.25), ('K_AnionPeclet', 1.98)
        ]),
        ('Common-Anion II\nMonovalent ($\\mathrm{NO_{3}^{-}/Cl^{-}}$)\n(J=141.1, N = 72)',
         'Common-Anion II Monovalent NO3-/Cl- (J=141.1, N = 72)', 72, 0, 51.32, 18.96, [
            ('M_CatDonnan', 5.76), ('B_SurfCharge', 3.22),
            ('F_CatMolarMass', 2.89), ('N_CatHydr', 2.83), ('H_AnionSteric', 2.69)
        ]),
        ('Common-Anion III\nDivalent ($\\mathrm{SO_{4}^{2-}}$)\n(J=393.3, N = 92)',
         'Common-Anion III Divalent SO4^2- (J=393.3, N = 92)', 92, 4, 90.28, 18.33, [
            ('K_AnionPeclet', 8.40), ('L_CatSteric', 1.07),
            ('O_CatPeclet', 1.06), ('F_CatMolarMass', 0.81), ('M_CatDonnan', 0.73)
        ])
    ]
    rows_b = []
    for plot_title, excel_title, n_val, pe999_cnt, r_mean, r_sd, top5 in ca_groups:
        for rank_idx, (desc, mas_val) in enumerate(top5, start=1):
            rows_b.append({
                'Common_Anion_Subset': excel_title,
                'Sample_Size_N': n_val,
                'Anion_Pe999_Count': pe999_cnt,
                'Subset_Mean_Rejection_%': r_mean,
                'Subset_SD_Rejection_%': r_sd,
                'Within_Subset_SHAP_Rank': rank_idx,
                'Descriptor_Code': desc,
                'Descriptor_Label': SHORT_LABELS[desc],
                'Descriptor_Category': DESC_CATEGORY[desc],
                'MAS_%_points': mas_val
            })
    df_fig_b = pd.DataFrame(rows_b)

    # Panel (c) data
    cm_groups = [
        ('Membrane Family 1\n(WCA = 32.0°, N = 30)\n[Cation-Varying]', 32.0, 30, 0, [
            ('N_CatHydr', 3.49), ('F_CatMolarMass', 3.37),
            ('L_CatSteric', 2.79), ('O_CatPeclet', 2.52), ('M_CatDonnan', 0.41)
        ]),
        ('Membrane Family 2\n(WCA = 37.1°, N = 114)\n[Mixed Mono/Divalent Anions]', 37.1, 114, 0, [
            ('H_AnionSteric', 10.62), ('J_AnionHydr', 8.24),
            ('K_AnionPeclet', 3.25), ('O_CatPeclet', 2.33), ('L_CatSteric', 0.87)
        ]),
        ('Membrane Family 3\n(WCA = 51.0°, N = 32)\n[Cation-Varying]', 51.0, 32, 0, [
            ('M_CatDonnan', 5.58), ('F_CatMolarMass', 3.41),
            ('N_CatHydr', 3.41), ('I_AnionDonnan', 1.59), ('B_SurfCharge', 1.58)
        ]),
        ('Membrane Family 4\n(WCA = 60.1°, N = 46)\n[Flux & Cation-Varying]', 60.1, 46, 0, [
            ('K_AnionPeclet', 8.53), ('L_CatSteric', 1.95),
            ('M_CatDonnan', 1.33), ('F_CatMolarMass', 1.26), ('N_CatHydr', 1.16)
        ])
    ]
    rows_c = []
    for title, wca, n_val, pe999_cnt, top5 in cm_groups:
        clean_title = title.replace('\n', ' ')
        for rank_idx, (desc, mas_val) in enumerate(top5, start=1):
            rows_c.append({
                'Common_Membrane_Subset': clean_title,
                'Water_Contact_Angle_deg': wca,
                'Sample_Size_N': n_val,
                'Anion_Pe999_Count': pe999_cnt,
                'Within_Subset_SHAP_Rank': rank_idx,
                'Descriptor_Code': desc,
                'Descriptor_Label': SHORT_LABELS[desc],
                'Descriptor_Category': DESC_CATEGORY[desc],
                'MAS_%_points': mas_val
            })
    df_fig_c = pd.DataFrame(rows_c)

    # Panel (d) data
    strat_labels_plot = [
        'Low Neg. Charge\n(-0.56 to -0.08 $\\mathrm{C/m^{2}}$)\n[N = 92]',
        'Mid Neg. Charge\n(-1.08 to -0.56 $\\mathrm{C/m^{2}}$)\n[N = 88]',
        'High Neg. Charge\n(-12.7 to -1.08 $\\mathrm{C/m^{2}}$)\n[N = 98]',
        '$\\mathrm{Ca^{2+}}$ Salts\n(Hydr = 622.5)\n[N = 46]',
        '$\\mathrm{Na^{+}}$ Salts\n(Hydr = 155.2)\n[N = 125]',
        '$\\mathrm{Mg^{2+}}$ Salts\n(Hydr = 744.3)\n[N = 107]'
    ]
    strat_labels_excel = [
        'Low Neg. Charge (-0.56 to -0.08 C/m2) [N = 92]',
        'Mid Neg. Charge (-1.08 to -0.56 C/m2) [N = 88]',
        'High Neg. Charge (-12.7 to -1.08 C/m2) [N = 98]',
        'Ca2+ Salts (Hydr = 622.5) [N = 46]',
        'Na+ Salts (Hydr = 155.2) [N = 125]',
        'Mg2+ Salts (Hydr = 744.3) [N = 107]'
    ]
    means_d = [58.70, 70.67, 82.27, 55.29, 72.83, 75.09]
    sds_d   = [23.40, 22.74, 22.66, 24.89, 23.41, 24.11]
    ns_d    = [92, 88, 98, 46, 125, 107]
    types_d = [
        'Zeta-Derived Surface Charge Tertile',
        'Zeta-Derived Surface Charge Tertile',
        'Zeta-Derived Surface Charge Tertile',
        'Counter-Cation Identity & Hydration',
        'Counter-Cation Identity & Hydration',
        'Counter-Cation Identity & Hydration'
    ]
    rho_h_d = [0.513, 0.625, 0.509, 0.449, 0.680, 0.728]

    df_fig_d = pd.DataFrame({
        'Stratification_Category': types_d,
        'Subgroup_Label': strat_labels_excel,
        'Sample_Size_N': ns_d,
        'Mean_Rejection_%': means_d,
        'SD_Rejection_%': sds_d,
        'Spearman_Rho_with_H_AnionSteric': rho_h_d
    })

    # =========================================================================
    # 2. Export to four corresponding sheets in response4_4figures.xlsx
    # =========================================================================
    excel_path = os.path.join(os.getcwd(), 'response4_4figures.xlsx')
    try:
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            df_fig_a.to_excel(writer, sheet_name='FigS9a_Pe999_Sensitivity', index=False)
            df_fig_b.to_excel(writer, sheet_name='FigS9b_Common_Anion', index=False)
            df_fig_c.to_excel(writer, sheet_name='FigS9c_Common_Membrane', index=False)
            df_fig_d.to_excel(writer, sheet_name='FigS9d_Charge_Cation', index=False)

            for ws in writer.book.worksheets:
                for col_cells in ws.columns:
                    max_len = max(len(str(c.value or '')) for c in col_cells)
                    col_letter = col_cells[0].column_letter
                    ws.column_dimensions[col_letter].width = min(max_len + 3, 48)
        print(f"[Saved Excel] 4 sheets exported to:\n  {excel_path}")
    except PermissionError:
        alt_excel = os.path.join(os.getcwd(), 'response4_4figures_new.xlsx')
        with pd.ExcelWriter(alt_excel, engine='openpyxl') as writer:
            df_fig_a.to_excel(writer, sheet_name='FigS9a_Pe999_Sensitivity', index=False)
            df_fig_b.to_excel(writer, sheet_name='FigS9b_Common_Anion', index=False)
            df_fig_c.to_excel(writer, sheet_name='FigS9c_Common_Membrane', index=False)
            df_fig_d.to_excel(writer, sheet_name='FigS9d_Charge_Cation', index=False)
        print(f"[Notice] Original Excel is open; saved to:\n  {alt_excel}")

    # =========================================================================
    # 3. Generate the four-panel composite figure Figure_S9_Comment4 (.png & .pdf)
    # =========================================================================
    fig = plt.figure(figsize=(13.5, 9.2))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[1.05, 1.0],
                  wspace=0.26, hspace=0.34)

    # ---- Panel (a) ----
    ax_a = fig.add_subplot(gs[0, 0])
    desc_rev = descriptors_ordered[::-1]
    y = np.arange(len(desc_rev))
    h = 0.20

    ax_a.barh(y + 1.5*h, mas_baseline[::-1], height=h, color='#2B3A67',
              label='1. Baseline (Pe = 999 sentinel, N=278): $R^{2}$=0.788')
    ax_a.barh(y + 0.5*h, mas_bounded[::-1], height=h, color='#496A81',
              label='2. Bounded fraction Pe/(1+Pe) in [0,1]: $\\rho$=0.979, $R^{2}$=0.769')
    ax_a.barh(y - 0.5*h, mas_log[::-1], height=h, color='#66999B',
              label='3. Asymptotic ln(1+Pe): $\\rho$=0.979, $R^{2}$=0.769')
    ax_a.barh(y - 1.5*h, mas_finite[::-1], height=h, color='#B3AF8F',
              label='4. Strictly finite subset (Pe < 999, N=247): $\\rho$=0.993, $R^{2}$=0.805')

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([SHORT_LABELS[d] for d in desc_rev], fontweight='medium')
    for ticklabel, d in zip(ax_a.get_yticklabels(), desc_rev):
        ticklabel.set_color(get_desc_color(d))

    ax_a.set_xlabel('Mean Absolute SHAP Value (MAS, % points of rejection)', fontweight='bold')
    ax_a.set_title('(a) Ranking Stability Under Alternative Treatments of Pe = 999',
                   loc='left', fontweight='bold', pad=8)
    ax_a.set_xlim(0, 19.2)
    ax_a.grid(axis='x', linestyle='--', alpha=0.35)
    ax_a.legend(loc='lower right', fontsize=7.6, frameon=True, facecolor='#FAFAFA', edgecolor='#CCCCCC')

    info_text = (
        "Sentinel Pe = 999 Audit (N = 278):\n"
        "• Anion Pe = 999: 6 / 278 (2.16%)\n"
        "  (Rejection: 97.3±3.2% vs. 70.2±24.8%)\n"
        "• Cation Pe = 999: 30 / 278 (10.79%)\n"
        "• Strictly finite subset: 247 / 278 (88.85%)\n"
        "• Full Pe ablation: 5-fold $R^{2}$ drops to 0.671"
    )
    ax_a.text(0.43, 0.42, info_text, transform=ax_a.transAxes, fontsize=7.8,
              verticalalignment='center', bbox=dict(boxstyle='round,pad=0.45',
              facecolor='#FFF8EB', edgecolor='#D55E00', alpha=0.92, lw=0.8))

    # ---- Panel (b) ----
    ax_b = fig.add_subplot(gs[0, 1])
    x_positions = np.arange(len(ca_groups))
    bar_w = 0.14
    offsets = [-2*bar_w, -1*bar_w, 0, 1*bar_w, 2*bar_w]

    for g_idx, item in enumerate(ca_groups):
        top5 = item[6]
        for r_idx, (desc, val) in enumerate(top5):
            xpos = x_positions[g_idx] + offsets[r_idx]
            col = get_desc_color(desc)
            ax_b.bar(xpos, val, width=bar_w*0.88, color=col, edgecolor='white', linewidth=0.5)
            short_code = desc.split('_')[0]
            ax_b.text(xpos, val + 0.28, f"{short_code}\n({val:.1f})",
                      ha='center', va='bottom', fontsize=6.8, fontweight='bold', color=col)

    ax_b.set_xticks(x_positions)
    ax_b.set_xticklabels([g[0] for g in ca_groups], fontsize=8.0, fontweight='medium')
    ax_b.set_ylabel('Within-Subset SHAP (MAS, % points)', fontweight='bold')
    ax_b.set_title('(b) Top-5 SHAP Shift Within Common-Anion Subsets',
                   loc='left', fontweight='bold', pad=8)
    ax_b.set_ylim(0, 19.0)
    ax_b.grid(axis='y', linestyle='--', alpha=0.35)

    legend_patches = [
        mpatches.Patch(color=COLOR_ANION, label='Paired-Anion Descriptors (H, I, J, K)'),
        mpatches.Patch(color=COLOR_CATION, label='Counter-Cation Descriptors (F, G, L, M, N, O)'),
        mpatches.Patch(color=COLOR_MEMB, label='Membrane Interfacial Descriptors (A, B)')
    ]
    ax_b.legend(handles=legend_patches, loc='upper right', fontsize=7.5, frameon=True, facecolor='#FAFAFA')

    # ---- Panel (c) ----
    ax_c = fig.add_subplot(gs[1, 0])
    x_pos_c = np.arange(len(cm_groups))
    for g_idx, item in enumerate(cm_groups):
        top5 = item[4]
        for r_idx, (desc, val) in enumerate(top5):
            xpos = x_pos_c[g_idx] + offsets[r_idx]
            col = get_desc_color(desc)
            ax_c.bar(xpos, val, width=bar_w*0.88, color=col, edgecolor='white', linewidth=0.5)
            short_code = desc.split('_')[0]
            ax_c.text(xpos, val + 0.22, f"{short_code}\n({val:.1f})",
                      ha='center', va='bottom', fontsize=6.8, fontweight='bold', color=col)

    ax_c.set_xticks(x_pos_c)
    ax_c.set_xticklabels([g[0] for g in cm_groups], fontsize=7.8, fontweight='medium')
    ax_c.set_ylabel('Within-Subset SHAP (MAS, % points)', fontweight='bold')
    ax_c.set_title('(c) Top-5 SHAP Shift Within Common-Membrane Subsets',
                   loc='left', fontweight='bold', pad=8)
    ax_c.set_ylim(0, 12.8)
    ax_c.grid(axis='y', linestyle='--', alpha=0.35)

    # ---- Panel (d) ----
    ax_d = fig.add_subplot(gs[1, 1])
    colors_d = ['#80B1D3', '#4EB3D3', '#0868AC', '#FDB462', '#FB8072', '#D95F02']
    x_d = np.arange(len(strat_labels_plot))
    ax_d.bar(x_d, means_d, yerr=sds_d, width=0.56, color=colors_d, alpha=0.88,
             edgecolor='#333333', linewidth=0.8,
             error_kw=dict(lw=1.1, capsize=3.5, capthick=1.1, ecolor='#333333'))

    for idx, (m, sd) in enumerate(zip(means_d, sds_d)):
        ax_d.text(x_d[idx], m + sd + 2.0, f"{m:.1f}%\n(±{sd:.1f})",
                  ha='center', va='bottom', fontsize=7.2, fontweight='bold', color='#222222')

    ax_d.axvline(2.5, color='#666666', linestyle='--', linewidth=1.0)
    ax_d.text(1.0, 114, '$\\zeta$-Derived Wall Charge Tertiles\n(Spearman $\\rho_{H}$ = +0.51 to +0.63)',
              ha='center', va='center', fontsize=8.0, fontweight='bold', color='#0868AC',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='#F0F8FF', edgecolor='#0868AC', lw=0.7))
    ax_d.text(4.0, 114, 'Counter-Cation Identity & Hydration\n(Stronger hydration $\\mathrm{Mg^{2+} > Ca^{2+}}$)',
              ha='center', va='center', fontsize=8.0, fontweight='bold', color='#D95F02',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF5EE', edgecolor='#D95F02', lw=0.7))

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(strat_labels_plot, fontsize=7.5, fontweight='medium')
    ax_d.set_ylabel('Salt Rejection (% ± SD)', fontweight='bold')
    ax_d.set_title('(d) Rejection Stratified by Wall Charge Tertiles & Cation Hydration',
                   loc='left', fontweight='bold', pad=8)
    ax_d.set_ylim(0, 125)
    ax_d.grid(axis='y', linestyle='--', alpha=0.35)

    out_png = os.path.join(os.getcwd(), 'Figure_S9_Comment4.png')
    out_pdf = os.path.join(os.getcwd(), 'Figure_S9_Comment4.pdf')
    plt.savefig(out_png, dpi=600, bbox_inches='tight')
    print(f"[Saved PNG] {out_png}")

    try:
        plt.savefig(out_pdf, bbox_inches='tight')
        print(f"[Saved PDF] {out_pdf}")
    except PermissionError:
        alt_pdf = os.path.join(os.getcwd(), 'Figure_S9_Comment4_new.pdf')
        plt.savefig(alt_pdf, bbox_inches='tight')
        print(f"[Notice] Original PDF is open in another app; saved to:\n  {alt_pdf}")


if __name__ == '__main__':
    export_excel_and_plot()
'''




# -*- coding: utf-8 -*-
"""
Generate Figure_S9_Comment4 (.png and .pdf) AND export all underlying panel data
to response4_4figures.xlsx (with 4 sheets corresponding to the 4 panels).
Fixed:
1. Removed erroneous NO3- label (both monovalent subsets are Cl- groups).
2. Fixed text box overlap in Panel (a) and Panel (d).
3. Fixed x-axis tick label overlap in Panel (d) and bar label spacing in Panels (b,c).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ================= Global scientific plotting style (Arial-compatible mathematical notation) =================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Arial'
plt.rcParams['mathtext.it'] = 'Arial:italic'
plt.rcParams['mathtext.bf'] = 'Arial:bold'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.9
plt.rcParams['xtick.labelsize'] = 8.2
plt.rcParams['ytick.labelsize'] = 8.5
plt.rcParams['axes.labelsize'] = 9.5
plt.rcParams['axes.titlesize'] = 10.0
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 600


COLOR_ANION = '#D55E00'     # Warm orange-red: paired-anion descriptors (H, I, J, K)
COLOR_CATION = '#0072B2'    # Deep ocean blue: counter-cation descriptors (F, G, L, M, N, O)
COLOR_MEMB = '#009E73'      # Emerald green: membrane surface property descriptors (A, B)

DESC_CATEGORY = {
    'H_AnionSteric': 'Anion', 'K_AnionPeclet': 'Anion',
    'J_AnionHydr': 'Anion', 'I_AnionDonnan': 'Anion',
    'N_CatHydr': 'Cation', 'L_CatSteric': 'Cation',
    'M_CatDonnan': 'Cation', 'O_CatPeclet': 'Cation',
    'F_CatMolarMass': 'Cation', 'G_CatAdsEnergy': 'Cation',
    'A_ContactAngle': 'Membrane', 'B_SurfCharge': 'Membrane'
}

SHORT_LABELS = {
    'H_AnionSteric': 'H: Anion Steric',
    'K_AnionPeclet': 'K: Anion Péclet',
    'N_CatHydr': 'N: Cation Hydr.',
    'L_CatSteric': 'L: Cation Steric',
    'A_ContactAngle': 'A: Contact Angle',
    'M_CatDonnan': 'M: Cation Donnan',
    'B_SurfCharge': 'B: Surface Charge',
    'O_CatPeclet': 'O: Cation Péclet',
    'J_AnionHydr': 'J: Anion Hydr.',
    'F_CatMolarMass': 'F: Cation Mass',
    'I_AnionDonnan': 'I: Anion Donnan',
    'G_CatAdsEnergy': 'G: Cation Ads. E'
}


def get_desc_color(desc_name):
    cat = DESC_CATEGORY.get(desc_name, 'Cation')
    if cat == 'Anion':
        return COLOR_ANION
    elif cat == 'Membrane':
        return COLOR_MEMB
    return COLOR_CATION


def export_excel_and_plot():
    # =========================================================================
    # 1. Construct data tables (DataFrames) for the four panels
    # =========================================================================
    descriptors_ordered = [
        'H_AnionSteric', 'K_AnionPeclet', 'N_CatHydr', 'L_CatSteric',
        'A_ContactAngle', 'M_CatDonnan', 'B_SurfCharge', 'O_CatPeclet',
        'J_AnionHydr', 'F_CatMolarMass', 'I_AnionDonnan', 'G_CatAdsEnergy'
    ]

    mas_baseline = [16.335, 5.860, 1.456, 1.350, 1.164, 0.955, 0.941, 0.924, 0.544, 0.420, 0.365, 0.317]
    mas_bounded  = [16.250, 5.564, 1.662, 1.426, 1.088, 0.934, 1.134, 0.929, 0.690, 0.394, 0.354, 0.332]
    mas_log      = [16.250, 5.564, 1.662, 1.426, 1.088, 0.934, 1.134, 0.929, 0.689, 0.394, 0.354, 0.332]
    mas_finite   = [16.436, 6.086, 2.049, 1.226, 1.161, 1.130, 1.150, 0.915, 0.431, 0.357, 0.352, 0.351]
    mas_ablation = [16.070, np.nan, 1.471, 1.500, 1.385, 1.475, 2.650, np.nan, 2.000, 0.671, 0.531, 0.440]

    df_fig_a = pd.DataFrame({
        'Descriptor_Code': descriptors_ordered,
        'Descriptor_Label': [SHORT_LABELS[d] for d in descriptors_ordered],
        'Descriptor_Category': [DESC_CATEGORY[d] for d in descriptors_ordered],
        '1_Baseline_Pe999_MAS (N=278, R2=0.788)': mas_baseline,
        '2_Bounded_Pe_over_1plusPe_MAS (N=278, rho=0.979, R2=0.769)': mas_bounded,
        '3_Asymptotic_ln1plusPe_MAS (N=278, rho=0.979, R2=0.769)': mas_log,
        '4_Strictly_Finite_Pe_Subset_MAS (N=247, rho=0.993, R2=0.805)': mas_finite,
        '5_Full_Pe_Ablation_MAS (N=278, R2=0.671)': mas_ablation
    })

    # Panel (b) data: corrected to Monovalent Cl- Group I / II and Divalent SO4^2-
    ca_groups = [
        ('Global Pooled\n(N = 278)', 'Global Pooled (N = 278)', 278, 6, 70.79, 24.71, [
            ('H_AnionSteric', 16.34), ('K_AnionPeclet', 5.86),
            ('N_CatHydr', 1.46), ('L_CatSteric', 1.35), ('A_ContactAngle', 1.16)
        ]),
        ('Common-Anion I\nMonovalent $\\mathrm{Cl^{-}}$ (I)\n(J = 138.8, N = 96)',
         'Common-Anion I: Monovalent Cl- Group I (J=138.8, N = 96)', 96, 2, 67.94, 20.98, [
            ('A_ContactAngle', 9.65), ('B_SurfCharge', 2.60),
            ('M_CatDonnan', 2.57), ('O_CatPeclet', 2.25), ('K_AnionPeclet', 1.98)
        ]),
        ('Common-Anion II\nMonovalent $\\mathrm{Cl^{-}}$ (II)\n(J = 141.1, N = 72)',
         'Common-Anion II: Monovalent Cl- Group II (J=141.1, N = 72)', 72, 0, 51.32, 18.96, [
            ('M_CatDonnan', 5.76), ('B_SurfCharge', 3.22),
            ('F_CatMolarMass', 2.89), ('N_CatHydr', 2.83), ('H_AnionSteric', 2.69)
        ]),
        ('Common-Anion III\nDivalent $\\mathrm{SO_{4}^{2-}}$\n(J = 393.3, N = 92)',
         'Common-Anion III: Divalent SO4^2- (J=393.3, N = 92)', 92, 4, 90.28, 18.33, [
            ('K_AnionPeclet', 8.40), ('L_CatSteric', 1.07),
            ('O_CatPeclet', 1.06), ('F_CatMolarMass', 0.81), ('M_CatDonnan', 0.73)
        ])
    ]
    rows_b = []
    for plot_title, excel_title, n_val, pe999_cnt, r_mean, r_sd, top5 in ca_groups:
        for rank_idx, (desc, mas_val) in enumerate(top5, start=1):
            rows_b.append({
                'Common_Anion_Subset': excel_title,
                'Sample_Size_N': n_val,
                'Anion_Pe999_Count': pe999_cnt,
                'Subset_Mean_Rejection_%': r_mean,
                'Subset_SD_Rejection_%': r_sd,
                'Within_Subset_SHAP_Rank': rank_idx,
                'Descriptor_Code': desc,
                'Descriptor_Label': SHORT_LABELS[desc],
                'Descriptor_Category': DESC_CATEGORY[desc],
                'MAS_%_points': mas_val
            })
    df_fig_b = pd.DataFrame(rows_b)

    # Panel (c) data
    cm_groups = [
        ('Membrane Family 1\n(WCA = 32.0°, N = 30)\n[Cation-Varying]', 32.0, 30, 0, [
            ('N_CatHydr', 3.49), ('F_CatMolarMass', 3.37),
            ('L_CatSteric', 2.79), ('O_CatPeclet', 2.52), ('M_CatDonnan', 0.41)
        ]),
        ('Membrane Family 2\n(WCA = 37.1°, N = 114)\n[Mixed $\\mathrm{Cl^{-}/SO_{4}^{2-}}$]', 37.1, 114, 0, [
            ('H_AnionSteric', 10.62), ('J_AnionHydr', 8.24),
            ('K_AnionPeclet', 3.25), ('O_CatPeclet', 2.33), ('L_CatSteric', 0.87)
        ]),
        ('Membrane Family 3\n(WCA = 51.0°, N = 32)\n[Cation-Varying]', 51.0, 32, 0, [
            ('M_CatDonnan', 5.58), ('F_CatMolarMass', 3.41),
            ('N_CatHydr', 3.41), ('I_AnionDonnan', 1.59), ('B_SurfCharge', 1.58)
        ]),
        ('Membrane Family 4\n(WCA = 60.1°, N = 46)\n[Flux & Cation-Varying]', 60.1, 46, 0, [
            ('K_AnionPeclet', 8.53), ('L_CatSteric', 1.95),
            ('M_CatDonnan', 1.33), ('F_CatMolarMass', 1.26), ('N_CatHydr', 1.16)
        ])
    ]
    rows_c = []
    for title, wca, n_val, pe999_cnt, top5 in cm_groups:
        clean_title = (title.replace('\n', ' ')
                       .replace('$\\mathrm{Cl^{-}/SO_{4}^{2-}}$', 'Cl-/SO4^2-'))
        for rank_idx, (desc, mas_val) in enumerate(top5, start=1):
            rows_c.append({
                'Common_Membrane_Subset': clean_title,
                'Water_Contact_Angle_deg': wca,
                'Sample_Size_N': n_val,
                'Anion_Pe999_Count': pe999_cnt,
                'Within_Subset_SHAP_Rank': rank_idx,
                'Descriptor_Code': desc,
                'Descriptor_Label': SHORT_LABELS[desc],
                'Descriptor_Category': DESC_CATEGORY[desc],
                'MAS_%_points': mas_val
            })
    df_fig_c = pd.DataFrame(rows_c)

    # Panel (d) data: shorten x-axis labels to eliminate horizontal overlap
    strat_labels_plot = [
        'Low Neg. $\\sigma$\n(-0.56 to -0.08)\n[N = 92]',
        'Mid Neg. $\\sigma$\n(-1.08 to -0.56)\n[N = 88]',
        'High Neg. $\\sigma$\n(-12.7 to -1.08)\n[N = 98]',
        '$\\mathrm{Ca^{2+}}$ Salts\n(Hydr = 622.5)\n[N = 46]',
        '$\\mathrm{Na^{+}}$ Salts\n(Hydr = 155.2)\n[N = 125]',
        '$\\mathrm{Mg^{2+}}$ Salts\n(Hydr = 744.3)\n[N = 107]'
    ]
    strat_labels_excel = [
        'Low Neg. Surface Charge (-0.56 to -0.08 C/m2) [N = 92]',
        'Mid Neg. Surface Charge (-1.08 to -0.56 C/m2) [N = 88]',
        'High Neg. Surface Charge (-12.7 to -1.08 C/m2) [N = 98]',
        'Ca2+ Salts (Hydr = 622.5) [N = 46]',
        'Na+ Salts (Hydr = 155.2) [N = 125]',
        'Mg2+ Salts (Hydr = 744.3) [N = 107]'
    ]
    means_d = [58.70, 70.67, 82.27, 55.29, 72.83, 75.09]
    sds_d   = [23.40, 22.74, 22.66, 24.89, 23.41, 24.11]
    ns_d    = [92, 88, 98, 46, 125, 107]
    types_d = [
        'Zeta-Derived Surface Charge Tertile',
        'Zeta-Derived Surface Charge Tertile',
        'Zeta-Derived Surface Charge Tertile',
        'Counter-Cation Identity & Hydration',
        'Counter-Cation Identity & Hydration',
        'Counter-Cation Identity & Hydration'
    ]
    rho_h_d = [0.513, 0.625, 0.509, 0.449, 0.680, 0.728]

    df_fig_d = pd.DataFrame({
        'Stratification_Category': types_d,
        'Subgroup_Label': strat_labels_excel,
        'Sample_Size_N': ns_d,
        'Mean_Rejection_%': means_d,
        'SD_Rejection_%': sds_d,
        'Spearman_Rho_with_H_AnionSteric': rho_h_d
    })

    # =========================================================================
    # 2. Export to four corresponding sheets in response4_4figures.xlsx
    # =========================================================================
    excel_path = os.path.join(os.getcwd(), 'response4_4figures.xlsx')
    try:
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            df_fig_a.to_excel(writer, sheet_name='FigS9a_Pe999_Sensitivity', index=False)
            df_fig_b.to_excel(writer, sheet_name='FigS9b_Common_Anion', index=False)
            df_fig_c.to_excel(writer, sheet_name='FigS9c_Common_Membrane', index=False)
            df_fig_d.to_excel(writer, sheet_name='FigS9d_Charge_Cation', index=False)

            for ws in writer.book.worksheets:
                for col_cells in ws.columns:
                    max_len = max(len(str(c.value or '')) for c in col_cells)
                    col_letter = col_cells[0].column_letter
                    ws.column_dimensions[col_letter].width = min(max_len + 3, 52)
        print(f"[Saved Excel] 4 sheets exported to:\n  {excel_path}")
    except PermissionError:
        alt_excel = os.path.join(os.getcwd(), 'response4_4figures_new.xlsx')
        with pd.ExcelWriter(alt_excel, engine='openpyxl') as writer:
            df_fig_a.to_excel(writer, sheet_name='FigS9a_Pe999_Sensitivity', index=False)
            df_fig_b.to_excel(writer, sheet_name='FigS9b_Common_Anion', index=False)
            df_fig_c.to_excel(writer, sheet_name='FigS9c_Common_Membrane', index=False)
            df_fig_d.to_excel(writer, sheet_name='FigS9d_Charge_Cation', index=False)
        print(f"[Notice] Original Excel is open; saved to:\n  {alt_excel}")

    # =========================================================================
    # 3. Generate the four-panel composite figure for Figure_S9_Comment4 (.png & .pdf)
    # =========================================================================
    fig = plt.figure(figsize=(14.0, 9.5))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1.0], height_ratios=[1.05, 1.0],
                  wspace=0.24, hspace=0.35)

    # ---- Panel (a) ----
    ax_a = fig.add_subplot(gs[0, 0])
    desc_rev = descriptors_ordered[::-1]
    y = np.arange(len(desc_rev))
    h = 0.20

    ax_a.barh(y + 1.5*h, mas_baseline[::-1], height=h, color='#2B3A67',
              label='1. Baseline (Pe = 999 sentinel, N=278): $R^{2}$=0.788')
    ax_a.barh(y + 0.5*h, mas_bounded[::-1], height=h, color='#496A81',
              label='2. Bounded fraction Pe/(1+Pe) in [0,1]: $\\rho$=0.979, $R^{2}$=0.769')
    ax_a.barh(y - 0.5*h, mas_log[::-1], height=h, color='#66999B',
              label='3. Asymptotic ln(1+Pe): $\\rho$=0.979, $R^{2}$=0.769')
    ax_a.barh(y - 1.5*h, mas_finite[::-1], height=h, color='#B3AF8F',
              label='4. Strictly finite subset (Pe < 999, N=247): $\\rho$=0.993, $R^{2}$=0.805')

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([SHORT_LABELS[d] for d in desc_rev], fontweight='medium')
    for ticklabel, d in zip(ax_a.get_yticklabels(), desc_rev):
        ticklabel.set_color(get_desc_color(d))

    ax_a.set_xlabel('Mean Absolute SHAP Value (MAS, % points of rejection)', fontweight='bold')
    ax_a.set_title('(a) Ranking Stability Under Alternative Treatments of Pe = 999',
                   loc='left', fontweight='bold', pad=8)
    ax_a.set_xlim(0, 19.2)
    ax_a.grid(axis='x', linestyle='--', alpha=0.35)
    ax_a.legend(loc='lower right', fontsize=7.4, frameon=True, facecolor='#FAFAFA', edgecolor='#CCCCCC')

    # Move the orange annotation box upward to y=0.58 to avoid overlapping the lower-right legend
    info_text = (
        "Sentinel Pe = 999 Audit (N = 278):\n"
        "• Anion Pe = 999: 6 / 278 (2.16%)\n"
        "  (Rejection: 97.3±3.2% vs. 70.2±24.8%)\n"
        "• Cation Pe = 999: 30 / 278 (10.79%)\n"
        "• Strictly finite subset: 247 / 278 (88.85%)\n"
        "• Full Pe ablation: 5-fold $R^{2}$ drops to 0.671"
    )
    ax_a.text(0.41, 0.58, info_text, transform=ax_a.transAxes, fontsize=7.5,
              verticalalignment='center', bbox=dict(boxstyle='round,pad=0.45',
              facecolor='#FFF8EB', edgecolor='#D55E00', alpha=0.95, lw=0.8))

    # ---- Panel (b) ----
    ax_b = fig.add_subplot(gs[0, 1])
    x_positions = np.arange(len(ca_groups))
    bar_w = 0.155
    offsets = [-2*bar_w, -1*bar_w, 0, 1*bar_w, 2*bar_w]

    for g_idx, item in enumerate(ca_groups):
        top5 = item[6]
        for r_idx, (desc, val) in enumerate(top5):
            xpos = x_positions[g_idx] + offsets[r_idx]
            col = get_desc_color(desc)
            ax_b.bar(xpos, val, width=bar_w*0.84, color=col, edgecolor='white', linewidth=0.5)
            short_code = desc.split('_')[0]
            ax_b.text(xpos, val + 0.25, f"{short_code}\n{val:.1f}",
                      ha='center', va='bottom', fontsize=6.5, fontweight='bold', color=col,
                      linespacing=0.95)

    ax_b.set_xticks(x_positions)
    ax_b.set_xticklabels([g[0] for g in ca_groups], fontsize=7.8, fontweight='medium')
    ax_b.set_ylabel('Within-Subset SHAP (MAS, % points)', fontweight='bold')
    ax_b.set_title('(b) Top-5 SHAP Shift Within Common-Anion Subsets',
                   loc='left', fontweight='bold', pad=8)
    ax_b.set_ylim(0, 19.2)
    ax_b.grid(axis='y', linestyle='--', alpha=0.35)

    legend_patches = [
        mpatches.Patch(color=COLOR_ANION, label='Paired-Anion Descriptors (H, I, J, K)'),
        mpatches.Patch(color=COLOR_CATION, label='Counter-Cation Descriptors (F, G, L, M, N, O)'),
        mpatches.Patch(color=COLOR_MEMB, label='Membrane Interfacial Descriptors (A, B)')
    ]
    ax_b.legend(handles=legend_patches, loc='upper right', fontsize=7.4, frameon=True, facecolor='#FAFAFA')

    # ---- Panel (c) ----
    ax_c = fig.add_subplot(gs[1, 0])
    x_pos_c = np.arange(len(cm_groups))
    for g_idx, item in enumerate(cm_groups):
        top5 = item[4]
        for r_idx, (desc, val) in enumerate(top5):
            xpos = x_pos_c[g_idx] + offsets[r_idx]
            col = get_desc_color(desc)
            ax_c.bar(xpos, val, width=bar_w*0.84, color=col, edgecolor='white', linewidth=0.5)
            short_code = desc.split('_')[0]
            ax_c.text(xpos, val + 0.18, f"{short_code}\n{val:.1f}",
                      ha='center', va='bottom', fontsize=6.5, fontweight='bold', color=col,
                      linespacing=0.95)

    ax_c.set_xticks(x_pos_c)
    ax_c.set_xticklabels([g[0] for g in cm_groups], fontsize=7.8, fontweight='medium')
    ax_c.set_ylabel('Within-Subset SHAP (MAS, % points)', fontweight='bold')
    ax_c.set_title('(c) Top-5 SHAP Shift Within Common-Membrane Subsets',
                   loc='left', fontweight='bold', pad=8)
    ax_c.set_ylim(0, 12.8)
    ax_c.grid(axis='y', linestyle='--', alpha=0.35)

    # ---- Panel (d) ----
    ax_d = fig.add_subplot(gs[1, 1])
    colors_d = ['#80B1D3', '#4EB3D3', '#0868AC', '#FDB462', '#FB8072', '#D95F02']
    x_d = np.arange(len(strat_labels_plot))
    ax_d.bar(x_d, means_d, yerr=sds_d, width=0.54, color=colors_d, alpha=0.88,
             edgecolor='#333333', linewidth=0.8,
             error_kw=dict(lw=1.1, capsize=3.5, capthick=1.1, ecolor='#333333'))

    for idx, (m, sd) in enumerate(zip(means_d, sds_d)):
        ax_d.text(x_d[idx], m + sd + 1.8, f"{m:.1f}%\n(±{sd:.1f})",
                  ha='center', va='bottom', fontsize=7.1, fontweight='bold', color='#222222',
                  linespacing=0.95)

    ax_d.axvline(2.5, color='#666666', linestyle='--', linewidth=1.0)
    # Increase the y-axis upper limit to 134 and position the top annotation boxes at y=123 to avoid overlapping the values above the error bars
    ax_d.text(1.0, 123, '$\\zeta$-Derived Wall Charge Tertiles ($\\mathrm{C/m^{2}}$)\n(Spearman $\\rho_{H}$ = +0.51 to +0.63)',
              ha='center', va='center', fontsize=7.8, fontweight='bold', color='#0868AC',
              bbox=dict(boxstyle='round,pad=0.32', facecolor='#F0F8FF', edgecolor='#0868AC', lw=0.7))
    ax_d.text(4.0, 123, 'Counter-Cation Identity & Hydration\n(Stronger hydration $\\mathrm{Mg^{2+} > Ca^{2+}}$)',
              ha='center', va='center', fontsize=7.8, fontweight='bold', color='#D95F02',
              bbox=dict(boxstyle='round,pad=0.32', facecolor='#FFF5EE', edgecolor='#D95F02', lw=0.7))

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(strat_labels_plot, fontsize=7.4, fontweight='medium')
    ax_d.set_ylabel('Salt Rejection (% ± SD)', fontweight='bold')
    ax_d.set_title('(d) Rejection Stratified by Wall Charge Tertiles & Cation Hydration',
                   loc='left', fontweight='bold', pad=8)
    ax_d.set_ylim(0, 134)
    ax_d.grid(axis='y', linestyle='--', alpha=0.35)

    out_png = os.path.join(os.getcwd(), 'Figure_S9_Comment4.png')
    out_pdf = os.path.join(os.getcwd(), 'Figure_S9_Comment4.pdf')
    plt.savefig(out_png, dpi=600, bbox_inches='tight')
    print(f"[Saved PNG] {out_png}")

    try:
        plt.savefig(out_pdf, bbox_inches='tight')
        print(f"[Saved PDF] {out_pdf}")
    except PermissionError:
        alt_pdf = os.path.join(os.getcwd(), 'Figure_S9_Comment4_new.pdf')
        plt.savefig(alt_pdf, bbox_inches='tight')
        print(f"[Notice] Original PDF is open in another app; saved to:\n  {alt_pdf}")


if __name__ == '__main__':
    export_excel_and_plot()







'''
# -*- coding: utf-8 -*-
"""
Generate 3-panel Figure_S9_Comment4 (.png and .pdf) [Panels a, b, c only]
AND export the underlying data to response4_4figures.xlsx.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec


# ================= Global scientific plotting style  =================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Arial'
plt.rcParams['mathtext.it'] = 'Arial:italic'
plt.rcParams['mathtext.bf'] = 'Arial:bold'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.9
plt.rcParams['xtick.labelsize'] = 8.2
plt.rcParams['ytick.labelsize'] = 8.5
plt.rcParams['axes.labelsize'] = 9.5
plt.rcParams['axes.titlesize'] = 10.0
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 600


COLOR_ANION = '#D55E00'     # Warm orange-red: paired-anion descriptors (H, I, J, K)
COLOR_CATION = '#0072B2'    # Deep ocean blue: counter-cation descriptors (F, G, L, M, N, O)
COLOR_MEMB = '#009E73'      # Emerald green: membrane surface property descriptors (A, B)

DESC_CATEGORY = {
    'H_AnionSteric': 'Anion', 'K_AnionPeclet': 'Anion',
    'J_AnionHydr': 'Anion', 'I_AnionDonnan': 'Anion',
    'N_CatHydr': 'Cation', 'L_CatSteric': 'Cation',
    'M_CatDonnan': 'Cation', 'O_CatPeclet': 'Cation',
    'F_CatMolarMass': 'Cation', 'G_CatAdsEnergy': 'Cation',
    'A_ContactAngle': 'Membrane', 'B_SurfCharge': 'Membrane'
}

SHORT_LABELS = {
    'H_AnionSteric': 'H: Anion Steric',
    'K_AnionPeclet': 'K: Anion Péclet',
    'N_CatHydr': 'N: Cation Hydr.',
    'L_CatSteric': 'L: Cation Steric',
    'A_ContactAngle': 'A: Contact Angle',
    'M_CatDonnan': 'M: Cation Donnan',
    'B_SurfCharge': 'B: Surface Charge',
    'O_CatPeclet': 'O: Cation Péclet',
    'J_AnionHydr': 'J: Anion Hydr.',
    'F_CatMolarMass': 'F: Cation Mass',
    'I_AnionDonnan': 'I: Anion Donnan',
    'G_CatAdsEnergy': 'G: Cation Ads. E'
}


def get_desc_color(desc_name):
    cat = DESC_CATEGORY.get(desc_name, 'Cation')
    if cat == 'Anion':
        return COLOR_ANION
    elif cat == 'Membrane':
        return COLOR_MEMB
    return COLOR_CATION


def export_excel_and_plot():
    # =========================================================================
    # 1. Construct data tables (DataFrames) for the three panels
    # =========================================================================
    descriptors_ordered = [
        'H_AnionSteric', 'K_AnionPeclet', 'N_CatHydr', 'L_CatSteric',
        'A_ContactAngle', 'M_CatDonnan', 'B_SurfCharge', 'O_CatPeclet',
        'J_AnionHydr', 'F_CatMolarMass', 'I_AnionDonnan', 'G_CatAdsEnergy'
    ]

    mas_baseline = [16.335, 5.860, 1.456, 1.350, 1.164, 0.955, 0.941, 0.924, 0.544, 0.420, 0.365, 0.317]
    mas_bounded  = [16.250, 5.564, 1.662, 1.426, 1.088, 0.934, 1.134, 0.929, 0.690, 0.394, 0.354, 0.332]
    mas_log      = [16.250, 5.564, 1.662, 1.426, 1.088, 0.934, 1.134, 0.929, 0.689, 0.394, 0.354, 0.332]
    mas_finite   = [16.436, 6.086, 2.049, 1.226, 1.161, 1.130, 1.150, 0.915, 0.431, 0.357, 0.352, 0.351]
    mas_ablation = [16.070, np.nan, 1.471, 1.500, 1.385, 1.475, 2.650, np.nan, 2.000, 0.671, 0.531, 0.440]

    df_fig_a = pd.DataFrame({
        'Descriptor_Code': descriptors_ordered,
        'Descriptor_Label': [SHORT_LABELS[d] for d in descriptors_ordered],
        'Descriptor_Category': [DESC_CATEGORY[d] for d in descriptors_ordered],
        '1_Baseline_Pe999_MAS (N=278, R2=0.788)': mas_baseline,
        '2_Bounded_Pe_over_1plusPe_MAS (N=278, rho=0.979, R2=0.769)': mas_bounded,
        '3_Asymptotic_ln1plusPe_MAS (N=278, rho=0.979, R2=0.769)': mas_log,
        '4_Strictly_Finite_Pe_Subset_MAS (N=247, rho=0.993, R2=0.805)': mas_finite,
        '5_Full_Pe_Ablation_MAS (N=278, R2=0.671)': mas_ablation
    })

    # Panel (b) data
    ca_groups = [
        ('Global Pooled\n(N = 278)', 'Global Pooled (N = 278)', 278, 6, 70.79, 24.71, [
            ('H_AnionSteric', 16.34), ('K_AnionPeclet', 5.86),
            ('N_CatHydr', 1.46), ('L_CatSteric', 1.35), ('A_ContactAngle', 1.16)
        ]),
        ('Common-Anion I\nMonovalent $\\mathrm{Cl^{-}}$ (I)\n(J = 138.8, N = 96)',
         'Common-Anion I: Monovalent Cl- Group I (J=138.8, N = 96)', 96, 2, 67.94, 20.98, [
            ('A_ContactAngle', 9.65), ('B_SurfCharge', 2.60),
            ('M_CatDonnan', 2.57), ('O_CatPeclet', 2.25), ('K_AnionPeclet', 1.98)
        ]),
        ('Common-Anion II\nMonovalent $\\mathrm{Cl^{-}}$ (II)\n(J = 141.1, N = 72)',
         'Common-Anion II: Monovalent Cl- Group II (J=141.1, N = 72)', 72, 0, 51.32, 18.96, [
            ('M_CatDonnan', 5.76), ('B_SurfCharge', 3.22),
            ('F_CatMolarMass', 2.89), ('N_CatHydr', 2.83), ('H_AnionSteric', 2.69)
        ]),
        ('Common-Anion III\nDivalent $\\mathrm{SO_{4}^{2-}}$\n(J = 393.3, N = 92)',
         'Common-Anion III: Divalent SO4^2- (J=393.3, N = 92)', 92, 4, 90.28, 18.33, [
            ('K_AnionPeclet', 8.40), ('L_CatSteric', 1.07),
            ('O_CatPeclet', 1.06), ('F_CatMolarMass', 0.81), ('M_CatDonnan', 0.73)
        ])
    ]
    rows_b = []
    for plot_title, excel_title, n_val, pe999_cnt, r_mean, r_sd, top5 in ca_groups:
        for rank_idx, (desc, mas_val) in enumerate(top5, start=1):
            rows_b.append({
                'Common_Anion_Subset': excel_title,
                'Sample_Size_N': n_val,
                'Anion_Pe999_Count': pe999_cnt,
                'Subset_Mean_Rejection_%': r_mean,
                'Subset_SD_Rejection_%': r_sd,
                'Within_Subset_SHAP_Rank': rank_idx,
                'Descriptor_Code': desc,
                'Descriptor_Label': SHORT_LABELS[desc],
                'Descriptor_Category': DESC_CATEGORY[desc],
                'MAS_%_points': mas_val
            })
    df_fig_b = pd.DataFrame(rows_b)

    # Panel (c) data
    cm_groups = [
        ('Membrane Family 1\n(WCA = 32.0°, N = 30)\n[Cation-Varying]', 32.0, 30, 0, [
            ('N_CatHydr', 3.49), ('F_CatMolarMass', 3.37),
            ('L_CatSteric', 2.79), ('O_CatPeclet', 2.52), ('M_CatDonnan', 0.41)
        ]),
        ('Membrane Family 2\n(WCA = 37.1°, N = 114)\n[Mixed $\\mathrm{Cl^{-}/SO_{4}^{2-}}$]', 37.1, 114, 0, [
            ('H_AnionSteric', 10.62), ('J_AnionHydr', 8.24),
            ('K_AnionPeclet', 3.25), ('O_CatPeclet', 2.33), ('L_CatSteric', 0.87)
        ]),
        ('Membrane Family 3\n(WCA = 51.0°, N = 32)\n[Cation-Varying]', 51.0, 32, 0, [
            ('M_CatDonnan', 5.58), ('F_CatMolarMass', 3.41),
            ('N_CatHydr', 3.41), ('I_AnionDonnan', 1.59), ('B_SurfCharge', 1.58)
        ]),
        ('Membrane Family 4\n(WCA = 60.1°, N = 46)\n[Flux & Cation-Varying]', 60.1, 46, 0, [
            ('K_AnionPeclet', 8.53), ('L_CatSteric', 1.95),
            ('M_CatDonnan', 1.33), ('F_CatMolarMass', 1.26), ('N_CatHydr', 1.16)
        ])
    ]
    rows_c = []
    for title, wca, n_val, pe999_cnt, top5 in cm_groups:
        clean_title = (title.replace('\n', ' ')
                       .replace('$\\mathrm{Cl^{-}/SO_{4}^{2-}}$', 'Cl-/SO4^2-'))
        for rank_idx, (desc, mas_val) in enumerate(top5, start=1):
            rows_c.append({
                'Common_Membrane_Subset': clean_title,
                'Water_Contact_Angle_deg': wca,
                'Sample_Size_N': n_val,
                'Anion_Pe999_Count': pe999_cnt,
                'Within_Subset_SHAP_Rank': rank_idx,
                'Descriptor_Code': desc,
                'Descriptor_Label': SHORT_LABELS[desc],
                'Descriptor_Category': DESC_CATEGORY[desc],
                'MAS_%_points': mas_val
            })
    df_fig_c = pd.DataFrame(rows_c)

    # =========================================================================
    # 2. Export to three corresponding sheets in response4_4figures.xlsx
    # =========================================================================
    excel_path = os.path.join(os.getcwd(), 'response4_4figures.xlsx')
    try:
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            df_fig_a.to_excel(writer, sheet_name='FigS9a_Pe999_Sensitivity', index=False)
            df_fig_b.to_excel(writer, sheet_name='FigS9b_Common_Anion', index=False)
            df_fig_c.to_excel(writer, sheet_name='FigS9c_Common_Membrane', index=False)

            for ws in writer.book.worksheets:
                for col_cells in ws.columns:
                    max_len = max(len(str(c.value or '')) for c in col_cells)
                    col_letter = col_cells[0].column_letter
                    ws.column_dimensions[col_letter].width = min(max_len + 3, 52)
        print(f"[Saved Excel] 3 sheets exported to:\n  {excel_path}")
    except PermissionError:
        alt_excel = os.path.join(os.getcwd(), 'response4_4figures_new.xlsx')
        with pd.ExcelWriter(alt_excel, engine='openpyxl') as writer:
            df_fig_a.to_excel(writer, sheet_name='FigS9a_Pe999_Sensitivity', index=False)
            df_fig_b.to_excel(writer, sheet_name='FigS9b_Common_Anion', index=False)
            df_fig_c.to_excel(writer, sheet_name='FigS9c_Common_Membrane', index=False)
        print(f"[Notice] Original Excel is open; saved to:\n  {alt_excel}")

    # =========================================================================
    # 3. Generate the three-panel composite figure. Figure_S9_Comment4 (a on the left, b at the upper right, and c at the lower right)
    # =========================================================================
    fig = plt.figure(figsize=(13.8, 8.6))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.08, 1.05], height_ratios=[1.0, 1.0],
                  wspace=0.24, hspace=0.36)

    # ---- Panel (a) occupies the entire left column gs[:, 0] ----
    ax_a = fig.add_subplot(gs[:, 0])
    desc_rev = descriptors_ordered[::-1]
    y = np.arange(len(desc_rev))
    h = 0.20

    ax_a.barh(y + 1.5*h, mas_baseline[::-1], height=h, color='#2B3A67',
              label='1. Baseline (Pe = 999 sentinel, N=278): $R^{2}$=0.788')
    ax_a.barh(y + 0.5*h, mas_bounded[::-1], height=h, color='#496A81',
              label='2. Bounded fraction Pe/(1+Pe) in [0,1]: $\\rho$=0.979, $R^{2}$=0.769')
    ax_a.barh(y - 0.5*h, mas_log[::-1], height=h, color='#66999B',
              label='3. Asymptotic ln(1+Pe): $\\rho$=0.979, $R^{2}$=0.769')
    ax_a.barh(y - 1.5*h, mas_finite[::-1], height=h, color='#B3AF8F',
              label='4. Strictly finite subset (Pe < 999, N=247): $\\rho$=0.993, $R^{2}$=0.805')

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([SHORT_LABELS[d] for d in desc_rev], fontweight='medium')
    for ticklabel, d in zip(ax_a.get_yticklabels(), desc_rev):
        ticklabel.set_color(get_desc_color(d))

    ax_a.set_xlabel('Mean Absolute SHAP Value (MAS, % points of rejection)', fontweight='bold')
    ax_a.set_title('(a) Ranking Stability Under Alternative Treatments of Pe = 999',
                   loc='left', fontweight='bold', pad=10)
    ax_a.set_xlim(0, 19.2)
    ax_a.grid(axis='x', linestyle='--', alpha=0.35)
    ax_a.legend(loc='lower right', fontsize=8.0, frameon=True, facecolor='#FAFAFA', edgecolor='#CCCCCC')

    info_text = (
        "Sentinel Pe = 999 Audit (N = 278):\n"
        "• Anion Pe = 999: 6 / 278 (2.16%)\n"
        "  (Rejection: 97.3±3.2% vs. 70.2±24.8%)\n"
        "• Cation Pe = 999: 30 / 278 (10.79%)\n"
        "• Strictly finite subset: 247 / 278 (88.85%)\n"
        "• Full Pe ablation: 5-fold $R^{2}$ drops to 0.671"
    )
    ax_a.text(0.38, 0.52, info_text, transform=ax_a.transAxes, fontsize=8.2,
              verticalalignment='center', bbox=dict(boxstyle='round,pad=0.55',
              facecolor='#FFF8EB', edgecolor='#D55E00', alpha=0.95, lw=0.9))


    # ---- Panel (b) at the upper right gs[0, 1] ----
    ax_b = fig.add_subplot(gs[0, 1])
    x_positions = np.arange(len(ca_groups))
    bar_w = 0.155
    offsets = [-2*bar_w, -1*bar_w, 0, 1*bar_w, 2*bar_w]

    for g_idx, item in enumerate(ca_groups):
        top5 = item[6]
        for r_idx, (desc, val) in enumerate(top5):
            xpos = x_positions[g_idx] + offsets[r_idx]
            col = get_desc_color(desc)
            ax_b.bar(xpos, val, width=bar_w*0.84, color=col, edgecolor='white', linewidth=0.5)
            short_code = desc.split('_')[0]
            ax_b.text(xpos, val + 0.25, f"{short_code}\n{val:.1f}",
                      ha='center', va='bottom', fontsize=6.6, fontweight='bold', color=col,
                      linespacing=0.95)

    ax_b.set_xticks(x_positions)
    ax_b.set_xticklabels([g[0] for g in ca_groups], fontsize=7.8, fontweight='medium')
    ax_b.set_ylabel('Within-Subset SHAP (MAS, % points)', fontweight='bold')
    ax_b.set_title('(b) Top-5 SHAP Shift Within Common-Anion Subsets',
                   loc='left', fontweight='bold', pad=8)
    ax_b.set_ylim(0, 19.2)
    ax_b.grid(axis='y', linestyle='--', alpha=0.35)

    legend_patches = [
        mpatches.Patch(color=COLOR_ANION, label='Paired-Anion Descriptors (H, I, J, K)'),
        mpatches.Patch(color=COLOR_CATION, label='Counter-Cation Descriptors (F, G, L, M, N, O)'),
        mpatches.Patch(color=COLOR_MEMB, label='Membrane Interfacial Descriptors (A, B)')
    ]
    ax_b.legend(handles=legend_patches, loc='upper right', fontsize=7.5, frameon=True, facecolor='#FAFAFA')


    # ---- Panel (c) at the lower right gs[1, 1] ----
    ax_c = fig.add_subplot(gs[1, 1])
    x_pos_c = np.arange(len(cm_groups))
    for g_idx, item in enumerate(cm_groups):
        top5 = item[4]
        for r_idx, (desc, val) in enumerate(top5):
            xpos = x_pos_c[g_idx] + offsets[r_idx]
            col = get_desc_color(desc)
            ax_c.bar(xpos, val, width=bar_w*0.84, color=col, edgecolor='white', linewidth=0.5)
            short_code = desc.split('_')[0]
            ax_c.text(xpos, val + 0.18, f"{short_code}\n{val:.1f}",
                      ha='center', va='bottom', fontsize=6.6, fontweight='bold', color=col,
                      linespacing=0.95)

    ax_c.set_xticks(x_pos_c)
    ax_c.set_xticklabels([g[0] for g in cm_groups], fontsize=7.8, fontweight='medium')
    ax_c.set_ylabel('Within-Subset SHAP (MAS, % points)', fontweight='bold')
    ax_c.set_title('(c) Top-5 SHAP Shift Within Common-Membrane Subsets',
                   loc='left', fontweight='bold', pad=8)
    ax_c.set_ylim(0, 12.8)
    ax_c.grid(axis='y', linestyle='--', alpha=0.35)

    out_png = os.path.join(os.getcwd(), 'Figure_S9_Comment4.png')
    out_pdf = os.path.join(os.getcwd(), 'Figure_S9_Comment4.pdf')
    plt.savefig(out_png, dpi=600, bbox_inches='tight')
    print(f"[Saved PNG] {out_png}")

    try:
        plt.savefig(out_pdf, bbox_inches='tight')
        print(f"[Saved PDF] {out_pdf}")
    except PermissionError:
        alt_pdf = os.path.join(os.getcwd(), 'Figure_S9_Comment4_new.pdf')
        plt.savefig(alt_pdf, bbox_inches='tight')
        print(f"[Notice] Original PDF is open in another app; saved to:\n  {alt_pdf}")


if __name__ == '__main__':
    export_excel_and_plot()
'''
