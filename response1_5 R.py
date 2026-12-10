# My name is Thomas Wu.
# Today is happy day, of course.
# I wish you can keep going with happiness and positive attitude.
# Clean:Ctrl + Alt + Shift + l

import pandas as pd
import numpy as np

def find_col(columns, keywords):
    for kw in keywords:
        for col in columns:
            if kw.lower() in str(col).lower():
                return col
    return None

def main():
    file_path = "Supplementary_Data_Raw_and_Processed_Datasets.xlsx"
    df_mixed = pd.read_excel(file_path, sheet_name="Sheet3_Mixed")
    df_resi = pd.read_excel(file_path, sheet_name="Sheet14_Mix_Resi_ML")

    print("=== Sheet3_Mixed Columns ===")
    print(list(df_mixed.columns))

    mem_col = find_col(df_mixed.columns, ["membrane", "mem", "type", "model"])
    doi_col = find_col(df_mixed.columns, ["doi", "ref", "source", "author"])
    id_col = find_col(df_mixed.columns, ["number", "id", "no"])
    anion_col = find_col(df_mixed.columns, ["anion", "co-ion", "salt"])
    ph_col = find_col(df_mixed.columns, ["ph"])

    augmented_rows = []
    for idx, row in df_mixed.iterrows():
        t1 = str(row["Targeted ion/cation"]).strip()
        c1 = str(row["Competing ion/cation"]).strip()
        conc_t1 = float(row["Single salt concentration (M)"])
        conc_tot = float(row["Total concentration (M)"])
        conc_c1 = conc_tot - conc_t1

        z1 = abs(float(row["Valence"]))
        z2 = abs(float(row["Valence.1"]))
        za = abs(float(row["Valence.2"]))
        # Electroneutrality ionic strength I = 0.5 * sum(c_i * z_i^2)
        conc_anion = (conc_t1 * z1 + conc_c1 * z2) / za if za > 0 else 0.0
        ionic_strength = 0.5 * (conc_t1 * (z1 ** 2) + conc_c1 * (z2 ** 2) + conc_anion * (za ** 2))

        common_meta = {
            "Exp_Row": idx + 1,
            "Exp_ID": row[id_col] if id_col else idx + 1,
            "Membrane": row[mem_col] if mem_col else "NA",
            "Anion_Info": row[anion_col] if anion_col else f"z_a=-{int(za)}",
            "Valence_Anion": -int(za),
            "P_bar": float(row["Hydraulic pressure (bar)"]),
            "Zeta_mV": float(row["zeta potential (mV)"]),
            "Charge_C_m2": float(row["Charge density (C/m2)"]),
            "pH": row[ph_col] if ph_col else np.nan,
            "DOI": row[doi_col] if doi_col else "NA",
            "Total_Cation_M": conc_tot,
            "Ionic_Strength_M": ionic_strength,
        }

        rej_1 = row.get(t1, np.nan)
        if pd.notna(rej_1):
            d1 = common_meta.copy()
            d1.update({
                "Target": t1,
                "Competitor": c1,
                "z_t": int(z1),
                "z_c": int(z2),
                "beta": z1 / z2,
                "C_t_mM": conc_t1 * 1000.0,
                "C_c_mM": conc_c1 * 1000.0,
                "sigma": conc_t1 / (conc_t1 + conc_c1),
                "delta": float(row["Pore_diffusion coefficient D (10-9m2/s)"]) / max(float(row["Pore_diffusion coefficient D (10-9m2/s).1"]), 1e-9),
                "R_actual": float(rej_1),
            })
            augmented_rows.append(d1)

        rej_2 = row.get(c1, np.nan)
        if pd.notna(rej_2):
            d2 = common_meta.copy()
            d2.update({
                "Target": c1,
                "Competitor": t1,
                "z_t": int(z2),
                "z_c": int(z1),
                "beta": z2 / z1,
                "C_t_mM": conc_c1 * 1000.0,
                "C_c_mM": conc_t1 * 1000.0,
                "sigma": conc_c1 / (conc_t1 + conc_c1),
                "delta": float(row["Pore_diffusion coefficient D (10-9m2/s).1"]) / max(float(row["Pore_diffusion coefficient D (10-9m2/s)"]), 1e-9),
                "R_actual": float(rej_2),
            })
            augmented_rows.append(d2)

    df = pd.DataFrame(augmented_rows)
    df["r"] = df_resi["Residual_Rejection"].values
    df["R_base"] = df["R_actual"] - df["r"]
    df["Pair_System"] = df.apply(lambda x: f"{x['Target']}/{x['Competitor']}", axis=1)
    df["Support_Flag"] = np.where(df["Target"] == "Li+", "Extrapolated (No single-salt Li+)", "In-support")

    df.to_excel("Comment5_144Rows_Full_Check.xlsx", index=False)

    print("\n=== 1. Global & Threshold Counts (N = 144) ===")
    print(f"Total rows: {len(df)}")
    print(f"r < 0 count: {(df['r'] < 0).sum()} / {len(df)} ({(df['r'] < 0).mean()*100:.1f}%)")
    print(f"R_actual < 0 count: {(df['R_actual'] < 0).sum()} / {len(df)} ({(df['R_actual'] < 0).mean()*100:.1f}%)")
    print(f"r < 0 AND R_actual >= 0 (suppressed positive rejection): {((df['r'] < 0) & (df['R_actual'] >= 0)).sum()}")
    print(f"r < 0 AND R_actual < 0 (true negative rejection): {((df['r'] < 0) & (df['R_actual'] < 0)).sum()}")

    df["Sigma_Regime"] = pd.cut(
        df["sigma"],
        bins=[-0.01, 0.20, 0.50, 1.01],
        labels=["Low (sigma <= 0.2)", "Mid (0.2 < sigma <= 0.5)", "High (sigma > 0.5)"]
    )

    print("\n=== 2. Breakdown by Sigma_Regime & Pair_System ===")
    summary = df.groupby(["Sigma_Regime", "Pair_System"], observed=True).agg(
        N=("r", "count"),
        sigma_min=("sigma", "min"),
        sigma_max=("sigma", "max"),
        I_mM_mean=("Ionic_Strength_M", lambda s: s.mean() * 1000.0),
        R_act_mean=("R_actual", "mean"),
        R_act_min=("R_actual", "min"),
        R_base_mean=("R_base", "mean"),
        r_mean=("r", "mean"),
        r_min=("r", "min"),
        n_r_neg=("r", lambda s: (s < 0).sum()),
        n_Ract_neg=("R_actual", lambda s: (s < 0).sum()),
    ).reset_index()
    print(summary.to_string(index=False))

    print("\n=== 3. All Low & Near-Threshold Monovalent Target Rows (sigma <= 0.35) ===")
    cols_show = [
        "Exp_ID", "Membrane", "Pair_System", "z_t", "z_c", "Valence_Anion",
        "C_t_mM", "C_c_mM", "sigma", "Ionic_Strength_M",
        "Zeta_mV", "Charge_C_m2", "P_bar", "R_actual", "R_base", "r", "Support_Flag"
    ]
    sub_low = df[df["sigma"] <= 0.35].sort_values(by=["Pair_System", "sigma", "P_bar"])
    print(sub_low[cols_show].round(4).to_string(index=False))

    print("\n=== 4. Sample High-Sigma / Far-from-Threshold Rows (sigma > 0.35) ===")
    sub_high = df[df["sigma"] > 0.35].sort_values(by=["Pair_System", "sigma", "P_bar"])
    # Print every 4th row to cover full diversity without truncation
    print(sub_high.iloc[::4][cols_show].round(4).to_string(index=False))

if __name__ == "__main__":
    main()


