# My name is Thomas Wu.
# Today is happy day, of course.
# I wish you can keep going with happiness and positive attitude.
# Clean:Ctrl + Alt + Shift + l

import pandas as pd
import numpy as np


file_path = "Supplementary_Data_Raw_and_Processed_Datasets.xlsx"
df_m_raw = pd.read_excel(file_path, sheet_name="Sheet3_Mixed")
df_m3 = pd.read_excel(file_path, sheet_name="Sheet10_Mix3")
df_r = pd.read_excel(file_path, sheet_name="Sheet14_Mix_Resi_ML")

print("=== 1. Actual Operating Domain of the Mixed-Salt Dataset (72 Experiments / 144 Records) ===")
print("Membrane:", df_m_raw["Membrane"].value_counts().to_dict())
print("Co-anion:", df_m_raw["Co-anion/anion"].value_counts().to_dict())
print("Targeted/Competing Cations:", df_m_raw["Targeted ion/cation"].unique(), "|", df_m_raw["Competing ion/cation"].unique())
print("Valence:", df_m_raw[["Valence", "Valence.1"]].drop_duplicates().values.tolist())

for col in ["zeta potential (mV)", "Charge density (C/m2)", "pH",
            "Total concentration (M)", "Ionic strength (I, M)",
            "Water permeability (L/m2*h*bar)", "Hydraulic pressure (bar)"]:
    s = df_m_raw[col].dropna()
    print(f"  {col:<32}: [{s.min():.4f}, {s.max():.4f}]")

# Calculate a real-world case using Eqs. 11 and 12 from the paper
def calc_eq11(row):
    A = row["Water contact angle (°)"]
    H = row["Steric Number (Anion)"]
    J = row["Hydration Number (Anion)"]
    K = row["Pe Number (Anion)"]
    L = row["Steric Number (Cation)"]
    M = row["Donnan Number (Cation)"]
    inner = A * (H + abs(J / (L * M)) / (0.0739 / K)) + (J / A)
    Z = 4.71 - 66.07 / abs(inner)
    return 100.0 / (1.0 + np.exp(-Z))

def calc_eq12(row, eps=1e-4):
    d1 = max(abs(row["Comp_Conc_Fraction"] + row["Comp_Ratio_Valence"] - 0.6892), eps)
    d2 = row["Comp_Ratio_D"] - 0.0933
    if abs(d2) < eps:
        d2 = eps if d2 >= 0 else -eps
    return -0.0103 * row["Comp_Ratio_D"] - (0.7042 / d1) - (0.2501 / d2)

# Select a representative low-concentration divalent/monovalent competition case (e.g., row 0 or row 1)
for idx in [0, 1, 2, 3]:
    exp_row = df_m_raw.iloc[idx // 2]
    m3_row = df_m3.iloc[idx]
    r_base = calc_eq11(m3_row)
    r_dev = calc_eq12(m3_row)
    r_pred = np.clip(r_base + r_dev, 0.0, 100.0)
    print(f"\n=== case idx={idx} ({exp_row['Membrane']}, Target={m3_row['Target_Ion_Name']}) ===")
    print(f"  pH={exp_row['pH']}, Total_C={exp_row['Total concentration (M)']} M, P={exp_row['Hydraulic pressure (bar)']} bar")
    print(f"  beta={m3_row['Comp_Ratio_Valence']:.2f}, sigma={m3_row['Comp_Conc_Fraction']:.4f}, delta={m3_row['Comp_Ratio_D']:.4f}")
    print(f"  R_base={r_base:.2f}%, r_dev={r_dev:.2f}%, R_pred={r_pred:.2f}%, Actual={m3_row['Actual_Rejection']:.2f}%")




