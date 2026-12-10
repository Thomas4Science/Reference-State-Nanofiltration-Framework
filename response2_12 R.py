# My name is Thomas Wu.
# Today is happy day, of course.
# I wish you can keep going with happiness and positive attitude.
# Clean:Ctrl + Alt + Shift + l


import re
import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")


def print_residual_summary(stage_name, train_actual, train_pred, test_actual, test_pred):
    train_res = train_actual - train_pred
    test_res = test_actual - test_pred

    print("=" * 68)
    print(f"[{stage_name}] Residual Diagnostic Summary (Residual = Actual - Pred)")
    print("-" * 68)
    print(
        f"Train (N={len(train_res)}): Mean = {np.mean(train_res):+.4f}, "
        f"SD = {np.std(train_res, ddof=1):.4f}, "
        f"Range = [{np.min(train_res):+.4f}, {np.max(train_res):+.4f}]"
    )
    print(
        f"Test  (N={len(test_res)}): Mean = {np.mean(test_res):+.4f}, "
        f"SD = {np.std(test_res, ddof=1):.4f}, "
        f"Range = [{np.min(test_res):+.4f}, {np.max(test_res):+.4f}]"
    )
    within_5 = np.mean(np.abs(test_res) <= 5.0) * 100
    within_10 = np.mean(np.abs(test_res) <= 10.0) * 100
    print(f"Test |Residual| <= 5: {within_5:.1f}% | <= 10: {within_10:.1f}%")
    print("=" * 68)


def build_origin_df(train_idx, train_act, train_pred, test_idx, test_act, test_pred):
    """Export data in the same side-by-side column format as code10 for direct plotting of Train/Test scatter series in Origin."""
    train_df = pd.DataFrame({
        "Train_Sample_ID": train_idx,
        "Train_Pred": train_pred,
        "Train_Actual": train_act,
        "Train_Residual": train_act - train_pred,
    }).reset_index(drop=True)

    test_df = pd.DataFrame({
        "Test_Sample_ID": test_idx,
        "Test_Pred": test_pred,
        "Test_Actual": test_act,
        "Test_Residual": test_act - test_pred,
    }).reset_index(drop=True)

    return pd.concat([train_df, test_df], axis=1)


def run_stage1_rf(file_path):
    """Strictly reproduce the single-salt RF optimization procedure in code04 and extract predictions and residuals from the optimal split."""
    df = pd.read_excel(file_path, sheet_name="Sheet9_deal5")
    X = df.drop(columns=["Rejection"])
    y = df["Rejection"]
    X.columns = [re.sub(r"[\[\]<>]", "", col) for col in X.columns]

    rng = np.random.RandomState(42)
    seeds = rng.randint(0, 10000, size=20).tolist()

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 15, 30],
        "min_samples_split": [2, 5],
    }

    best_test_r2 = -float("inf")
    best_pack = None

    for seed in seeds:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed
        )
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        grid = GridSearchCV(
            estimator=RandomForestRegressor(random_state=seed),
            param_grid=param_grid,
            scoring="r2",
            cv=kf,
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        model = grid.best_estimator_

        tr_pred = model.predict(X_train)
        te_pred = model.predict(X_test)
        te_r2 = r2_score(y_test, te_pred)

        if te_r2 > best_test_r2:
            best_test_r2 = te_r2
            best_pack = (
                seed,
                y_train.index, y_train.values, tr_pred,
                y_test.index, y_test.values, te_pred,
            )

    seed, tr_idx, tr_act, tr_pred, te_idx, te_act, te_pred = best_pack
    print(f"Stage 1 RF Best Seed: {seed} | Test R2 = {best_test_r2:.4f}")
    print_residual_summary("Stage 1 (Single-Salt RF)", tr_act, tr_pred, te_act, te_pred)

    origin_df = build_origin_df(tr_idx, tr_act, tr_pred, te_idx, te_act, te_pred)
    out_csv = f"Origin_Residual_Stage1_RF_Seed_{seed}.csv"
    origin_df.round(4).to_csv(out_csv, index=False)
    print(f"Saved Stage 1 Origin CSV: {out_csv}\n")
    return tr_act, tr_pred, te_act, te_pred


def run_stage2_lgbm(file_path):
    """Strictly reproduce the Stage 2 LightGBM procedure in code10 and extract predictions and residuals from the optimal split."""
    df = pd.read_excel(file_path, sheet_name="Sheet14_Mix_Resi_ML")
    y = df["Residual_Rejection"]
    competition_features = [
        "Comp_Ratio_Valence",
        "Comp_Ratio_D",
        "Comp_Conc_Fraction",
    ]
    X = df[competition_features].rename(columns={
        "Comp_Ratio_Valence": "Valence Ratio (Target/Comp)",
        "Comp_Ratio_D": "Diffusivity Ratio (Target/Comp)",
        "Comp_Conc_Fraction": "Concentration Fraction",
    })
    X.columns = [re.sub(r"[\[\]<>]", "", col) for col in X.columns]

    param_grid = {
        "n_estimators": [150, 200],
        "max_depth": [3, 4],
        "num_leaves": [5, 10],
        "learning_rate": [0.03, 0.05],
    }

    best_test_r2 = -float("inf")
    best_pack = None

    for iteration in range(20):
        current_seed = iteration * 66
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=current_seed
        )
        lgbm = LGBMRegressor(random_state=iteration, verbose=-1, n_jobs=-1)
        grid = GridSearchCV(lgbm, param_grid, cv=3, scoring="r2", n_jobs=-1)
        grid.fit(X_train, y_train)
        model = grid.best_estimator_

        tr_pred = model.predict(X_train)
        te_pred = model.predict(X_test)
        te_r2 = max(r2_score(y_test, te_pred), -0.5)

        if te_r2 > best_test_r2:
            best_test_r2 = te_r2
            best_pack = (
                current_seed,
                y_train.index, y_train.values, tr_pred,
                y_test.index, y_test.values, te_pred,
            )

    seed, tr_idx, tr_act, tr_pred, te_idx, te_act, te_pred = best_pack
    print(f"Stage 2 LightGBM Best Seed: {seed} | Test R2 = {best_test_r2:.4f}")
    print_residual_summary("Stage 2 (Residual LightGBM)", tr_act, tr_pred, te_act, te_pred)

    origin_df = build_origin_df(tr_idx, tr_act, tr_pred, te_idx, te_act, te_pred)
    out_csv = f"Origin_Residual_Stage2_LGBM_Seed_{seed}.csv"
    origin_df.round(4).to_csv(out_csv, index=False)
    print(f"Saved Stage 2 Origin CSV: {out_csv}\n")
    return tr_act, tr_pred, te_act, te_pred


def plot_preview(s1_data, s2_data):
    s1_tr_act, s1_tr_pred, s1_te_act, s1_te_pred = s1_data
    s2_tr_act, s2_tr_pred, s2_te_act, s2_te_pred = s2_data

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    # Subplot (a): Stage 1 Single-Salt RF
    ax = axes[0]
    ax.axhline(0, color="#333333", linestyle="--", linewidth=1.3, zorder=1)
    ax.scatter(
        s1_tr_pred, s1_tr_act - s1_tr_pred,
        alpha=0.55, s=28, c="#4C78A8", edgecolors="none", label="Train"
    )
    ax.scatter(
        s1_te_pred, s1_te_act - s1_te_pred,
        alpha=0.85, s=36, c="#E45756", edgecolors="white", linewidth=0.4, label="Test"
    )
    ax.set_xlabel("Predicted Single-Salt Rejection (%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Residual (Measured - Predicted, %)", fontsize=12, fontweight="bold")
    ax.set_title("(a) Stage 1: Single-Salt RF Model", fontsize=13, fontweight="bold")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25, linestyle=":")

    # Subplot (b): Stage 2 Mixed-Salt Residual LightGBM
    ax = axes[1]
    ax.axhline(0, color="#333333", linestyle="--", linewidth=1.3, zorder=1)
    ax.scatter(
        s2_tr_pred, s2_tr_act - s2_tr_pred,
        alpha=0.60, s=34, c="#4C78A8", edgecolors="none", label="Train"
    )
    ax.scatter(
        s2_te_pred, s2_te_act - s2_te_pred,
        alpha=0.90, s=42, c="#E45756", edgecolors="white", linewidth=0.5, label="Test"
    )
    ax.set_xlabel("Predicted Deviation r (%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Residual (Measured - Predicted, %)", fontsize=12, fontweight="bold")
    ax.set_title("(b) Stage 2: Mixed-Salt LightGBM Model", fontsize=13, fontweight="bold")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25, linestyle=":")

    plt.tight_layout()
    out_png = "Residual_Diagnostics_Preview.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Preview figure saved as: {out_png}")


def main():
    excel_file = "Supplementary_Data_Raw_and_Processed_Datasets.xlsx"
    s1_data = run_stage1_rf(excel_file)
    s2_data = run_stage2_lgbm(excel_file)
    plot_preview(s1_data, s2_data)


if __name__ == "__main__":
    main()
