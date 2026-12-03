from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from modules.custom_ridge import CustomRidgeRegressor
from modules.data_loader import build_preprocessor, load_mvcd_dataset
from modules.eval_utils import evaluate_model_cv

RESULTS_DIR = Path("results")


def main():
    print("Wczytywanie bazy MVCD (7 cech: bitrate, resolution, SI, TI, framerate, qp, codec)...")
    X, y, groups, meta, num_cols, cat_cols = load_mvcd_dataset("MVCD")
    print(f"Rekordy: {len(X)} | Unikalne filmy: {groups.nunique()}")

    # 1. Badanie parametru regularyzacji alpha (RQ3)
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    gkf = GroupKFold(n_splits=5)
    alpha_rows = []

    print("\n--- Badanie wpływu parametru regularyzacji alpha ---")
    for alpha in alphas:
        fold_rmses = []
        for train_idx, test_idx in gkf.split(X, y, groups=groups):
            pipe = Pipeline([
                ("prep", build_preprocessor(num_cols, cat_cols)),
                ("model", CustomRidgeRegressor(alpha=alpha)),
            ])
            pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            y_pred = pipe.predict(X.iloc[test_idx])
            fold_rmses.append(np.sqrt(mean_squared_error(y.iloc[test_idx], y_pred)))

        mean_rmse = float(np.mean(fold_rmses))
        alpha_rows.append({"alpha": alpha, "RMSE_mean": mean_rmse, "RMSE_std": float(np.std(fold_rmses))})
        print(f"  alpha={alpha:>7} -> RMSE = {mean_rmse:.4f}")

    df_alpha = pd.DataFrame(alpha_rows)
    df_alpha.to_csv(RESULTS_DIR / "CustomRidgeRegressor_alpha.csv", index=False)
    best_alpha = float(df_alpha.loc[df_alpha["RMSE_mean"].idxmin(), "alpha"])
    print(f"Najlepsze alpha: {best_alpha}")

    # 2. Pełna ewaluacja dla najlepszego alpha
    custom_model = CustomRidgeRegressor(alpha=best_alpha)
    evaluate_model_cv(
        estimator=custom_model,
        model_name="CustomRidgeRegressor",
        X=X, y=y, groups=groups, meta=meta,
        num_cols=num_cols, cat_cols=cat_cols,
        n_splits=5,
        results_dir=RESULTS_DIR,
    )

    # 3. Weryfikacja zgodności własnej implementacji z sklearn.linear_model.Ridge
    prep = build_preprocessor(num_cols, cat_cols)
    X_proc = prep.fit_transform(X)

    custom_check = CustomRidgeRegressor(alpha=best_alpha).fit(X_proc, y)
    sklearn_check = Ridge(alpha=best_alpha, solver="cholesky").fit(X_proc, y)

    max_pred_diff = np.max(np.abs(custom_check.predict(X_proc) - sklearn_check.predict(X_proc)))
    print(f"\n[WERYFIKACJA] Maks. różnica predykcji względem sklearn.Ridge: {max_pred_diff:.2e}")

    # 4. Wykres standaryzowanych wag cech (interpretowalność modelu liniowego - XAI)
    ohe_names = prep.named_transformers_["cat"].get_feature_names_out(cat_cols)
    feat_names = list(num_cols) + list(ohe_names)
    coefs = custom_check.coef_

    idx = np.argsort(np.abs(coefs))
    colors = ["#2b6cb0" if coefs[i] >= 0 else "#c53030" for i in idx]

    plt.figure(figsize=(7.5, 4.5))
    plt.barh([feat_names[i] for i in idx], [coefs[i] for i in idx], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Waga współczynnika regresji (niebieski = podnosi VMAF, czerwony = obniża)")
    plt.title(f"CustomRidgeRegressor (alpha={best_alpha}) – wagi cech")
    plt.grid(axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "CustomRidgeRegressor_weights.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()