from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from modules.data_loader import build_preprocessor, load_mvcd_dataset
from modules.eval_utils import evaluate_model_cv

RANDOM_STATE = 42
RESULTS_DIR = Path("results")


def main():
    print("Wczytywanie bazy MVCD (7 cech: bitrate, resolution, SI, TI, framerate, qp, codec)...")
    X, y, groups, meta, num_cols, cat_cols = load_mvcd_dataset("MVCD")
    print(f"Rekordy: {len(X)} | Unikalne filmy: {groups.nunique()}")

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    evaluate_model_cv(
        estimator=model,
        model_name="RandomForestRegressor",
        X=X, y=y, groups=groups, meta=meta,
        num_cols=num_cols, cat_cols=cat_cols,
        n_splits=5,
        results_dir=RESULTS_DIR,
    )

    # Ważność cech (XAI) na pełnym zbiorze
    pipe = Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols)),
        ("model", model),
    ])
    pipe.fit(X, y)

    ohe_names = pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_cols)
    feat_names = list(num_cols) + list(ohe_names)
    importances = pipe.named_steps["model"].feature_importances_

    idx = np.argsort(importances)
    plt.figure(figsize=(7, 4.5))
    plt.barh([feat_names[i] for i in idx], importances[idx], color="#2c5282")
    plt.xlabel("Ważność cechy (Feature Importance)")
    plt.title("RandomForestRegressor – ważność cech dla predykcji VMAF")
    plt.grid(axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "RandomForestRegressor_feature_importance.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()