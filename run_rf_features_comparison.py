import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from modules.data_loader import build_preprocessor

MVCD_DIR = Path("MVCD")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    raise KeyError(f"Nie znaleziono kolumny {candidates}. Dostępne: {list(df.columns)}")


def _parse_resolution(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)

    def convert(val):
        s = str(val).strip().lower()
        m_wh = re.match(r"^(\d+)\s*[x×]\s*(\d+)$", s)
        if m_wh:
            return float(int(m_wh.group(1)) * int(m_wh.group(2)))
        m_p = re.match(r"^(\d+)p?$", s)
        if m_p:
            return float(m_p.group(1))
        return np.nan

    return series.apply(convert)


def _parse_numeric_clean(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = series.astype(str).str.lower().str.replace("fps", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def load_extended_mvcd(mvcd_dir: Path) -> pd.DataFrame:
    df_enc = pd.read_csv(mvcd_dir / "Encoding" / "encoding.csv")
    df_comp = pd.read_csv(mvcd_dir / "Video complexity" / "complexity.csv")
    df = pd.merge(df_enc, df_comp, on="video", how="inner")

    data = pd.DataFrame({
        "video_id": df[_find_col(df, ["video", "video_id"])].astype(str),
        "bitrate": _parse_numeric_clean(df[_find_col(df, ["bitrate", "bit_rate", "kbps"])]),
        "resolution_num": _parse_resolution(df[_find_col(df, ["resolution", "res", "height"])]),
        "codec": df[_find_col(df, ["codec", "encoder"])].astype(str),
        "SI": _parse_numeric_clean(df[_find_col(df, ["SI", "si"])]),
        "TI": _parse_numeric_clean(df[_find_col(df, ["TI", "ti"])]),
        "framerate": _parse_numeric_clean(df[_find_col(df, ["framerate", "fps", "frame_rate"])]),
        "qp": _parse_numeric_clean(df[_find_col(df, ["qp", "crf"])]),
        "preset": df[_find_col(df, ["preset"])].astype(str),
        "vmaf": _parse_numeric_clean(df[_find_col(df, ["vmaf", "VMAF"])]),
    })

    # Jednorazowe czyszczenie, aby wszystkie warianty miały identyczny zbiór rekordów
    data = data.dropna().reset_index(drop=True)
    data = data[(data["vmaf"] >= 0) & (data["vmaf"] <= 100)].reset_index(drop=True)
    return data


def evaluate_variant(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str], n_splits: int = 5):
    X = df[num_cols + cat_cols]
    y = df["vmaf"]
    groups = df["video_id"]

    gkf = GroupKFold(n_splits=n_splits)
    rmses, maes, r2s, pred_times = [], [], [], []
    oof_preds = np.zeros(len(y))

    for train_idx, test_idx in gkf.split(X, y, groups=groups):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        pipe = Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols)),
            ("rf", RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ])

        pipe.fit(X_train, y_train)

        t0 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        pred_times.append(((time.perf_counter() - t0) / len(X_test)) * 1000.0)

        oof_preds[test_idx] = y_pred
        rmses.append(np.sqrt(mean_squared_error(y_test, y_pred)))
        maes.append(mean_absolute_error(y_test, y_pred))
        r2s.append(r2_score(y_test, y_pred))

    abs_err = np.abs(y.values - oof_preds)
    return {
        "RMSE_mean": np.mean(rmses),
        "RMSE_std": np.std(rmses),
        "MAE_mean": np.mean(maes),
        "MAE_std": np.std(maes),
        "R2_mean": np.mean(r2s),
        "R2_std": np.std(r2s),
        "cov_2": np.mean(abs_err <= 2.0) * 100.0,
        "cov_4": np.mean(abs_err <= 4.0) * 100.0,
        "pred_ms": np.mean(pred_times),
    }


def plot_comparison(df_res: pd.DataFrame, output_path: Path):
    x = np.arange(len(df_res))
    width = 0.36

    plt.figure(figsize=(9, 5))
    bars1 = plt.bar(x - width / 2, df_res["RMSE_mean"], width, label="RMSE [pkt VMAF]", color="#1a3e72")
    bars2 = plt.bar(x + width / 2, df_res["MAE_mean"], width, label="MAE [pkt VMAF]", color="#4a90e2")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=9)

    plt.xticks(x, df_res["Wariant"], rotation=15, ha="right")
    plt.ylabel("Błąd predykcji [pkt VMAF]")
    plt.title("Porównanie błędów Random Forest dla różnych zestawów metadanych")
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_feature_importance_full(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str], output_path: Path):
    X = df[num_cols + cat_cols]
    y = df["vmaf"]

    pipe = Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols)),
        ("rf", RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    pipe.fit(X, y)

    ohe_names = pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_cols)
    feat_names = list(num_cols) + list(ohe_names)
    importances = pipe.named_steps["rf"].feature_importances_

    # Pokaż 12 najważniejszych cech
    idx = np.argsort(importances)[-12:]
    plt.figure(figsize=(7.5, 5))
    plt.barh([feat_names[i] for i in idx], importances[idx], color="#2c5282")
    plt.xlabel("Ważność cechy (Feature Importance)")
    plt.title("Najważniejsze cechy w rozszerzonym modelu Random Forest")
    plt.grid(axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    print("1. Wczytywanie rozszerzonych danych z MVCD...")
    df = load_extended_mvcd(MVCD_DIR)
    print(f"   Załadowano {len(df)} rekordów | Unikalnych filmów: {df['video_id'].nunique()}")
    print(f"   Unikalne wartości framerate: {sorted(df['framerate'].unique().tolist())}")
    print(f"   Unikalne wartości preset: {sorted(df['preset'].unique().tolist())}\n")

    variants = [
        (
            "1. Baseline (5 cech)",
            ["bitrate", "resolution_num", "SI", "TI"],
            ["codec"],
        ),
        (
            "2. + framerate (kontener)",
            ["bitrate", "resolution_num", "SI", "TI", "framerate"],
            ["codec"],
        ),
        (
            "3. + framerate + preset",
            ["bitrate", "resolution_num", "SI", "TI", "framerate"],
            ["codec", "preset"],
        ),
        (
            "4. + framerate + qp (bitstream)",
            ["bitrate", "resolution_num", "SI", "TI", "framerate", "qp"],
            ["codec"],
        ),
        (
            "5. Pełny (+ fps + qp + preset)",
            ["bitrate", "resolution_num", "SI", "TI", "framerate", "qp"],
            ["codec", "preset"],
        ),
    ]

    rows = []
    for name, num_cols, cat_cols in variants:
        print(f"Trenowanie: {name} ...")
        res = evaluate_variant(df, num_cols, cat_cols)
        rows.append({"Wariant": name, **res})
        print(
            f"   -> RMSE={res['RMSE_mean']:.2f}±{res['RMSE_std']:.2f} | "
            f"MAE={res['MAE_mean']:.2f}±{res['MAE_std']:.2f} | "
            f"R2={res['R2_mean']:.4f} | <=2pkt: {res['cov_2']:.1f}% | <=4pkt: {res['cov_4']:.1f}%"
        )

    df_res = pd.DataFrame(rows)
    df_res.to_csv(RESULTS_DIR / "porownanie_cech_rf.csv", index=False)

    print("\n=== PODSUMOWANIE PORÓWNANIA ZESTAWÓW CECH ===")
    display_cols = ["Wariant", "RMSE_mean", "MAE_mean", "R2_mean", "cov_2", "cov_4", "pred_ms"]
    print(df_res[display_cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    plot_comparison(df_res, RESULTS_DIR / "porownanie_cech_rmse_mae.png")
    plot_feature_importance_full(
        df,
        ["bitrate", "resolution_num", "SI", "TI", "framerate", "qp"],
        ["codec", "preset"],
        RESULTS_DIR / "waznosc_cech_rozszerzony.png",
    )
    print(f"\nGotowe! Tabela i wykresy zapisane w: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()