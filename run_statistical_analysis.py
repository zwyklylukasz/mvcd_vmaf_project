from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, wilcoxon

RESULTS_DIR = Path("results")
MODELS = [
    "RandomForestRegressor",
    "GradientBoostingRegressor",
    "CustomRidgeRegressor",
]
SHORT_LABELS = {
    "RandomForestRegressor": "Random Forest",
    "GradientBoostingRegressor": "Gradient Boosting",
    "CustomRidgeRegressor": "Custom Ridge (NumPy)",
}


def load_fold_summary() -> pd.DataFrame:
    rows = []
    for m in MODELS:
        df = pd.read_csv(RESULTS_DIR / f"{m}_foldy.csv")
        rows.append({
            "Model": SHORT_LABELS[m],
            "RMSE_mean": df["RMSE"].mean(),
            "RMSE_std": df["RMSE"].std(),
            "MAE_mean": df["MAE"].mean(),
            "MAE_std": df["MAE"].std(),
            "R2_mean": df["R2"].mean(),
            "R2_std": df["R2"].std(),
            "Fit_s": df["fit_s"].mean(),
            "Pred_ms": df["pred_ms"].mean(),
        })
    return pd.DataFrame(rows)


def load_per_video_errors() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wyznacza RMSE i MAE osobno dla każdego z 1000 unikalnych filmów (out-of-fold)."""
    rmse_per_video = pd.DataFrame()
    mae_per_video = pd.DataFrame()

    for m in MODELS:
        df = pd.read_csv(RESULTS_DIR / f"{m}_porownanie.csv")
        grouped = df.groupby("video_id")
        rmse_per_video[m] = grouped["roznica_pkt"].apply(lambda s: np.sqrt(np.mean(s ** 2)))
        mae_per_video[m] = grouped["blad_bezwzgledny"].mean()

    return rmse_per_video.dropna(), mae_per_video.dropna()


def run_stat_tests(err_df: pd.DataFrame, metric_name: str = "RMSE"):
    print(f"\n=== ANALIZA STATYSTYCZNA (po 1000 niezależnych filmach, metryka: {metric_name}) ===")

    # 1. Średnie rangi (1 = najniższy błąd / najlepszy model)
    ranks = err_df.rank(axis=1, ascending=True)
    mean_ranks = ranks.mean().sort_values()
    print("\nŚrednie rangi modeli (1.0 = najlepszy):")
    for m, r in mean_ranks.items():
        print(f"  {SHORT_LABELS[m]:<22}: {r:.4f}")

    # 2. Globalny test rankingowy Friedmana
    stat_f, p_f = friedmanchisquare(*[err_df[m].values for m in MODELS])
    print(f"\nTest globalny Friedmana: chi2 = {stat_f:.4f}, p-value = {p_f:.3e}")
    print("  -> Różnice między modelami są istotne statystycznie (p < 0.05)." if p_f < 0.05 else "  -> Brak podstaw do odrzucenia H0.")

    # 3. Testy parowe znakowanych rang Wilcoxona + poprawka Holma-Bonferroniego
    pairs = list(combinations(MODELS, 2))
    pair_rows = []
    for m1, m2 in pairs:
        stat_w, p_w = wilcoxon(err_df[m1].values, err_df[m2].values)
        diff_median = float(np.median(err_df[m1].values - err_df[m2].values))
        better = SHORT_LABELS[m1] if err_df[m1].mean() < err_df[m2].mean() else SHORT_LABELS[m2]
        pair_rows.append({
            "Para": f"{SHORT_LABELS[m1]} vs {SHORT_LABELS[m2]}",
            "Lepszy (niższy błąd)": better,
            "Mediana różnicy": diff_median,
            "Statystyka W": stat_w,
            "p_raw": p_w,
        })

    df_pairs = pd.DataFrame(pair_rows).sort_values("p_raw").reset_index(drop=True)
    m_tests = len(df_pairs)
    df_pairs["p_holm"] = [min(1.0, p * (m_tests - i)) for i, p in enumerate(df_pairs["p_raw"])]
    df_pairs["Istotna (alpha=0.05)"] = df_pairs["p_holm"] < 0.05

    print("\nTesty parowe Wilcoxona (z poprawką Holma):")
    print(df_pairs.to_string(index=False))

    return mean_ranks, df_pairs


def plot_summary_bars(df_sum: pd.DataFrame, out_path: Path):
    x = np.arange(len(df_sum))
    w = 0.35

    plt.figure(figsize=(8, 4.8))
    b1 = plt.bar(x - w / 2, df_sum["RMSE_mean"], w, yerr=df_sum["RMSE_std"], capsize=4, label="RMSE [pkt]", color="#1a3e72")
    b2 = plt.bar(x + w / 2, df_sum["MAE_mean"], w, yerr=df_sum["MAE_std"], capsize=4, label="MAE [pkt]", color="#4a90e2")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}", ha="center", va="bottom", fontsize=9.5)

    plt.xticks(x, df_sum["Model"])
    plt.ylabel("Błąd predykcji [pkt VMAF]")
    plt.title("Porównanie błędów modeli regresyjnych (5-Fold GroupKFold, 7 cech)")
    plt.ylim(0, max(df_sum["RMSE_mean"]) + 1.8)
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_per_video_boxplot(rmse_df: pd.DataFrame, out_path: Path):
    plt.figure(figsize=(7.5, 4.8))
    data = [rmse_df[m].values for m in MODELS]
    labels = [SHORT_LABELS[m] for m in MODELS]

    bp = plt.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
    colors = ["#2b6cb0", "#4299e1", "#e53e3e"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    plt.ylabel("RMSE per film [pkt VMAF]")
    plt.title("Rozkład błędu RMSE na 1000 niezależnych filmach (bez wartości odstających)")
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main():
    df_sum = load_fold_summary()
    print("=== TABELA ZBIORCZA MODELI (5-Fold GroupKFold) ===")
    print(df_sum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    df_sum.to_csv(RESULTS_DIR / "porownanie_modeli_zbiorcze.csv", index=False)

    rmse_vid, mae_vid = load_per_video_errors()
    mean_ranks, df_wilcoxon = run_stat_tests(rmse_vid, metric_name="RMSE")
    df_wilcoxon.to_csv(RESULTS_DIR / "testy_wilcoxona_rmse.csv", index=False)

    plot_summary_bars(df_sum, RESULTS_DIR / "porownanie_modeli_bary.png")
    plot_per_video_boxplot(rmse_vid, RESULTS_DIR / "porownanie_modeli_boxplot.png")
    print(f"\nZapisano tabele i wykresy porównawcze w: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()