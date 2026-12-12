import argparse
import numpy as np
import pandas as pd
from scipy.stats import chi2


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray):
    b = int(np.sum((correct_a == 1) & (correct_b == 0)))
    c = int(np.sum((correct_a == 0) & (correct_b == 1)))
    denom = b + c
    if denom == 0:
        return 0.0, 1.0, b, c
    stat = ((abs(b - c) - 1) ** 2) / denom
    p_val = float(chi2.sf(stat, df=1))
    return float(stat), p_val, b, c


def bootstrap_ci(correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diffs = correct_b.astype(np.float64) - correct_a.astype(np.float64)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1) * 100.0
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def evaluate_csv_pair(csv_a: str, csv_b: str):
    df_a = pd.read_csv(csv_a)
    df_b = pd.read_csv(csv_b)

    corr_a = (df_a["pred_answer"].astype(str).str.strip().str.lower() == df_a["true_answer"].astype(str).str.strip().str.lower()).to_numpy()
    corr_b = (df_b["pred_answer"].astype(str).str.strip().str.lower() == df_b["true_answer"].astype(str).str.strip().str.lower()).to_numpy()
    is_closed = df_a["true_answer"].astype(str).str.strip().str.lower().isin(["yes", "no"]).to_numpy()

    for name, mask in [
        ("Overall", np.ones_like(corr_a, dtype=bool)),
        ("Closed-Ended (yes/no)", is_closed),
        ("Open-Ended", ~is_closed),
    ]:
        acc_a = corr_a[mask].mean() * 100.0
        acc_b = corr_b[mask].mean() * 100.0
        stat, p_val, b, c = mcnemar_test(corr_a[mask], corr_b[mask])
        lo, hi = bootstrap_ci(corr_a[mask], corr_b[mask])
        print(
            f"[{name}] N={mask.sum()} | Model A: {acc_a:.2f}% -> Model B: {acc_b:.2f}% "
            f"(Delta: {acc_b - acc_a:+.2f}%, 95% CI [{lo:+.2f}%, {hi:+.2f}%]) | "
            f"McNemar chi2={stat:.2f}, p={p_val:.3e} (A-only={b}, B-only={c})"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paired statistical evaluation on PathVQA prediction CSVs.")
    parser.add_argument("--csv_a", default="results/option1_pathvqa_test_predictions.csv")
    parser.add_argument("--csv_b", default="results/option2_pathvqa_test_predictions.csv")
    args = parser.parse_args()
    evaluate_csv_pair(args.csv_a, args.csv_b)
