# Auswertung der Ergebnisse
#
#   python evaluation/analyze.py results/results_seed28.csv
#
# Erzeugt summary.csv, mcnemar.csv, tokens.csv und accuracy.png im Ordner results/.
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

# Projektordner = eine Ebene ueber evaluation/
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def wilson_ci(k, n, z=1.96):
    # 95%-Konfidenzintervall nach Wilson
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def holm_correction(pvals):
    # Holm-Bonferroni, Ergebnis in derselben Reihenfolge wie die Eingabe
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        p = min(1.0, (m - rank) * pvals[i])
        running_max = max(running_max, p)   # darf nicht wieder kleiner werden
        adjusted[i] = running_max
    return adjusted


def accuracy_table(df):
    rows = []
    for (model, task, mode), g in df.groupby(["model", "task", "mode"]):
        k, n = int(g.correct.sum()), len(g)
        lo, hi = wilson_ci(k, n)
        rows.append({"model": model, "task": task, "mode": mode, "n": n, "correct": k,
                     "accuracy": k / n, "ci_low": lo, "ci_high": hi,
                     "parse_rate": g.parsed.mean()})
    return pd.DataFrame(rows)


def mcnemar_table(df):
    # exakter McNemar-Test: direct vs. cot auf denselben Items
    rows = []
    for (model, task), g in df.groupby(["model", "task"]):
        p = g.pivot(index="item_id", columns="mode", values="correct").dropna()
        if "direct" not in p.columns or "cot" not in p.columns:
            continue
        only_direct = int(((p.direct == 1) & (p.cot == 0)).sum())
        only_cot = int(((p.direct == 0) & (p.cot == 1)).sum())
        if only_direct + only_cot > 0:
            pval = binomtest(only_direct, only_direct + only_cot, 0.5).pvalue
        else:
            pval = 1.0
        rows.append({"model": model, "task": task, "n": len(p),
                     "acc_direct": p.direct.mean(), "acc_cot": p.cot.mean(),
                     "delta": p.cot.mean() - p.direct.mean(),
                     "only_direct": only_direct, "only_cot": only_cot, "p_value": pval})

    mc = pd.DataFrame(rows)
    if len(mc) > 0:
        mc["p_holm"] = holm_correction(list(mc.p_value))
        mc["signif_holm"] = mc.p_holm < 0.05
    return mc


def token_table(df):
    # Median und Max zusaetzlich zum Mittelwert, weil einzelne Ausreisser den Mittelwert ziehen
    keys = ["model", "task", "mode"]
    tok = df.groupby(keys).agg(
        prompt_tokens=("prompt_tokens", "mean"),
        output_tokens=("output_tokens", "mean"),
        seconds=("seconds", "mean"),
        prompt_tokens_median=("prompt_tokens", "median"),
        output_tokens_median=("output_tokens", "median"),
        seconds_median=("seconds", "median"),
        prompt_tokens_max=("prompt_tokens", "max"),
        output_tokens_max=("output_tokens", "max"),
    ).reset_index()

    # alte CSVs haben noch keine Spalte done_reason
    if "done_reason" in df.columns:
        df["truncated"] = (df.done_reason == "length").astype(int)
        cut = df.groupby(keys).truncated.sum().reset_index(name="n_truncated")
        tok = tok.merge(cut, on=keys)
    return tok


def plot_accuracy(summary, path):
    task_names = sorted(summary.task.unique())
    models = sorted(summary.model.unique())
    x = np.arange(len(task_names))

    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        s = summary[summary.model == model]
        for offset, mode in ((-0.2, "direct"), (0.2, "cot")):
            v = s[s["mode"] == mode].set_index("task").reindex(task_names)
            err = [v.accuracy - v.ci_low, v.ci_high - v.accuracy]
            ax.bar(x + offset, v.accuracy, 0.4, label=mode, yerr=err, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels(task_names, rotation=45, ha="right")
        ax.set_title(model)
        ax.set_ylim(0, 1)

    axes[0][0].set_ylabel("Accuracy (95%-Wilson-KI)")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main(path):
    df = pd.read_csv(path)

    RESULTS_DIR.mkdir(exist_ok=True)

    summary = accuracy_table(df)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)

    mc = mcnemar_table(df)
    mc.to_csv(RESULTS_DIR / "mcnemar.csv", index=False)

    tok = token_table(df)
    tok.to_csv(RESULTS_DIR / "tokens.csv", index=False)

    plot_accuracy(summary, RESULTS_DIR / "accuracy.png")

    pd.set_option("display.width", 200)
    print(mc.round(3).to_string(index=False))
    print()
    print(tok.round(1).to_string(index=False))
    print(f"\ngeschrieben nach {RESULTS_DIR}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else RESULTS_DIR / "results_seed28.csv")
