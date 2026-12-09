"""Benchmark section: figures and tables from results/benchmark_*.csv (written by 02_benchmark.py)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import storyteller as sty
from report_util import sources
from sklearn.metrics import confusion_matrix

sty.theme.use()
r = sty.Report.open("reports/hackathon")
folds = pd.concat([pd.read_csv("results/benchmark_folds.csv"), pd.read_csv("results/benchmark_stable_folds.csv")])
preds = pd.concat([pd.read_csv("results/benchmark_predictions.csv"),
                   pd.read_csv("results/benchmark_stable_predictions.csv")])
diag = pd.read_csv("results/v5_diagnostic.csv")
ORDER = ["Majority class", "Logistic regression", "V1 dense MLP", "V2 protein-set", "V3 polarity pooling",
         "V4 S-aware hierarchy", "V5 multitask", "V6 kNN on V4 encoder", "V5 + full vocabulary",
         "V4 (stable selection)", "V5 (stable selection)", "V5 + full vocabulary (stable selection)"]
INPUTS = {"notebook": "Notebook input (ComBat on all cells)", "foldsafe": "Fold-safe input"}
folds["input_label"] = folds["input"].map(INPUTS)

summary = (folds.groupby(["model", "input"])
           .agg(balanced_accuracy=("balanced_accuracy", "mean"), sd=("balanced_accuracy", "std"),
                macro_f1=("macro_f1", "mean"), recall_G1=("recall_G1", "mean"), recall_S=("recall_S", "mean"),
                recall_G2=("recall_G2", "mean"), time_R2=("time_R2", "mean"), seconds=("seconds", "mean"))
           .reset_index())
summary["model"] = pd.Categorical(summary["model"], ORDER, ordered=True)
summary = summary.sort_values(["input", "model"])
summary.to_csv("results/benchmark_summary.csv", index=False)

# paired comparison with V1 on the same folds
paired = folds.pivot_table(index=["input", "repeat", "fold"], columns="model", values="balanced_accuracy")
diff_rows = []
for inp in INPUTS:
    p = paired.loc[inp]
    for m in ORDER:
        if m == "V1 dense MLP":
            continue
        d = p[m] - p["V1 dense MLP"]
        diff_rows.append({"input": inp, "model": m, "mean difference vs V1": d.mean(),
                          "folds better than V1": f"{(d > 0).sum()} / {len(d)}"})
diffs = pd.DataFrame(diff_rows)


def get(model, inp, col="balanced_accuracy"):
    return float(summary.loc[(summary.model == model) & (summary.input == inp), col].iloc[0])


def show(fig, caption, key):
    fig.savefig(f"figures/{key}.png", dpi=150, bbox_inches="tight")
    r.figure(fig, caption=caption, key=key)


with r.section("benchmark", "Controlled re-benchmark on scSIS",
               description="Every version on the same 15 folds, with two inputs"):
    r.text(
        "The recorded numbers come from one 73-cell test set, and the version-to-version differences are "
        "about as large as the noise on that set. To compare the versions fairly, all of them were re-run "
        "under identical conditions: **5-fold stratified cross-validation repeated 3 times** (15 test folds "
        "of 73 cells). In every fold 20 % of the training cells are held out for early stopping, using each "
        "notebook's own stopping rule. Two inputs were used:\n\n"
        "- **Notebook input**: the ComBat-corrected, imputed, scaled matrix the hackathon models used. It was "
        "prepared on all 365 cells, with the sort label (= state) as a ComBat covariate.\n"
        "- **Fold-safe input**: log10 intensities centred per cell, with the instruments aligned and "
        "proteins standardised using training cells only. Missing values stay missing; the protein-set "
        "models simply leave them out of the set.\n\n"
        "Diagnostic variants were added. **V5 + full vocabulary** gives every protein its own token (still "
        "the top 512 per cell), which removes the alphabetical cap described in [the vocabulary "
        "note](#reported-vocab). The **stable selection** variants of V4 and V5 are explained in "
        "[the selection note](#benchmark-selection)."
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 5.0), sharey=True)
    for ax, inp in zip(axes, INPUTS):
        d = folds[folds.input == inp]
        sns.stripplot(data=d, y="model", x="balanced_accuracy", order=ORDER, size=2.5, alpha=0.45, jitter=0.18,
                      ax=ax, color="#888888")
        m = d.groupby("model")["balanced_accuracy"].agg(["mean", "std"]).reindex(ORDER)
        ax.errorbar(m["mean"], np.arange(len(ORDER)), xerr=m["std"], fmt="o", ms=6, capsize=3, zorder=5)
        ax.axvline(1 / 3, ls="--", lw=1, color="#888888")
        ax.axvline(m.loc["V1 dense MLP", "mean"], ls=":", lw=1, color="#555555")
        for i, v in enumerate(m["mean"]):
            ax.text(1.09, i, f"{v:.2f}", va="center", ha="right", fontsize=8)
        ax.axhline(ORDER.index("V4 (stable selection)") - 0.5, color="#999999", lw=0.8)
        ax.set(xlim=(0.2, 1.1), xticks=[0.2, 0.4, 0.6, 0.8, 1.0], xlabel="Balanced accuracy (15 test folds)", ylabel="",
               title=INPUTS[inp].replace(" (", "\n("))
        ax.title.set_fontsize(10)
    fig.tight_layout()
    show(fig, "Balanced accuracy of every version on the same 15 test folds. Grey dots: single folds; "
         "coloured dot and bar: mean ± SD; dotted line: V1; dashed line: chance. Numbers on the right "
         "are the means. Below the grey line: V4 and V5 re-trained with the stable selection rule.", "benchmark-bacc")

    v1n, v1f = get("V1 dense MLP", "notebook"), get("V1 dense MLP", "foldsafe")
    lrn, lrf = get("Logistic regression", "notebook"), get("Logistic regression", "foldsafe")
    v2n, v2f = get("V2 protein-set", "notebook"), get("V2 protein-set", "foldsafe")
    v5n, v5f = get("V5 multitask", "notebook"), get("V5 multitask", "foldsafe")  # noqa: F841
    s5n, s5f = get("V5 (stable selection)", "notebook"), get("V5 (stable selection)", "foldsafe")
    sfn, sff = (get("V5 + full vocabulary (stable selection)", "notebook"),
                get("V5 + full vocabulary (stable selection)", "foldsafe"))
    r.text(
        f"**The dataset-specific models set the ceiling.** V1, the reference built on scSIS's fixed protein "
        f"columns, reaches {v1n:.2f} balanced accuracy on the notebook input and {v1f:.2f} on the fold-safe "
        f"input. A plain logistic regression on the same fixed columns does as well or better ({lrn:.2f} / "
        f"{lrf:.2f}), so V1's score is a practical ceiling rather than a theoretical maximum. Neither is "
        f"overfitted in the statistical sense: both hold up on cells they never saw. They are *specialised*: "
        f"their weights are tied to this dataset's 3,767 columns.\n\n"
        f"**The general models pay a price for being panel-independent.** As built in the notebooks, V2 comes "
        f"closest ({v2n:.2f} / {v2f:.2f}) and V3–V5 fall to between 0.46 and 0.56, with large swings between "
        f"folds ([](#benchmark-bacc)). Most of that swing is a training-rule problem, not the architecture "
        f"([the selection note](#benchmark-selection)). With it fixed, V5 reaches {get('V5 (stable selection)', 'notebook'):.2f} / "
        f"{get('V5 (stable selection)', 'foldsafe'):.2f}, so the cost of generality on scSIS is about "
        f"{v1f - get('V5 (stable selection)', 'foldsafe'):.2f} in balanced accuracy relative to V1. Whether "
        f"that price buys transfer to another dataset is tested in [](#transfer).\n\n"
        f"**ComBat on all cells did not inflate the scores.** The fold-safe input, which never sees the test "
        f"cells, scores {v1f - v1n:+.2f} for V1 and {lrf - lrn:+.2f} for logistic regression compared with the "
        f"notebook input. Simple per-cell centring with per-instrument alignment is at least as good a "
        f"representation as the ComBat-corrected, imputed matrix."
    )
    r.callout("warning",
              "**V4 and V5 are unstable because of how the best epoch is chosen.** Their selection score is "
              "0.5 × S recall + 0.5 × macro-F1. An untrained network that calls every cell S already scores "
              "about 0.58 on it, so the first epoch often wins and training stops 18–25 epochs later. "
              "[](#benchmark-diag) repeats V5 on the notebooks' own split with five seeds: with the original "
              f"rule {int((diag[diag.selection == 'notebook'].best_epoch == 1).sum())} of 5 runs kept the "
              "epoch-1 model. Selecting on macro-F1 with patience 50 (the **stable selection** variants) "
              f"lifts V5 to {s5n:.2f} / {s5f:.2f} across the 15 folds, the best protein-set result, but still "
              f"clearly below V1. Giving every protein its own token on top does *not* help ({sfn:.2f} / "
              f"{sff:.2f}). With about 3,900 protein embeddings to learn from 233 training cells, the larger "
              f"vocabulary seems to overfit; the alphabetical cap was a bug, but not what held the models back.",
              key="benchmark-selection")
    dshow = diag[["selection", "seed", "best_epoch", "epochs_run", "balanced_accuracy", "recall_S", "time_R2"]].copy()
    dshow["selection"] = dshow["selection"].map({"notebook": "0.5 S recall + 0.5 macro-F1 (notebook)",
                                                 "macro_f1": "macro-F1, patience 50"})
    r.table(dshow, caption="V5 on the notebooks' exact split (seed 42, the same 73 test cells) with five "
            "training seeds. With the notebook's rule, three runs kept the epoch-1 model; the recorded 0.74 "
            "came from a favourable run.",
            format={"balanced_accuracy": "{:.3f}", "recall_S": "{:.2f}", "time_R2": "{:.2f}"},
            key="benchmark-diag")
    r.table(diffs.pivot(index="model", columns="input", values="mean difference vs V1").reindex(
                [m for m in ORDER if m != "V1 dense MLP"]).rename(columns=INPUTS).reset_index().merge(
                diffs[diffs.input == "foldsafe"][["model", "folds better than V1"]].rename(
                    columns={"folds better than V1": "folds better than V1 (fold-safe)"}), on="model"),
            caption="Paired comparison with V1 on the same folds: mean difference in balanced accuracy "
            "(negative = worse than V1) and how often a model beat V1.",
            format={INPUTS["notebook"]: "{:+.3f}", INPUTS["foldsafe"]: "{:+.3f}"}, key="benchmark-paired")

    # per-class recall heat map
    rec = summary[summary.model != "Majority class"].copy()
    rec["label"] = rec["model"].astype(str)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.4), sharey=True)
    for ax, inp in zip(axes, INPUTS):
        h = rec[rec.input == inp].set_index("label")[["recall_G1", "recall_S", "recall_G2"]]
        h.columns = ["G1", "S", "G2"]
        sns.heatmap(h, annot=True, fmt=".2f", vmin=0, vmax=1, cmap="cf_teal", cbar=False, ax=ax,
                    annot_kws={"size": 8})
        ax.set(title=INPUTS[inp].replace(" (", "\n("), xlabel="Recall of true state", ylabel="")
        ax.title.set_fontsize(10)
    fig.tight_layout()
    show(fig, "Mean recall per state. G1 is easiest for every model; S is where models differ most "
         "and where most errors happen.", "benchmark-recall")

    # pooled confusion matrices on the fold-safe input
    pick = ["Logistic regression", "V1 dense MLP", "V5 multitask", "V5 (stable selection)"]
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.3))
    for ax, m in zip(axes, pick):
        p = preds[(preds.model == m) & (preds.input == "foldsafe")]
        cm = confusion_matrix(p["true"], p["pred"], labels=[0, 1, 2], normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", vmin=0, vmax=1, cmap="cf_teal", cbar=False, ax=ax,
                    xticklabels=["G1", "S", "G2"], yticklabels=["G1", "S", "G2"], annot_kws={"size": 7.5})
        ax.set_title(m.replace(" (", "\n(").replace(" dense", "\ndense").replace(" multitask", "\nmultitask")
                     .replace(" regression", "\nregression"), fontsize=8.5)
        ax.set(xlabel="Predicted", ylabel="True" if ax is axes[0] else "")
    fig.tight_layout()
    show(fig, "Confusion matrices on the fold-safe input, pooled over all 15 folds and normalised per true "
         "state. S cells are split between G1 and G2, as in the hackathon notebooks.", "benchmark-confusion")

    t = folds[folds.model.str.startswith("V5") & ~folds.model.str.contains("kNN")].groupby(["model", "input"])[
        ["time_R2", "time_spearman", "time_MAE"]].mean().reset_index()
    t["input"] = t["input"].map(INPUTS)
    r.table(t, caption="V5 pseudo-time head: how well it recovers the FUCCI score on the test folds "
            "(mean over 15 folds). A constant prediction scores R² = 0 and MAE ≈ 0.27.",
            format={"time_R2": "{:.2f}", "time_spearman": "{:.2f}", "time_MAE": "{:.3f}"}, key="benchmark-time")
    tab = summary.copy()
    tab["input"] = tab["input"].map(INPUTS)
    r.table(tab, caption="All benchmark results (means over 15 folds; sd is the SD of balanced accuracy "
            "across folds; seconds is the training time per fold on 2 CPU threads).",
            format={c: "{:.3f}" for c in ["balanced_accuracy", "sd", "macro_f1", "recall_G1", "recall_S",
                                          "recall_G2", "time_R2"]} | {"seconds": "{:.0f}"},
            key="benchmark-table")
    sources(r, [], ["bench_lib.py (data, inputs and models V1–V6)", "02_benchmark.py (15-fold benchmark)",
                    "02b_v5_diagnostic.py (V5 seeds on the notebook split)",
                    "02c_benchmark_stable.py (stable-selection variants)", "06_benchmark_report.py (this section)"])
print(summary.to_string())
print(diffs.to_string())
