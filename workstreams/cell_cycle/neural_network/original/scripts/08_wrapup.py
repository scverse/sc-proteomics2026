"""Limitations, methods, summary and headline metrics; finalises the report."""
import platform

import numpy as np
import pandas as pd
import storyteller as sty
from report_util import nb, sc

r = sty.Report.open("reports/hackathon")
summ = pd.read_csv("results/benchmark_summary.csv")
tr = pd.read_csv("results/transfer_summary.csv")


def get(model, inp="foldsafe"):
    return float(summ.loc[(summ.model == model) & (summ.input == inp), "balanced_accuracy"].iloc[0])


lr_f, v1_f, v1_n = get("Logistic regression"), get("V1 dense MLP"), get("V1 dense MLP", "notebook")
v5_f, v5s_f = get("V5 multitask"), get("V5 (stable selection)")
v5fs_f = get("V5 + full vocabulary (stable selection)")
v2_f = get("V2 protein-set")
x_lr = float(tr.loc[(tr.direction == "scSIS → Brunner") & (tr.scaling == "per-dataset") &
                    (tr.model == "Logistic regression"), "balanced_accuracy"].iloc[0])
x_rev = float(tr.loc[(tr.direction == "Brunner → scSIS") & (tr.scaling == "per-dataset"),
                     "balanced_accuracy"].max())
GEN = "V5 protein-set, own panel (stable selection)"
x_gen = float(tr.loc[(tr.direction == "scSIS → Brunner") & (tr.model == GEN), "balanced_accuracy"].iloc[0])
x_gen_rev = float(tr.loc[(tr.direction == "Brunner → scSIS") & (tr.model == GEN), "balanced_accuracy"].iloc[0])

with r.section("limits", "Limitations and next steps"):
    r.text(
        "- **Each scSIS state is its own sample tube.** Every sort population (four G1 gates, S, G2) was "
        "processed as a separate tube on each instrument. Within scSIS, state is therefore inseparable from "
        "tube handling, and part of what any classifier learns may be tube effects. Brunner has the same "
        "problem with drug treatments. Neither dataset alone can prove a model reads the cell cycle; the "
        "cross-dataset agreement in [](#transfer-effects) is the best evidence here that some of it is real.\n"
        "- **Small data.** 365 cells and 73-cell test folds: a single score is uncertain by about ±0.1. The "
        "15-fold benchmark averages over this, but folds share training cells, so its spread understates the "
        "true uncertainty.\n"
        "- **Hyper-parameters were kept from the notebooks.** The protein-set models might do better with "
        "tuning (learning rate, longer training, attention instead of pooling). The benchmark compares the "
        "versions as they were built, plus the two fixes tested here (selection rule, vocabulary).\n"
        "- **Cross-dataset labels differ in meaning.** Brunner's 'S' is a thymidine block at G1/S, and its "
        "'G2' merges released and nocodazole-arrested G2/M cells. A 3-class mapping is approximate.\n\n"
        "**Next steps worth trying**, in order of expected payoff:\n"
        "1. Keep V1 and logistic regression on the fold-safe input as the dataset-specific reference, and "
        "report every general model's gap to it on repeated CV.\n"
        "2. Judge the general models where they are meant to win: across datasets. Use per-dataset "
        "standardisation and test them against dense models restricted to shared proteins, ideally on a "
        "third dataset or a panel with little overlap.\n"
        "3. Make the protein-set models train reliably: macro-F1 selection as a minimum. A full vocabulary "
        "needs fewer free parameters to help (smaller or shared embeddings, or embeddings pretrained on protein "
        "sequence or function). Then all detected proteins rather than the top 512, and attention pooling.\n"
        "4. A dataset where state and sample batch are not confounded (several states per tube, or "
        "FUCCI-measured cells sorted together) would settle how much of the signal is biological."
    )

NOTEBOOKS = [
    ("data.ipynb", "Builds scSIS.h5ad (pivot, filter, ComBat, KNN imputation, scaling, sim_w variants) and brunner.h5ad"),
    ("markers.ipynb", "Stub for a cell-cycle marker list"),
    ("classifier.ipynb", "V1 dense MLP on scSIS"),
    ("classifier_v2_set_transformer.ipynb", "V2 protein-set encoder, with a fixed-width MLP comparison"),
    ("classifier_v3_polarity_pooling.ipynb", "V3 polarity pooling"),
    ("classifier_v4_hierarchical.ipynb", "V4 S-aware hierarchy (hard hierarchical heads)"),
    ("pseudotime_v4_protein_set.ipynb", "FUCCI-score regressor on the V4 encoder"),
    ("classifier_v5_multitask.ipynb", "V5 multitask: state heads + pseudo-time head"),
    ("classifier_v5_1_hparam_sweep.ipynb", "V5.1 sweep over 10 configurations"),
    ("classifier_v6_knn.ipynb", "V6 kNN on the frozen V4 encoder"),
    ("qc.ipynb", "scSIS vs Brunner QC audit (written, not executed)"),
    ("batch_effects.ipynb", "Dataset separability in the shared protein space"),
    ("brunner.ipynb", "Frozen V5 applied to Brunner"),
    ("brunner_independent_v1.ipynb", "V1 trained and tested on Brunner only"),
    ("classifier_v5_scSIS_to_brunner.ipynb", "V5 transfer: train scSIS, test Brunner"),
    ("inverted.ipynb", "Inverted V5: train Brunner, test scSIS"),
    ("combined.ipynb", "V1 trained on both datasets"),
    ("model_evolution.ipynb", "The hackathon's own summary of the model lineage"),
]
SCRIPTS = [
    ("00_report.py", "Lays out the report's sections"),
    ("00_dump_notebooks.py", "Extracts code and saved outputs from the notebooks (for reading the recorded metrics)"),
    ("01_data.py", "Data section"),
    ("bench_lib.py", "Shared data loading, fold-safe input and re-implementations of V1–V6"),
    ("02_benchmark.py", "15-fold benchmark of every version on two inputs"),
    ("02b_v5_diagnostic.py", "V5 on the notebooks' exact split with five seeds and two selection rules"),
    ("02c_benchmark_stable.py", "Stable-selection variants of V4 and V5 on the same folds"),
    ("03_transfer.py", "Cross-dataset re-run with matched preprocessing; state-effect agreement"),
    ("03b_transfer_general.py", "Cross-dataset test of the general V5, each dataset read on its own full panel"),
    ("04_sketches.py", "Draws the architecture sketches and the project map (SVG)"),
    ("05_story.py", "Overview, architecture evolution and recorded-results sections"),
    ("06_benchmark_report.py", "Benchmark section"),
    ("07_transfer_report.py", "Cross-dataset section"),
    ("08_wrapup.py", "Limitations, methods, this file list, summary; finalises the report"),
    ("report_util.py", "Link helpers used by the report scripts"),
]
with r.section("files", "Files in this archive"):
    r.text("The archive unpacks to this report (`hackathon.html`) next to four folders; the links below open "
           "the files from there. `notebooks/` holds the hackathon notebooks unchanged, `scripts/` the "
           "re-analysis that produced this report (run in the numbered order; they read the processed data "
           "from the project's `data/processed/` folder), `figures/` the figures as PNG and the sketches as "
           "editable SVG and PDF, and `results/` every table behind the figures as CSV.")
    r.text("**Hackathon notebooks** (September 2026)\n\n" +
           "\n".join(f"- {nb(n)}: {d}" for n, d in NOTEBOOKS))
    r.text("**Re-analysis scripts** (this report)\n\n" +
           "\n".join(f"- {sc(n)}: {d}" for n, d in SCRIPTS))

with r.section("methods", "Methods"):
    r.text(
        "**Sources.** All notebooks, processed data and saved models in the project folder "
        "(`/Users/lutrarutra/Documents/dev/proteomics`) were read, none modified. Recorded metrics "
        "([](#reported)) are copied from the notebooks' saved outputs. The architecture sketches were drawn "
        "from the notebooks' model code; parameter counts were computed from the re-implementations.\n\n"
        "**Re-implementation.** `scripts/bench_lib.py` re-implements V1–V6 with the notebooks' layers, losses, "
        "optimisers (AdamW; V1 lr 1e-3, others 2e-4), batch sizes, augmentation (15 % token/feature dropout + "
        "Gaussian noise 0.03) and early-stopping rules. Protein-set records are built with vectorised code that "
        "was checked to give identical tokens and values to the notebooks' `build_record` loop.\n\n"
        "**Benchmark.** `RepeatedStratifiedKFold(5 splits × 3 repeats, seed 42)` on the 365 scSIS cells; inside "
        "each training fold a stratified 20 % validation split (seed per fold). Same folds for every model "
        "and input. Fold-safe input: log10 intensity − per-cell median; per instrument, subtract the "
        "per-protein median of that instrument's training cells; standardise with training mean/SD; clip ±10; "
        "missing → 0. Logistic regression: scikit-learn, L2, C = 1, balanced class weights. V6: distance-"
        "weighted kNN on the V4 encoder of the same fold, k chosen on validation macro-F1 from 3–25. Stable "
        "selection: validation macro-F1 (minus 2 × MSE for V5), patience 50.\n\n"
        "**Cross-dataset.** 1,453 protein groups shared by name; log10 and per-cell median centring in both "
        "datasets; Brunner states mapped G1/S → S and G2/M → G2; train on all cells of one dataset, test on all "
        "of the other; V1 with 5 seeds, early stopping on a 20 % split of the training dataset. General V5: "
        "stable selection, trained on the full panel of the training dataset, applied to the other dataset's "
        "full panel by protein ID, cell-size input set to 0, 3 seeds, both vocabularies.\n\n"
        f"**Software.** Python {platform.python_version()}, PyTorch, scikit-learn, anndata, matplotlib/seaborn "
        "for the plots (as in the notebooks); sketches as hand-written SVG. Runs on CPU (8 cores) in about "
        "45 minutes in total."
    )
    with r.tabs():
        for name in ["bench_lib.py", "02_benchmark.py", "02c_benchmark_stable.py", "03_transfer.py",
                     "03b_transfer_general.py"]:
            with r.tab(name):
                r.code(f"scripts/{name}", collapsed=True)

# ------------------------------------------------------------------ results-at-a-glance figure
import matplotlib.pyplot as plt  # noqa: E402

sty.theme.use()
recorded = pd.read_csv("results/recorded_scsis_metrics.csv").set_index("model")["balanced accuracy"]
rows = [  # label, recorded (one split), re-benchmark as built, re-benchmark with fixes
    ("Logistic regression", None, lr_f, None),
    ("V1 dense MLP (reference)", recorded["V1 dense MLP"], v1_f, None),
    ("V2 protein-set", recorded["V2 protein-set"], v2_f, None),
    ("V3 polarity pooling", recorded["V3 polarity pooling"], get("V3 polarity pooling"), None),
    ("V4 S-aware hierarchy", recorded["V4 S-aware hierarchy"], get("V4 S-aware hierarchy"),
     get("V4 (stable selection)")),
    ("V5 multitask", recorded["V5 multitask"], v5_f, v5s_f),
]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), gridspec_kw={"width_ratios": [1.45, 1]})
ax = axes[0]
yy = np.arange(len(rows))[::-1]
for yi, (lab, rec_, built, fixed) in zip(yy, rows):
    vals = [v for v in (rec_, built, fixed) if v is not None]
    ax.hlines(yi, min(vals), max(vals), color="#cccccc", lw=1.5, zorder=1)
ax.scatter([r_[1] if r_[1] is not None else np.nan for r_ in rows], yy, marker="o", s=38, zorder=3,
           label="recorded (one 73-cell split)", facecolors="none", edgecolors="#555555")
ax.scatter([r_[2] for r_ in rows], yy, marker="o", s=42, zorder=4, label="re-run as built (15 folds)")
ax.scatter([r_[3] if r_[3] is not None else np.nan for r_ in rows], yy, marker="D", s=34, zorder=4,
           label="re-run, selection rule fixed (15 folds)")
ax.axvline(1 / 3, ls="--", lw=1, color="#888888")
ax.axhline(yy[1] - 0.5, color="#999999", lw=0.8)
ax.text(0.94, yy[1] - 0.38, "dataset-specific ↑   general ↓", ha="right", va="bottom", fontsize=7, color="#555555")
ax.set(yticks=yy, yticklabels=[r_[0] for r_ in rows], xlim=(0.3, 0.95), xlabel="Balanced accuracy on scSIS",
       title="scSIS: accuracy of each version")
ax.title.set_fontsize(10)
fig.legend(*ax.get_legend_handles_labels(), fontsize=7.5, loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(0.36, -0.01))
ax = axes[1]
x_lr_rev = float(tr.loc[(tr.direction == "Brunner → scSIS") & (tr.scaling == "per-dataset") &
                        (tr.model == "Logistic regression"), "balanced_accuracy"].iloc[0])
labels = ["scSIS →\nBrunner", "Brunner →\nscSIS"]
xs = np.arange(2)
w = 0.27
ax.bar(xs - w, [0.32, 0.40], width=w, label="hackathon notebooks", color="#bbbbbb")
ax.bar(xs, [x_lr, x_lr_rev], width=w, label="dense, shared proteins")
ax.bar(xs + w, [x_gen, x_gen_rev], width=w, label="general V5, own panel")
ax.axhline(1 / 3, ls="--", lw=1, color="#888888")
for xi, v in zip(list(xs - w) + list(xs) + list(xs + w), [0.32, 0.40, x_lr, x_lr_rev, x_gen, x_gen_rev]):
    ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
ax.set(xticks=xs, xticklabels=labels, ylim=(0, 0.95), ylabel="Balanced accuracy on the other dataset",
       title="Across datasets")
ax.title.set_fontsize(10)
ax.yaxis.label.set_fontsize(8.5)
ax.legend(fontsize=7, loc="upper right", frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("figures/summary_glance.png", dpi=200, bbox_inches="tight")
plt.close(fig)

r.summary(
    f"**In one sentence:** the hackathon moved from V1, a dense network that measures how much "
    f"cell-cycle information scSIS carries (balanced accuracy {v1_f:.2f}), to general protein-set models "
    f"(V2–V5) that can read any protein panel. These give up some accuracy on scSIS for that flexibility "
    f"(best: V5, {v5s_f:.2f}, once a training bug is fixed), and transfer to an independent dataset above "
    f"chance, but in this pair of datasets not yet better than a dense model restricted to shared proteins.\n\n"
    "![Results at a glance](figures/summary_glance.png)\n\n"
    "*Left: balanced accuracy of each version on scSIS. Above the grey line: the dataset-specific models "
    "(fixed scSIS protein columns); below it: the general protein-set models. Open circles are the numbers "
    "the notebooks recorded on one 73-cell test set; filled dots the controlled re-run on 15 folds; diamonds "
    "the re-run after fixing the epoch-selection rule. Right: training on one dataset and testing on the other. "
    "Dashed lines: chance (1/3).*\n\n"
    "**The project** ([](#overview)). Goal: predict G1, S or G2 from single-cell mass-spectrometry "
    "proteomes with a model that can be applied beyond one dataset. The work spans 18 notebooks from "
    "4–5 September 2026: a main line of five model versions, three side experiments and five on a second "
    "dataset.\n\n"
    "**The data** ([](#data)). scSIS: 365 FUCCI-sorted cells on two instruments, balanced over the three "
    "states, with a continuous FUCCI score. Brunner 2022: 231 drug-synchronised HeLa cells, few in S. In "
    "both, each state was prepared separately (one tube per sort gate; one drug per state).\n\n"
    "**How the architecture evolved** ([](#evolution)). V1 is a dense MLP over scSIS's 3,767 fixed protein "
    "columns. It was built as a dataset-specific reference: it shows what this input supports, but cannot "
    "read another panel. V2 turns a cell into a set of learned protein embeddings, so any panel can be read. "
    "V3 pools up- and down-regulated proteins separately, V4 adds an 'is it S?' head before 'G1 or G2?', "
    "and V5 adds a head predicting the FUCCI score. One sketch per step marks what changed.\n\n"
    "**What the notebooks recorded** ([](#reported)). All versions were scored on the same 73 test cells. "
    "V1 scored highest (0.82), as expected of the reference; the general versions scored 0.50–0.74. The "
    "hackathon's own progression plot mixed a validation score with test scores. Code review found that "
    "V2–V6 kept only the alphabetically first 1,024 proteins in their vocabulary.\n\n"
    f"**Controlled re-benchmark** ([](#benchmark)). Every version was re-run on the same 15 cross-validation "
    f"folds, with the original input and with one that never sees test cells. The dataset-specific models "
    f"set the ceiling: V1 {v1_f:.2f}, and a logistic regression on the same columns {lr_f:.2f}, so V1 is a "
    f"practical rather than a strict maximum. As built, V2 reaches {v2_f:.2f} and V3–V5 about 0.5. V4 and "
    f"V5 were unstable because their epoch-selection score rewards calling every cell S. Fixing that lifts "
    f"V5 to {v5s_f:.2f}, a cost of about {v1_f - v5s_f:.2f} for generality on scSIS. The full vocabulary does "
    f"not help ({v5fs_f:.2f}), and the all-cell ComBat step did not inflate scores.\n\n"
    f"**Across datasets** ([](#transfer)). The hackathon's transfer attempts scored at chance (0.32–0.40) "
    f"because the datasets entered the models on incompatible scales; none tested the general models as "
    f"intended. Re-run with matched preprocessing, the general V5 trained on scSIS's full panel reaches "
    f"{x_gen:.2f} on Brunner's own panel without any manual alignment, which V1 cannot do. Dense models given the "
    f"shared proteins still do better ({x_lr:.2f} for logistic regression). Brunner → scSIS is weak for all "
    f"models (≤ {max(x_rev, x_gen_rev):.2f}). G2-versus-G1 protein changes agree moderately between the "
    "datasets; Brunner-only scores of ~100 % reflect its drug treatments.\n\n"
    "**How sure, and what next** ([](#limits)). The gap between the dataset-specific and the general "
    "models is consistent across folds, inputs and seeds. How much of any accuracy is biology rather than "
    "sample batch cannot be settled with these designs. Suggested next steps: test the general models where "
    "they should win (a third dataset or a panel with little overlap), make their training reliable, and get "
    "data where several states share a batch. [](#methods) gives the protocol; [](#files) links every "
    "notebook and script in the archive.",
    title="Summary of the project and results",
)
r.metrics([
    sty.Metric("Dataset-specific reference", f"{v1_f:.2f}", note="V1 on scSIS (logistic regression: "
               f"{lr_f:.2f})"),
    sty.Metric("Best general model", f"{v5s_f:.2f}", note=f"V5 with fixed selection (as built: {v5_f:.2f})",
               status="warning"),
    sty.Metric("General V5: scSIS → Brunner", f"{x_gen:.2f}", note="own panels, no alignment; 0.33 = chance"),
    sty.Metric("Dense, shared proteins", f"{x_lr:.2f}", note="scSIS → Brunner, logistic regression"),
])
r.finalize()
