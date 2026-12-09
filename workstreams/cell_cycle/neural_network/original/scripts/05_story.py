"""Overview, architecture evolution (sketches) and the metrics recorded in the hackathon notebooks."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import storyteller as sty
from report_util import nb, sources

sty.theme.use()
r = sty.Report.open("reports/hackathon")

notebooks = pd.DataFrame([
    ("4 Sep 14:37", "markers.ipynb", "Cell-cycle marker list (stub)"),
    ("4 Sep 17:06", "classifier_v3_polarity_pooling.ipynb", "V3"),
    ("5 Sep 09:31", "classifier_v2_set_transformer.ipynb", "V2 (re-run)"),
    ("5 Sep 10:14", "classifier_v4_hierarchical.ipynb", "V4"),
    ("5 Sep 10:14", "pseudotime_v4_protein_set.ipynb", "Pseudo-time regressor on the V4 encoder"),
    ("5 Sep 11:43", "classifier_v5_1_hparam_sweep.ipynb", "V5.1 hyper-parameter sweep"),
    ("5 Sep 11:43", "classifier_v6_knn.ipynb", "V6 kNN on the frozen V4 encoder"),
    ("5 Sep 13:13", "classifier_v5_multitask.ipynb", "V5"),
    ("5 Sep 13:13", "qc.ipynb", "scSIS vs Brunner QC audit (not executed)"),
    ("5 Sep 13:56", "batch_effects.ipynb", "Dataset separability"),
    ("5 Sep 14:19", "data.ipynb", "scSIS / Brunner preprocessing (last re-run)"),
    ("5 Sep 14:22", "brunner_independent_v1.ipynb", "V1 trained on Brunner only"),
    ("5 Sep 14:39", "classifier_v5_scSIS_to_brunner.ipynb", "V5 transfer scSIS → Brunner"),
    ("5 Sep 14:39", "combined.ipynb", "V1 on both datasets"),
    ("5 Sep 14:42", "model_evolution.ipynb", "Summary figure"),
    ("19 Nov (re-saved)", "classifier.ipynb", "V1 on scSIS"),
    ("19 Nov (re-saved)", "brunner.ipynb", "Frozen V5 applied to Brunner"),
    ("19 Nov (re-saved)", "inverted.ipynb", "Inverted V5: train Brunner, test scSIS"),
], columns=["Last saved", "Notebook", "What it holds"])

with r.section("overview", "The project at a glance"):
    r.text(
        "**Question.** Can a neural network read a cell's cell-cycle phase (G1, S or G2) from its single-cell "
        "proteome, and does what it learns carry over to an independent dataset?\n\n"
        "**What was built.** Over two days the model went through five numbered versions. It started from a "
        "plain dense network over all 3,767 proteins (V1). Then it became a *protein-set* model that treats a "
        "cell as a bag of (protein, abundance) tokens (V2), tried a sign-aware pooling (V3), gave the hard "
        "S phase its own decision (V4), and finally added the continuous FUCCI score as a second training "
        "target (V5). Around this lineage sit side experiments (a hyper-parameter sweep, a kNN read-out, a "
        "pure pseudo-time regressor) and four attempts to bring in the public Brunner 2022 HeLa data. "
        "[](#overview-map) shows how they connect."
    )
    r.figure("figures/project_map.svg", caption="Project map. Top row: the numbered lineage V1 → V5, all "
             "trained and tested on scSIS. Middle: side experiments built on the V4/V5 encoder. Bottom: "
             "experiments with the Brunner 2022 dataset. Drawn from the notebooks' code.", key="overview-map")
    r.table(notebooks, caption="The notebooks in the project folder, by the time they were last saved. Save "
            "times show the order of the final runs, not necessarily the order the ideas came in.",
            key="overview-notebooks")
    r.text("All notebooks are in the archive's `notebooks/` folder; the re-analysis scripts that built this "
           "report are in `scripts/` ([](#files) lists them all).")

NB = {"V1": "classifier.ipynb", "V2": "classifier_v2_set_transformer.ipynb",
      "V3": "classifier_v3_polarity_pooling.ipynb", "V4": "classifier_v4_hierarchical.ipynb",
      "V5": "classifier_v5_multitask.ipynb"}
STEPS = [
    ("V1", "arch_v1", "V1 is a standard multilayer perceptron over the full, fixed-width protein vector, the "
     "ComBat-corrected, imputed and scaled matrix from data.ipynb. It was built as a **reference**: an estimate "
     "of how much cell-cycle information this dataset's input carries at all, with nothing traded away for "
     "generality ([the design note](#evolution-design))."),
    ("V2", "arch_v2", "The first big change is in the *representation*, and with it the goal: from a "
     "dataset-specific reference to a model that can be applied to other datasets. Instead of a fixed column per protein, "
     "each cell becomes a set of tokens: a learned 64-dimensional embedding for each protein's identity, "
     "modulated by its abundance and averaged over the cell. The idea is that a set model could handle "
     "missing proteins and new datasets with different protein panels. Cell size (FSC-W) joins as metadata. "
     "Two implementation details matter later: only the 512 proteins with the largest |value| in each cell "
     "are kept, and the vocabulary is capped at 1,024 proteins (see [the vocabulary note](#reported-vocab))."),
    ("V3", "arch_v3", "V3 keeps the tokens but changes how they are pooled. Positive and negative deviations "
     "are pooled separately, by mean and by max, so that strongly up- and down-regulated proteins are no "
     "longer averaged away."),
    ("V4", "arch_v4", "V4 changes the *decision structure*. S, the transitional state, was the class every "
     "earlier model confused most. V4 answers 'is it S?' with its own head, then 'G1 or G2?' with a second "
     "head trained on G cells only. It also returns to mean pooling and adds a count channel per token."),
    ("V5", "arch_v5", "V5 changes the *objective*. The FUCCI score is a continuous measure of cell-cycle "
     "progress (it rises steadily across the sort gates, [](#data-labels)). V5 adds a head that regresses it "
     "from the same representation, as an extra training signal and a pseudo-time read-out."),
]
with r.section("evolution", "How the model architecture evolved",
               description="Each sketch marks in orange what was new in that version"):
    r.text("The five sketches below follow the notebooks' code. They share one visual language: grey is the "
           "input, blue is carried over from the previous version, **orange is what changed**, green is the "
           "prediction and pink the pseudo-time head. In one line: *dense vector → protein identity → "
           "polarity → S-aware decisions → continuous multitask signal*.")
    for version, fig, text in STEPS:
        r.text(f"**{version}.** {text}")
        r.figure(f"figures/{fig}.svg", caption=f"{version} architecture as implemented in {nb(NB[version])}.",
                 key=f"evolution-{version.lower()}")
        if version == "V1":
            r.callout("note",
                      "**Why V1 exists, and why it is not the end product.** V1's first layer has one weight per "
                      "scSIS protein column, in a fixed order. It can only read data with exactly these 3,767 "
                      "protein groups, measured and corrected the same way, so it cannot be applied to another "
                      "dataset without rebuilding and retraining it on matched columns. It is tailored to this "
                      "dataset, and that is why it was expected to score highest. Its "
                      "score marks what the scSIS input supports: a practical ceiling for the general models, "
                      "though not a strict theoretical maximum (a plain logistic regression on the same input "
                      "does slightly better, [](#benchmark)). V2–V5 give up the fixed columns: a cell is a set "
                      "of (protein ID, value) pairs, so the same model can take any protein panel. A gap to V1 "
                      "is the expected price of that generality; how large the gap is, and whether the "
                      "generality pays off on another dataset, are what [](#benchmark) and [](#transfer) measure.",
                      key="evolution-design")
    r.text("**After V5.** The remaining notebooks reuse these pieces rather than introduce new architectures. "
           "V5.1 sweeps activations, widths, dropout and the pseudo-time weight over 10 configurations, and the "
           "original V5 settings won. V6 replaces the classification heads by a k-nearest-neighbour vote in the "
           "frozen V4 embedding. The Brunner experiments run V1 or V5 on the second dataset in four ways "
           "([](#transfer)).")
    sources(r, ["classifier.ipynb", "classifier_v2_set_transformer.ipynb", "classifier_v3_polarity_pooling.ipynb",
                "classifier_v4_hierarchical.ipynb", "classifier_v5_multitask.ipynb",
                "classifier_v5_1_hparam_sweep.ipynb", "classifier_v6_knn.ipynb", "pseudotime_v4_protein_set.ipynb"],
            ["04_sketches.py (draws the SVG sketches)", "bench_lib.py (the same models, re-implemented)"])

# ------------------------------------------------------------------ recorded metrics
rec = pd.DataFrame([
    ("V1 dense MLP", 0.820, 0.808, 0.54, "classifier.ipynb", "dataset-specific reference; 80 fixed epochs, no validation split"),
    ("V2 protein-set", 0.657, 0.650, 0.46, "classifier_v2", "same split; a fixed-width MLP in the same notebook: 0.834"),
    ("V3 polarity pooling", 0.502, 0.501, 0.50, "classifier_v3", ""),
    ("V4 S-aware hierarchy", 0.654, 0.650, 0.46, "classifier_v4", "flat V2-style model in the same notebook: 0.574"),
    ("V5 multitask", 0.741, 0.735, 0.58, "classifier_v5_multitask", "pseudo-time R² 0.46, MAE 0.15"),
    ("V5.1 swept", 0.711, 0.704, 0.50, "classifier_v5_1", "the default V5 configuration won the sweep"),
    ("V6 kNN on V4 encoder", 0.600, 0.597, 0.42, "classifier_v6_knn", "pseudo-time R² 0.50"),
], columns=["model", "balanced accuracy", "macro-F1", "S recall", "notebook", "note"])
rec.to_csv("results/recorded_scsis_metrics.csv", index=False)

cross = pd.DataFrame([
    ("V1 on Brunner only", "Brunner 70/15/15 split", 1.000, "35 test cells; logistic regression 0.976"),
    ("Combined V1, Brunner cells", "both datasets, joint split", 0.921, "34 test cells"),
    ("Combined V1, scSIS cells", "both datasets, joint split", 0.746, "56 test cells"),
    ("Frozen V5 → Brunner", "trained on scSIS", 0.377, "405 proteins in the V5 vocabulary"),
    ("V5 transfer → Brunner", "trained on scSIS (min-max layer)", 0.32, "predicts no G1 at all"),
    ("Inverted V5 → scSIS", "trained on Brunner", 0.404, "predicts no S at all; Brunner validation 0.892"),
], columns=["experiment", "training data", "balanced accuracy", "note"])
cross.to_csv("results/recorded_cross_dataset_metrics.csv", index=False)

with r.section("reported", "Results as recorded during the hackathon",
               description="Numbers copied from the notebooks' saved outputs"):
    r.text("V1–V6 all split scSIS with `train_test_split(test_size=0.2, stratify=state, random_state=42)`, so "
           "they were scored on **the same 73 test cells**. V2–V6 then held out a further 20 % of the training "
           "cells for early stopping; V1 trained on all 292 for a fixed 80 epochs. [](#reported-dots) and "
           "[](#reported-table) collect their scores.")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(rec))[::-1]
    ax.hlines(y, 0.333, rec["balanced accuracy"], color="#cccccc", lw=1.5, zorder=1)
    ax.scatter(rec["balanced accuracy"], y, s=60, zorder=3, label="balanced accuracy")
    ax.scatter(rec["S recall"], y, s=40, marker="D", zorder=3, label="S recall")
    ax.axvline(1 / 3, ls="--", lw=1, color="#888888")
    ax.text(0.338, -0.75, "chance", fontsize=8, color="#666666")
    for yi, v in zip(y, rec["balanced accuracy"]):
        ax.text(v + 0.012, yi + 0.18, f"{v:.2f}", fontsize=8)
    ax.set(yticks=y, yticklabels=rec["model"], xlim=(0.3, 0.9), ylim=(-0.95, y.max() + 0.5), xlabel="Score on the shared 73-cell test set",
           title="Recorded scSIS test scores (one split)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/reported_dots.png", dpi=150)
    r.figure(fig, caption="Scores the notebooks printed for their held-out test cells. V1, the dataset-specific "
             "reference, is the highest; each general protein-set version scores below it. With 73 test cells, one balanced-"
             "accuracy value carries an uncertainty of roughly ±0.1, so neighbouring versions are not clearly "
             "different.", key="reported-dots")
    r.table(rec, caption="Recorded scSIS test metrics. S recall is the share of true S cells called S.",
            format={"balanced accuracy": "{:.3f}", "macro-F1": "{:.3f}", "S recall": "{:.2f}"},
            key="reported-table")
    r.callout("note", "model_evolution.ipynb plotted V2 at 0.559, which is its *validation* score, next to *test* "
              "scores for V4 and V5, and left V1 and V3 out. That made it look as if every version improved on "
              "the last. On the same test cells, V1, the dataset-specific reference, scores highest as designed, "
              "and the general protein-set line climbs from V3 to V5 towards it.", key="reported-evolution-note")
    r.callout("warning", "**The protein vocabulary keeps about a quarter of the proteins.** V2–V6 count each "
              "protein once per feature column it is observed in. Almost every protein then has a count of 1, "
              "so the sort `(-count, name)` with a cap of 1,024 keeps the first 1,024 proteins "
              "*alphabetically* (accessions A0A… to P28370). The other ~2,900 proteins all map to a single "
              "[UNK] token and are averaged into one value per cell. [](#benchmark) tests whether fixing "
              "this helps.", key="reported-vocab")
    r.table(cross, caption="Recorded cross-dataset results (details in [](#transfer)).",
            format={"balanced accuracy": "{:.3f}"}, key="reported-cross")
    sources(r, ["classifier.ipynb", "classifier_v2_set_transformer.ipynb", "classifier_v3_polarity_pooling.ipynb",
                "classifier_v4_hierarchical.ipynb", "classifier_v5_multitask.ipynb",
                "classifier_v5_1_hparam_sweep.ipynb", "classifier_v6_knn.ipynb", "model_evolution.ipynb",
                "brunner_independent_v1.ipynb", "combined.ipynb", "brunner.ipynb",
                "classifier_v5_scSIS_to_brunner.ipynb", "inverted.ipynb"],
            ["00_dump_notebooks.py (extracts the notebooks' saved outputs)", "05_story.py"])
