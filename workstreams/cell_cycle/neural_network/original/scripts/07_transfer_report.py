"""Cross-dataset section: recorded attempts, why they failed, and the re-run from 03_transfer.py."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import storyteller as sty
from report_util import sources
from scipy.stats import spearmanr

sty.theme.use()
r = sty.Report.open("reports/hackathon")
tm = pd.read_csv("results/transfer_metrics.csv")
gen = pd.read_csv("results/transfer_general.csv")
GEN = "V5 protein-set, own panel (stable selection)"
gen_full = gen[gen.vocabulary == "full"].assign(scaling="per-dataset", model=GEN)
tm = pd.concat([tm, gen_full.drop(columns="vocabulary")], ignore_index=True)
eff = pd.read_csv("results/state_effects_shared.csv")


def show(fig, caption, key):
    fig.savefig(f"figures/{key}.png", dpi=150, bbox_inches="tight")
    r.figure(fig, caption=caption, key=key)


agg = (tm.groupby(["direction", "scaling", "model"])
       [["balanced_accuracy", "recall_G1", "recall_S", "recall_G2"]].mean().reset_index())
agg.to_csv("results/transfer_summary.csv", index=False)
lr = agg[agg.model == "Logistic regression"].set_index(["direction", "scaling"])["balanced_accuracy"]
g = gen.groupby(["direction", "vocabulary"])["balanced_accuracy"].mean()
rho_g = spearmanr(eff["G2_minus_G1__scSIS"], eff["G2_minus_G1__Brunner"]).statistic
rho_s = spearmanr(eff["S_minus_G__scSIS"], eff["S_minus_G__Brunner"]).statistic

with r.section("transfer", "Cross-dataset generalisation", description="scSIS ↔ Brunner 2022"):
    r.text(
        "Four notebooks brought in Brunner 2022 ([](#reported-cross)). Two of them look excellent and two "
        "fail, and both outcomes have mostly technical explanations:\n\n"
        "- **V1 on Brunner alone (100 %) and the Brunner half of the combined model (92 %)**: each Brunner "
        "state is one drug treatment ([](#data-labels)), so these scores measure how well the treatments can "
        "be told apart, not the cell cycle.\n"
        "- **The two datasets are trivially separable**: batch_effects.ipynb identified the dataset of every "
        "cell with ROC-AUC 1.00, even after balancing states, so any model sees two distinct domains.\n"
        "- **V5 transfer scSIS → Brunner (0.32)** fed the model two incompatible inputs. scSIS used its "
        "row-rescaled `minmax` layer (values around 0.0002), but Brunner has no such layer, so the notebook "
        "fell back to raw linear intensities (median about 3,400).\n"
        "- **Inverted V5 Brunner → scSIS (0.40)** computed scSIS's cell-size proxy `sim_w` from the already "
        "scaled matrix, which puts every scSIS cell about 6 SD away from anything the model saw in training. "
        "The scSIS layer it used, `model_log10_centered`, is identical to the imputed and protein-centred "
        "`normalized_log10`, not the per-cell-centred matrix used for Brunner.\n"
        "- **Frozen V5 on Brunner (0.38)**: only 405 of V5's 1,024 vocabulary proteins exist in Brunner.\n\n"
        "None of these was therefore a fair test of the general models' main promise: applying a model "
        "trained on one protein panel to another."
    )
    r.text(
        "**Re-run with matched inputs.** Both datasets were restricted to their 1,453 shared protein groups and "
        "transformed identically (log10, per-cell median centring). A logistic regression and the V1 MLP "
        "(5 seeds) were trained on all of one dataset and tested on all of the other. Two standardisations "
        "were compared: statistics from the training dataset only, as the notebooks did, or each dataset "
        "standardised with its own statistics, which needs no labels from the test dataset.\n\n"
        "**The general model, as intended.** V5 (stable selection) was trained on the *whole* panel of one "
        "dataset, with no restriction to shared proteins, and applied to the other dataset's own panel, "
        "matched by protein ID. Proteins it never saw fall into the [UNK] token. Same per-cell centring and "
        "per-dataset standardisation; the cell-size input was switched off because scSIS FSC-W and the "
        "Brunner intensity sum are different quantities; 3 seeds. With the full scSIS vocabulary, 66 % of "
        "a Brunner cell's measured proteins have their own token; with the notebooks' 1,024-protein cap, "
        "only 21 %."
    )
    fig, ax = plt.subplots(figsize=(7, 3.4))
    plot = tm.copy()
    plot["setting"] = plot["direction"] + "\n" + plot["scaling"] + " scaling"
    order = [f"{d}\n{s} scaling" for d in ["scSIS → Brunner", "Brunner → scSIS"]
             for s in ["source-fitted", "per-dataset"]]
    sns.barplot(data=plot, y="setting", x="balanced_accuracy", hue="model", order=order, errorbar="sd",
                ax=ax, orient="h")
    ax.axvline(1 / 3, ls="--", lw=1, color="#888888")
    ax.set(xlim=(0, 1), xlabel="Balanced accuracy on the other dataset", ylabel="")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.legend(fontsize=8, title="", loc="upper right")
    fig.tight_layout()
    show(fig, "Training on one dataset and testing on the other. With source-fitted scaling every model "
         "predicts a single class (balanced accuracy 1/3, dashed line). Standardising each dataset on its own "
         "brings scSIS → Brunner well above chance; the reverse direction stays weak. Logistic regression and "
         "V1 use the 1,453 shared proteins; the general V5 reads each dataset's full panel. Error bars: SD "
         "over seeds (5 for V1, 3 for V5).", "transfer-bars")
    r.table(agg, caption="Cross-dataset re-run: mean balanced accuracy and recall per state. The two "
            "vocabularies of the general V5 give: " + "; ".join(f"{d}, {v}: {x:.2f}" for (d, v), x in g.items()) + ".",
            format={c: "{:.2f}" for c in ["balanced_accuracy", "recall_G1", "recall_S", "recall_G2"]},
            key="transfer-table")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, k, rho, title in [(axes[0], "G2_minus_G1", rho_g, "G2 − G1"), (axes[1], "S_minus_G", rho_s, "S − mean(G1, G2)")]:
        ax.scatter(eff[f"{k}__scSIS"], eff[f"{k}__Brunner"], s=4, alpha=0.35, linewidths=0, rasterized=True)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set(xlabel="scSIS (log10 difference)", ylabel="Brunner (log10 difference)" if ax is axes[0] else "",
               title=f"{title}: Spearman ρ = {rho:.2f}")
        ax.title.set_fontsize(10)
        lx = np.nanpercentile(np.abs(eff[f"{k}__scSIS"]), 99.5)
        ly = np.nanpercentile(np.abs(eff[f"{k}__Brunner"]), 99.5)
        ax.set(xlim=(-lx, lx), ylim=(-ly, ly))
    fig.tight_layout()
    show(fig, f"State effects on the {len(eff):,} shared proteins, one dot per protein (axes scaled per dataset). G2-versus-G1 "
         f"differences agree moderately between the datasets (ρ = {rho_g:.2f}); S effects agree only weakly "
         f"(ρ = {rho_s:.2f}), consistent with Brunner's 'S' being thymidine-arrested G1/S cells rather than "
         "cells in S phase.", "transfer-effects")
    r.callout("success" if lr[("scSIS → Brunner", "per-dataset")] > 0.55 else "note",
              f"**There is shared cell-cycle signal.** A logistic regression trained on scSIS reaches "
              f"{lr[('scSIS → Brunner', 'per-dataset')]:.2f} balanced accuracy on Brunner once each dataset is "
              f"standardised on its own, against {lr[('scSIS → Brunner', 'source-fitted')]:.2f} without that "
              "step. G1 transfers best. S transfers only partly, and from Brunner to scSIS hardly at all: the "
              "two datasets define 'S' differently (a sorted S-transition gate versus a thymidine block at "
              "G1/S).", key="transfer-takeaway")
    r.callout("note",
              f"**Does generality pay off yet? Partly.** The general V5 transfers above chance without aligning "
              f"the two panels by hand ({g[('scSIS → Brunner', 'full')]:.2f} scSIS → Brunner), which V1 cannot "
              f"do at all: V1 needs the same input columns. But when the dense models are given that alignment "
              f"(the shared proteins), they transfer better ({lr[('scSIS → Brunner', 'per-dataset')]:.2f} for "
              f"logistic regression). In this pair of datasets, the protein-set models' flexibility has not yet "
              f"turned into better transfer. Testing them on a third dataset, or on a panel with little "
              f"overlap, where restricting to shared proteins costs more, would show their advantage most "
              f"clearly.", key="transfer-general")
    sources(r, ["brunner_independent_v1.ipynb", "combined.ipynb", "brunner.ipynb",
                "classifier_v5_scSIS_to_brunner.ipynb", "inverted.ipynb", "batch_effects.ipynb"],
            ["03_transfer.py", "03b_transfer_general.py", "07_transfer_report.py"])
print(agg.to_string())
