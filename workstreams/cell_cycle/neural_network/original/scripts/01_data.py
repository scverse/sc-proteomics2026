"""Data section: what the two datasets contain and how they differ."""
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import storyteller as sty
from report_util import sources

sty.theme.use()
r = sty.Report.open("reports/hackathon")
DATA = "/data/output/folder/data"
STATES = ["G1", "S", "G2"]


def show(fig, caption, key):
    fig.savefig(f"figures/{key}.png", dpi=150, bbox_inches="tight")
    r.figure(fig, caption=caption, key=key)


raw = pd.read_parquet(f"{DATA}/Protein_scSiS_ultra1+ultra2_Filtered.parquet",
                      columns=["Run", "Well", "Protein.Group", "Machine"])
s = ad.read_h5ad(f"{DATA}/processed/scSIS.h5ad")
b_raw = ad.read_h5ad(f"{DATA}/Brunner2022_pg_matrix.h5ad")
b = ad.read_h5ad(f"{DATA}/processed/brunner.h5ad")
b_map = {"G1": "G1", "G1/S": "S", "G2": "G2", "G2/M": "G2"}
b.obs["state3"] = b.obs["state"].astype(str).map(b_map)

bx = b.X.toarray() if hasattr(b.X, "toarray") else np.asarray(b.X)
detected = pd.concat([
    pd.DataFrame({"dataset": "scSIS · " + s.obs["Machine"].astype(str),
                  "proteins": np.isfinite(np.asarray(s.layers["log10_intensity"])).sum(1)}),
    pd.DataFrame({"dataset": "Brunner 2022", "proteins": np.isfinite(bx).sum(1)}),
])

summary = pd.DataFrame({
    "scSIS (FUCCI-sorted)": {
        "Cells with a state label": s.n_obs,
        "Protein groups (after filtering)": s.n_vars,
        "Missing values": f"{np.isnan(np.asarray(s.layers['log10_intensity'])).mean():.0%}",
        "Labels": "6 FACS gates → G1 / S / G2",
        "Continuous label": "FUCCI score (cc_score_fucci, 0–1)",
        "Cell size": "FSC-W (flow cytometry)",
        "Technical batches": "2 instruments (ultra1, ultra2)",
    },
    "Brunner 2022 (HeLa)": {
        "Cells with a state label": f"{b.n_obs} of {b_raw.n_obs}",
        "Protein groups (after filtering)": b.n_vars,
        "Missing values": f"{np.isnan(bx).mean():.0%}",
        "Labels": "4 drug treatments → G1 / G1-S / G2 / G2-M",
        "Continuous label": "none",
        "Cell size": "none (sum of intensities, 'sim_w', used instead)",
        "Technical batches": "1",
    },
})

with r.section("data", "Data", description="Two single-cell proteomics datasets with cell-cycle labels"):
    r.text(
        "The project used two single-cell mass-spectrometry datasets. **scSIS** is the main one: "
        f"{s.n_obs} single cells measured on two instruments, each sorted by FACS on the FUCCI cell-cycle "
        "reporter into six gates that collapse to three states (four G1 gates → G1, S-transition → S, "
        "S&G2 → G2). Each cell also has a continuous FUCCI score and a forward-scatter width (FSC-W) as a "
        f"cell-size proxy. **Brunner 2022** is a public HeLa dataset: {b.n_obs} of {b_raw.n_obs} cells carry "
        "a state, assigned by the drug used to synchronise them. G1/S was mapped to S and G2/M to G2. "
        "[](#data-summary) compares them."
    )
    r.table(summary.reset_index(names=""), caption="The two datasets side by side.", key="data-summary")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1, 1.25]})
    counts = pd.concat([
        s.obs["state"].astype(str).value_counts().rename("scSIS"),
        b.obs["state3"].value_counts().rename("Brunner 2022"),
    ], axis=1).reindex(STATES).reset_index(names="state").melt(id_vars="state", var_name="dataset", value_name="cells")
    sns.barplot(data=counts, x="state", y="cells", hue="dataset", ax=axes[0])
    axes[0].set(title="Cells per state", xlabel="", ylabel="Cells")
    axes[0].legend(title="", fontsize=8)
    sns.boxplot(data=detected, x="dataset", y="proteins", ax=axes[1], fliersize=2,
                order=["scSIS · ultra1", "scSIS · ultra2", "Brunner 2022"])
    axes[1].set(title="Proteins detected per cell", xlabel="", ylabel="Protein groups")
    axes[1].tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    show(fig, caption="Left: scSIS is balanced across the three states; Brunner has few S cells. "
             "Right: the two scSIS instruments differ by ~400 detected proteins per cell, and Brunner cells "
             "are both shallower and far more variable.", key="data-counts")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    order = ["G1-1", "G1-2", "G1-3", "G1-4", "S-trans", "S&G2"]
    sns.stripplot(data=s.obs, x="CC_Status", y="cc_score_fucci", order=order, hue="state",
                  hue_order=STATES, size=2.5, jitter=0.25, ax=axes[0], legend=False)
    axes[0].set(title="FUCCI score per sort gate", xlabel="scSIS sort gate", ylabel="cc_score_fucci")
    axes[0].tick_params(axis="x", labelsize=7, rotation=30)
    ct = pd.crosstab(b.obs["treatment"].astype(str).str.replace(", ", "\n", n=1), b.obs["state"].astype(str))
    sns.heatmap(ct, annot=True, fmt="d", cmap="cf_teal", cbar=False, ax=axes[1], annot_kws={"size": 8})
    axes[1].set(title="Brunner: treatment vs state", xlabel="Annotated state", ylabel="")
    axes[1].tick_params(axis="y", labelsize=6.5)
    fig.tight_layout()
    show(fig, caption="Left: in scSIS the FUCCI score rises across the sort gates, so the continuous "
             "target (used by V5) carries the same information as the labels. Right: in Brunner every "
             "state comes from exactly one drug treatment, so state and treatment cannot be told apart.",
             key="data-labels")

    from sklearn.decomposition import PCA
    L = np.asarray(s.layers["log10_intensity"])
    centred = L - np.nanmedian(L, axis=1, keepdims=True)
    z = (centred - np.nanmean(centred, 0)) / np.nanstd(centred, 0)
    pre = PCA(2, random_state=0).fit_transform(np.nan_to_num(z))
    post = PCA(2, random_state=0).fit_transform(np.asarray(s.X))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    for ax, xy, col, title in [(axes[0], pre, "Machine", "Uncorrected\ninstrument"),
                               (axes[1], post, "Machine", "ComBat (model input)\ninstrument"),
                               (axes[2], post, "state", "ComBat (model input)\nstate")]:
        hue_order = STATES if col == "state" else ["ultra1", "ultra2"]
        sns.scatterplot(x=xy[:, 0], y=xy[:, 1], hue=s.obs[col].astype(str).to_numpy(), hue_order=hue_order,
                        s=7, linewidth=0, ax=ax)
        ax.set_title(title, fontsize=9)
        ax.set(xlabel="PC1", ylabel="PC2" if ax is axes[0] else "", xticks=[], yticks=[])
        ax.legend(fontsize=7, markerscale=1.5, title="")
    fig.tight_layout()
    show(fig, caption="PCA of scSIS. Left: per-cell median-centred log10 intensities without batch "
         "correction, where the two instruments separate completely. Middle and right: the ComBat-corrected, "
         "imputed and scaled matrix that V1–V5 were trained on; the instrument effect is gone and the cells partly "
         "order by state (G1 to the left, G2 to the right).", key="data-pca")
    r.callout("warning",
              "**Two properties of the data shape every result below.** (1) In scSIS, ComBat, imputation and "
              "scaling were fitted on all 365 cells with the sort label (which *is* the state) as a protected "
              "covariate, so the matrix every model saw had already been adjusted using the test cells' "
              "labels. [](#benchmark) measures how much this matters. (2) In Brunner, each state is one "
              "drug treatment, so a Brunner-only classifier can reach 100 % by recognising the treatment, "
              "not the cell cycle.", key="data-caveat")
    sources(r, ["data.ipynb", "batch_effects.ipynb", "qc.ipynb"], ["01_data.py"])
