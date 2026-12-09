# WP2 - Cell-cycle annotation (sc-proteomics2026 hackathon)

| folder | contents | author(s) |
|---|---|---|
| `literature_marker/` | R pipeline benchmarking published marker sets against FUCCI-sorted single-cell proteomes; marker tables behind Fig. 2a (`tables/`) | Anna |
| `ANOVA_signatures/` | ANOVA signatures along FUCCI pseudotime: original notebook and R re-implementation (Fig. 2b) | Zixiang (notebook) |
| `multinomial_regression/` | multinomial-regression signatures and their validation on label-free and Brunner data (Fig. 2c, d); `clara_signature_and_heatmaps.R` runs the original code end to end | Clara |
| `neural_network/` | classifiers (logistic regression, dense and protein-set networks) and cross-dataset transfer (Fig. 2e, f): scripts, notebooks, result tables | Artur |
| `figure2/` | scripts that assemble the six-panel Figure 2, plus the figure | - |

No data are included: download them from the corresponding publications (see `literature_marker/data/README.md`). The scripts of the last four folders were written for
the original project layout. Our rewritten scripts expect to be run from this `cell_cycle/` folder, with the input data in `literature_marker/data/` (paths: `literature_marker/data/...`, `neural_network/original/results`, `literature_marker/results_extended`, created by running the pipeline there). Clara's original scripts keep their `setwd(...)` and bare file names.
Brunner's annotation file labels the G2 group `G2 (early)`; the multinomial scripts expect `G2`.

Each of `ANOVA_signatures/`, `multinomial_regression/` and `neural_network/` has two subfolders:
`original/` (code and results exactly as supplied by the contributor) and `rewritten_for_preprint/` (our adaptation used for Figure 2).
- ANOVA: `make_figure2_B.R` re-implements Zixiang's notebook in R (same filtering, ANOVA, ranking; 821 significant proteins, same top-8 per phase).
- multinomial regression: `clara_signature_and_heatmaps.R` runs Clara's code end to end (cached model fits, use-before-define fix, G2 label mapping).
- neural network: Artur's work was not rewritten; `make_figure2_AEF.R` only redraws Fig. 2e, f (and a) from his result tables.

Each of the four analysis folders has its own `README.md` listing the data it needs. All raw data are too large for this
repository and must be downloaded from the corresponding publications.
