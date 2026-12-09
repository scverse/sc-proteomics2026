# WP2 - Cell-cycle annotation (sc-proteomics2026 hackathon)

| folder | contents | author(s) |
|---|---|---|
| `literature_marker/` | R pipeline benchmarking published marker sets against FUCCI-sorted single-cell proteomes, and literature marker tables | Anna |
| `ANOVA_signatures/` | Python scripts for ANOVA signatures along FUCCI pseudotime: original notebook, R re-implementation, and derived signature table | Zixiang |
| `multinomial_regression/` | R pipeline to derive multinomial-regression signatures and their validation on label-free and Brunner data, and signature table | Clara |
| `neural_network/` | Python notebook to build classifiers (logistic regression, dense and protein-set networks) and cross-dataset transfer  | Artur |
| `figure2/` | scripts that assemble the corresponding WP2 figure, plus the figure | - |

No data are included: download them from the corresponding publications.

Each of `ANOVA_signatures/`, `multinomial_regression/` and `neural_network/` has two subfolders:
`original/` (code and results exactly as supplied by the contributor) and `rewritten_for_preprint/` (adaptation used to generate the figure).

Each of the four analysis folders has its own `README.md` listing the data it needs. All raw data are too large for this
repository and must be downloaded from the corresponding publications.
