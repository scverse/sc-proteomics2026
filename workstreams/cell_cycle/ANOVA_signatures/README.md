# ANOVA signatures (Fig. 2b)

`original/results_zixiang.ipynb` - Zixiang's notebook. `rewritten_for_preprint/make_figure2_B.R` - R re-implementation
(821 significant proteins at q < 0.05, same top-8 per phase). The ANOVA result table for all proteins is included.

## Data required (NOT included - too large; download from the corresponding publication)
- `Protein_scSiS_ultra1+ultra2_Filtered.parquet` - FUCCI-sorted single cells, DIA-NN output.
  Notebook: set `dir_scp` to its folder. R script: place it in `literature_marker/data/` and run from `cell_cycle/`.
