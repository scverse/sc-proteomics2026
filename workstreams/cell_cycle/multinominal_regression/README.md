# Multinomial-regression signatures and their validation (Fig. 2c, d)

`original/` - Clara's scripts as supplied (`setwd(...)` points to her server; adapt it). `rewritten_for_preprint/` -
`clara_signature_and_heatmaps.R` runs the same logic end to end (cached model fits) and writes the signature and the
C/D matrices, which are included.

## Data required (NOT included - too large; download from the corresponding publications)
- `Protein_scSiS_ultra1+ultra2_Filtered.parquet` - discovery set (signature fitting).
- `Protein_labelFree_Filtered.parquet` - independent label-free validation set (panel c).
- Brunner et al. 2022: `20210919_DIANN_SingleCellOutput.pg_matrix.tsv` and `brunner2022_sample_annotation.csv`
  (the annotation is derived from the run names; the deposit has none) (panel d).
- Only for the original collapsed/literature variants: `INX_Tube_002CC_fucci_score.csv`, `signature_4state.csv`,
  `signature2_top10_per_state.csv`, and `agreeing_markers_by_gene.csv` (output of `literature_marker/R/11_agreeing_markers.R`).
  The 4-state files were not supplied; the figure uses the 6-state version.

Place the files in `literature_marker/data/` (Brunner files in `literature_marker/data/Brunner_2022/`) and run from `cell_cycle/`.
