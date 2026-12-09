# Neural-network / logistic-regression classifiers and cross-dataset transfer (Fig. 2e, f)

`original/` - Artur's scripts, notebooks and result tables. `rewritten_for_preprint/make_figure2_AEF.R` redraws
panels a, e and f **from the included result tables** (`original/results/`), so the figure needs no raw data.

## Data required to re-run the classifiers (NOT included - too large; download from the corresponding publications)
- `Protein_scSiS_ultra1+ultra2_Filtered.parquet` (scSiS, discovery set).
- Brunner et al. 2022 protein-group matrix (`Brunner2022_pg_matrix.h5ad`, built from the PRIDE deposit).
- Processed AnnData files `processed/scSIS.h5ad` and `processed/brunner.h5ad`, produced by `original/scripts/01_data.py`
  from the two files above.
Scripts hard-code Artur's paths (`DATA = "/data/output/folder/data"`); adapt them to where you put the data.
