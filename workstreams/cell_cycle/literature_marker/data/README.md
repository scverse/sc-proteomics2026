# data/

**No data are included in this repository.** Download all datasets from the corresponding publications (see the
data-availability statement of each paper and the accession it names), and place them here under the file names below.
Only this file and `marker_extensions.csv` are committed (see `.gitignore`).

| file | used by | what it is | source |
|---|---|---|---|
| `Protein_scSiS_ultra1+ultra2_Filtered.parquet` | R/03, lib_score_genes.R | FUCCI-sorted single cells, SILAC, two instruments, DIA-NN precursor-level output (`Log10.Abundance` is **unnormalised**) | download from the corresponding publication (scSiS, this study) |
| `Protein_labelFree_Filtered.parquet` | R/03, lib_score_genes.R | label-free FUCCI-sorted cells (validation) | download from the corresponding publication (label-free, this study) |
| `proteomics_cell_cycle_markers_trusted.xlsx` (sheet `Proteomics markers`, `Source quality`) | R/00 | integrated protein marker table, 7 resources | LLM-compiled, then re-read against the papers - TODO: decide whether to publish |
| `cell_cycle_markers_condensed_with_behavior.xlsx` (sheet `Marker list`) | R/00 | RNA marker resources only (Tirosh, Whitfield, peco) | as above |
| `Brunner_2022/20210919_DIANN_SingleCellOutput.pg_matrix_cellcyclepred.tsv` | R/12 | Brunner et al. 2022 protein-group matrix | download from the Brunner et al. 2022 publication (PRIDE accession in its data-availability statement) |
| `Brunner_2022/brunner2022_sample_annotation.csv` | R/12 | cell-cycle label parsed from the run name (`_G1_`/`_TB_`/`_G2_`/`_NB_`, `_UB_` = never assigned) - **there is no annotation file in the original deposit** | derived from the downloaded Brunner run names (script TODO) |
| `marker_extensions.csv` | R_ext/13 | markers and phase corrections read back out of the primary papers (PMCID, location and verbatim quote per row) | **committed** |

Gotchas:

- Brunner 2022: acquisition batch is confounded with treatment group (every G1 cell is
  from 20201121, every G2 cell from 20201113). Only batch 20201010 holds more than one
  group. Their matrix is already cross-run normalised - do not add a per-cell
  normalisation on top.
- `marker_extensions.csv` is applied at run time in `R_ext/13_marker_overlap.R`; the
  xlsx marker tables are never modified.
