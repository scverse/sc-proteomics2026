# Cell-cycle marker benchmark (WP2, sc-proteomics2026 hackathon)

R pipeline that benchmarks published cell-cycle marker sets against FUCCI-sorted
single-cell proteomes (DIA-NN), and compares the marker sets with each other.

Two questions:

1. How redundant or contradictory are published marker sets (14 sets, 7 protein / 7 RNA)?
2. Do the proteomics-native sets behave as published in our measured single-cell data?

> **Data are not included.** Download them from the corresponding publications; see `data/README.md` for the file names the scripts expect.
> The Python work of the other WP2 contributors (FUCCI signatures, neural classifier)
> is not part of this folder.

## Quick start

```r
# from the project root (the folder containing R/, R_ext/, data/)
source("run_all.R")                  # runs everything: results_sum/, results/, results_extended/

options(hackathon.no_autorun = TRUE) # or run one group only:
source("run_all.R")
run_pipeline("ext")                  # "sum" | "none" | "ext"
```

The scripts are shared by all runs and never forked. `R/config.R` holds the only two
knobs (`CELL_NORM`: `none` / `median` / `sum`, and the output directory); `run_all.R`
sets them per group.

## Pipeline

| script | does | output |
|---|---|---|
| `R/lib_score_genes.R` | shared machinery: `score_genes` port (scanpy), matrix builder, plot chrome | - |
| `R/00_marker_table.R` | integrates the marker sources, harmonises every phase string onto one 6-position circle (G1, G1/S, S, G2, G2/M, M/G1) | sourced by 01, 03, 06-12 |
| `R/01_marker_overview.R`, `R/02_marker_overview_plots.R` | marker sets against each other, as compiled | fig1-4, fig3b |
| `R/03_marker_behaviour_in_data.R`, `R/04_marker_behaviour_plots.R` | how each marker behaves across the six FUCCI states | fig5-9 |
| `R/05_brunner_score_genes.R` | Brunner's own `score_genes` scoring reproduced | fig10 |
| `R/06_score_all_sets.R` | that scoring for every set, and for agreeing markers only | fig11-12 |
| `R/07_normalisation_comparison.R` | none / median / sum per-cell normalisation | fig13 |
| `R/08_early_g1_exclusion.R` | does dropping post-mitotic G1-1 / G1-2 help? | fig14 |
| `R/09_g1_trends.R` | trend across G1 for every protein; dilution vs degradation (uses both normalisations) | fig15 |
| `R/10_marker_trace_atlas.R` | per-marker trace atlas (both normalisations) | `marker_trace_atlas.pdf` |
| `R/11_agreeing_markers.R` | markers that are quantified and behave as published, with the state they peak in | `agreeing_markers*.csv` |
| `R/12_brunner_pseudotime.R` | Brunner 2022 cells projected onto our FUCCI circle; normalisation-stable cyclic proteins | fig16-18, `fucci_cyclic_proteins.csv` |
| `R/15_postmitotic_normalisation.R` | post-mitotic carry-over proteins and H1-4 under both normalisations | fig24 |
| `R_ext/13_marker_overlap.R` | overlap and phase agreement between marker sets, on the paper-corrected table | fig19-23 |
| `R_ext/14_consensus_vs_measured.R` | the markers the resources agree on, crossed with their behaviour in our cells | `consensus_vs_measured.csv` |

Output folders: `results_sum/` (sum-normalised; the current analysis), `results/`
(unnormalised; also holds fig13/fig14), `results_extended/` (marker table only, no
measured data).

## Things that are easy to get wrong

- **The six FUCCI states are a circle, not a line** (G1-1 -> G1-2 -> G1-3 -> G1-4 ->
  S-trans -> S&G2 -> back to G1-1). G1-1 cells are freshly post-mitotic, so mitotic
  proteins are legitimately high at both ends. All phase scoring is circular.
- **Angle vs direction.** The peak angle is only meaningful for a peaked profile; for
  monotone profiles use a rank correlation with an expected sign. Always report an
  effect size next to a significance test.
- **Cell size is the dominant confound.** `Log10.Abundance` is unnormalised. Sum
  normalisation removes the size trend but makes sub-linear scalers (CANX, LETM1, CKB)
  look like G1 markers; both runs are kept for that reason.
- **Marker-table versions differ.** `R/01-12` use the table as compiled; `R_ext/13`
  applies `data/marker_extensions.csv` (paper-verified additions and phase corrections;
  the xlsx is never modified). Marker counts therefore differ between the two families.
- **Brunner 2022**: batch is confounded with treatment group; do not add a per-cell
  normalisation to its already cross-run-normalised matrix.
- **The FUCCI reporters** are in the data as `RFP_CDT1` and `GFP_GMNN` and are the
  positive controls for any new cell-cycle analysis.

## Requirements

R (tidyverse: dplyr, tidyr, purrr, stringr, tibble, forcats, readr, ggplot2, scales),
`readxl`, `arrow`, `ggrepel`, `cowplot`, `org.Hs.eg.db` (+ `S4Vectors`).
`library(org.Hs.eg.db)` must be loaded before dplyr's `select` / `rename` / `count` /
`first` are re-bound (done in the scripts). Plots are composed with **cowplot**
(patchwork 1.1.2 is incompatible with ggplot2 3.5.2). PDFs carrying phase strings use
`cairo_pdf()`, because the strings contain arrows the base PDF device cannot encode on
Windows. Tested versions: TODO (`sessionInfo()`).

## Use of AI tools

The literature marker lists were first compiled with ChatGPT; Claude re-checked the
sources against the primary papers and assisted with code and writing. Lists from
supplementary-only sources (Ly, Leduc, Herr) remain unverified.

## Contact / licence

TODO: contact, licence.

## Marker tables behind Figure 2a (`tables/`)

- `TableS_panel_a_all_markers.csv` - all 153 marker entries of the three independent proteomic sets in panel a
  (Kelly 73, Brunner + Aviner pooled 56, Lane 24), with the paper-corrected phase.
- `TableS_panel_a_19_shared_markers.tsv` - the 19 markers found in at least two of those sets: gene, sets, corrected
  phase per set, and the label as originally compiled/published per set. (`.csv` = same markers with agreement and
  severity columns.)
- `export_marker_tables.R` regenerates them (run from this folder: `Rscript tables/export_marker_tables.R`).
