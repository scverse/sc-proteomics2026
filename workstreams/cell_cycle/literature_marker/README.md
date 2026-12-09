# Cell-cycle marker benchmark (WP2, sc-proteomics2026 hackathon)

R pipeline that benchmarks published cell-cycle marker sets against FUCCI-sorted
single-cell proteomes (DIA-NN), and compares the marker sets with each other.

Two questions:

1. How redundant or contradictory are published marker sets (14 sets, 7 protein / 7 RNA)? Note, that for the Preprint we focused on the protein sets only.
2. Do the proteomics-native sets behave as published in our measured single-cell data? The corresponding scripts have not been checked after the hackathon and results were not published in the preprint.

> **Data are not included.** Download them from the corresponding publications; see `data/README.md` for the file names the scripts expect.


## Marker tables behind Figure 2a (`tables/`)

- `TableS_panel_a_all_markers.csv` - all 153 marker entries of the three independent proteomic sets in panel a
  (Kelly 73, Brunner + Aviner pooled 56, Lane 24), with the paper-corrected phase.
- `TableS_panel_a_19_shared_markers.tsv` - the 19 markers found in at least two of those sets: gene, sets, corrected
  phase per set, and the label as originally compiled/published per set. (`.csv` = same markers with agreement and
  severity columns.)
- `export_marker_tables.R` regenerates them (run from this folder: `Rscript tables/export_marker_tables.R`).
