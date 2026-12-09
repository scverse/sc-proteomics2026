# data/

**The MS data are not included in this repository.** Download them from the corresponding publications.

| file | used by | what it is | source |
|---|---|---|---|
| `proteomics_cell_cycle_markers_trusted.xlsx` (sheet `Proteomics markers`, `Source quality`) | R/00 | integrated protein marker table, 7 resources | LLM-compiled, then re-read against the papers; Ly, Leduc and Herr lists remain unverified |
| `cell_cycle_markers_condensed_with_behavior.xlsx` (sheet `Marker list`) | R/00 | RNA marker resources only (Tirosh, Whitfield, peco) | above |
| `marker_extensions.csv` | R_ext/13 | markers and phase corrections read back out of the primary papers (PMCID, location and verbatim quote per row) |  |

- `marker_extensions.csv` is applied at run time in `R_ext/13_marker_overlap.R`
