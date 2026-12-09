# ---------------------------------------------------------------------------
# config.R — the two things a pipeline run varies
#
#   .cfg_cell_norm : "none" | "median" | "sum"  — per-cell normalisation
#   .cfg_results   : output directory
#
# A driver script sets these in the global env before sourcing the pipeline
# (see run_all.R). Sourced on their own, the scripts fall back to the
# original behaviour: no per-cell normalisation, writing to results/.
#
# Everything downstream must use res_path() / fig_path() rather than a literal
# "results/..." so that a run cannot overwrite another run's output.
# ---------------------------------------------------------------------------

CELL_NORM <- if (exists(".cfg_cell_norm")) get(".cfg_cell_norm") else "none"
RESULTS   <- if (exists(".cfg_results"))   get(".cfg_results")   else "results"
FIGURES   <- file.path(RESULTS, "figures")

res_path <- function(...) file.path(RESULTS, ...)
fig_path <- function(...) file.path(FIGURES, ...)

dir.create(FIGURES, recursive = TRUE, showWarnings = FALSE)
