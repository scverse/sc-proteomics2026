# ---------------------------------------------------------------------------
# run_all.R  -  one driver for the whole cell-cycle marker benchmark
#
# Run from the PROJECT ROOT (the folder that contains R/, R_ext/ and data/):
#
#     source("run_all.R")                        # everything (sum, none, ext)
#
#     options(hackathon.no_autorun = TRUE)       # or: load the functions only,
#     source("run_all.R")
#     run_pipeline("ext")                        # e.g. just the marker-overlap family
#
# The scripts in R/ and R_ext/ are shared, never forked. What changes between
# runs is only R/config.R's two knobs, set here before each group:
#
#   .cfg_cell_norm : "none" | "median" | "sum"   per-cell normalisation
#   .cfg_results   : output directory            (so runs cannot overwrite each other)
#
# Three groups, three output folders:
#
#   "sum"  -> results_sum/       sum-normalised run (the CURRENT / default analysis)
#             R/01-06 (marker overview, behaviour in FUCCI cells, Brunner scoring,
#             all sets), then 09 (G1 trends), 10 (marker trace atlas), 11 (agreeing
#             markers), 12 (Brunner pseudotime), 15 (post-mitotic proteins).
#             09, 10, 11, 12 and 15 use BOTH normalisations internally by design.
#
#   "none" -> results/           unnormalised run. R/01-06 again, plus 07
#             (normalisation comparison) and 08 (early-G1 exclusion). 07 and 08
#             sweep the normalisation settings internally, so they are never run
#             "under" a setting; they are kept with the unnormalised run.
#
#   "ext"  -> results_extended/  marker sets against each other (marker table
#             only, no measured data, so no normalisation): R_ext/13 (overlap,
#             fig19-23) and R_ext/14 (consensus vs. measured). 14 needs
#             results_sum/marker_agreement_detail.csv from R/11, so "sum" must
#             have been run first; 14 skips itself with a message otherwise.
#
# Inputs (NOT in the repository - see README.md and data/README.md):
#   data/proteomics_cell_cycle_markers_trusted.xlsx
#   data/cell_cycle_markers_condensed_with_behavior.xlsx
#   data/Protein_scSiS_ultra1+ultra2_Filtered.parquet
#   data/Protein_labelFree_Filtered.parquet
#   data/Brunner_2022/...            (only R/12)
#   data/marker_extensions.csv       (in the repository)
#
# Note on the shared global environment: 01->02 and 03->04 pass objects to each
# other through the global environment, so objects are NOT cleared between the
# scripts of one group. Clear them yourself (rm(list = ls()); gc()) before a clean
# full re-run.
# ---------------------------------------------------------------------------

stopifnot("run from the project root (R/config.R not found)" = file.exists("R/config.R"))

# ---- definition of the three groups ----------------------------------------
PIPELINE <- list(
  sum = list(
    norm = "sum", results = "results_sum",
    steps = c("R/01_marker_overview.R",           # marker table overview            -> csv
              "R/02_marker_overview_plots.R",     # fig1-4, fig3b
              "R/03_marker_behaviour_in_data.R",  # per-marker behaviour             -> csv
              "R/04_marker_behaviour_plots.R",    # fig5-9
              "R/05_brunner_score_genes.R",       # fig10  Brunner's own scoring
              "R/06_score_all_sets.R",            # fig11-12  scoring for every set
              "R/09_g1_trends.R",                 # fig15  dilution vs degradation
              "R/10_marker_trace_atlas.R",        # marker_trace_atlas.pdf
              "R/11_agreeing_markers.R",          # agreeing_markers*.csv
              "R/12_brunner_pseudotime.R",        # fig16-18  needs data/Brunner_2022
              "R/15_postmitotic_normalisation.R") # fig24
  ),
  none = list(
    norm = "none", results = "results",
    steps = c("R/01_marker_overview.R",
              "R/02_marker_overview_plots.R",
              "R/03_marker_behaviour_in_data.R",
              "R/04_marker_behaviour_plots.R",
              "R/05_brunner_score_genes.R",
              "R/06_score_all_sets.R",
              "R/07_normalisation_comparison.R",  # fig13  none / median / sum
              "R/08_early_g1_exclusion.R")        # fig14  drop G1-1 / G1-2
  ),
  ext = list(
    norm = NULL, results = "results_extended",
    steps = c("R_ext/13_marker_overlap.R",        # fig19-23
              "R_ext/14_consensus_vs_measured.R") # consensus_vs_measured.csv
  )
)

# ---- input check ------------------------------------------------------------
required <- c("data/proteomics_cell_cycle_markers_trusted.xlsx",
              "data/cell_cycle_markers_condensed_with_behavior.xlsx",
              "data/marker_extensions.csv")
measured <- c("data/Protein_scSiS_ultra1+ultra2_Filtered.parquet",
              "data/Protein_labelFree_Filtered.parquet")
brunner  <- "data/Brunner_2022/20210919_DIANN_SingleCellOutput.pg_matrix_cellcyclepred.tsv"

check_inputs <- function(groups) {
  need <- required
  if (any(c("sum", "none") %in% groups)) need <- c(need, measured)
  miss <- need[!file.exists(need)]
  if (length(miss)) stop("missing input file(s):\n  ", paste(miss, collapse = "\n  "),
                         "\nSee data/README.md.", call. = FALSE)
}

# ---- runner ------------------------------------------------------------------
run_group <- function(g) {
  cfg <- PIPELINE[[g]]
  if (!is.null(cfg$norm)) assign(".cfg_cell_norm", cfg$norm, envir = globalenv())
  assign(".cfg_results", cfg$results, envir = globalenv())
  # always clear the overrides afterwards, or a later plain source("R/0x_...")
  # in the same session would silently keep writing into this group's folder
  on.exit({
    for (v in c(".cfg_cell_norm", ".cfg_results"))
      if (exists(v, envir = globalenv())) rm(list = v, envir = globalenv())
  }, add = TRUE)

  for (s in cfg$steps) {
    if (s == "R/12_brunner_pseudotime.R" && !file.exists(brunner)) {
      message("!! skipping ", s, ": data/Brunner_2022/ not found"); next
    }
    message("\n=========== [", g, "] ", s,
            if (!is.null(cfg$norm)) paste0("  (cell_norm = ", cfg$norm, ")"), " ===========")
    t <- system.time(source(s))
    message(sprintf("  %.1f s", t[["elapsed"]]))
  }
  message("\n[", g, "] done. Outputs in ", cfg$results, "/ and ", cfg$results, "/figures/")
}

run_pipeline <- function(groups = c("sum", "none", "ext")) {
  groups <- match.arg(groups, names(PIPELINE), several.ok = TRUE)
  check_inputs(groups)
  for (g in groups) run_group(g)
  invisible(groups)
}

# Running source("run_all.R") executes everything. To only load the functions
# (and then call run_pipeline("ext") etc. yourself), set
# options(hackathon.no_autorun = TRUE) first.
if (!isTRUE(getOption("hackathon.no_autorun"))) run_pipeline()
