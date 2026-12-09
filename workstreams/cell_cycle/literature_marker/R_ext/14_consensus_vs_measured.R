# ---------------------------------------------------------------------------
# R_ext/14_consensus_vs_measured.R
#
# The intersection of the two halves of this project: markers the published
# proteomics resources AGREE on (fig19/fig20, this folder) crossed with how
# those markers actually BEHAVE in our FUCCI cells (R/11, results_sum/).
#
# Answers "which published consensus markers also pop up correctly in our
# data?" in one table -> results_extended/consensus_vs_measured.csv
#
# Note the cross-dependency: the measured half comes from
# results_sum/marker_agreement_detail.csv, i.e. the sum-normalised run of
# R/11_agreeing_markers.R. If that file is absent this script skips rather than
# failing the driver - run R/11 under .cfg_results = "results_sum" first.
#
# Status categories, in order of decreasing usefulness:
#   REPRODUCES      measured, real amplitude, peaks where published, and the
#                   direction on the G1-1-trimmed axis agrees too
#   peaks right ... the angle is right but the trimmed-axis direction contradicts
#   moves differently
#   flat            measured but no usable amplitude (effect < 0.25 or FDR >= 0.05)
#   not testable    fails the >=30 cells in all 6 states bar
# ---------------------------------------------------------------------------

source("R/config.R")
suppressPackageStartupMessages({library(dplyr); library(readr)})

DETAIL <- "results_sum/marker_agreement_detail.csv"
SCOPES <- c(fig20 = res_path("fig20_set_overlap.csv"),
            fig19 = res_path("fig19_set_overlap.csv"))

if (!file.exists(DETAIL)) {
  message("!! ", DETAIL, " not found - skipping 14. Run R/11 into results_sum/ first.")
} else {

  # --- the literature half: markers every claiming resource phases the same --
  cons <- purrr::imap(SCOPES, function(p, tag) {
    read_csv(p, show_col_types = FALSE, progress = FALSE) |>
      filter(severity == "same phase") |>
      transmute(gene, consensus_phase = phases, n_resources = n_sets,
                resources, scope = tag)
  }) |> bind_rows()

  # fig19 is the superset, so keep the widest scope per gene and record whether
  # it also survives the stricter independent-resources view
  consensus <- cons |>
    group_by(gene) |>
    summarise(consensus_phase = consensus_phase[which.max(n_resources)],
              n_resources = max(n_resources),
              resources = resources[which.max(n_resources)],
              in_fig20_core = any(scope == "fig20"), .groups = "drop")

  # --- the measured half -----------------------------------------------------
  det <- read_csv(DETAIL, show_col_types = FALSE, progress = FALSE)

  one <- function(ds, nrm) {
    det |> filter(dataset == ds, cell_norm == nrm) |>
      group_by(gene) |>
      summarise(n_cells = suppressWarnings(max(n_cells, na.rm = TRUE)),
                measured = any(measured),
                peaks_right = any(peaks_right),
                dir_ok = any(coalesce(dir_ok, FALSE)),
                agrees = any(agrees_strict),
                peak_state = paste(sort(unique(peak_state)), collapse = "/"),
                effect = suppressWarnings(max(effect, na.rm = TRUE)),
                rho_trunc = suppressWarnings(max(rho_trunc, na.rm = TRUE)),
                .groups = "drop")
  }
  sc_sum  <- one("scSiS (ultra1+ultra2)", "sum")
  sc_none <- one("scSiS (ultra1+ultra2)", "none") |> transmute(gene, agrees_unnorm = agrees)
  lf_sum  <- one("labelFree (ultra2)", "sum")     |> transmute(gene, agrees_labelFree = agrees)

  out <- consensus |>
    left_join(sc_sum, by = "gene") |>
    left_join(sc_none, by = "gene") |>
    left_join(lf_sum, by = "gene") |>
    mutate(
      status = case_when(
        is.na(n_cells)             ~ "not testable",
        !measured                  ~ "flat (no usable amplitude)",
        agrees                     ~ "REPRODUCES",
        peaks_right                ~ "peaks right, direction contradicts",
        TRUE                       ~ "moves differently than published"),
      # G1-1 is freshly post-mitotic, so a G2/M marker peaking there is correct
      # on the circle - it is reporting time SINCE mitosis rather than approach
      # to it. Worth separating for anyone building a classifier.
      peak_reading = case_when(
        is.na(n_cells)             ~ NA_character_,
        peak_state == "G1-1"       ~ "post-mitotic carry-over (time since mitosis)",
        peak_state == "S&G2"       ~ "accumulates into S&G2 (approach to mitosis)",
        grepl("^G1-[234]$", peak_state) ~ "mid/late G1",
        peak_state == "S-trans"    ~ "G1/S transition",
        TRUE                       ~ peak_state),
      across(c(effect, rho_trunc), \(x) ifelse(is.finite(x), round(x, 2), NA_real_))) |>
    arrange(factor(status, levels = c("REPRODUCES", "peaks right, direction contradicts",
                                      "moves differently than published",
                                      "flat (no usable amplitude)", "not testable")),
            desc(effect), gene)

  write_csv(out, res_path("consensus_vs_measured.csv"))

  message("14 done: consensus_vs_measured.csv - ", nrow(out),
          " consensus markers, ", sum(out$status == "REPRODUCES"), " reproduce in scSiS")
  print(out |> select(gene, consensus_phase, n_resources, in_fig20_core, status,
                      peak_state, effect) |> as.data.frame(), right = FALSE)
  cat("\n"); print(out |> count(status) |> as.data.frame())
  cat("\nby consensus phase:\n")
  print(out |> count(consensus_phase, reproduces = status == "REPRODUCES") |> as.data.frame())
}
