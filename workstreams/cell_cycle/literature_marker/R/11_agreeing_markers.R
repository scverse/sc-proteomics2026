# ---------------------------------------------------------------------------
# 11_agreeing_markers.R
# The usable list: published protein markers that ARE quantified in our data
# AND do in our data what their paper says, with the state they peak in.
#
# A marker has to clear three gates, per dataset:
#   1. measured   - >= 30 cells, all 6 states present (same bar as 03)
#   2. real       - KW FDR < 0.05 AND effect >= 0.25, where effect is
#                   (range of state medians) / (mean within-state SD). With 365
#                   cells the KW test alone calls tiny ripples significant.
#   3. in the right place - the resultant-vector angle of the profile sits
#                   within 60 deg (= one state) of the published phase's angle.
#                   Circular, so a G2/M marker peaking at G1-1 still passes -
#                   G1-1 cells are freshly post-mitotic.
#
# Run under BOTH normalisations. A marker that only agrees under one of them is
# reported but flagged: the sum/none split is exactly where the cell-size
# confound lives (see REPORT.md 4 and 09_g1_trends.R).
#
# Reading the peak state (biology of the sort order, not of the assay):
#   G1-1    freshly post-mitotic -> a peak here is M/G1 carry-over
#   G1-2/3  mid G1
#   G1-4    late G1, but this bin may also hold cells leaving into G0
#   S-trans the G1/S transition
#   S&G2    likely G2 rather than S, so an "S" marker peaking here confirms G2
# ---------------------------------------------------------------------------

source("R/lib_score_genes.R")
source("R/00_marker_table.R")
source("R/config.R")

MIN_CELLS  <- 30
MIN_EFFECT <- 0.25          # same amplitude gate as 08
MAX_OFFSET <- 60            # one state on the circle

NORMS <- c("sum", "none")

prot <- markers_all |>
  filter(Modality == "Protein", !is.na(phase)) |>
  transmute(set = paste0(Marker_set, " (", Resource_ID, ")"),
            Resource_ID, Trust_level, Marker,
            source_phase = Source_phase_or_state,
            expected = as.character(phase),
            gene = canonical_symbol(Marker)) |>
  distinct() |>
  mutate(expected_angle = unname(expected_angle_of[expected]))

# --- per-marker behaviour, one dataset x one normalisation ------------------
behaviour_one <- function(path, dname, nrm) {
  d <- read_parquet(path) |>
    select(Run, Machine, CC.Status, Protein.Group, Genes, Log10.Abundance) |>
    filter(is.finite(Log10.Abundance))

  if (nrm != "none") {
    d <- d |> group_by(Run) |>
      mutate(Log10.Abundance = Log10.Abundance -
               if (nrm == "median") median(Log10.Abundance, na.rm = TRUE)
               else log10(sum(10^Log10.Abundance, na.rm = TRUE))) |>
      ungroup()
  }

  d |>
    group_by(Machine, Protein.Group) |>
    mutate(z = (Log10.Abundance - mean(Log10.Abundance, na.rm = TRUE)) /
                sd(Log10.Abundance, na.rm = TRUE)) |>
    ungroup() |>
    filter(is.finite(z)) |>
    separate_longer_delim(Genes, delim = ";") |>
    mutate(gene = canonical_symbol(trimws(Genes))) |>
    filter(gene %in% prot$gene) |>
    mutate(CC.Status = factor(CC.Status, levels = cc_levels)) |>
    group_by(gene) |>
    filter(n() >= MIN_CELLS, n_distinct(CC.Status) == length(cc_levels)) |>
    summarise(
      n_cells   = n(),
      p_kw      = kruskal.test(z, CC.Status)$p.value,
      med       = list(tapply(z, CC.Status, median)[cc_levels]),
      within_sd = mean(tapply(z, CC.Status, sd), na.rm = TRUE),
      rho_order = cor(z, as.integer(CC.Status), method = "spearman"),
      # direction on the axis with the post-mitotic bin removed. G1-1 cells are
      # freshly divided, so on the full circle a mitotic protein FALLS at the
      # start and the sign is meaningless; drop G1-1 and the axis is an arc on
      # which the published phase implies a sign (same test as 08).
      rho_trunc = cor(z[CC.Status != "G1-1"],
                      as.integer(CC.Status)[CC.Status != "G1-1"],
                      method = "spearman"),
      .groups = "drop") |>
    mutate(
      peak_state = map_chr(med, \(m) cc_levels[which.max(m)]),
      amplitude  = map_dbl(med, \(m) diff(range(m))),
      effect     = amplitude / within_sd,
      obs_angle  = map_dbl(med, \(m) preferred_phase(m)[["angle"]]),
      dataset = dname, cell_norm = nrm) |>
    select(-med)
}

beh <- imap(datasets, function(path, dname) {
  map(NORMS, \(n) behaviour_one(path, dname, n)) |> bind_rows()
}) |> bind_rows() |>
  group_by(dataset, cell_norm) |>
  mutate(fdr_kw = p.adjust(p_kw, "BH")) |>
  ungroup()

# --- does each marker do what its paper says? -------------------------------
# sign the published phase implies once G1-1 is cut off the axis; M/G1 is
# ambiguous there by construction and is not direction-tested
dir_sign <- c(G1 = -1, `G1/S` = 1, S = 1, G2 = 1, `G2/M` = 1, `M/G1` = NA)

scored <- prot |>
  inner_join(beh, by = "gene", relationship = "many-to-many") |>
  mutate(angle_offset = circ_diff(obs_angle, expected_angle),
         measured = fdr_kw < 0.05 & effect >= MIN_EFFECT,
         peaks_right = !is.na(angle_offset) & angle_offset <= MAX_OFFSET,
         # the two tests disagree exactly where the angle is unstable, which is
         # why both are kept - see the "angle vs direction" note in CLAUDE.md
         dir_ok = (rho_trunc * unname(dir_sign[expected])) > 0,
         agrees = measured & peaks_right,
         agrees_strict = agrees & coalesce(dir_ok, TRUE))

readr::write_csv(scored, res_path("marker_agreement_detail.csv"))

ds1 <- names(datasets)[1]; ds2 <- names(datasets)[2]

wide <- scored |>
  select(set, Resource_ID, Trust_level, Marker, gene, source_phase, expected,
         dataset, cell_norm, agrees) |>
  pivot_wider(names_from = c(dataset, cell_norm), values_from = agrees,
              names_sep = " | ")

# the primary run is the default (sum); "none" is the robustness check
agree_col <- function(d, n) paste(d, n, sep = " | ")

# --- the list ---------------------------------------------------------------
prim <- scored |> filter(cell_norm == "sum", dataset == ds1)
alt  <- scored |> filter(cell_norm == "none", dataset == ds1)
lf   <- scored |> filter(cell_norm == "sum", dataset == ds2)

agreeing <- prim |>
  filter(agrees) |>
  select(set, Resource_ID, Trust_level, Marker, gene, source_phase, expected,
         peak_state, amplitude, effect, rho_order, rho_trunc, dir_ok,
         agrees_strict, angle_offset, n_cells) |>
  left_join(alt |> transmute(gene, set, agrees_unnormalised = agrees,
                             peak_state_unnormalised = peak_state),
            by = c("gene", "set")) |>
  left_join(lf |> transmute(gene, set, agrees_labelFree = agrees,
                            peak_state_labelFree = peak_state),
            by = c("gene", "set")) |>
  mutate(
    agrees_unnormalised = coalesce(agrees_unnormalised, FALSE),
    agrees_labelFree    = coalesce(agrees_labelFree, NA),   # NA = not testable
    robust = case_when(
      agrees_unnormalised & coalesce(agrees_labelFree, FALSE) ~
        "both normalisations, both datasets",
      agrees_unnormalised ~ "both normalisations, scSiS only",
      coalesce(agrees_labelFree, FALSE) ~ "sum only, both datasets",
      TRUE ~ "sum + scSiS only"),
    # what the peak state means once the sort order is read biologically
    peak_reading = case_when(
      peak_state == "G1-1"    ~ "freshly post-mitotic (M/G1 carry-over)",
      peak_state %in% c("G1-2", "G1-3") ~ "mid G1",
      peak_state == "G1-4"    ~ "late G1 - may include cells entering G0",
      peak_state == "S-trans" ~ "G1/S transition",
      peak_state == "S&G2"    ~ "S&G2 bin - likely G2 rather than S"),
    # A: peaks where published, moves the published way, survives both
    #    normalisations -> use it
    # B: peaks and moves right, but only under sum
    # C: peaks in the right place but the trimmed-axis direction contradicts the
    #    paper - the profile is peaked, not monotone; check the panel by eye
    evidence = case_when(
      !agrees_strict ~ "C - peaks right, direction contradicts",
      agrees_unnormalised ~ "A - agrees under both normalisations",
      TRUE ~ "B - agrees under sum only"),
    caveat = case_when(
      expected == "S" & peak_state == "S&G2" ~
        "published S, but this bin is probably G2 only - S and G2 cannot be separated here",
      expected == "G1" & peak_state == "G1-1" ~
        "published G1, but peaks in the post-mitotic bin - reads as M/G1, not G1 proper",
      peak_state == "G1-4" ~
        "peaks in the bin that may also hold cells entering G0 - could be quiescence, not late G1",
      expected %in% c("G2/M", "M/G1") & peak_state == "G1-1" ~
        "passes on the circle: highest in freshly post-mitotic cells, i.e. undegraded mitotic protein",
      expected == "G2/M" & peak_state == "S&G2" ~
        "accumulates into the S&G2 bin (probably G2) rather than persisting past division",
      TRUE ~ "")) |>
  arrange(factor(expected, levels = names(expected_angle_of)),
          desc(effect))

readr::write_csv(agreeing, res_path("agreeing_markers.csv"))

# one row per gene, listing every set that claims it
by_gene <- agreeing |>
  group_by(gene, expected, peak_state, peak_reading) |>
  summarise(sets = paste(sort(unique(Resource_ID)), collapse = ", "),
            n_sets = n_distinct(set),
            effect = max(effect), rho_trunc = first(rho_trunc),
            evidence = first(evidence), robust = first(robust),
            caveat = first(caveat), .groups = "drop") |>
  arrange(evidence, factor(expected, levels = names(expected_angle_of)),
          desc(effect))

readr::write_csv(by_gene, res_path("agreeing_markers_by_gene.csv"))

message("11 done: ", nrow(agreeing), " agreeing marker/list pairs, ",
        nrow(by_gene), " unique genes")
print(as.data.frame(by_gene |> count(expected, name = "genes")))
print(as.data.frame(by_gene |> count(peak_state, name = "genes")))
