# ---------------------------------------------------------------------------
# 03_marker_behaviour_in_data.R
# Check every proteomics-native marker set (all resources in the trusted
# proteomics workbook: R01 Brunner, R02 Aviner, R03 Kelly, R06 Ly, R13 Leduc,
# R14 Herr, R15 Lane) in the two measured datasets:
#   - how many markers are actually quantified
#   - how they behave along the FUCCI cell-cycle axis
#
# Normalisation: z-score per protein group per machine (no per-cell normalisation).
#
# Datasets
#   scSiS : Protein_scSiS_ultra1+ultra2_Filtered.parquet  (SILAC, ultra1+ultra2)
#   LF    : Protein_labelFree_Filtered.parquet            (label free, ultra2)
# Cell-cycle states, in order:
#   G1-1 -> G1-2 -> G1-3 -> G1-4 -> S-trans -> S&G2
#   (confirmed by monotonically increasing cc_score_fucci and FSC-W)
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(org.Hs.eg.db)          # first: AnnotationDbi masks dplyr::select otherwise
  library(arrow); library(dplyr); library(tidyr); library(purrr)
  library(stringr); library(readxl); library(tibble)
})

# AnnotationDbi / S4Vectors (pulled in by org.Hs.eg.db) mask these dplyr verbs
select <- dplyr::select
rename <- dplyr::rename
count  <- dplyr::count

source("R/config.R")

# Per-cell normalisation applied BEFORE the per-protein z-score.
#   "none"   - the current choice (see the note in load_ds)
#   "median" - divide each cell by its own median detected intensity
#   "sum"    - divide each cell by its own total intensity (composition)
# 07 sets .cell_norm_override to compare the three; on its own 03 uses "none"
# and writes the canonical result files.
cell_norm <- if (exists(".cell_norm_override")) get(".cell_norm_override") else CELL_NORM
# 07 compares the settings inside ONE results dir, so its runs need a filename
# suffix. A normal run writes to its own dir (see config.R) and needs none.
out_suffix <- if (exists(".cell_norm_override") && cell_norm != "none")
  paste0("_", cell_norm) else ""

cc_levels <- c("G1-1", "G1-2", "G1-3", "G1-4", "S-trans", "S&G2")

# --- canonical gene symbols (resolve legacy / alias symbols both ways) -------
alias2eg <- as.list(org.Hs.egALIAS2EG)
eg2sym   <- unlist(as.list(org.Hs.egSYMBOL))

canonical_symbol <- function(x) {
  u <- unique(x)                              # resolve once per symbol, not per row
  hits <- alias2eg[u]
  res <- map2_chr(u, hits, \(orig, eg) {
    if (is.null(eg) || length(eg) == 0) return(orig)
    s <- unique(eg2sym[eg])
    if (length(s) == 1) s else orig           # ambiguous alias -> keep as given
  })
  unname(setNames(res, u)[x])
}

# --- markers ----------------------------------------------------------------
# integrated table from 00; keep the protein-derived resources only, since the
# RNA sets have no protein-level expectation to test here
source("R/00_marker_table.R")

markers <- markers_all |>
  filter(Modality == "Protein") |>
  transmute(
    marker_set = paste0(Marker_set, " (", Resource_ID, ")"),
    Resource_ID, Trust_level,
    Marker,
    source_phase = Source_phase_or_state,
    expected     = as.character(phase),        # harmonised in 00
    gene = canonical_symbol(Marker)
  ) |>
  distinct()

# set order: biggest first, so facets and legends read consistently everywhere
set_levels <- markers |> count(marker_set, sort = TRUE) |> pull(marker_set)
markers <- markers |> mutate(marker_set = factor(marker_set, levels = set_levels))

trust_levels <- c("High", "Medium-high", "Medium")

# expected position on the coarse axis the FUCCI data can actually resolve
# The six FUCCI states are a CIRCLE, not a line: G1-1 cells are freshly
# post-mitotic, so a mitotic protein is legitimately high in both S&G2 and G1-1.
# Everything below therefore works in degrees on that circle.
state_angle <- setNames(seq(0, 300, by = 60), cc_levels)   # G1-1 = 0 deg

# where on the measured circle each harmonised phase should peak. The measured
# axis resolves G1 finely and compresses S/G2/M into the last two states, so the
# late phases sit close together near S&G2 (300 deg) and wrap toward G1-1.
expected_angle_of <- c(G1 = 120, `G1/S` = 210, S = 270,
                       G2 = 300, `G2/M` = 320, `M/G1` = 350)

markers <- markers |>
  mutate(expected_angle = unname(expected_angle_of[expected]))

# --- data -------------------------------------------------------------------
load_ds <- function(path, name) {
  read_parquet(path) |>
    # Normalisation: z-score every protein group within each machine (one dataset
    # per call, so Machine == dataset x machine). Puts all proteins on a common
    # scale and removes the machine offset, and leaves the cells untouched.
    # NOTE: nothing corrects for per-cell loading/depth here, so a coherent
    # "everything rises together" trend is possible - rho_fscw below is the
    # diagnostic for that.
    # optional per-cell step first, on the linear scale (see cell_norm above)
    group_by(Run) |>
    mutate(Log10.Abundance = switch(
      cell_norm,
      none   = Log10.Abundance,
      median = Log10.Abundance - median(Log10.Abundance, na.rm = TRUE),
      sum    = Log10.Abundance - log10(sum(10^Log10.Abundance, na.rm = TRUE)))) |>
    ungroup() |>
    group_by(Machine, Protein.Group) |>
    mutate(z = (Log10.Abundance - mean(Log10.Abundance, na.rm = TRUE)) /
                sd(Log10.Abundance, na.rm = TRUE)) |>
    ungroup() |>
    filter(is.finite(z)) |>                                  # drops sd = 0 / n = 1
    mutate(gene_raw = Genes) |>
    separate_longer_delim(gene_raw, delim = ";") |>          # multi-gene groups
    mutate(gene = canonical_symbol(trimws(gene_raw)),
           dataset = name,
           CC.Status = factor(CC.Status, levels = cc_levels)) |>
    select(dataset, Run, Machine, CC.Status, cc_score_fucci, fsc_w = `FSC-W`,
           nProt, gene, z)
}

ds <- bind_rows(
  load_ds("data/Protein_scSiS_ultra1+ultra2_Filtered.parquet", "scSiS (ultra1+ultra2)"),
  load_ds("data/Protein_labelFree_Filtered.parquet",           "labelFree (ultra2)")
)

n_cells <- ds |> distinct(dataset, Run) |> count(dataset, name = "n_cells")

# --- 1. coverage ------------------------------------------------------------
detected <- ds |>
  distinct(dataset, gene) |>
  mutate(detected = TRUE)

coverage_markers <- markers |>
  distinct(marker_set, Resource_ID, Trust_level, Marker, gene, source_phase,
           expected, expected_angle) |>
  crossing(dataset = unique(ds$dataset)) |>
  left_join(detected, by = c("dataset", "gene")) |>
  mutate(detected = coalesce(detected, FALSE))

coverage_summary <- coverage_markers |>
  group_by(marker_set, Resource_ID, Trust_level, dataset) |>
  summarise(n_markers = n_distinct(Marker),
            n_detected = n_distinct(Marker[detected]),
            frac = n_detected / n_markers, .groups = "drop") |>
  arrange(marker_set, dataset)

# markers found in one dataset but not the other
coverage_wide <- coverage_markers |>
  select(marker_set, Resource_ID, Trust_level, Marker, source_phase, dataset,
         detected) |>
  pivot_wider(names_from = dataset, values_from = detected) |>
  rename(scSiS = `scSiS (ultra1+ultra2)`, labelFree = `labelFree (ultra2)`) |>
  mutate(status = case_when(scSiS & labelFree ~ "both",
                            scSiS             ~ "scSiS only",
                            labelFree         ~ "labelFree only",
                            TRUE              ~ "neither"))

# --- 2. behaviour along the cycle ------------------------------------------
marker_data <- ds |>
  inner_join(distinct(markers, marker_set, Resource_ID, Trust_level, Marker,
                      gene, source_phase, expected, expected_angle),
             by = "gene", relationship = "many-to-many")

# circular helpers, degrees
circ_diff <- function(a, b) { d <- abs((a - b) %% 360); pmin(d, 360 - d) }

# resultant vector of a 6-state profile -> preferred phase + how peaked it is
preferred_phase <- function(med) {
  w <- med - min(med)                       # non-negative weights
  if (sum(w) == 0) return(c(angle = NA_real_, conc = 0))
  th <- state_angle * pi / 180
  x <- sum(w * cos(th)); y <- sum(w * sin(th))
  c(angle = (atan2(y, x) * 180 / pi) %% 360,
    conc  = sqrt(x^2 + y^2) / sum(w))       # 0 = flat, 1 = one state only
}

behaviour <- marker_data |>
  group_by(dataset, marker_set, Resource_ID, Trust_level, Marker, gene,
           source_phase, expected, expected_angle) |>
  filter(n() >= 30, n_distinct(CC.Status) == length(cc_levels)) |>
  summarise(
    n_cells_obs = n(),
    rho_fucci   = cor(z, cc_score_fucci, method = "spearman"),
    rho_fscw    = cor(z, fsc_w,          method = "spearman"),
    p_kw        = kruskal.test(z, CC.Status)$p.value,
    med         = list(tapply(z, CC.Status, median)[cc_levels]),
    .groups = "drop"
  ) |>
  mutate(
    peak_state   = map_chr(med, \(m) cc_levels[which.max(m)]),
    trough_state = map_chr(med, \(m) cc_levels[which.min(m)]),
    amplitude    = map_dbl(med, \(m) diff(range(m))),
    obs_angle    = map_dbl(med, \(m) preferred_phase(m)[["angle"]]),
    concentration= map_dbl(med, \(m) preferred_phase(m)[["conc"]]),
    # shape of the profile across the circle
    shape = case_when(
      peak_state == "S&G2"   & trough_state %in% c("G1-2","G1-3","G1-4") ~ "rises into S/G2",
      peak_state == "G1-1"   & trough_state %in% c("G1-3","G1-4","S-trans") ~ "high post-mitotic (M/G1), decays through G1",
      peak_state %in% c("G1-2","G1-3","G1-4") & trough_state %in% c("S&G2","S-trans") ~ "high in G1, falls into S/G2",
      TRUE ~ "other"
    )
  ) |>
  group_by(dataset) |>
  mutate(fdr_kw = p.adjust(p_kw, "BH")) |>
  ungroup() |>
  mutate(
    angle_offset = circ_diff(obs_angle, expected_angle),
    call = case_when(
      fdr_kw >= 0.05        ~ "flat (no cycle signal)",
      is.na(angle_offset)   ~ "cycles (no expectation to test)",
      angle_offset <= 60    ~ "cycles as expected",
      angle_offset <= 120   ~ "cycles, shifted",
      TRUE                  ~ "cycles, opposite phase"
    )
  ) |>
  select(-med)

# per-state median profile of every detected marker (for plotting)
profiles <- marker_data |>
  group_by(dataset, marker_set, Marker, expected, CC.Status) |>
  summarise(med = median(z), n = n(), .groups = "drop") |>
  filter(n >= 5)

# --- 3. does the combined dataset behave the same on both machines? ---------
machine_check <- marker_data |>
  filter(dataset == "scSiS (ultra1+ultra2)") |>
  group_by(marker_set, Resource_ID, Trust_level, Marker, Machine) |>
  filter(n() >= 30) |>
  summarise(rho = cor(z, cc_score_fucci, method = "spearman"), .groups = "drop") |>
  pivot_wider(names_from = Machine, values_from = rho) |>
  filter(!is.na(ultra1), !is.na(ultra2)) |>
  mutate(delta = ultra2 - ultra1)

# --- write ------------------------------------------------------------------
walk2(
  list(coverage_summary, coverage_wide, behaviour, machine_check),
  c("proteomics_coverage_summary", "proteomics_coverage_per_marker",
    "proteomics_behaviour", "proteomics_machine_consistency"),
  \(d, nm) readr::write_csv(d, res_path(paste0(nm, out_suffix, ".csv")))
)

message("03 done (cell_norm = ", cell_norm, ")")
