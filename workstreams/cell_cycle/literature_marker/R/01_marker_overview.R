# ---------------------------------------------------------------------------
# 01_marker_overview.R
# Overview of the curated cell-cycle marker table:
#   - what marker sets are in there
#   - which markers are unique to one set vs. shared across sets
#   - which markers are annotated in a *distinct direction* (different phase)
#     compared to the other sets that also contain them
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(readxl)
  library(dplyr)
  library(tidyr)
  library(stringr)
  library(purrr)
  library(tibble)
  library(ggplot2)
})

# 03 attaches org.Hs.eg.db in the same session; AnnotationDbi/S4Vectors then mask
# these dplyr verbs for good, so bind them explicitly here too.
select <- dplyr::select
rename <- dplyr::rename
count  <- dplyr::count

source("R/config.R")

# integrated marker table: proteomics resources from the trusted proteomics
# workbook, RNA resources from the condensed table. Defines markers_all,
# resource_meta, phase_levels, harmonise_phase(), circ_dist().
source("R/00_marker_table.R")

dataset_level <- resource_meta

markers <- markers_all |> mutate(set_label = Marker_set)

# --- 1. the sets themselves -------------------------------------------------
set_summary <- markers |>
  group_by(Resource_ID, Marker_set, Modality, Assay_level) |>
  summarise(
    n_markers   = n_distinct(Marker),
    phases      = paste(sort(unique(as.character(phase))), collapse = ", "),
    directions  = paste(sort(unique(Expected_direction)), collapse = "; "),
    .groups = "drop"
  ) |>
  arrange(Modality, Resource_ID, Marker_set)

# --- 2. uniqueness ----------------------------------------------------------
marker_membership <- markers |>
  distinct(Marker, Resource_ID, Marker_set, Modality, phase)

marker_sharing <- marker_membership |>
  group_by(Marker) |>
  summarise(
    n_sets      = n_distinct(Marker_set),
    n_resources = n_distinct(Resource_ID),
    modalities  = paste(sort(unique(Modality)), collapse = "+"),
    sets        = paste(sort(unique(Marker_set)), collapse = " | "),
    phases      = paste(sort(unique(as.character(phase))), collapse = " | "),
    .groups = "drop"
  ) |>
  mutate(sharing = if_else(n_sets == 1, "unique to one set", "shared"))

# markers that only ever occur in a single set (per set)
unique_per_set <- marker_membership |>
  left_join(select(marker_sharing, Marker, n_sets), by = "Marker") |>
  group_by(Resource_ID, Marker_set) |>
  summarise(
    n_markers  = n_distinct(Marker),
    n_unique   = n_distinct(Marker[n_sets == 1]),
    frac_unique = n_unique / n_markers,
    .groups = "drop"
  ) |>
  arrange(desc(frac_unique))

# pairwise overlap between sets (Jaccard)
set_pairs <- marker_membership |>
  distinct(Marker, Marker_set) |>
  { \(d) inner_join(d, d, by = "Marker", suffix = c("_a", "_b")) }() |>
  count(Marker_set_a, Marker_set_b, name = "n_shared")

set_sizes <- marker_membership |>
  count(Marker_set, name = "n") |>
  deframe()

set_overlap <- set_pairs |>
  mutate(
    jaccard = n_shared / (set_sizes[Marker_set_a] + set_sizes[Marker_set_b] - n_shared)
  )

# --- 3. direction / phase concordance --------------------------------------
# circ_dist() (circular distance on the 6-position circle) comes from 00.
phase_calls <- markers |>
  filter(has_phase) |>
  distinct(Marker, Marker_set, Modality, phase, phase_pos)

discordance <- phase_calls |>
  group_by(Marker) |>
  filter(n_distinct(Marker_set) >= 2) |>
  summarise(
    n_sets_with_phase = n_distinct(Marker_set),
    n_distinct_phases = n_distinct(phase),
    max_shift = {
      p <- unique(phase_pos)
      if (length(p) < 2) 0L else max(outer(p, p, circ_dist))
    },
    calls = paste(sort(unique(paste0(as.character(phase), " [", Marker_set, "]"))),
                  collapse = " ; "),
    phases = paste(sort(unique(as.character(phase))), collapse = " / "),
    modalities = paste(sort(unique(Modality)), collapse = "+"),
    .groups = "drop"
  ) |>
  arrange(desc(max_shift), desc(n_sets_with_phase), Marker)

# how far apart, in words
discordance <- discordance |>
  mutate(conflict = case_when(
    max_shift == 0 ~ "concordant",
    max_shift == 1 ~ "adjacent phase (soft)",
    max_shift == 2 ~ "two phases apart",
    max_shift == 3 ~ "opposite side of the cycle"
  ))

# markers a *single* set places somewhere no other set does
odd_one_out <- phase_calls |>
  group_by(Marker) |>
  filter(n_distinct(Marker_set) >= 3, n_distinct(phase) > 1) |>
  mutate(n_sets_total = n_distinct(Marker_set)) |>
  group_by(Marker, phase) |>
  mutate(n_sets_this_phase = n_distinct(Marker_set)) |>
  ungroup() |>
  filter(n_sets_this_phase == 1) |>
  left_join(select(discordance, Marker, max_shift, phases, calls), by = "Marker") |>
  filter(max_shift >= 2) |>
  arrange(desc(max_shift), Marker) |>
  select(Marker, dissenting_set = Marker_set, dissenting_phase = phase,
         n_sets_total, max_shift, consensus_phases = phases, calls)

# protein- vs RNA-derived phase call for the same marker
protein_vs_rna <- phase_calls |>
  group_by(Marker, Modality) |>
  summarise(pos = list(unique(phase_pos)),
            ph  = paste(sort(unique(as.character(phase))), collapse = "/"),
            .groups = "drop") |>
  pivot_wider(names_from = Modality, values_from = c(pos, ph)) |>
  filter(!map_lgl(pos_Protein, is.null), !map_lgl(pos_RNA, is.null)) |>
  mutate(shift = map2_int(pos_Protein, pos_RNA, \(a, b) max(outer(a, b, circ_dist)))) |>
  select(Marker, protein_phase = ph_Protein, rna_phase = ph_RNA, shift) |>
  arrange(desc(shift), Marker)

# --- write out --------------------------------------------------------------
walk2(
  list(set_summary, unique_per_set, marker_sharing, discordance, odd_one_out,
       protein_vs_rna, dataset_level),
  c("marker_set_summary", "marker_uniqueness_per_set", "marker_sharing",
    "marker_phase_discordance", "marker_odd_one_out", "marker_protein_vs_rna",
    "marker_resources_without_rows"),
  \(d, nm) readr::write_csv(d, res_path(paste0(nm, ".csv")))
)

message("done: ", nrow(markers), " marker rows, ",
        n_distinct(markers$Marker), " unique markers")
