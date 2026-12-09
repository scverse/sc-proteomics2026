# ---------------------------------------------------------------------------
# 00_marker_table.R
# Build the integrated marker table used by 01 (overview) and 03 (behaviour).
#
#   proteomics side : data/proteomics_cell_cycle_markers_trusted.xlsx
#                     ("Proteomics markers" sheet) - this file is authoritative
#                     for every protein-derived resource, including R01/R03.
#   RNA side        : data/cell_cycle_markers_condensed_with_behavior.xlsx
#                     ("Marker list" sheet), RNA resources only (R08/R09/R10).
#
# R01 (Brunner) and R03 (Kelly) are present in both files and are row-for-row
# identical (38 and 73 markers), so restricting them to the new list changes no
# membership - it only attaches the Trust_level / Trust_score columns.
#
# Sourcing this defines: markers_all, resource_meta, phase_levels,
# harmonise_phase(), circ_dist()
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(readxl); library(dplyr); library(tidyr); library(stringr)
  library(purrr); library(tibble)
})
select <- dplyr::select
rename <- dplyr::rename
count  <- dplyr::count

prot_xlsx <- "data/proteomics_cell_cycle_markers_trusted.xlsx"
rna_xlsx  <- "data/cell_cycle_markers_condensed_with_behavior.xlsx"

# --- short, stable set labels ----------------------------------------------
set_label_of <- function(rid, phase_state) {
  case_when(
    rid == "R01" ~ "Brunner SCP",
    rid == "R02" ~ "Aviner bulk HeLa",
    rid == "R03" ~ "Kelly PsP",
    rid == "R06" ~ "Ly NB4 elutriation",
    rid == "R13" ~ "Leduc nPOP",
    rid == "R14" ~ "Herr HeLa-FUCCI TMT",
    rid == "R15" ~ "Lane",
    rid == "R08" ~ "Tirosh / Seurat cc.genes",
    rid == "R10" ~ "peco top-101",
    rid == "R09" ~ paste0("Whitfield ", phase_state),
    TRUE         ~ rid
  )
}

# --- proteomics side --------------------------------------------------------
prot <- read_excel(prot_xlsx, sheet = "Proteomics markers") |>
  transmute(
    Marker,
    Resource_ID,
    Publication           = `Publication / resource`,
    Marker_set            = set_label_of(Resource_ID, `Phase / state`),
    Modality              = "Protein",
    Assay_level           = Experimental_design,
    Source_phase_or_state = `Phase / state`,
    Expected_behavior,
    Expected_direction    = Direction,
    Set_completeness      = Completeness,
    Source_URL,
    Trust_level,
    Trust_score           = as.numeric(Trust_score),
    origin                = "proteomics_trusted"
  )

prot_quality <- read_excel(prot_xlsx, sheet = "Source quality") |>
  select(Resource_ID, Publication_quality = `Publication / resource`,
         Design, Trust_for_marker_portability, Why,
         What_was_included, What_was_not_included)

# --- RNA side (from the older condensed table) ------------------------------
rna_all <- read_excel(rna_xlsx, sheet = "Marker list")

rna <- rna_all |>
  filter(Row_type == "Marker", Modality == "RNA") |>
  transmute(
    Marker,
    Resource_ID,
    Publication           = `Publication / resource`,
    Marker_set            = set_label_of(Resource_ID, `Phase / state`),
    Modality,
    Assay_level           = Data_origin,
    Source_phase_or_state = `Phase / state`,
    Expected_behavior,
    Expected_direction    = str_extract(Expected_behavior, "^[^.]+"),
    Set_completeness      = Set_status,
    Source_URL,
    Trust_level           = NA_character_,
    Trust_score           = NA_real_,
    origin                = "condensed_rna"
  )

# resources registered but contributing no marker rows
resource_meta <- rna_all |>
  filter(Row_type == "Dataset-level") |>
  select(Resource_ID, `Publication / resource`, Modality, Data_origin,
         `Phase / state`, Set_status) |>
  full_join(prot_quality, by = "Resource_ID")

markers_all <- bind_rows(prot, rna)

# --- harmonise every phase string onto one 6-position cell-cycle circle ------
# order: G1 -> G1/S -> S -> G2 -> G2/M -> M/G1 -> (back to G1)
phase_levels <- c("G1", "G1/S", "S", "G2", "G2/M", "M/G1")

harmonise_phase <- function(x) {
  x_l <- str_to_lower(x)
  case_when(
    x_l == "g1"                                  ~ "G1",
    str_detect(x_l, "^interphase")               ~ "G1",   # incl. "Interphase / G0-G1 enriched"
    x_l == "g1/s"                                ~ "G1/S",
    str_detect(x_l, "^late g1")                  ~ "G1/S",
    str_detect(x_l, "^g1 (->|→) s")              ~ "G1/S",  # Lane R15
    x_l == "s"                                   ~ "S",
    str_detect(x_l, "^s phase")                  ~ "S",
    str_detect(x_l, "^early s")                  ~ "S",     # Aviner R02
    x_l == "g2"                                  ~ "G2",
    str_detect(x_l, "^late s")                   ~ "G2",    # incl. "late S / G2 peak"
    str_detect(x_l, "^g2-associated")            ~ "G2",    # Leduc R13
    str_detect(x_l, "^s ?(\\+|->|→) ?g2")        ~ "G2",    # Herr R14, midpoint of S..G2/M
    x_l == "g2/m"                                ~ "G2/M",
    x_l == "mitosis"                             ~ "G2/M",  # Aviner R02
    str_detect(x_l, "mitosis peak")              ~ "G2/M",
    str_detect(x_l, "^mitosis-associated")       ~ "G2/M",
    x_l == "m/g1"                                ~ "M/G1",
    str_detect(x_l, "^mitosis (->|→) g1")        ~ "M/G1",  # Aviner R02
    TRUE                                         ~ NA_character_   # continuous / cyclic
  )
}

markers_all <- markers_all |>
  mutate(
    phase     = factor(harmonise_phase(Source_phase_or_state), levels = phase_levels),
    phase_pos = as.integer(phase) - 1L,
    has_phase = !is.na(phase)
  )

# circular distance on the 6-position circle (max = 3 = opposite side)
circ_dist <- function(a, b) pmin(abs(a - b), 6L - abs(a - b))

# --- sanity: every phase string must be handled or knowingly NA -------------
unmapped <- markers_all |>
  filter(!has_phase) |>
  count(Resource_ID, Source_phase_or_state, name = "n")

if (nrow(unmapped)) {
  message("phase strings left unmapped (treated as continuous / cyclic):")
  print(as.data.frame(unmapped))
}

message(sprintf("integrated marker table: %d rows, %d unique markers, %d sets (%d protein / %d RNA)",
                nrow(markers_all), n_distinct(markers_all$Marker),
                n_distinct(markers_all$Marker_set),
                n_distinct(markers_all$Marker_set[markers_all$Modality == "Protein"]),
                n_distinct(markers_all$Marker_set[markers_all$Modality == "RNA"])))
