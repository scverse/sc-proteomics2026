#Test on Brunner Dataset

# ============================================================
# VALIDATION DATASET 2 — BRUNNER 2022
# ============================================================

library(dplyr)
library(tidyr)
library(ggplot2)

# ------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------

brunner_pg <- read.delim(
  "20210919_DIANN_SingleCellOutput.pg_matrix.tsv",
  check.names = FALSE
)

brunner_meta <- read.csv(
  "brunner2022_sample_annotation.csv"
)

# Your signature from discovery dataset
signature <- read.csv(
  "signature.csv"
)


# ------------------------------------------------------------
# 2. Check external cell-cycle states
# ------------------------------------------------------------

table(
  brunner_meta$cell_cycle_state,
  useNA = "ifany"
)


# ------------------------------------------------------------
# 3. Check signature protein overlap
# ------------------------------------------------------------

sum(
  signature$Protein %in%
    brunner_pg$Protein.Group
)

nrow(signature)


# Which signature proteins are missing?
signature %>%
  dplyr::filter(
    !Protein %in% brunner_pg$Protein.Group
  ) %>%
  dplyr::select(
    Protein,
    Genes,
    Assigned_state
  )


# ------------------------------------------------------------
# 4. Convert protein matrix from wide -> long
# ------------------------------------------------------------

sample_cols <- names(brunner_pg)[
  6:ncol(brunner_pg)
]

brunner_long <- brunner_pg %>%
  
  # only keep our signature proteins
  dplyr::filter(
    Protein.Group %in% signature$Protein
  ) %>%
  
  dplyr::select(
    Protein.Group,
    Genes,
    dplyr::all_of(sample_cols)
  ) %>%
  
  tidyr::pivot_longer(
    cols = dplyr::all_of(sample_cols),
    names_to = "Raw_run",
    values_to = "Intensity"
  )


# ------------------------------------------------------------
# 5. Clean run names
#
# Matrix:
# D:\...\sample_name.d
#
# Annotation:
# sample_name
# ------------------------------------------------------------

brunner_long <- brunner_long %>%
  dplyr::mutate(
    
    run_name = sub(
      "^.*\\\\",
      "",
      Raw_run
    ),
    
    run_name = sub(
      "\\.d$",
      "",
      run_name
    )
  )


# Check matching
mean(
  brunner_long$run_name %in%
    brunner_meta$run_name
)


# ------------------------------------------------------------
# 6. Add cell-cycle annotation
# ------------------------------------------------------------

brunner_long <- brunner_long %>%
  dplyr::left_join(
    brunner_meta,
    by = "run_name"
  )


table(
  brunner_long$cell_cycle_state,
  useNA = "ifany"
)


# ------------------------------------------------------------
# 7. Log-transform intensities
# ------------------------------------------------------------

brunner_long <- brunner_long %>%
  dplyr::mutate(
    log2_abundance =
      dplyr::if_else(
        Intensity > 0,
        log2(Intensity),
        NA_real_
      )
  )


# ------------------------------------------------------------
# 8. Standardize each protein within this dataset
# ------------------------------------------------------------

brunner_long <- brunner_long %>%
  dplyr::group_by(
    Protein.Group
  ) %>%
  dplyr::mutate(
    abundance_z =
      as.numeric(
        scale(log2_abundance)
      )
  ) %>%
  dplyr::ungroup()


# ------------------------------------------------------------
# 9. Add original signature assignment
# ------------------------------------------------------------

brunner_sig <- brunner_long %>%
  dplyr::left_join(
    signature %>%
      dplyr::select(
        Protein,
        Assigned_state
      ),
    by = c(
      "Protein.Group" = "Protein"
    )
  )


# ------------------------------------------------------------
# 10. Check how many proteins contribute to each signature
# ------------------------------------------------------------

brunner_sig %>%
  dplyr::group_by(
    Assigned_state
  ) %>%
  dplyr::summarise(
    n_signature_proteins =
      dplyr::n_distinct(
        Protein.Group
      ),
    .groups = "drop"
  )


# ============================================================
# 11. Calculate signature score per cell
# ============================================================

brunner_scores <- brunner_sig %>%
  dplyr::group_by(
    run_name,
    cell_cycle_state,
    Assigned_state
  ) %>%
  dplyr::summarise(
    
    Signature_score =
      mean(
        abundance_z,
        na.rm = TRUE
      ),
    
    n_proteins =
      sum(
        !is.na(abundance_z)
      ),
    
    .groups = "drop"
  ) %>%
  
  # mean(..., na.rm = TRUE) gives NaN
  # if no proteins were detected
  dplyr::filter(
    is.finite(Signature_score)
  )


# Check protein coverage
brunner_scores %>%
  dplyr::group_by(
    Assigned_state
  ) %>%
  dplyr::summarise(
    median_n =
      median(n_proteins),
    min_n =
      min(n_proteins),
    max_n =
      max(n_proteins),
    .groups = "drop"
  )


# ============================================================
# 12. Use only cells with known external cell-cycle state
# ============================================================

brunner_scores_known <- brunner_scores %>%
  dplyr::filter(
    cell_cycle_state != "Not assigned",
    !is.na(cell_cycle_state)
  ) %>%
  dplyr::mutate(
    
    cell_cycle_state = factor(
      cell_cycle_state,
      levels = c(
        "G1",
        "G1/S",
        "G2",
        "G2/M"
      )
    ),
    
    Assigned_state = factor(
      Assigned_state,
      levels = c(
        "G1-1",
        "G1-2",
        "G1-3",
        "G1-4",
        "S-trans",
        "S&G2"
      )
    )
  )


# ============================================================
# 13. Mean signature score per external state
# ============================================================

brunner_score_summary <-
  brunner_scores_known %>%
  
  dplyr::group_by(
    cell_cycle_state,
    Assigned_state
  ) %>%
  
  dplyr::summarise(
    
    Mean_signature_score =
      mean(
        Signature_score,
        na.rm = TRUE
      ),
    
    .groups = "drop"
  )


# ============================================================
# 14. HEATMAP
# ============================================================

p_brunner_heatmap <- ggplot(
  brunner_score_summary,
  aes(
    x = cell_cycle_state,
    y = Assigned_state,
    fill = Mean_signature_score
  )
) +
  
  geom_tile() +
  
  scale_fill_gradient2(
    low = "blue",
    mid = "white",
    high = "red",
    midpoint = 0
  ) +
  
  labs(
    x = "Brunner cell-cycle state",
    y = "FUCCI-derived protein signature",
    fill = "Mean signature score",
    title = "External validation of cell-cycle protein signatures",
    subtitle = "Brunner et al. single-cell proteomics dataset"
  ) +
  
  theme_classic() +
  
  theme(
    axis.text.x = element_text(
      angle = 45,
      hjust = 1
    )
  )


p_brunner_heatmap


######vennn###

library(dplyr)
library(ggplot2)
library(ggVennDiagram)

# Signature proteins
sig_proteins <- unique(signature$Protein)

# Brunner proteins
brunner_proteins <- unique(brunner_pg$Protein.Group)

# Check overlap numerically
overlap_proteins <- intersect(sig_proteins, brunner_proteins)

length(sig_proteins)
length(brunner_proteins)
length(overlap_proteins)

# Optional: see which ones overlap
overlap_proteins


venn_list <- list(
  Signature = sig_proteins,
  Brunner = brunner_proteins
)

ggVennDiagram(venn_list, label_alpha = 0) +
  scale_fill_gradient(low = "white", high = "red") +
  labs(
    title = "Overlap of signature proteins with Brunner dataset"
  ) +
  theme_classic()



#####include new markers##

# ============================================================
# COMBINE OUR DISCOVERED SIGNATURE WITH LITERATURE MARKERS
# ============================================================

library(dplyr)
library(tidyr)

# Our discovered signature
# columns:
# Protein, Genes, Assigned_state, Best_delta

signature_own <- signature %>%
  dplyr::transmute(
    Gene = Genes,
    Protein = Protein,
    Assigned_state = as.character(Assigned_state),
    Source = "Our signature",
    Best_delta = Best_delta,
    Literature_expected = NA_character_
  )


# ============================================================
# Load literature marker table
# ============================================================

literature <- read.csv(
  "agreeing_markers_by_gene.csv"
)


# ============================================================
# Assign literature markers according to EXPECTED biology
# ============================================================

literature_signature <- literature %>%
  dplyr::select(
    gene,
    expected
  ) %>%
  dplyr::distinct() %>%
  
  # map broad literature phases to our FUCCI states
  dplyr::mutate(
    Assigned_state = dplyr::case_when(
      
      expected == "G1"   ~ "G1",
      
      expected %in% c(
        "G1/S",
        "S"
      ) ~ "S-trans",
      
      expected %in% c(
        "G2",
        "G2/M"
      ) ~ "S&G2",
      
      TRUE ~ NA_character_
    )
  )


# ============================================================
# G1 literature markers belong to all four G1 bins
# ============================================================

literature_G1 <- literature_signature %>%
  dplyr::filter(
    Assigned_state == "G1"
  ) %>%
  dplyr::select(
    gene,
    expected
  ) %>%
  tidyr::crossing(
    Assigned_state = c(
      "G1-1",
      "G1-2",
      "G1-3",
      "G1-4"
    )
  )


literature_other <- literature_signature %>%
  dplyr::filter(
    Assigned_state != "G1"
  )


literature_signature_final <- dplyr::bind_rows(
  literature_G1,
  literature_other
) %>%
  dplyr::transmute(
    Gene = gene,
    Protein = NA_character_,
    Assigned_state,
    Source = "Literature",
    Best_delta = NA_real_,
    Literature_expected = expected
  )


# ============================================================
# Combine
# ============================================================

combined_signature <- dplyr::bind_rows(
  signature_own,
  literature_signature_final
)


# ============================================================
# Mark genes supported by BOTH our signature and literature
# ============================================================

combined_signature <- combined_signature %>%
  dplyr::group_by(
    Gene,
    Assigned_state
  ) %>%
  dplyr::mutate(
    Evidence = dplyr::case_when(
      any(Source == "Our signature") &
        any(Source == "Literature") ~ "Our data + literature",
      
      any(Source == "Our signature") ~ "Our data",
      
      TRUE ~ "Literature"
    )
  ) %>%
  dplyr::ungroup()


# Remove exact duplicated entries if present
combined_signature <- combined_signature %>%
  dplyr::distinct()


# Look at combined signature
combined_signature %>%
  dplyr::arrange(
    factor(
      Assigned_state,
      levels = c(
        "G1-1",
        "G1-2",
        "G1-3",
        "G1-4",
        "S-trans",
        "S&G2"
      )
    ),
    Gene
  )


# Save
write.csv(
  combined_signature,
  "combined_signature_ourData_literature.csv",
  row.names = FALSE
)

combined_signature_genelevel <- combined_signature %>%
  dplyr::group_by(
    Gene,
    Assigned_state
  ) %>%
  dplyr::summarise(
    Evidence = dplyr::case_when(
      any(Source == "Our signature") &
        any(Source == "Literature") ~ "Our data + literature",
      
      any(Source == "Our signature") ~ "Our data",
      
      TRUE ~ "Literature"
    ),
    
    Best_delta = ifelse(
      any(!is.na(Best_delta)),
      max(Best_delta, na.rm = TRUE),
      NA_real_
    ),
    
    .groups = "drop"
  )


#################

# ============================================================
# BRUNNER VALIDATION
# OUR SIGNATURE + LITERATURE MARKERS
# ============================================================

library(dplyr)
library(tidyr)
library(ggplot2)

# ------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------

brunner_pg <- read.delim(
  "20210919_DIANN_SingleCellOutput.pg_matrix.tsv",
  check.names = FALSE
)

brunner_meta <- read.csv(
  "brunner2022_sample_annotation.csv"
)

literature <- read.csv(
  "agreeing_markers_by_gene.csv"
)

# 'signature' = our original FUCCI-derived signature
# Protein | Genes | Assigned_state | Best_delta


# ============================================================
# 2. OUR SIGNATURE AT GENE LEVEL
# ============================================================

own_signature <- signature %>%
  dplyr::filter(
    !is.na(Genes),
    Genes != ""
  ) %>%
  dplyr::select(
    Genes,
    Assigned_state
  ) %>%
  
  # in case one protein group contains several gene symbols
  tidyr::separate_rows(
    Genes,
    sep = ";"
  ) %>%
  
  dplyr::transmute(
    Gene = trimws(Genes),
    Assigned_state = as.character(Assigned_state),
    Source = "Our signature"
  ) %>%
  
  dplyr::filter(
    !grepl("GFP|RFP", Gene, ignore.case = TRUE)
  ) %>%
  
  dplyr::distinct()


# ============================================================
# 3. LITERATURE SIGNATURE
# use EXPECTED biological state
# ============================================================

literature_base <- literature %>%
  dplyr::select(
    gene,
    expected
  ) %>%
  dplyr::distinct() %>%
  dplyr::mutate(
    
    broad_assignment = dplyr::case_when(
      
      expected == "G1" ~ "G1",
      
      expected %in% c(
        "G1/S",
        "S"
      ) ~ "S-trans",
      
      expected %in% c(
        "G2",
        "G2/M"
      ) ~ "S&G2",
      
      TRUE ~ NA_character_
    )
  ) %>%
  dplyr::filter(
    !is.na(broad_assignment)
  )


# ------------------------------------------------------------
# G1 literature markers:
# literature does not distinguish G1-1 ... G1-4,
# so include them in all four G1 signatures
# ------------------------------------------------------------

literature_G1 <- literature_base %>%
  dplyr::filter(
    broad_assignment == "G1"
  ) %>%
  dplyr::select(
    gene
  ) %>%
  tidyr::crossing(
    Assigned_state = c(
      "G1-1",
      "G1-2",
      "G1-3",
      "G1-4"
    )
  ) %>%
  dplyr::transmute(
    Gene = gene,
    Assigned_state,
    Source = "Literature"
  )


# ------------------------------------------------------------
# S / G1-S and G2 / G2-M markers
# ------------------------------------------------------------

literature_other <- literature_base %>%
  dplyr::filter(
    broad_assignment != "G1"
  ) %>%
  dplyr::transmute(
    Gene = gene,
    Assigned_state = broad_assignment,
    Source = "Literature"
  )


literature_signature <- dplyr::bind_rows(
  literature_G1,
  literature_other
) %>%
  dplyr::distinct()


# ============================================================
# 4. COMBINE BOTH SIGNATURE SOURCES
# ============================================================

combined_signature <- dplyr::bind_rows(
  own_signature,
  literature_signature
) %>%
  
  dplyr::group_by(
    Gene,
    Assigned_state
  ) %>%
  
  dplyr::summarise(
    
    Evidence = dplyr::case_when(
      
      any(Source == "Our signature") &
        any(Source == "Literature") ~
        "Our data + literature",
      
      any(Source == "Our signature") ~
        "Our data",
      
      TRUE ~
        "Literature"
    ),
    
    .groups = "drop"
  )


# inspect number of genes per signature
combined_signature %>%
  dplyr::count(
    Assigned_state
  )


# ============================================================
# 5. PREPARE BRUNNER GENE-LEVEL DATA
# ============================================================

metadata_cols <- c(
  "Protein.Group",
  "Protein.Ids",
  "Protein.Names",
  "Genes",
  "First.Protein.Description"
)

sample_cols <- setdiff(
  names(brunner_pg),
  metadata_cols
)


# ------------------------------------------------------------
# Split multi-gene entries BEFORE filtering
# ------------------------------------------------------------

brunner_gene_matrix <- brunner_pg %>%
  dplyr::select(
    Genes,
    dplyr::all_of(sample_cols)
  ) %>%
  
  tidyr::separate_rows(
    Genes,
    sep = ";"
  ) %>%
  
  dplyr::mutate(
    Gene = trimws(Genes)
  ) %>%
  
  dplyr::filter(
    Gene %in% combined_signature$Gene
  )


# ============================================================
# 6. WIDE -> LONG
# ============================================================

brunner_long <- brunner_gene_matrix %>%
  
  dplyr::select(
    Gene,
    dplyr::all_of(sample_cols)
  ) %>%
  
  tidyr::pivot_longer(
    cols = dplyr::all_of(sample_cols),
    names_to = "Raw_run",
    values_to = "Intensity"
  )


# ============================================================
# 7. CLEAN SAMPLE NAMES
# ============================================================

brunner_long <- brunner_long %>%
  dplyr::mutate(
    
    run_name = sub(
      "^.*[\\\\/]",
      "",
      Raw_run
    ),
    
    run_name = sub(
      "\\.d$",
      "",
      run_name
    )
  )


# check matching to metadata
mean(
  brunner_long$run_name %in%
    brunner_meta$run_name
)


# ============================================================
# 8. COMBINE DUPLICATE GENE ENTRIES IF PRESENT
# ============================================================

brunner_long <- brunner_long %>%
  dplyr::group_by(
    Gene,
    run_name
  ) %>%
  dplyr::summarise(
    
    Intensity = if (
      all(is.na(Intensity))
    ) {
      NA_real_
    } else {
      mean(
        Intensity,
        na.rm = TRUE
      )
    },
    
    .groups = "drop"
  )


# ============================================================
# 9. ADD TRUE BRUNNER CELL-CYCLE LABEL
# ============================================================

brunner_long <- brunner_long %>%
  dplyr::left_join(
    brunner_meta,
    by = "run_name"
  )


table(
  brunner_long$cell_cycle_state,
  useNA = "ifany"
)


# ============================================================
# 10. LOG TRANSFORM
# ============================================================

brunner_long <- brunner_long %>%
  dplyr::mutate(
    
    log2_abundance = dplyr::if_else(
      Intensity > 0,
      log2(Intensity),
      NA_real_
    )
  )


# ============================================================
# 11. STANDARDIZE EACH GENE
# within the independent Brunner dataset
# ============================================================

brunner_long <- brunner_long %>%
  
  dplyr::group_by(
    Gene
  ) %>%
  
  dplyr::mutate(
    
    abundance_z = if (
      all(is.na(log2_abundance)) ||
      sd(log2_abundance, na.rm = TRUE) == 0
    ) {
      
      NA_real_
      
    } else {
      
      as.numeric(
        scale(log2_abundance)
      )
    }
  ) %>%
  
  dplyr::ungroup()


# ============================================================
# 12. HOW MUCH OF THE NEW SIGNATURE IS DETECTED?
# ============================================================

detected_genes <- unique(
  brunner_long$Gene[
    !is.na(brunner_long$abundance_z)
  ]
)


signature_coverage <- combined_signature %>%
  
  dplyr::mutate(
    detected_Brunner =
      Gene %in% detected_genes
  ) %>%
  
  dplyr::group_by(
    Assigned_state
  ) %>%
  
  dplyr::summarise(
    
    n_signature_genes =
      dplyr::n_distinct(Gene),
    
    n_detected =
      dplyr::n_distinct(
        Gene[detected_Brunner]
      ),
    
    percent_detected =
      100 * n_detected /
      n_signature_genes,
    
    .groups = "drop"
  )


signature_coverage


# ============================================================
# 13. ADD SIGNATURE ASSIGNMENT
# ============================================================

brunner_sig <- brunner_long %>%
  
  dplyr::inner_join(
    combined_signature,
    by = "Gene"
  )


# ============================================================
# 14. CALCULATE SIGNATURE SCORE FOR EACH CELL
# ============================================================

brunner_scores <- brunner_sig %>%
  
  dplyr::group_by(
    run_name,
    cell_cycle_state,
    Assigned_state
  ) %>%
  
  dplyr::summarise(
    
    Signature_score =
      mean(
        abundance_z,
        na.rm = TRUE
      ),
    
    n_genes =
      sum(
        !is.na(abundance_z)
      ),
    
    .groups = "drop"
  ) %>%
  
  dplyr::filter(
    is.finite(Signature_score)
  )


# ============================================================
# 15. REMOVE CELLS WITHOUT KNOWN TRUE STATE
# ============================================================

brunner_scores_known <- brunner_scores %>%
  
  dplyr::filter(
    !is.na(cell_cycle_state),
    cell_cycle_state != "Not assigned"
  ) %>%
  
  dplyr::mutate(
    
    cell_cycle_state = factor(
      cell_cycle_state,
      levels = c(
        "G1",
        "G1/S",
        "G2",
        "G2/M"
      )
    ),
    
    Assigned_state = factor(
      Assigned_state,
      levels = c(
        "G1-1",
        "G1-2",
        "G1-3",
        "G1-4",
        "S-trans",
        "S&G2"
      )
    )
  )


# ============================================================
# 16. SUMMARIZE SCORES BY TRUE BRUNNER STATE
# ============================================================

brunner_score_summary <- brunner_scores_known %>%
  
  dplyr::group_by(
    cell_cycle_state,
    Assigned_state
  ) %>%
  
  dplyr::summarise(
    
    Mean_signature_score =
      mean(
        Signature_score,
        na.rm = TRUE
      ),
    
    .groups = "drop"
  )


# ============================================================
# 17. HEATMAP
# ============================================================

p_combined_brunner <- ggplot(
  brunner_score_summary,
  aes(
    x = cell_cycle_state,
    y = Assigned_state,
    fill = Mean_signature_score
  )
) +
  
  geom_tile() +
  
  scale_fill_gradient2(
    low = "blue",
    mid = "white",
    high = "red",
    midpoint = 0
  ) +
  
  labs(
    x = "True Brunner cell-cycle state",
    y = "FUCCI-derived protein signature",
    fill = "Mean signature score",
    title = "External validation of combined cell-cycle signatures",
    subtitle = "Data-derived + literature-informed markers"
  ) +
  
  theme_classic() +
  
  theme(
    axis.text.x = element_text(
      angle = 45,
      hjust = 1
    )
  )


p_combined_brunner