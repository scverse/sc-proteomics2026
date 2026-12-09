#Mixedmodel but G1-1&G1-2 collapsed and G1-3&G1-4 collapsed 

# ============================================================
# CELL-CYCLE PROTEIN SIGNATURE
# 4 STATES:
# Early G1 = G1-1 + G1-2
# Late G1  = G1-3 + G1-4
# S-trans
# S&G2
# ============================================================

setwd("/lisc/data/work/radiology/CM/Proteomics_hackathon")

library(arrow)
library(dplyr)
library(tidyr)
library(nnet)
library(purrr)
library(tibble)
library(ggplot2)


# ============================================================
# 1. LOAD DATA
# ============================================================

prot <- read_parquet(
  "Protein_scSiS_ultra1+ultra2_Filtered.parquet"
)


# ============================================================
# 2. CELL-LEVEL METADATA
# ============================================================

cell_meta <- prot %>%
  dplyr::select(
    Run,
    Machine,
    Well,
    CC.Status,
    cc_score_fucci,
    `FSC-W`
  ) %>%
  dplyr::distinct() %>%
  dplyr::mutate(
    
    CellCycle = dplyr::case_when(
      
      CC.Status %in% c(
        "G1-1",
        "G1-2"
      ) ~ "Early G1",
      
      CC.Status %in% c(
        "G1-3",
        "G1-4"
      ) ~ "Late G1",
      
      CC.Status == "S-trans" ~ "S-trans",
      
      CC.Status == "S&G2" ~ "S&G2",
      
      TRUE ~ NA_character_
    ),
    
    CellCycle = factor(
      CellCycle,
      levels = c(
        "Early G1",
        "Late G1",
        "S-trans",
        "S&G2"
      )
    ),
    
    Machine = factor(Machine)
  )


# Check class sizes
cell_meta %>%
  dplyr::count(CellCycle)

# Check distribution across machines
cell_meta %>%
  dplyr::count(CellCycle)

'''
# A tibble: 4 × 2
CellCycle     n
<fct>     <int>
1 Early G1     64
2 Late G1      66
3 S-trans     120
4 S&G2        115
'''

# ============================================================
# 3. ONE PROTEIN ABUNDANCE PER CELL
# ============================================================

protein_long <- prot %>%
  dplyr::select(
    Run,
    Protein.Group,
    Log10.Abundance
  ) %>%
  dplyr::group_by(
    Run,
    Protein.Group
  ) %>%
  dplyr::summarise(
    Log10.Abundance =
      mean(
        Log10.Abundance,
        na.rm = TRUE
      ),
    .groups = "drop"
  )


protein_wide <- protein_long %>%
  tidyr::pivot_wider(
    names_from = Protein.Group,
    values_from = Log10.Abundance
  )

# ============================================================
# 4. MERGE METADATA + PROTEINS
# ============================================================

dat <- cell_meta %>%
  dplyr::rename(
    FSC_W = `FSC-W`
  ) %>%
  dplyr::left_join(
    protein_wide,
    by = "Run"
  )

nrow(dat)
# should be 365

# ============================================================
# 5. PROTEIN FILTERING
# ============================================================

metadata_cols <- c(
  "Run",
  "Machine",
  "Well",
  "CC.Status",
  "CellCycle",
  "cc_score_fucci",
  "FSC_W"
)

protein_cols <- setdiff(
  names(dat),
  metadata_cols
)


coverage <- sapply(
  dat[, protein_cols],
  function(x) {
    mean(!is.na(x))
  }
)


# Keep proteins detected in >= 90% of cells
proteins_keep <- names(
  coverage[
    coverage >= 0.90
  ]
)

length(proteins_keep)

# ============================================================
# 6. MULTINOMIAL MODEL:
# DOES EACH PROTEIN ADD INFORMATION?
# ============================================================

test_protein <- function(protein, data) {
  
  d <- data %>%
    dplyr::filter(
      !is.na(.data[[protein]]),
      !is.na(CellCycle),
      !is.na(Machine),
      !is.na(FSC_W)
    )
  
  
  # enough cells must remain in every state
  class_n <- table(d$CellCycle)
  
  if (any(class_n < 20)) {
    return(NULL)
  }
  
  
  # Standardize protein abundance
  d$protein_z <- as.numeric(
    scale(d[[protein]])
  )
  
  
  # Null model
  m0 <- nnet::multinom(
    CellCycle ~
      Machine +
      FSC_W,
    data = d,
    trace = FALSE
  )
  
  
  # Model including protein
  m1 <- nnet::multinom(
    CellCycle ~
      Machine +
      FSC_W +
      protein_z,
    data = d,
    trace = FALSE
  )
  
  
  ll0 <- logLik(m0)
  ll1 <- logLik(m1)
  
  
  LR <- 2 * (
    as.numeric(ll1) -
      as.numeric(ll0)
  )
  
  
  df_diff <-
    attr(ll1, "df") -
    attr(ll0, "df")
  
  
  tibble::tibble(
    Protein = protein,
    n_cells = nrow(d),
    min_cells_per_class =
      min(class_n),
    LR = LR,
    df = df_diff,
    p_value = pchisq(
      LR,
      df = df_diff,
      lower.tail = FALSE
    )
  )
}

#run model
protein_results <- purrr::map_dfr(
  proteins_keep,
  test_protein,
  data = dat
) %>%
  dplyr::mutate(
    FDR = p.adjust(
      p_value,
      method = "BH"
    )
  ) %>%
  dplyr::arrange(
    dplyr::desc(LR)
  )


table(protein_results$df)


# ============================================================
# 7. ADD GENE SYMBOLS
# ============================================================

protein_lookup <- prot %>%
  dplyr::select(
    Protein.Group,
    Genes
  ) %>%
  dplyr::distinct(
    Protein.Group,
    .keep_all = TRUE
  )


protein_results_named <- protein_results %>%
  dplyr::left_join(
    protein_lookup,
    by = c(
      "Protein" = "Protein.Group"
    )
  )


protein_results_named %>%
  dplyr::filter(
    !grepl(
      "^GFP",
      Protein,
      ignore.case = TRUE
    )
  ) %>%
  dplyr::select(
    Genes,
    Protein,
    LR,
    p_value,
    FDR
  ) %>%
  dplyr::slice_head(
    n = 30
  )

# ============================================================
# 8. STATE-SPECIFIC EFFECT OF EACH PROTEIN
# ============================================================

get_state_effects <- function(protein, data) {
  
  d <- data %>%
    dplyr::filter(
      !is.na(.data[[protein]]),
      !is.na(CellCycle),
      !is.na(Machine),
      !is.na(FSC_W)
    )
  
  
  if (nrow(d) < 100) {
    return(NULL)
  }
  
  
  sd_protein <- sd(
    d[[protein]],
    na.rm = TRUE
  )
  
  
  if (
    is.na(sd_protein) ||
    sd_protein == 0
  ) {
    return(NULL)
  }
  
  
  d$protein_z <- as.numeric(
    scale(d[[protein]])
  )
  
  
  m <- tryCatch(
    
    nnet::multinom(
      CellCycle ~
        Machine +
        FSC_W +
        protein_z,
      data = d,
      trace = FALSE
    ),
    
    error = function(e) NULL
  )
  
  
  if (is.null(m)) {
    return(NULL)
  }
  
  
  # Relatively low abundance
  d_low <- d
  d_low$protein_z <- -1
  
  
  # Relatively high abundance
  d_high <- d
  d_high$protein_z <- 1
  
  
  p_low <- predict(
    m,
    newdata = d_low,
    type = "probs"
  )
  
  
  p_high <- predict(
    m,
    newdata = d_high,
    type = "probs"
  )
  
  
  mean_low <- colMeans(p_low)
  
  mean_high <- colMeans(p_high)
  
  
  tibble::tibble(
    Protein = protein,
    CellCycle = names(mean_low),
    
    Prob_low =
      as.numeric(mean_low),
    
    Prob_high =
      as.numeric(mean_high),
    
    Delta_probability =
      as.numeric(
        mean_high -
          mean_low
      )
  )
}

state_effects <- purrr::map_dfr(
  proteins_keep,
  get_state_effects,
  data = dat
)

state_effects <- state_effects %>%
  dplyr::left_join(
    protein_lookup,
    by = c(
      "Protein" = "Protein.Group"
    )
  ) %>%
  dplyr::left_join(
    protein_results_named %>%
      dplyr::select(
        Protein,
        LR,
        FDR
      ),
    by = "Protein"
  )

# ============================================================
# 9. ASSIGN EACH PROTEIN TO ITS STRONGEST STATE
# ============================================================

protein_assignment <- state_effects %>%
  
  dplyr::filter(
    !grepl(
      "^GFP",
      Protein,
      ignore.case = TRUE
    ),
    FDR < 0.05
  ) %>%
  
  dplyr::group_by(Protein) %>%
  
  dplyr::slice_max(
    Delta_probability,
    n = 1,
    with_ties = FALSE
  ) %>%
  
  dplyr::ungroup() %>%
  
  dplyr::rename(
    Assigned_state = CellCycle,
    Best_delta =
      Delta_probability
  )

protein_assignment %>%
  
  dplyr::select(
    Genes,
    Protein,
    Assigned_state,
    Best_delta,
    LR,
    FDR
  ) %>%
  
  dplyr::arrange(
    Assigned_state,
    dplyr::desc(Best_delta)
  )

# ============================================================
# 10. TOP 10 PROTEINS PER STATE
# ============================================================

top_assigned <- protein_assignment %>%
  
  dplyr::group_by(
    Assigned_state
  ) %>%
  
  dplyr::slice_max(
    Best_delta,
    n = 10,
    with_ties = FALSE
  ) %>%
  
  dplyr::ungroup()

top_assigned %>%
  
  dplyr::select(
    Assigned_state,
    Genes,
    Best_delta,
    LR,
    FDR
  ) %>%
  
  dplyr::arrange(
    Assigned_state,
    dplyr::desc(Best_delta)
  )

# ============================================================
# 11. HEATMAP
# ============================================================

selected_proteins <-
  top_assigned$Protein


heatmap_data <- state_effects %>%
  
  dplyr::filter(
    Protein %in%
      selected_proteins
  ) %>%
  
  dplyr::left_join(
    top_assigned %>%
      dplyr::select(
        Protein,
        Assigned_state,
        Best_delta
      ),
    by = "Protein"
  ) %>%
  
  dplyr::mutate(
    
    label = dplyr::if_else(
      is.na(Genes) |
        Genes == "",
      Protein,
      Genes
    ),
    
    CellCycle = factor(
      CellCycle,
      levels = c(
        "Early G1",
        "Late G1",
        "S-trans",
        "S&G2"
      )
    ),
    
    Assigned_state = factor(
      Assigned_state,
      levels = c(
        "Early G1",
        "Late G1",
        "S-trans",
        "S&G2"
      )
    )
  )

ggplot(
  heatmap_data,
  aes(
    x = CellCycle,
    y = label,
    fill = Delta_probability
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
    x = "FUCCI cell-cycle state",
    y = NULL,
    fill = expression(
      Delta*" probability"
    ),
    title =
      "State-specific protein signatures",
    subtitle =
      "Red = higher protein abundance increases probability of the state"
  ) +
  
  theme_classic() +
  
  theme(
    axis.text.x =
      element_text(
        angle = 45,
        hjust = 1
      )
  )


# ============================================================
# 12. SAVE SIGNATURE
# ============================================================

signature <- top_assigned %>%
  
  dplyr::select(
    Protein,
    Genes,
    Assigned_state,
    Best_delta,
    LR,
    FDR
  ) %>%
  
  dplyr::distinct()


write.csv(
  signature,
  "signature_4state.csv",
  row.names = FALSE
)


# ============================================================
# TOP 10 PROTEINS SELECTED SEPARATELY FOR EACH STATE
# ============================================================

top_per_state <- state_effects %>%
  dplyr::filter(
    !grepl("^GFP", Protein, ignore.case = TRUE),
    FDR < 0.05
  ) %>%
  dplyr::group_by(CellCycle) %>%
  dplyr::slice_max(
    Delta_probability,
    n = 10,
    with_ties = FALSE
  ) %>%
  dplyr::ungroup()

ggplot(
  heatmap_balanced,
  aes(
    x = CellCycle,
    y = label,
    fill = Delta_probability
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
    x = "FUCCI cell-cycle state",
    y = NULL,
    fill = expression(Delta*" probability"),
    title = "State-specific protein associations",
    subtitle = "Top 10 proteins selected separately for each cell-cycle state"
  ) +
  theme_classic() +
  theme(
    axis.text.x = element_text(
      angle = 45,
      hjust = 1
    )
  )

# ============================================================
# SAVE TOP-10-PER-STATE SIGNATURE
# ============================================================

signature2 <- top_per_state %>%
  dplyr::select(
    Protein,
    Genes,
    CellCycle,
    Delta_probability,
    LR,
    FDR
  ) %>%
  dplyr::distinct()



write.csv(
  signature2,
  file = "signature2_top10_per_state.csv",
  row.names = FALSE
)