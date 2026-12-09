setwd("/lisc/data/work/radiology/CM/Proteomics_hackathon")

library(arrow)
library(dplyr)
library(tidyr)
library(nnet)
library(purrr)
library(tibble)

prot <- read_parquet(
  "Protein_scSiS_ultra1+ultra2_Filtered.parquet"
)

dim(prot)
names(prot)

# Important: see exactly what the ground-truth categories are
table(prot$CC.Status, useNA = "ifany")

# Number of cells
n_distinct(prot$Run)

# Machines / batches
table(prot$Machine)

# ============================================================
# 1. CREATE ONE ROW PER CELL
# ============================================================

cell_meta <- prot %>%
  select(
    Run,
    Machine,
    Well,
    CC.Status,
    cc_score_fucci,
    `FSC-W`
  ) %>%
  distinct()

dim(cell_meta)
n_distinct(cell_meta$Run)

cell_meta %>%
  dplyr::count(Run) %>%
  dplyr::filter(n > 1)


# actual number of cells per cell-cycle class
cell_meta %>%
  dplyr::count(CC.Status)

# cells by machine and cell-cycle class
cell_meta %>%
  dplyr::count(Machine, CC.Status)


cell_meta %>%
  dplyr::count(Machine, CC.Status) %>%
  tidyr::pivot_wider(
    names_from = CC.Status,
    values_from = n,
    values_fill = 0
  )


#sixclass outcome

cell_meta <- cell_meta %>%
  mutate(
    CellCycle = factor(
      CC.Status,
      levels = c(
        "G1-1",
        "G1-2",
        "G1-3",
        "G1-4",
        "S-trans",
        "S&G2"
      )
    ),
    Machine = factor(Machine)
  )

# One protein abundance value per cell and protein
protein_long <- prot %>%
  dplyr::select(
    Run,
    Protein.Group,
    Log10.Abundance
  ) %>%
  dplyr::group_by(Run, Protein.Group) %>%
  dplyr::summarise(
    Log10.Abundance = mean(Log10.Abundance, na.rm = TRUE),
    .groups = "drop"
  )

# Wide format: one row = one cell
protein_wide <- protein_long %>%
  tidyr::pivot_wider(
    names_from = Protein.Group,
    values_from = Log10.Abundance
  )



# ============================================================
# 1. MERGE PROTEIN MATRIX WITH CELL METADATA
# ============================================================

dat <- cell_meta %>%
  dplyr::rename(FSC_W = `FSC-W`) %>%
  dplyr::left_join(
    protein_wide,
    by = "Run"
  )

# ============================================================
# 2. DEFINE OUTCOME + BATCH
# ============================================================

dat <- dat %>%
  dplyr::mutate(
    CellCycle = factor(
      CC.Status,
      levels = c(
        "G1-1",
        "G1-2",
        "G1-3",
        "G1-4",
        "S-trans",
        "S&G2"
      )
    ),
    Machine = factor(Machine)
  )


dat$FSC_W_z <- as.numeric(scale(dat$FSC_W))

metadata_cols <- c(
  "Run",
  "Machine",
  "Well",
  "CC.Status",
  "CellCycle",
  "cc_score_fucci",
  "FSC_W",
  "FSC_W_z"
)

protein_cols <- setdiff(
  names(dat),
  metadata_cols
)

length(protein_cols)

##############

coverage <- sapply(
  dat[, protein_cols],
  function(x) mean(!is.na(x))
)

summary(coverage)

c(
  detected_20pct = sum(coverage >= 0.20),
  detected_30pct = sum(coverage >= 0.30),
  detected_40pct = sum(coverage >= 0.40),
  detected_50pct = sum(coverage >= 0.50),
  detected_70pct = sum(coverage >= 0.70)
)

c(
  detected_70pct = sum(coverage >= 0.70),
  detected_80pct = sum(coverage >= 0.80),
  detected_90pct = sum(coverage >= 0.90),
  detected_95pct = sum(coverage >= 0.95)
)

# Keep proteins detected in >=90% of cells
proteins_keep <- names(
  coverage[coverage >= 0.90]
)

length(proteins_keep)
# 2548


test_protein <- function(protein, data) {
  
  d <- data %>%
    dplyr::filter(
      !is.na(.data[[protein]]),
      !is.na(CellCycle),
      !is.na(Machine),
      !is.na(FSC_W)
    )
  
  # Check number of observed cells per cell-cycle class
  class_n <- table(d$CellCycle)
  
  # Skip if a class has too few cells
  if (any(class_n < 15)) {
    return(NULL)
  }
  
  # Standardising protein does NOT remove biological information.
  # It just gives effects per 1 SD increase and improves numerical stability.
  d$protein_z <- as.numeric(scale(d[[protein]]))
  
  # Model without protein
  m0 <- nnet::multinom(
    CellCycle ~ Machine + FSC_W,
    data = d,
    trace = FALSE
  )
  
  # Model with protein
  m1 <- nnet::multinom(
    CellCycle ~ Machine + FSC_W + protein_z,
    data = d,
    trace = FALSE
  )
  
  ll0 <- logLik(m0)
  ll1 <- logLik(m1)
  
  LR <- 2 * (
    as.numeric(ll1) -
      as.numeric(ll0)
  )
  
  df_diff <- attr(ll1, "df") -
    attr(ll0, "df")
  
  tibble::tibble(
    Protein = protein,
    n_cells = nrow(d),
    min_cells_per_class = min(class_n),
    LR = LR,
    df = df_diff,
    p_value = pchisq(
      LR,
      df = df_diff,
      lower.tail = FALSE
    )
  )
}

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

protein_results_named <- protein_results %>%
      dplyr::left_join(
           protein_lookup,
           by = c("Protein" = "Protein.Group")
         )


protein_results_named %>%
  dplyr::select(
    Protein,
    Genes,
    LR,
    p_value,
    FDR
  ) %>%
  dplyr::slice_head(n = 30)

###top20###

top20 <- protein_results_named %>%
  dplyr::filter(!grepl("^GFP", Protein)) %>%
  dplyr::slice_max(LR, n = 20) %>%
  dplyr::arrange(LR) %>%
  dplyr::mutate(
    Genes = factor(Genes, levels = Genes)
  )

ggplot(top20, aes(x = LR, y = Genes)) +
  geom_col() +
  theme_classic() +
  labs(
    x = "Likelihood-ratio statistic",
    y = NULL,
    title = "Top proteins associated with cell-cycle state"
  )

anln_col <- protein_results_named %>%
  dplyr::filter(Genes == "ANLN") %>%
  dplyr::pull(Protein)

d_anln <- dat %>%
  dplyr::filter(!is.na(.data[[anln_col]]))

d_anln$ANLN_z <- as.numeric(scale(d_anln[[anln_col]]))

m_anln <- nnet::multinom(
  CellCycle ~ Machine + FSC_W + ANLN_z,
  data = d_anln,
  trace = FALSE,
  Hess = TRUE
)

summary(m_anln)$coefficients[, "ANLN_z"]


####allproteins#####
get_state_effects <- function(protein, data) {
  
  d <- data %>%
    dplyr::filter(
      !is.na(.data[[protein]]),
      !is.na(CellCycle),
      !is.na(Machine),
      !is.na(FSC_W)
    )
  
  # Skip unsuitable proteins
  if (nrow(d) < 100) {
    return(NULL)
  }
  
  # Standardize protein
  sd_protein <- sd(d[[protein]], na.rm = TRUE)
  
  if (is.na(sd_protein) || sd_protein == 0) {
    return(NULL)
  }
  
  d$protein_z <- as.numeric(
    scale(d[[protein]])
  )
  
  # Multinomial model
  m <- tryCatch(
    nnet::multinom(
      CellCycle ~ Machine + FSC_W + protein_z,
      data = d,
      trace = FALSE
    ),
    error = function(e) NULL
  )
  
  if (is.null(m)) {
    return(NULL)
  }
  
  # Protein low = -1 SD
  d_low <- d
  d_low$protein_z <- -1
  
  # Protein high = +1 SD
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
    Prob_low = as.numeric(mean_low),
    Prob_high = as.numeric(mean_high),
    Delta_probability =
      as.numeric(mean_high - mean_low)
  )
}

state_effects <- purrr::map_dfr(
  proteins_keep,
  get_state_effects,
  data = dat
)

protein_lookup <- prot %>%
       dplyr::select(
           Protein.Group,
            Genes
         ) %>%
      dplyr::distinct(
            Protein.Group,
             .keep_all = TRUE
        )

state_effects <- state_effects %>%
      dplyr::left_join(
           protein_lookup,
           by = c("Protein" = "Protein.Group")
       )

state_effects <- state_effects %>%
      dplyr::left_join(
           protein_results_named %>%
                  dplyr::select(
                        Protein,
                        LR,
                        FDR
                   ),
             by = "Protein"
         )


protein_state_assignment <- state_effects %>%
  dplyr::group_by(Protein) %>%
  dplyr::slice_max(
    Delta_probability,
    n = 1,
    with_ties = FALSE
  ) %>%
  dplyr::ungroup() %>%
  dplyr::arrange(
    dplyr::desc(Delta_probability)
  )

protein_state_assignment %>%
  dplyr::select(
    Genes,
    Protein,
    CellCycle,
    Delta_probability,
    LR,
    FDR
  ) %>%
  head(50)


######select per state####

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


balanced_proteins <- unique(top_per_state$Protein)

heatmap_balanced <- state_effects %>%
  dplyr::filter(
    Protein %in% balanced_proteins
  ) %>%
  dplyr::mutate(
    label = dplyr::if_else(
      is.na(Genes) | Genes == "",
      Protein,
      Genes
    ),
    CellCycle = factor(
      CellCycle,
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



######different approach####

protein_assignment <- state_effects %>%
  dplyr::filter(,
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
    Best_delta = Delta_probability
  )



top_assigned <- protein_assignment %>%
  dplyr::group_by(Assigned_state) %>%
  dplyr::slice_max(
    Best_delta,
    n = 10,
    with_ties = FALSE
  ) %>%
  dplyr::ungroup()



selected_proteins <- top_assigned$Protein

heatmap_data2 <- state_effects %>%
  dplyr::filter(
    Protein %in% selected_proteins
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
      is.na(Genes) | Genes == "",
      Protein,
      Genes
    ),
    CellCycle = factor(
      CellCycle,
      levels = c(
        "G1-1",
        "G1-2",
        "G1-3",
        "G1-4",
        "S-trans",
        "S&G2"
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


protein_order <- heatmap_data2 %>%
  dplyr::distinct(
    Protein,
    label,
    Assigned_state,
    Best_delta
  ) %>%
  dplyr::arrange(
    Assigned_state,
    dplyr::desc(Best_delta)
  ) %>%
  dplyr::pull(label)

heatmap_data2$label <- factor(
  heatmap_data2$label,
  levels = rev(protein_order)
)

ggplot(
  heatmap_data2,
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
    title = "State-specific protein signatures",
    subtitle = "Proteins assigned to the state with their strongest positive association"
  ) +
  theme_classic() +
  theme(
    axis.text.x = element_text(
      angle = 45,
      hjust = 1
    )
  )


signature <- top_assigned %>%
  dplyr::select(
    Protein,
    Genes,
    Assigned_state,
    Best_delta
  ) %>%
  dplyr::distinct()


write.csv(
  signature,
  file = "signature.csv",
  row.names = FALSE
)

####combine Histones####

# ============================================================
# DIFFERENT APPROACH
# Assign each protein to the state with strongest association
# ============================================================

protein_assignment <- state_effects %>%
  dplyr::filter(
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
    Best_delta = Delta_probability
  )


# ============================================================
# Select top 10 proteins for each assigned state
# ============================================================

top_assigned <- protein_assignment %>%
  dplyr::group_by(Assigned_state) %>%
  dplyr::slice_max(
    Best_delta,
    n = 10,
    with_ties = FALSE
  ) %>%
  dplyr::ungroup()


selected_proteins <- top_assigned$Protein


# ============================================================
# Prepare heatmap data
# ============================================================

heatmap_data2 <- state_effects %>%
  dplyr::filter(
    Protein %in% selected_proteins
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
    
    # --------------------------------------------
    # Shorten displayed gene labels
    # --------------------------------------------
    label = dplyr::case_when(
      grepl("H2B", Genes, ignore.case = TRUE) ~ "H2B",
      is.na(Genes) | Genes == "" ~ Protein,
      TRUE ~ Genes
    ),
    
    CellCycle = factor(
      CellCycle,
      levels = c(
        "G1-1",
        "G1-2",
        "G1-3",
        "G1-4",
        "S-trans",
        "S&G2"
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
# Order proteins by assigned state and effect strength
# ============================================================

protein_order <- heatmap_data2 %>%
  dplyr::distinct(
    Protein,
    label,
    Assigned_state,
    Best_delta
  ) %>%
  dplyr::arrange(
    Assigned_state,
    dplyr::desc(Best_delta)
  ) %>%
  dplyr::pull(label)


heatmap_data2$label <- factor(
  heatmap_data2$label,
  levels = rev(unique(protein_order))
)


# ============================================================
# Plot heatmap
# ============================================================

ggplot(
  heatmap_data2,
  aes(
    x = label,
    y = CellCycle,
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
    title = "State-specific protein signatures",
    subtitle = "Proteins assigned to the state with their strongest positive association"
  ) +
  theme_classic() +
  theme(
    axis.text.x = element_text(
      angle = 45,
      hjust = 1
    )
  )


# ============================================================
# Save signature
# ============================================================

signature <- top_assigned %>%
  dplyr::select(
    Protein,
    Genes,
    Assigned_state,
    Best_delta
  ) %>%
  dplyr::distinct()


write.csv(
  signature,
  file = "signature.csv",
  row.names = FALSE
)
