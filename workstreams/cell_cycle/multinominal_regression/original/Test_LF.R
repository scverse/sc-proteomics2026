#check on label free data set

lf <- arrow::read_parquet(
  "Protein_labelFree_Filtered.parquet"
)

dim(lf)
names(lf)

table(lf$CC.Status)
dplyr::n_distinct(lf$Run)

lf_proteins <- unique(lf$Protein.Group)

signature <- signature %>%
  dplyr::mutate(
    detected_label_free = Protein %in% lf_proteins
  )

signature %>%
  dplyr::count(
    Assigned_state,
    detected_label_free
  )

mean(signature$detected_label_free)

signature %>%
  dplyr::filter(!detected_label_free) %>%
  dplyr::select(
    Genes,
    Protein,
    Assigned_state
  )

lf_sig_long <- lf %>%
  dplyr::filter(
    Protein.Group %in% signature$Protein
  ) %>%
  dplyr::select(
    Run,
    Well,
    CC.Status,
    cc_score_fucci,
    `FSC-W`,
    Protein.Group,
    Log10.Abundance
  ) %>%
  dplyr::group_by(
    Run,
    Well,
    CC.Status,
    cc_score_fucci,
    `FSC-W`,
    Protein.Group
  ) %>%
  dplyr::summarise(
    abundance = mean(
      Log10.Abundance,
      na.rm = TRUE
    ),
    .groups = "drop"
  )

lf_sig_long <- lf_sig_long %>%
  dplyr::group_by(Protein.Group) %>%
  dplyr::mutate(
    abundance_z = as.numeric(
      scale(abundance)
    )
  ) %>%
  dplyr::ungroup()



lf_sig_long <- lf_sig_long %>%
  dplyr::left_join(
    signature %>%
      dplyr::select(
        Protein,
        Assigned_state,
        Best_delta
      ),
    by = c(
      "Protein.Group" = "Protein"
    )
  )

lf_state_scores <- lf_sig_long %>%
  dplyr::group_by(
    Run,
    Well,
    CC.Status,
    cc_score_fucci,
    `FSC-W`,
    Assigned_state
  ) %>%
  dplyr::summarise(
    Signature_score = mean(
      abundance_z,
      na.rm = TRUE
    ),
    n_proteins = sum(
      !is.na(abundance_z)
    ),
    .groups = "drop"
  )



ggplot(
  lf_state_scores,
  aes(
    x = CC.Status,
    y = Signature_score
  )
) +
  geom_boxplot(
    outlier.shape = NA
  ) +
  geom_jitter(
    width = 0.15,
    alpha = 0.3
  ) +
  facet_wrap(
    ~ Assigned_state,
    scales = "free_y"
  ) +
  theme_classic() +
  labs(
    x = "True FUCCI cell-cycle state",
    y = "Protein signature score",
    title = "Validation of proteomic cell-cycle signatures",
    subtitle = "Independent label-free dataset"
  ) +
  theme(
    axis.text.x = element_text(
      angle = 45,
      hjust = 1
    )
  )

###heatmap

lf_score_summary <- lf_state_scores %>%
  dplyr::group_by(
    CC.Status,
    Assigned_state
  ) %>%
  dplyr::summarise(
    Mean_signature_score =
      mean(Signature_score, na.rm = TRUE),
    .groups = "drop"
  )

# Make sure the order is correct
lf_score_summary <- lf_score_summary %>%
  dplyr::mutate(
    CC.Status = factor(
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


# Plot validation heatmap
ggplot(
  lf_score_summary,
  aes(
    x = CC.Status,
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
    x = "True FUCCI cell-cycle state",
    y = "Protein signature",
    fill = "Mean signature score",
    title = "Validation of cell-cycle protein signatures",
    subtitle = "Independent label-free proteomics dataset"
  ) +
  theme_classic() +
  theme(
    axis.text.x = element_text(
      angle = 45,
      hjust = 1
    )
  )


####preotins over state

# ============================================================
# Protein abundance across FUCCI states in label-free data
# ============================================================

lf_for_trajectory <- lf_sig_long %>%
  dplyr::select(
    -dplyr::any_of(c(
      "Genes",
      "Assigned_state",
      "Best_delta"
    ))
  ) %>%
  dplyr::left_join(
    signature %>%
      dplyr::select(
        Protein,
        Genes,
        Assigned_state
      ),
    by = c("Protein.Group" = "Protein")
  )


protein_trajectory <- lf_for_trajectory %>%
  dplyr::mutate(
    
    # shorten H2B name only for plotting
    label = dplyr::case_when(
      grepl("H2B", Genes, ignore.case = TRUE) ~ "H2B",
      is.na(Genes) | Genes == "" ~ Protein.Group,
      TRUE ~ Genes
    ),
    
    CC.Status = factor(
      CC.Status,
      levels = c(
        "G1-1",
        "G1-2",
        "G1-3",
        "G1-4",
        "S-trans",
        "S&G2"
      )
    )
  ) %>%
  dplyr::group_by(
    Protein.Group,
    label,
    Assigned_state,
    CC.Status
  ) %>%
  dplyr::summarise(
    mean_abundance = mean(abundance_z, na.rm = TRUE),
    
    se = sd(abundance_z, na.rm = TRUE) /
      sqrt(sum(!is.na(abundance_z))),
    
    .groups = "drop"
  )


ggplot(
  protein_trajectory,
  aes(
    x = CC.Status,
    y = mean_abundance,
    group = 1
  )
) +
  geom_line() +
  geom_point(size = 2) +
  geom_errorbar(
    aes(
      ymin = mean_abundance - se,
      ymax = mean_abundance + se
    ),
    width = 0.15
  ) +
  facet_wrap(
    ~ label,
    scales = "free_y"
  ) +
  labs(
    x = "FUCCI cell-cycle state",
    y = "Mean standardized protein abundance",
    title = "Protein abundance across the cell cycle",
    subtitle = "Label-free validation dataset"
  ) +
  theme_classic() +
  theme(
    axis.text.x = element_text(
      angle = 45,
      hjust = 1
    )
  )



#####perassigned group#######

# Mean abundance of each protein in each FUCCI state
protein_trajectory <- lf_for_trajectory %>%
  dplyr::mutate(
    label = dplyr::case_when(
      grepl("H2B", Genes, ignore.case = TRUE) ~ "H2B",
      is.na(Genes) | Genes == "" ~ Protein.Group,
      TRUE ~ Genes
    ),
    
    CC.Status = factor(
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
  ) %>%
  dplyr::group_by(
    Protein.Group,
    label,
    Assigned_state,
    CC.Status
  ) %>%
  dplyr::summarise(
    mean_abundance = mean(abundance_z, na.rm = TRUE),
    .groups = "drop"
  )



############
library(ggplot2)
library(dplyr)
library(patchwork)

# Correct ordering
protein_trajectory <- protein_trajectory %>%
  dplyr::mutate(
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
# Make one row of protein plots for each assigned state
# ============================================================

state_levels <- levels(protein_trajectory$Assigned_state)

plot_list <- lapply(state_levels, function(state_i) {
  
  dat_i <- protein_trajectory %>%
    dplyr::filter(Assigned_state == state_i)
  
  ggplot(
    dat_i,
    aes(
      x = CC.Status,
      y = mean_abundance,
      group = 1
    )
  ) +
    geom_line(linewidth = 0.7) +
    geom_point(size = 1.8) +
    
    facet_wrap(
      ~ label,
      nrow = 1,
      scales = "free_y"
    ) +
    
    labs(
      x = NULL,
      
      # cell-cycle assignment shown on the LEFT
      y = paste0(
        state_i,
        "\n\nMean standardized\nprotein abundance"
      )
    ) +
    
    theme_classic() +
    theme(
      strip.text = element_text(
        size = 9,
        face = "bold"
      ),
      
      axis.text.x = element_text(
        angle = 45,
        hjust = 1,
        size = 7
      ),
      
      axis.title.y = element_text(
        face = "bold",
        size = 9
      )
    )
})


# ============================================================
# Combine all state rows
# ============================================================

p_trajectory <- patchwork::wrap_plots(
  plot_list,
  ncol = 1
) +
  patchwork::plot_annotation(
    title = "Protein abundance across the cell cycle",
    subtitle = "Independent label-free validation dataset"
  )


p_trajectory

ggsave(
  "protein_trajectories_labelFree.pdf",
  plot = p_trajectory,
  width = 16,
  height = 22,
  units = "in"
)

ggsave(
  "protein_trajectories_labelFree.png",
  plot = p_trajectory,
  width = 16,
  height = 22,
  units = "in",
  dpi = 300
)