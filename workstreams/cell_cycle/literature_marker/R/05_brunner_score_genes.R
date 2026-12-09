# ---------------------------------------------------------------------------
# 05_brunner_score_genes.R
# Reproduce Brunner et al. 2022 (Mol Syst Biol) cell-cycle scoring on our data.
#
# Their Methods: "Cell cycle predictions were performed using the scanpy method
# score_genes ... based on three sets of proteins that are specifically expressed
# in the G1 ... S ... or G2/M phase ... This scoring method yields the average
# expression on the provided set of genes minus the average expression on a
# reference set of genes for each cell. The reference set is chosen to mirror the
# average expression of the target gene set. For this analysis, cells were
# filtered, log(x + 1) transformed, and missing values replaced by zeros."
#
# The point of the control subtraction is that it happens PER CELL against
# expression-matched proteins, so a global per-cell loading / cell-size factor
# cancels out. That is how Brunner get cell-size protection without per-cell
# normalisation - which matters here, because our Log10.Abundance is unnormalised
# (precursor L/H ratio intensities x one global factor).
# ---------------------------------------------------------------------------

source("R/lib_score_genes.R")   # canonical_symbol, score_genes, build_matrix,
                                # datasets, cc_levels, pal, theme_cc, ...
source("R/config.R")

# --- Brunner's three scoring sets, verbatim from the Methods ----------------
brunner_sets <- list(
  G1    = c("MARCKS", "KRT1", "HIST1H1E", "KRT18", "HNRNPA1", "CHCHD3", "CD44",
            "NASP", "TARDBP", "PODXL", "SUMO2", "STMN1", "TRIM28", "SPTAN1"),
  S     = c("NOLC1", "ATP2A2", "CANX", "TMX1", "CKB", "SLC25A3", "SLC16A1",
            "MT-CO2", "SRPRB", "CYB5R3", "LETM1", "ANP32B"),
  `G2/M` = c("TOP2A", "HMGB1", "EIF5B", "TMSB10", "EIF3D", "ANP32A", "RCC2",
             "FASN", "LUC7L2", "AARS", "KPNA2", "CKAP5")
)


marker_symbols <- map(brunner_sets, canonical_symbol)

scored <- imap(datasets, function(path, name) {
  b <- build_matrix(path, name, cell_norm = CELL_NORM)

  pg_of <- function(symbols) {
    b$pg_genes |> filter(gene %in% symbols) |> pull(Protein.Group) |> unique()
  }

  res <- imap(marker_symbols, function(syms, phase) {
    pgs <- pg_of(syms)
    s50 <- score_genes(b$X, pgs, ctrl_size = 50)     # scanpy default
    sal <- score_genes(b$X, pgs, ctrl_size = Inf)    # deterministic cross-check
    tibble(
      Run          = rownames(b$X),
      set          = phase,
      score        = s50$score,
      score_allctl = sal$score,
      raw_mean     = s50$raw_mean,
      n_markers    = length(syms),
      n_matched    = s50$n_genes,
      n_control    = s50$n_control
    )
  }) |> bind_rows()

  res |> left_join(b$cells, by = "Run")
}) |> bind_rows()

# --- per-cell wide table + phase call ---------------------------------------
# NOTE Brunner never take an argmax across the three scores - they use each score
# on its own, via ROC, "to discriminate between the cells of two cell cycle
# stages". The three scores sit at very different baselines (the G1 marker set is
# simply more abundant), so a raw argmax just returns the highest-baseline set for
# every cell. The fair per-cell call standardises each score across cells first,
# which asks "which phase is this cell most extreme for". Both are kept.
per_cell <- scored |>
  select(dataset, Run, Machine, CC.Status, cc_score_fucci, fsc_w, nProt,
         set, score) |>
  pivot_wider(names_from = set, values_from = score,
              names_prefix = "score_") |>
  group_by(dataset) |>
  mutate(across(starts_with("score_"), \(v) as.numeric(scale(v)),
                .names = "z_{.col}")) |>
  ungroup() |>
  rename_with(\(x) str_replace(x, "^z_score_", "z_"), starts_with("z_score_")) |>
  mutate(
    predicted_raw = c("G1", "S", "G2/M")[
      max.col(across(c(`score_G1`, `score_S`, `score_G2/M`)), ties.method = "first")],
    predicted = c("G1", "S", "G2/M")[
      max.col(across(c(`z_G1`, `z_S`, `z_G2/M`)), ties.method = "first")],
    across(c(predicted_raw, predicted), \(v) factor(v, levels = c("G1", "S", "G2/M")))
  )

# --- ROC AUC, the way the paper used the scores -----------------------------
# each score on its own, discriminating two cell-cycle stages:
# early G1 (G1-1 + G1-2, freshly post-mitotic) vs S&G2
auc_rank <- function(value, positive) {
  n1 <- sum(positive); n0 <- sum(!positive)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  (sum(rank(value)[positive]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

auc_tbl <- scored |>
  filter(CC.Status %in% c("G1-1", "G1-2", "S&G2")) |>
  group_by(dataset, set) |>
  summarise(auc = auc_rank(score, CC.Status == "S&G2"),
            n_earlyG1 = sum(CC.Status != "S&G2"),
            n_SG2     = sum(CC.Status == "S&G2"), .groups = "drop") |>
  mutate(set = factor(set, levels = c("G1", "S", "G2/M")))

# --- does the control subtraction actually cancel the loading effect? -------
# compare |rho with FSC-W| for the bare marker mean vs the score_genes score
loading_check <- scored |>
  group_by(dataset, set) |>
  summarise(
    rho_fscw_raw   = cor(raw_mean, fsc_w, method = "spearman"),
    rho_fscw_score = cor(score,    fsc_w, method = "spearman"),
    rho_nprot_raw  = cor(raw_mean, nProt, method = "spearman"),
    rho_nprot_score= cor(score,    nProt, method = "spearman"),
    rho_score_vs_allctl = cor(score, score_allctl),
    # dplyr:: prefix: S4Vectors (via org.Hs.eg.db) masks first()
    n_matched = dplyr::first(n_matched), n_markers = dplyr::first(n_markers),
    n_control = dplyr::first(n_control),
    .groups = "drop"
  )

# --- score profile along the measured FUCCI axis ----------------------------
profile <- scored |>
  group_by(dataset, set, CC.Status) |>
  summarise(med = median(score), q1 = quantile(score, .25),
            q3 = quantile(score, .75), n = n(), .groups = "drop")

confusion <- per_cell |>
  count(dataset, CC.Status, predicted) |>
  group_by(dataset, CC.Status) |>
  mutate(frac = n / sum(n)) |>
  ungroup()

walk2(
  list(per_cell, loading_check, profile, confusion, auc_tbl),
  c("brunner_score_per_cell", "brunner_score_loading_check",
    "brunner_score_profile", "brunner_score_confusion", "brunner_score_auc"),
  \(d, nm) readr::write_csv(d, res_path(paste0(nm, ".csv")))
)

message("05 done")

# ===========================================================================
# Fig 10
# ===========================================================================


set_cols <- c(G1 = pal$s1, S = pal$s2, `G2/M` = pal$s3)

fig10a <- ggplot(profile, aes(CC.Status, med, colour = set, group = set)) +
  geom_hline(yintercept = 0, colour = pal$axis, linetype = "22") +
  geom_ribbon(aes(ymin = q1, ymax = q3, fill = set), alpha = 0.13,
              colour = NA, show.legend = FALSE) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.4, colour = pal$surface, stroke = 1.6) +
  geom_point(size = 2.0) +
  facet_wrap(~ dataset) +
  scale_colour_manual(values = set_cols) +
  scale_fill_manual(values = set_cols) +
  labs(subtitle = "a  Brunner score_genes score along the measured FUCCI axis (median, IQR band)",
       x = NULL, y = "score_genes score") +
  theme_cc()

lc_long <- loading_check |>
  select(dataset, set, rho_fscw_raw, rho_fscw_score) |>
  pivot_longer(-c(dataset, set), names_to = "method", values_to = "rho") |>
  mutate(method = factor(if_else(method == "rho_fscw_raw",
                                 "bare marker mean", "score_genes score"),
                         levels = c("bare marker mean", "score_genes score")),
         set = factor(set, levels = c("G1", "S", "G2/M")))

fig10b <- ggplot(lc_long, aes(rho, fct_rev(set), fill = method)) +
  geom_vline(xintercept = 0, colour = pal$axis) +
  geom_col(width = 0.6, position = position_dodge(width = 0.68)) +
  facet_wrap(~ dataset) +
  scale_fill_manual(values = c("bare marker mean" = pal$s2,
                               "score_genes score" = pal$s1)) +
  labs(subtitle = "b  Does the control subtraction cancel the cell-size / loading effect?",
       x = "Spearman rho with FSC-W (cell size)", y = NULL) +
  theme_cc()

fig10c <- ggplot(confusion, aes(predicted, fct_rev(CC.Status), fill = frac)) +
  geom_tile(colour = pal$surface, linewidth = 0.8) +
  geom_text(aes(label = sprintf("%.0f%%", 100 * frac),
                colour = frac > 0.55), size = 3, show.legend = FALSE) +
  facet_wrap(~ dataset) +
  scale_colour_manual(values = c(`FALSE` = pal$ink, `TRUE` = pal$surface)) +
  scale_fill_gradientn(colours = pal$seq, labels = scales::percent,
                       name = "of cells in the state") +
  labs(subtitle = "c  Phase called by the highest of the three scores (standardised per dataset)",
       x = "phase called by score_genes", y = "measured FUCCI state") +
  theme_cc() +
  theme(panel.grid.major = element_blank(),
        legend.position = "right", legend.title = element_text(colour = pal$ink2))

fig10d <- ggplot(auc_tbl, aes(auc, fct_rev(set), fill = set)) +
  geom_vline(xintercept = 0.5, colour = pal$axis, linetype = "22") +
  geom_col(width = 0.6) +
  geom_text(aes(label = sprintf("%.2f", auc)), hjust = -0.2, size = 3.1,
            colour = pal$ink2) +
  facet_wrap(~ dataset) +
  scale_fill_manual(values = set_cols, guide = "none") +
  scale_x_continuous(limits = c(0, 1.05), breaks = c(0, 0.25, 0.5, 0.75, 1),
                     expand = expansion(mult = c(0, 0.02))) +
  labs(subtitle = "d  Each score on its own, as the paper used it: ROC AUC for early G1 (G1-1/G1-2) vs S&G2",
       x = "AUC  (0.5 = no discrimination; <0.5 = higher in early G1)", y = NULL) +
  theme_cc()


fig10 <- plot_grid(
  draw_line_of_text("Brunner et al. 2022 cell-cycle scoring (scanpy score_genes) on our data",
                    13, pal$ink, "bold"),
  plot_grid(fig10a, fig10b, fig10c, fig10d, ncol = 1,
            rel_heights = c(1, 0.85, 1.15, 0.7)),
  draw_line_of_text(paste("Score = mean of the phase's marker proteins minus the mean of an",
                          "expression-matched control set, per cell (ctrl_size = 50, n_bins = 25)."),
                    8, pal$muted),
  draw_line_of_text(paste0("Input follows their Methods: linear intensity, missing -> 0, log(x + 1). ",
                           if (CELL_NORM == "none") "No per-cell normalisation."
                           else paste0("Per-cell normalisation: ", CELL_NORM,
                                       " (their input was DIA-NN normalised; ours is not, so this is the closer match).")),
                    8, pal$muted),
  ncol = 1, rel_heights = c(0.05, 1, 0.025, 0.025)
)

ggsave(fig_path("fig10_brunner_score_genes.png"), fig10,
       width = 10, height = 13.5, dpi = 200, bg = pal$surface)

message("fig10 written")
