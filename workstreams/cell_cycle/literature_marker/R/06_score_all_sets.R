# ---------------------------------------------------------------------------
# 06_score_all_sets.R
# Two questions that 05 (Brunner only) left open:
#
#   A. Does ANY proteomics marker set recover our FUCCI states when scored the
#      way Brunner score theirs (scanpy score_genes)? Every resource x harmonised
#      phase panel with at least MIN_PANEL matched markers is scored.
#
#   B. Does it work if we keep only the markers that DO move as published
#      ("cycles as expected" in 03)? Two variants, because the obvious version is
#      circular:
#        B1 in-sample     - panel picked on all scSiS cells, scored on all scSiS
#                           cells. Upper bound only; the panel was selected using
#                           the very axis it is then tested against.
#        B2 held out      - panel picked on ultra1 cells only, scored on ultra2
#                           cells (and the mirror). Honest: selection and
#                           evaluation share no cell and no instrument.
#
# Also writes the requested list of markers that behave as published.
# ---------------------------------------------------------------------------

source("R/lib_score_genes.R")
source("R/00_marker_table.R")          # markers_all, harmonised phase

source("R/config.R")

MIN_PANEL <- 3                          # markers needed before a panel is scored

prot_markers <- markers_all |>
  filter(Modality == "Protein", !is.na(phase)) |>
  transmute(resource = Marker_set, Resource_ID, Trust_level, Marker,
            phase = as.character(phase), gene = canonical_symbol(Marker)) |>
  distinct()

built <- imap(datasets, \(p, n) build_matrix(p, n, cell_norm = CELL_NORM))

# ---------------------------------------------------------------------------
# summarise one score vector against the measured axis
# ---------------------------------------------------------------------------
summarise_score <- function(score, cells, expected_phase) {
  keep <- is.finite(score)
  s <- score[keep]; cc <- droplevels(cells$CC.Status[keep])
  if (nlevels(cc) < length(cc_levels)) return(NULL)

  med <- tapply(s, cc, median)[cc_levels]
  pp  <- preferred_phase(med)
  ea  <- unname(expected_angle_of[expected_phase])
  off <- circ_diff(pp[["angle"]], ea)

  early <- cells$CC.Status[keep] %in% c("G1-1", "G1-2")
  late  <- cells$CC.Status[keep] == "S&G2"

  tibble(
    n_cells      = sum(keep),
    peak_state   = cc_levels[which.max(med)],
    amplitude    = diff(range(med)),
    obs_angle    = pp[["angle"]],
    concentration= pp[["conc"]],
    expected_angle = ea,
    angle_offset = off,
    p_kw         = kruskal.test(s, cc)$p.value,
    auc_earlyG1_vs_SG2 = auc_rank(s[early | late], late[early | late]),
    rho_fscw     = cor(s, cells$fsc_w[keep], method = "spearman"),
    med_profile  = list(med)
  )
}

call_of <- function(p, offset) {
  case_when(p >= 0.05        ~ "flat (no cycle signal)",
            offset <= 60     ~ "peaks as expected",
            offset <= 120    ~ "peaks shifted",
            TRUE             ~ "peaks opposite")
}

# ---------------------------------------------------------------------------
# A. every resource x phase panel, full published lists
# ---------------------------------------------------------------------------
score_panels <- function(b, panels, cell_idx = NULL, label = "all cells") {
  X <- b$X; cells <- b$cells
  if (!is.null(cell_idx)) { X <- X[cell_idx, , drop = FALSE]; cells <- cells[cell_idx, ] }

  imap(panels, function(pg, key) {
    if (length(pg$pgs) < MIN_PANEL) return(NULL)
    sc <- score_genes(X, pg$pgs)
    s  <- summarise_score(sc$score, cells, pg$phase)
    if (is.null(s)) return(NULL)
    bind_cols(
      tibble(dataset = pg$dataset, subset = label, resource = pg$resource,
             Resource_ID = pg$Resource_ID, Trust_level = pg$Trust_level,
             phase = pg$phase, n_markers = pg$n_markers,
             n_matched = length(pg$pgs), n_control = sc$n_control),
      s
    )
  }) |> compact() |> bind_rows()
}

make_panels <- function(b, dataset_name, marker_tbl) {
  pg_of <- function(syms) {
    b$pg_genes |> filter(gene %in% syms) |> pull(Protein.Group) |> unique()
  }
  panels <- marker_tbl |>
    group_by(resource, Resource_ID, Trust_level, phase) |>
    group_map(\(d, k) list(
      dataset = dataset_name, resource = k$resource, Resource_ID = k$Resource_ID,
      Trust_level = k$Trust_level, phase = k$phase,
      n_markers = n_distinct(d$Marker), pgs = pg_of(d$gene)
    ))
  names(panels) <- map_chr(panels, \(p) paste(p$resource, p$phase, sep = " | "))
  panels
}

panels_full <- imap(built, \(b, nm) make_panels(b, nm, prot_markers))

panel_scores <- imap(built, \(b, nm) score_panels(b, panels_full[[nm]])) |>
  bind_rows() |>
  mutate(call = call_of(p_kw, angle_offset))

# ---------------------------------------------------------------------------
# B. only the markers that behave as published
# ---------------------------------------------------------------------------
behaviour <- readr::read_csv(res_path("proteomics_behaviour.csv"),
                             show_col_types = FALSE)

agreeing <- behaviour |>
  filter(call == "cycles as expected") |>
  select(dataset, marker_set, Resource_ID, Trust_level, Marker, gene,
         source_phase, expected, peak_state, obs_angle, expected_angle,
         angle_offset, amplitude, rho_fucci, rho_fscw, fdr_kw, n_cells_obs)

# the requested list: one row per marker, which datasets it held up in
validated_panel <- agreeing |>
  mutate(ok = TRUE) |>
  select(marker_set, Resource_ID, Trust_level, Marker, gene, source_phase,
         expected, dataset, peak_state, angle_offset, amplitude, rho_fucci,
         rho_fscw, fdr_kw, n_cells_obs) |>
  arrange(marker_set, expected, Marker, dataset)

validated_wide <- agreeing |>
  select(marker_set, Resource_ID, Trust_level, Marker, gene, source_phase,
         expected, dataset) |>
  mutate(v = TRUE) |>
  pivot_wider(names_from = dataset, values_from = v, values_fill = FALSE) |>
  rename(agrees_scSiS = `scSiS (ultra1+ultra2)`,
         agrees_labelFree = `labelFree (ultra2)`) |>
  mutate(agrees_in = case_when(agrees_scSiS & agrees_labelFree ~ "both datasets",
                               agrees_scSiS                    ~ "scSiS only",
                               TRUE                            ~ "labelFree only")) |>
  arrange(desc(agrees_scSiS & agrees_labelFree), marker_set, expected, Marker)

readr::write_csv(validated_panel,  res_path("validated_marker_panel_long.csv"))
readr::write_csv(validated_wide,   res_path("validated_marker_panel.csv"))

# --- B1: in-sample (circular - upper bound only) ----------------------------
agree_markers <- agreeing |>
  transmute(dataset, resource = marker_set, Resource_ID, Trust_level,
            Marker, phase = expected, gene) |>
  distinct()

panels_agree <- imap(built, function(b, nm) {
  make_panels(b, nm, filter(agree_markers, dataset == nm) |> select(-dataset))
})

panel_scores_agree <- imap(built, \(b, nm)
  score_panels(b, panels_agree[[nm]], label = "agreeing markers, in-sample")) |>
  bind_rows() |>
  mutate(call = call_of(p_kw, angle_offset))

# also pool every agreeing marker of a phase across resources -> one panel/phase
pooled_panels <- imap(built, function(b, nm) {
  m <- filter(agree_markers, dataset == nm) |>
    distinct(Marker, phase, gene) |>
    mutate(resource = "ALL resources pooled", Resource_ID = "pooled",
           Trust_level = NA_character_)
  make_panels(b, nm, m)
})

panel_scores_pooled <- imap(built, \(b, nm)
  score_panels(b, pooled_panels[[nm]], label = "agreeing markers, in-sample")) |>
  bind_rows() |>
  mutate(call = call_of(p_kw, angle_offset))

# --- B2: held out across instruments (scSiS only) ---------------------------
# Select the panel on one instrument's cells, score the other instrument's cells.
# Selection uses the same criterion as 03 (cycles, and peaks within 60 deg of the
# published phase) but computed on this matrix, so it is self-contained.
b_sc     <- built[["scSiS (ultra1+ultra2)"]]
machines <- unique(b_sc$cells$Machine)

select_markers_on <- function(b, idx, marker_tbl) {
  X <- b$X[idx, , drop = FALSE]; cc <- droplevels(b$cells$CC.Status[idx])
  if (nlevels(cc) < length(cc_levels)) return(marker_tbl[0, ])

  pg_map <- marker_tbl |>
    inner_join(b$pg_genes, by = "gene", relationship = "many-to-many") |>
    filter(Protein.Group %in% colnames(X)) |>
    distinct(resource, Resource_ID, Trust_level, Marker, gene, phase, Protein.Group)

  keep <- pmap_lgl(pg_map, function(..., Protein.Group, phase) {
    v <- X[, Protein.Group]
    if (sum(v > 0) < 30) return(FALSE)
    med <- tapply(v, cc, median)[cc_levels]
    if (anyNA(med)) return(FALSE)
    p <- suppressWarnings(kruskal.test(v, cc)$p.value)
    off <- circ_diff(preferred_phase(med)[["angle"]],
                     unname(expected_angle_of[phase]))
    isTRUE(p < 0.05) && isTRUE(off <= 60)
  })
  pg_map[keep, ]
}

held_out <- map(machines, function(m) {
  train <- which(b_sc$cells$Machine == m)
  test  <- which(b_sc$cells$Machine != m)
  sel <- select_markers_on(b_sc, train, distinct(prot_markers, resource, Resource_ID,
                                                 Trust_level, Marker, gene, phase))
  if (!nrow(sel)) return(NULL)

  pooled <- sel |>
    distinct(Marker, gene, phase, Protein.Group) |>
    mutate(resource = "ALL resources pooled", Resource_ID = "pooled",
           Trust_level = NA_character_)

  panels <- pooled |>
    group_by(resource, Resource_ID, Trust_level, phase) |>
    group_map(\(d, k) list(
      dataset = "scSiS (ultra1+ultra2)", resource = k$resource,
      Resource_ID = k$Resource_ID, Trust_level = k$Trust_level, phase = k$phase,
      n_markers = n_distinct(d$Marker), pgs = unique(d$Protein.Group)
    ))
  names(panels) <- map_chr(panels, \(p) paste(p$resource, p$phase, sep = " | "))

  score_panels(b_sc, panels, cell_idx = test,
               label = paste0("held out: selected on ", m)) |>
    mutate(selected_on = m, n_selected = nrow(sel))
}) |> compact() |> bind_rows()

if (nrow(held_out)) held_out <- held_out |> mutate(call = call_of(p_kw, angle_offset))

all_panels <- bind_rows(panel_scores, panel_scores_agree, panel_scores_pooled,
                        held_out) |>
  select(-med_profile)

readr::write_csv(all_panels, res_path("panel_score_summary.csv"))

message(sprintf("06: %d panels scored | validated list: %d markers (%d in both datasets)",
                nrow(all_panels), nrow(validated_wide),
                sum(validated_wide$agrees_scSiS & validated_wide$agrees_labelFree)))

# ===========================================================================
# Fig 11 - every set, full published lists
# ===========================================================================
call_levels <- c("peaks as expected", "peaks shifted", "peaks opposite",
                 "flat (no cycle signal)")
call_cols <- c("peaks as expected" = "#2a78d6", "peaks shifted" = "#eda100",
               "peaks opposite" = "#e34948", "flat (no cycle signal)" = "#c3c2b7")

fig11_df <- panel_scores |>
  mutate(call = factor(call, levels = call_levels),
         panel = paste0(resource, "  -  ", phase),
         phase = factor(phase, levels = names(expected_angle_of)))

fig11a <- ggplot(fig11_df, aes(angle_offset, fct_reorder(panel, -angle_offset),
                               colour = call)) +
  geom_vline(xintercept = c(60, 120), colour = pal$axis, linetype = "22") +
  geom_segment(aes(x = 0, xend = angle_offset, yend = after_stat(y)),
               colour = pal$grid, linewidth = 0.6) +
  geom_point(aes(size = n_matched)) +
  facet_wrap(~ dataset) +
  scale_colour_manual(values = call_cols, drop = FALSE) +
  scale_size_area(max_size = 5, name = "markers") +
  scale_x_continuous(breaks = c(0, 60, 120, 180), limits = c(0, 180)) +
  labs(subtitle = paste0("a  Does the panel score peak where the phase says it should?  (",
                         MIN_PANEL, "+ matched markers per panel)"),
       x = "offset of the panel score from the published phase (degrees)", y = NULL) +
  theme_cc() +
  guides(colour = guide_legend(order = 1), size = guide_legend(order = 2))

fig11b <- ggplot(fig11_df, aes(auc_earlyG1_vs_SG2, fct_reorder(panel, -angle_offset),
                               fill = phase)) +
  geom_vline(xintercept = 0.5, colour = pal$axis, linetype = "22") +
  geom_col(width = 0.6) +
  facet_wrap(~ dataset) +
  scale_fill_manual(values = phase_cols, drop = FALSE) +
  scale_x_continuous(limits = c(0, 1)) +
  labs(subtitle = "b  Same panels, ROC AUC for early G1 (G1-1/G1-2) vs S&G2",
       x = "AUC   (>0.5 = higher in S&G2)", y = NULL) +
  theme_cc()

fig11 <- plot_grid(
  draw_line_of_text("Brunner-style scoring (scanpy score_genes) applied to every proteomics marker set",
                    13, pal$ink, "bold"),
  plot_grid(fig11a, fig11b, ncol = 1, rel_heights = c(1, 1)),
  draw_line_of_text(paste("Panels are resource x harmonised phase. Score = mean(panel) -",
                          "mean(expression-matched controls), per cell."),
                    8, pal$muted),
  ncol = 1, rel_heights = c(0.05, 1, 0.03)
)

ggsave(fig_path("fig11_all_sets_score_genes.png"), fig11,
       width = 11, height = 2 + 0.34 * n_distinct(fig11_df$panel), dpi = 200,
       bg = pal$surface, limitsize = FALSE)

# ===========================================================================
# Fig 12 - the agreeing-marker panel, in-sample vs held out
# ===========================================================================
fig12_df <- bind_rows(
  panel_scores_pooled |> mutate(variant = "B1  in-sample (circular)"),
  if (nrow(held_out)) held_out |> mutate(variant = "B2  held out across instruments")
) |>
  filter(resource == "ALL resources pooled") |>
  mutate(call = factor(call, levels = call_levels),
         phase = factor(phase, levels = names(expected_angle_of)),
         lab = if_else(is.na(selected_on), as.character(dataset),
                       paste0("scSiS, selected on ", selected_on)))

fig12a <- ggplot(fig12_df, aes(angle_offset, fct_rev(phase), colour = call)) +
  geom_vline(xintercept = c(60, 120), colour = pal$axis, linetype = "22") +
  geom_point(aes(size = n_matched)) +
  # the right-hand strip is drawn rotated, so wrap it to fit the panel height
  facet_grid(variant ~ lab, scales = "free_y", space = "free_y",
             labeller = labeller(variant = label_wrap_gen(11))) +
  scale_colour_manual(values = call_cols, drop = FALSE) +
  scale_size_area(max_size = 5, name = "markers") +
  scale_x_continuous(breaks = c(0, 60, 120, 180), limits = c(0, 180)) +
  labs(subtitle = "a  Pooled panel of only the markers that behave as published",
       x = "offset of the panel score from the published phase (degrees)",
       y = "phase panel") +
  theme_cc() +
  theme(strip.text.y = element_text(size = 7))

fig12b <- ggplot(fig12_df, aes(auc_earlyG1_vs_SG2, fct_rev(phase), fill = phase)) +
  geom_vline(xintercept = 0.5, colour = pal$axis, linetype = "22") +
  geom_col(width = 0.6) +
  # the right-hand strip is drawn rotated, so wrap it to fit the panel height
  facet_grid(variant ~ lab, scales = "free_y", space = "free_y",
             labeller = labeller(variant = label_wrap_gen(11))) +
  scale_fill_manual(values = phase_cols, drop = FALSE, guide = "none") +
  scale_x_continuous(limits = c(0, 1)) +
  labs(subtitle = "b  Same panels, ROC AUC for early G1 vs S&G2",
       x = "AUC   (>0.5 = higher in S&G2)", y = "phase panel") +
  theme_cc() +
  theme(strip.text.y = element_text(size = 7))

fig12 <- plot_grid(
  draw_line_of_text("Scoring only the markers that do move as published",
                    13, pal$ink, "bold"),
  plot_grid(fig12a, fig12b, ncol = 1, rel_heights = c(1, 1)),
  draw_line_of_text(paste("B1 selects the markers on the same cells it then scores -",
                          "circular, so it is an upper bound, not a validation."),
                    8, pal$muted),
  draw_line_of_text(paste("B2 selects on one instrument and scores the other:",
                          "no cell and no instrument is shared between selection and test."),
                    8, pal$muted),
  ncol = 1, rel_heights = c(0.06, 1, 0.03, 0.03)
)

ggsave(fig_path("fig12_agreeing_markers_only.png"), fig12,
       width = 10, height = 8.5, dpi = 200, bg = pal$surface)

message("fig11, fig12 written")
