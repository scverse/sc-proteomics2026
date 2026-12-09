# ---------------------------------------------------------------------------
# 08_early_g1_exclusion.R
# Hypothesis under test: the G1 panels fail because the early-G1 bins (G1-1, and
# maybe G1-2) hold freshly post-mitotic cells that still look mitotic, so the
# "G1" end of the axis is contaminated. If so, dropping them should let the G1
# markers behave.
#
# Two things have to be right for this test to mean anything:
#
# 1. GEOMETRY. The 6 FUCCI states are a circle and the resultant-vector angle in
#    03/06/07 assumes the full circle. Drop G1-1 (and G1-2) and the retained axis
#    is an ARC, monotone in cycle time (G1-3 -> ... -> S&G2), so the angle is no
#    longer defined. On an arc the natural statistic is a rank correlation with
#    cycle order, and the published expectation collapses to a SIGN:
#      G1 markers should FALL across the retained arc; G1/S, S, G2, G2/M should
#      RISE; M/G1 is ambiguous once the wrap-around is cut out and is reported
#      but not scored.
#
# 2. AMPLITUDE. An angle (or a sign) computed from a flat profile is noise. With
#    365 cells the Kruskal-Wallis test calls tiny ripples significant, so every
#    panel here also carries an effect size (state-median range / within-state SD)
#    and is flagged unreliable below EFFECT_MIN.
# ---------------------------------------------------------------------------

source("R/lib_score_genes.R")
source("R/00_marker_table.R")

source("R/config.R")

MIN_PANEL  <- 3
EFFECT_MIN <- 0.25          # state-median range / within-state SD
# A sign read off a near-zero correlation is not a direction. Without this,
# HNRNPA1 (rho = +0.04, peak state G1-3) and NASP (rho = +0.02) were being called
# "moves the wrong way" when they simply have no trend.
RHO_MIN    <- 0.10

subsets <- list(
  `all 6 states`        = cc_levels,
  `drop G1-1`           = setdiff(cc_levels, "G1-1"),
  `drop G1-1 and G1-2`  = setdiff(cc_levels, c("G1-1", "G1-2"))
)

# sign the published phase predicts across a monotone G1 -> S&G2 arc
expected_sign_of <- c(G1 = -1, `G1/S` = 1, S = 1, G2 = 1, `G2/M` = 1, `M/G1` = NA)

prot_markers <- markers_all |>
  filter(Modality == "Protein", !is.na(phase)) |>
  transmute(resource = Marker_set, Resource_ID, Trust_level, Marker,
            phase = as.character(phase), gene = canonical_symbol(Marker)) |>
  distinct()

# ---------------------------------------------------------------------------
# evaluate one score vector on one subset of states
# ---------------------------------------------------------------------------
eval_on_arc <- function(score, cells, states, expected_phase) {
  keep <- is.finite(score) & cells$CC.Status %in% states
  s  <- score[keep]
  cc <- factor(as.character(cells$CC.Status[keep]), levels = states)
  if (nlevels(droplevels(cc)) < length(states) || length(s) < 30) return(NULL)

  med    <- tapply(s, cc, median)[states]
  within <- sd(unlist(lapply(split(s, cc), \(v) v - median(v))))
  rho    <- suppressWarnings(cor(s, as.integer(cc), method = "spearman"))

  es <- expected_sign_of[[expected_phase]]
  tibble(
    n_cells    = length(s),
    peak_state = states[which.max(med)],
    amplitude  = diff(range(med)),
    effect     = diff(range(med)) / within,
    rho_order  = rho,
    p_kw       = kruskal.test(s, cc)$p.value,
    expected_sign = es,
    sign_ok    = if (is.na(es)) NA else sign(rho) == es,
    med_profile = list(round(med, 4))
  )
}

score_all <- function(nrm) {
  imap(datasets, function(path, dname) {
    b <- build_matrix(path, dname, cell_norm = nrm)
    pg_of <- function(s) {
      b$pg_genes |> filter(gene %in% s) |> pull(Protein.Group) |> unique()
    }

    # --- panels ---
    panel_rows <- prot_markers |>
      group_by(resource, Resource_ID, Trust_level, phase) |>
      group_map(function(d, k) {
        pgs <- pg_of(d$gene)
        if (length(pgs) < MIN_PANEL) return(NULL)
        sc <- score_genes(b$X, pgs)$score
        imap(subsets, function(states, sname) {
          e <- eval_on_arc(sc, b$cells, states, k$phase)
          if (is.null(e)) return(NULL)
          bind_cols(tibble(cell_norm = nrm, dataset = dname, level = "panel",
                           resource = k$resource, phase = k$phase,
                           n_markers = length(pgs), states = sname), e)
        }) |> compact() |> bind_rows()
      }) |> bind_rows()

    # --- single markers, so a real G1 marker cannot hide inside a flat panel ---
    marker_rows <- prot_markers |>
      inner_join(b$pg_genes, by = "gene", relationship = "many-to-many") |>
      filter(Protein.Group %in% colnames(b$X)) |>
      distinct(resource, phase, Marker, Protein.Group) |>
      pmap(function(resource, phase, Marker, Protein.Group) {
        v <- b$X[, Protein.Group]
        if (sum(v > 0) < 30) return(NULL)
        imap(subsets, function(states, sname) {
          e <- eval_on_arc(v, b$cells, states, phase)
          if (is.null(e)) return(NULL)
          bind_cols(tibble(cell_norm = nrm, dataset = dname, level = "marker",
                           resource = resource, phase = phase, Marker = Marker,
                           n_markers = 1L, states = sname), e)
        }) |> compact() |> bind_rows()
      }) |> compact() |> bind_rows()

    bind_rows(panel_rows, marker_rows)
  }) |> bind_rows()
}

arc <- bind_rows(score_all("none"), score_all("sum")) |>
  mutate(states = factor(states, levels = names(subsets)),
         cell_norm = factor(cell_norm, levels = c("none", "sum")),
         reliable = effect >= EFFECT_MIN & abs(rho_order) >= RHO_MIN,
         verdict = case_when(
           !reliable        ~ "flat / no trend",
           is.na(sign_ok)   ~ "no directional expectation",
           sign_ok          ~ "moves as published",
           TRUE             ~ "moves the wrong way"))

readr::write_csv(select(arc, -med_profile), res_path("early_g1_exclusion.csv"))

# --- the headline question: do the G1 markers improve when early G1 is cut? ---
g1_summary <- arc |>
  filter(level == "marker", phase == "G1", dataset == "scSiS (ultra1+ultra2)") |>
  count(cell_norm, states, verdict)

panel_summary <- arc |>
  filter(level == "panel", dataset == "scSiS (ultra1+ultra2)") |>
  select(cell_norm, resource, phase, n_markers, states, effect, rho_order, verdict)

message("08 done")

# ===========================================================================
# Fig 14
# ===========================================================================
v_levels <- c("moves as published", "moves the wrong way",
              "flat / no trend", "no directional expectation")
v_cols <- c("moves as published" = "#2a78d6", "moves the wrong way" = "#e34948",
            "flat / no trend" = "#c3c2b7",
            "no directional expectation" = "#eda100")

fig14_df <- arc |>
  filter(level == "panel", dataset == "scSiS (ultra1+ultra2)") |>
  mutate(verdict = factor(verdict, levels = v_levels),
         panel = paste0(resource, "  -  ", phase))

fig14a <- ggplot(fig14_df, aes(rho_order, fct_rev(panel), colour = verdict)) +
  geom_vline(xintercept = 0, colour = pal$axis) +
  geom_point(aes(size = effect)) +
  facet_grid(cell_norm ~ states) +
  scale_colour_manual(values = v_cols, drop = FALSE) +
  scale_size_area(max_size = 4.5, name = "effect size") +
  scale_x_continuous(limits = c(-1, 1), breaks = c(-1, -0.5, 0, 0.5, 1)) +
  labs(subtitle = paste0("a  Panel score vs cycle order on the retained arc (scSiS).",
                         "  G1 panels should be NEGATIVE, all others positive."),
       x = "Spearman rho with cycle order", y = NULL) +
  theme_cc() +
  theme(strip.text.y = element_text(size = 7))

fig14b_df <- arc |>
  filter(level == "marker", dataset == "scSiS (ultra1+ultra2)",
         phase %in% c("G1", "G1/S", "S", "G2", "G2/M")) |>
  mutate(verdict = factor(verdict, levels = v_levels),
         phase = factor(phase, levels = names(expected_angle_of))) |>
  count(cell_norm, states, phase, verdict)

fig14b <- ggplot(fig14b_df, aes(n, fct_rev(phase), fill = verdict)) +
  geom_col(width = 0.62, colour = pal$surface, linewidth = 0.6,
           position = position_stack(reverse = TRUE)) +
  facet_grid(cell_norm ~ states) +
  scale_fill_manual(values = v_cols, drop = FALSE) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.02))) +
  labs(subtitle = "b  Single markers, grouped by their published phase (scSiS)",
       x = "markers", y = NULL) +
  theme_cc() +
  theme(strip.text.y = element_text(size = 7))

prof_df <- arc |>
  filter(level == "panel", dataset == "scSiS (ultra1+ultra2)",
         states == "all 6 states", phase %in% c("G1", "G1/S", "S", "G2/M")) |>
  mutate(p = map(med_profile, \(m) tibble(state = names(m), med = as.numeric(m)))) |>
  unnest(p) |>
  group_by(cell_norm, resource, phase) |>
  mutate(centred = med - mean(med)) |>
  ungroup() |>
  mutate(state = factor(state, levels = cc_levels),
         panel = paste0(resource, " - ", phase))

fig14c <- ggplot(prof_df, aes(state, centred, colour = phase, group = panel)) +
  geom_hline(yintercept = 0, colour = pal$axis, linetype = "22") +
  geom_line(linewidth = 0.8) +
  geom_point(size = 1.8) +
  facet_grid(cell_norm ~ phase) +
  scale_colour_manual(values = phase_cols, guide = "none") +
  labs(subtitle = paste0("c  The profiles themselves, mean-centred so shape is visible.",
                         "  Note the y range: the G1 panels barely move."),
       x = NULL, y = "panel score - its own mean") +
  theme_cc() +
  theme(axis.text.x = element_text(angle = 35, hjust = 1),
        strip.text.y = element_text(size = 7))

fig14 <- plot_grid(
  draw_line_of_text("Does excluding the post-mitotic early-G1 cells rescue the G1 markers?",
                    13, pal$ink, "bold"),
  plot_grid(fig14a, fig14b, fig14c, ncol = 1, rel_heights = c(1.15, 0.85, 0.95)),
  draw_line_of_text(paste0("On a truncated axis the resultant-vector angle is undefined, so ",
                           "the statistic is rank correlation with cycle order and the ",
                           "expectation is a sign."),
                    8, pal$muted),
  draw_line_of_text(paste0("effect size = range of state medians / within-state SD; below ",
                           EFFECT_MIN, " the direction is not interpretable."),
                    8, pal$muted),
  ncol = 1, rel_heights = c(0.05, 1, 0.028, 0.028)
)

ggsave(fig_path("fig14_early_g1_exclusion.png"), fig14,
       width = 12, height = 13, dpi = 200, bg = pal$surface, limitsize = FALSE)

message("fig14 written")
