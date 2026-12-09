# ---------------------------------------------------------------------------
# 07_normalisation_comparison.R
# Should we put a per-cell normalisation back in before looking at the cycle?
#
# The published marker expectations are COMPOSITIONAL - they come from equal-load
# bulk (Aviner -> Brunner), population proteomics (Kelly), or RNA (Whitfield,
# Tirosh, peco): "what fraction of the proteome is this protein". Our
# Log10.Abundance is closer to absolute content. A G1 protein is a larger
# FRACTION of a small G1 cell but a smaller ABSOLUTE amount than in a big G2
# cell, so testing a compositional claim against absolute content should invert
# exactly the G1 panels. fig11 shows that inversion. This script tests whether
# per-cell normalisation removes it.
#
# Three settings, everything else held fixed:
#   none   - current pipeline
#   median - each cell divided by its own median detected intensity
#   sum    - each cell divided by its own total intensity (composition)
#
# Two levels of evidence:
#   1. panel level  - score_genes panels (as in fig11)
#   2. marker level - the per-marker calls of 03 (as in fig7/fig9)
# ---------------------------------------------------------------------------

source("R/lib_score_genes.R")
source("R/00_marker_table.R")

source("R/config.R")

norms <- c("none", "median", "sum")
MIN_PANEL <- 3

prot_markers <- markers_all |>
  filter(Modality == "Protein", !is.na(phase)) |>
  transmute(resource = Marker_set, Resource_ID, Trust_level, Marker,
            phase = as.character(phase), gene = canonical_symbol(Marker)) |>
  distinct()

# ---------------------------------------------------------------------------
# 1. panel level
# ---------------------------------------------------------------------------
summarise_score <- function(score, cells, expected_phase) {
  keep <- is.finite(score)
  s <- score[keep]; cc <- droplevels(cells$CC.Status[keep])
  if (nlevels(cc) < length(cc_levels)) return(NULL)
  med <- tapply(s, cc, median)[cc_levels]
  pp  <- preferred_phase(med)
  ea  <- unname(expected_angle_of[expected_phase])
  early <- cells$CC.Status[keep] %in% c("G1-1", "G1-2")
  late  <- cells$CC.Status[keep] == "S&G2"
  tibble(peak_state = cc_levels[which.max(med)],
         amplitude = diff(range(med)),
         obs_angle = pp[["angle"]],
         angle_offset = circ_diff(pp[["angle"]], ea),
         p_kw = kruskal.test(s, cc)$p.value,
         auc_earlyG1_vs_SG2 = auc_rank(s[early | late], late[early | late]),
         rho_fscw = cor(s, cells$fsc_w[keep], method = "spearman"))
}

call_of <- function(p, offset) {
  case_when(p >= 0.05     ~ "flat (no cycle signal)",
            offset <= 60  ~ "peaks as expected",
            offset <= 120 ~ "peaks shifted",
            TRUE          ~ "peaks opposite")
}

panel_by_norm <- map(norms, function(nrm) {
  imap(datasets, function(path, dname) {
    b <- build_matrix(path, dname, cell_norm = nrm)
    pg_of <- function(syms) {
      b$pg_genes |> filter(gene %in% syms) |> pull(Protein.Group) |> unique()
    }
    prot_markers |>
      group_by(resource, Resource_ID, Trust_level, phase) |>
      group_map(function(d, k) {
        pgs <- pg_of(d$gene)
        if (length(pgs) < MIN_PANEL) return(NULL)
        sc <- score_genes(b$X, pgs)
        s  <- summarise_score(sc$score, b$cells, k$phase)
        if (is.null(s)) return(NULL)
        bind_cols(tibble(cell_norm = nrm, dataset = dname, resource = k$resource,
                         phase = k$phase, n_matched = length(pgs)), s)
      }) |> compact() |> bind_rows()
  }) |> bind_rows()
}) |> bind_rows() |>
  mutate(call = call_of(p_kw, angle_offset),
         cell_norm = factor(cell_norm, levels = norms))

readr::write_csv(panel_by_norm, res_path("normalisation_comparison_panels.csv"))

# ---------------------------------------------------------------------------
# 2. marker level - re-run 03 under each setting
# ---------------------------------------------------------------------------
marker_by_norm <- map(norms, function(nrm) {
  .cell_norm_override <<- nrm
  local_env <- new.env(parent = globalenv())
  sys.source("R/03_marker_behaviour_in_data.R", envir = local_env, chdir = FALSE)
  get("behaviour", envir = local_env) |> mutate(cell_norm = nrm)
}) |> bind_rows() |>
  mutate(cell_norm = factor(cell_norm, levels = norms))
rm(.cell_norm_override, envir = globalenv())

marker_calls <- marker_by_norm |>
  count(cell_norm, dataset, marker_set, call) |>
  pivot_wider(names_from = call, values_from = n, values_fill = 0)

marker_fscw <- marker_by_norm |>
  group_by(cell_norm, dataset) |>
  summarise(n = n(), median_rho_fscw = median(rho_fscw),
            frac_gt_0.2 = mean(rho_fscw > 0.2),
            cor_fucci_fscw = cor(rho_fucci, rho_fscw), .groups = "drop")

readr::write_csv(marker_by_norm |> select(-any_of("med")),
                 res_path("normalisation_comparison_markers.csv"))
readr::write_csv(marker_fscw, res_path("normalisation_comparison_fscw.csv"))

message("07 done")

# ===========================================================================
# Fig 13
# ===========================================================================
call_levels <- c("peaks as expected", "peaks shifted", "peaks opposite",
                 "flat (no cycle signal)")
call_cols <- c("peaks as expected" = "#2a78d6", "peaks shifted" = "#eda100",
               "peaks opposite" = "#e34948", "flat (no cycle signal)" = "#c3c2b7")

fig13_df <- panel_by_norm |>
  mutate(call = factor(call, levels = call_levels),
         panel = paste0(resource, "  -  ", phase))

ord13 <- fig13_df |>
  filter(cell_norm == "none") |>
  group_by(panel) |> summarise(o = mean(angle_offset), .groups = "drop")

fig13a <- fig13_df |>
  left_join(ord13, by = "panel") |>
  ggplot(aes(angle_offset, fct_reorder(panel, -o), colour = call)) +
  geom_vline(xintercept = c(60, 120), colour = pal$axis, linetype = "22") +
  geom_point(aes(size = n_matched)) +
  facet_grid(dataset ~ cell_norm, scales = "free_y", space = "free_y") +
  scale_colour_manual(values = call_cols, drop = FALSE) +
  scale_size_area(max_size = 4.5, name = "markers") +
  scale_x_continuous(breaks = c(0, 60, 120, 180), limits = c(0, 180)) +
  labs(subtitle = "a  Panel score offset from the published phase, under three per-cell normalisations",
       x = "offset (degrees)", y = NULL) +
  theme_cc() +
  theme(strip.text.y = element_text(size = 7))

fscw_df <- bind_rows(
  panel_by_norm |> transmute(cell_norm, dataset, level = "panel scores",
                             rho = rho_fscw),
  marker_by_norm |> transmute(cell_norm, dataset, level = "single markers",
                              rho = rho_fscw)
)

fig13b <- ggplot(fscw_df, aes(rho, cell_norm, fill = level)) +
  geom_vline(xintercept = 0, colour = pal$axis) +
  geom_boxplot(outlier.size = 0.6, outlier.colour = pal$muted,
               linewidth = 0.35, colour = pal$ink2, width = 0.62) +
  facet_wrap(~ dataset) +
  scale_fill_manual(values = c(`panel scores` = pal$s1, `single markers` = pal$s2)) +
  labs(subtitle = "b  How much cell-size signal is left (Spearman rho with FSC-W)",
       x = "rho with FSC-W", y = NULL) +
  theme_cc()

counts13 <- marker_by_norm |>
  filter(dataset == "scSiS (ultra1+ultra2)") |>
  count(cell_norm, call) |>
  mutate(call = factor(recode(call,
      "cycles as expected" = "peaks as expected",
      "cycles, shifted" = "peaks shifted",
      "cycles, opposite phase" = "peaks opposite",
      "flat (no cycle signal)" = "flat (no cycle signal)"), levels = call_levels))

fig13c <- ggplot(counts13, aes(n, fct_rev(cell_norm), fill = call)) +
  geom_col(width = 0.6, colour = pal$surface, linewidth = 0.7,
           position = position_stack(reverse = TRUE)) +
  geom_text(aes(label = n, colour = call == "flat (no cycle signal)"),
            position = position_stack(reverse = TRUE, vjust = 0.5), size = 3.1,
            show.legend = FALSE) +
  scale_fill_manual(values = call_cols, drop = FALSE) +
  scale_colour_manual(values = c(`FALSE` = pal$surface, `TRUE` = pal$ink)) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.02))) +
  labs(subtitle = "c  Single-marker calls in scSiS, all proteomics sets pooled",
       x = "markers tested", y = NULL) +
  theme_cc()

fig13 <- plot_grid(
  draw_line_of_text("Does a per-cell normalisation belong back in the pipeline?",
                    13, pal$ink, "bold"),
  plot_grid(fig13a, fig13b, fig13c, ncol = 1, rel_heights = c(1.55, 0.65, 0.6)),
  draw_line_of_text(paste("none = current pipeline; median = each cell / its median",
                          "detected intensity; sum = each cell / its total intensity."),
                    8, pal$muted),
  ncol = 1, rel_heights = c(0.045, 1, 0.028)
)

ggsave(fig_path("fig13_normalisation_comparison.png"), fig13,
       width = 11, height = 13, dpi = 200, bg = pal$surface)

message("fig13 written")
