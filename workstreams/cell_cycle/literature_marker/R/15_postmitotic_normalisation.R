# ---------------------------------------------------------------------------
# 15_postmitotic_normalisation.R
# fig24 - the post-mitotic proteins and H1-4 across the FUCCI states, under both
# normalisations, with the cell-size context that explains the difference.
#
# Why these proteins:
#   TOP2A, UBE2C, KIF11, CKAP5  published G2/M, but they peak at G1-1 in our
#                               data (consensus_vs_measured.csv) - freshly
#                               divided cells still carrying undegraded mitotic
#                               protein. This is the "post-mitotic" group.
#   H1-4 (HIST1H1E)             the contrast: a replication-dependent histone,
#                               which is HALVED at division rather than
#                               degraded, so it should behave differently.
#   CCNB1                       the other contrast: the best-attested mitotic
#                               marker in the whole benchmark, and it peaks at
#                               S&G2 - approach to mitosis rather than time
#                               since it. AURKB behaves the same way.
#
# The point of the figure: G1-1 cells are the SMALLEST cells, so an unnormalised
# measurement (which scales with cell size) works against a G1-1 peak, while
# sum normalisation removes the size trend and lets the peak show. H1-4 goes the
# other way - the halving is real in absolute terms but partly cancels under sum,
# because numerator and denominator halve together.
#
# Uses BOTH normalisations by design, like 09 and 10. Run with
# .cfg_results <- "results_sum" so it sits with the current run.
# ---------------------------------------------------------------------------

source("R/lib_score_genes.R")
source("R/config.R")

DS    <- "scSiS (ultra1+ultra2)"          # the only substrate deep enough
NORMS <- c(none = "unnormalised (absolute amount)",
           sum  = "sum-normalised (fraction of proteome)")

# Order is the narrative: controls and the one real G1 protein first, then the
# carry-over group, then the two contrasts. The FUCCI reporters are in the
# search space under these exact names - canonical_symbol() leaves them alone,
# which is why they must NOT be looked up as "CDT1" / "GMNN".
# Strips carry only WHERE THE PROTEIN IS SUPPOSED TO BE HIGH - the published
# phase for the markers, the reporter's own biology for the two controls. No
# interpretation of what the traces then do; that is for the reader.
groups <- tibble::tribble(
  ~gene,      ~grp,
  "RFP_CDT1", "expected high: G1",
  "GFP_GMNN", "expected high: S / G2",
  "HNRNPA1",  "expected high: G1",
  "TOP2A",    "expected high: G2/M",
  "UBE2C",    "expected high: G2/M",
  "KIF11",    "expected high: G2/M",
  "CKAP5",    "expected high: G2/M",
  # H1-4 deliberately blank: its only published call is Brunner's G1, which is
  # a replication-dependent histone annotated from a bulk fold-change ranking.
  # Stating an expectation we do not stand behind would be worse than none.
  "H1-4",     "",
  "CCNB1",    "expected high: G2/M") |>
  mutate(gene = ifelse(grepl("^(RFP|GFP)_", gene), gene, canonical_symbol(gene)),
         # a blank second line, not a missing one, so all strips stay the same height
         label = paste0(gene, "\n", ifelse(nzchar(grp), grp, " ")))

grp_levels  <- unique(groups$grp)
gene_levels <- groups$gene
lab_levels  <- groups$label

# --- per-state profiles under each normalisation ----------------------------
# Median of the LINEAR abundance per state, then divided by the mean across the
# six states, so 1.0 = the cycle average for that protein. Scaling to the mean
# rather than to G1-1 is deliberate: a G1-1-relative scale pins every line to 1
# at G1-1 and hides the very peak the figure is about.
profile_one <- function(nrm) {
  b <- build_matrix(datasets[[DS]], DS, cell_norm = nrm)
  pg <- b$pg_genes |> filter(gene %in% gene_levels)

  prof <- map(seq_len(nrow(pg)), function(i) {
    v <- expm1(b$X[, pg$Protein.Group[i]])          # back to linear
    m <- tapply(v, b$cells$CC.Status, median)[cc_levels]
    tibble(gene = pg$gene[i], state = factor(cc_levels, levels = cc_levels),
           med = as.numeric(m), rel_mean = as.numeric(m / mean(m)),
           rel_g11 = as.numeric(m / m[1]))
  }) |> bind_rows() |> mutate(cell_norm = nrm)

  # cell-size context: total signal per cell and FSC-W, per state
  size <- tibble(state = b$cells$CC.Status,
                 total = rowSums(expm1(b$X)), fsc = b$cells$fsc_w) |>
    group_by(state) |>
    summarise(total = median(total), fsc = median(fsc, na.rm = TRUE), .groups = "drop") |>
    mutate(cell_norm = nrm,
           total_rel = total / total[state == "G1-1"],
           fsc_rel   = fsc / fsc[state == "G1-1"])

  list(prof = prof, size = size)
}

runs <- map(names(NORMS), profile_one) |> setNames(names(NORMS))
prof <- map(runs, "prof") |> bind_rows() |>
  left_join(groups, by = "gene") |>
  mutate(gene = factor(gene, levels = gene_levels),
         grp = factor(grp, levels = grp_levels),
         label = factor(label, levels = lab_levels),
         cell_norm = factor(cell_norm, levels = names(NORMS)))

missing <- setdiff(gene_levels, unique(as.character(prof$gene)))
if (length(missing)) message("!! not quantified, dropped: ", paste(missing, collapse = ", "))
size <- map(runs, "size") |> bind_rows() |>
  mutate(cell_norm = factor(cell_norm, levels = names(NORMS)))

norm_cols <- c(none = pal$s2, sum = pal$s1)

# --- the division step, annotated straight onto each trace ------------------
# G1-1 / S&G2 is the step across mitosis. Printed in-panel rather than as a
# separate bar chart so the number sits next to the shape it describes.
div <- prof |>
  group_by(gene, label, grp, cell_norm) |>
  summarise(ratio = med[state == "G1-1"] / med[state == "S&G2"], .groups = "drop") |>
  mutate(txt = sprintf("%s  %.2f", ifelse(cell_norm == "none", "unnorm", "sum   "), ratio),
         y_at = ifelse(cell_norm == "none", 1, 2))          # stacked label rows

# --- a: the profiles --------------------------------------------------------
fig_a <- ggplot(prof, aes(state, rel_mean, colour = cell_norm, group = cell_norm)) +
  geom_hline(yintercept = 1, colour = pal$axis, linetype = "22") +
  geom_line(linewidth = 0.9) +
  geom_point(size = 1.9) +
  geom_text(data = div, aes(x = 6.4, y = Inf, label = txt, colour = cell_norm,
                            vjust = 1.2 + 1.3 * (y_at - 1)),
            inherit.aes = FALSE, hjust = 1, size = 2.6, family = "mono",
            show.legend = FALSE) +
  facet_wrap(~ label, nrow = 3) +
  scale_colour_manual(values = norm_cols, labels = NORMS, name = NULL) +
  # headroom at the top so the in-panel ratio labels never sit on the data
  # (GFP_GMNN peaks at the right edge, exactly where the labels go)
  scale_y_continuous(trans = "log2", breaks = c(0.25, 0.5, 0.7, 1, 1.4, 2, 4),
                     expand = expansion(mult = c(0.06, 0.30))) +
  labs(subtitle = paste0("a  Median abundance per FUCCI state, relative to that protein's cycle average (log2 axis). ",
                         DS, ".  Numbers = G1-1 / S&G2, the step across division"),
       x = NULL, y = "relative to cycle average") +
  theme_cc() +
  theme(axis.text.x = element_text(angle = 35, hjust = 1),
        strip.text = element_text(face = "bold", size = 7.5, lineheight = 1.1))

# --- b: why - the cells themselves grow -------------------------------------
ctx <- bind_rows(
  size |> filter(cell_norm == "none") |> transmute(state, value = total_rel,
                                                   what = "total protein signal per cell"),
  size |> filter(cell_norm == "none") |> transmute(state, value = fsc_rel,
                                                   what = "FSC-W (cell size proxy)"),
  size |> filter(cell_norm == "sum")  |> transmute(state, value = total_rel,
                                                   what = "total signal after sum normalisation"))

fig_b <- ggplot(ctx, aes(state, value, colour = what, group = what)) +
  geom_hline(yintercept = 1, colour = pal$axis, linetype = "22") +
  geom_line(linewidth = 0.9) + geom_point(size = 1.9) +
  scale_colour_manual(values = c("total protein signal per cell" = pal$s2,
                                 "FSC-W (cell size proxy)" = pal$ink2,
                                 "total signal after sum normalisation" = pal$s1),
                      name = NULL) +
  labs(subtitle = "b  Total protein signal per cell, and FSC-W, per state (median, relative to G1-1)",
       x = NULL, y = "median, relative to G1-1") +
  theme_cc() +
  theme(axis.text.x = element_text(angle = 35, hjust = 1),
        legend.position = "top", legend.direction = "horizontal")

# draw_label does not wrap, so the footer is split by hand
foot <- strwrap(paste("Strips give the phase each protein is published to be high in; the FUCCI reporters carry their own",
                      "expected phase. Numbers per panel are the median ratio G1-1 / S&G2, the step across division:",
                      "1.00 = no change, 0.50 = an exact halving. Bulk total signal falls to 0.61 across that step."),
                width = 150)

fig24 <- plot_grid(
  draw_line_of_text("Marker traces across the FUCCI states: unnormalised vs sum-normalised",
                    13, pal$ink, "bold"),
  fig_a,
  fig_b,
  plot_grid(plotlist = lapply(foot, draw_line_of_text, size = 8, colour = pal$muted), ncol = 1),
  ncol = 1, rel_heights = c(0.05, 1.7, 0.55, 0.035 * length(foot)))

ggsave(fig_path("fig24_postmitotic_normalisation.png"), fig24,
       width = 11.5, height = 11.5, dpi = 200, bg = pal$surface)

readr::write_csv(prof |> select(gene, grp, cell_norm, state, med, rel_mean, rel_g11),
                 res_path("postmitotic_profiles.csv"))
readr::write_csv(div |> select(gene, grp, cell_norm, ratio),
                 res_path("postmitotic_division_ratio.csv"))

message("15 done: fig24 + postmitotic_profiles.csv")
print(div |> tidyr::pivot_wider(names_from = cell_norm, values_from = ratio) |>
        as.data.frame(), digits = 2)
print(size |> select(cell_norm, state, total_rel, fsc_rel) |> as.data.frame(), digits = 3)
