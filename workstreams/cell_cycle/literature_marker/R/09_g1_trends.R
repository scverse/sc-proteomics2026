# ---------------------------------------------------------------------------
# 09_g1_trends.R
# What happens to proteins ACROSS G1 (G1-1 -> G1-2 -> G1-3 -> G1-4), and can we
# tell apart the two ways a protein can go down?
#
#   degradation - the absolute amount falls. Falls in BOTH normalisations.
#   dilution    - the absolute amount is roughly constant while the cell grows
#                 around it, so only the FRACTION falls. Flat unnormalised,
#                 negative under sum.
#   synthesis   - rises faster than bulk. Positive in both.
#   bulk-scaling- rises with the cell. Positive unnormalised, flat under sum.
#
# Running both normalisations is what makes the distinction possible, which is
# why this script deliberately uses both rather than the configured default.
#
# Positive controls: the FUCCI reporters are in the search space as RFP_CDT1 and
# GFP_GMNN. RFP-CDT1 must accumulate through G1 and drop at the G1/S transition;
# GFP-geminin must stay low through G1 and rise in S/G2. If those two do not come
# out right, nothing else here is trustworthy.
# ---------------------------------------------------------------------------

source("R/lib_score_genes.R")
source("R/00_marker_table.R")
source("R/config.R")

G1_STATES <- c("G1-1", "G1-2", "G1-3", "G1-4")
FLAT      <- 0.10          # |rho| below this counts as no trend
MIN_CELLS <- 30

reporters <- c("RFP_CDT1", "GFP_GMNN")

prot_markers <- markers_all |>
  filter(Modality == "Protein", !is.na(phase)) |>
  transmute(resource = Marker_set, Marker, phase = as.character(phase),
            gene = canonical_symbol(Marker)) |>
  distinct()

# --- rho across G1, and across the whole cycle, under both normalisations ----
trend_one <- function(dname, path, nrm) {
  b <- build_matrix(path, dname, cell_norm = nrm)

  ig  <- b$cells$CC.Status %in% G1_STATES
  Xg  <- b$X[ig, , drop = FALSE]
  ccg <- as.integer(factor(as.character(b$cells$CC.Status[ig]), levels = G1_STATES))
  cca <- as.integer(b$cells$CC.Status)

  keep <- colSums(Xg > 0) >= MIN_CELLS
  rg <- apply(Xg[, keep, drop = FALSE], 2,
              \(v) suppressWarnings(cor(v, ccg, method = "spearman")))
  ra <- apply(b$X[, keep, drop = FALSE], 2,
              \(v) suppressWarnings(cor(v, cca, method = "spearman")))

  tibble(dataset = dname, cell_norm = nrm, Protein.Group = names(rg),
         rho_G1 = as.numeric(rg), rho_cycle = as.numeric(ra)) |>
    left_join(distinct(b$pg_genes), by = "Protein.Group",
              relationship = "many-to-many")
}

trends <- imap(datasets, function(path, dname) {
  map(c("none", "sum"), \(n) trend_one(dname, path, n)) |> bind_rows()
}) |> bind_rows()

# --- classify the G1 behaviour, using both normalisations -------------------
wide <- trends |>
  select(dataset, gene, Protein.Group, cell_norm, rho_G1) |>
  pivot_wider(names_from = cell_norm, values_from = rho_G1,
              names_prefix = "rho_G1_") |>
  filter(!is.na(rho_G1_none), !is.na(rho_G1_sum)) |>
  mutate(
    g1_class = case_when(
      rho_G1_none < -FLAT & rho_G1_sum < -FLAT ~ "degraded through G1",
      abs(rho_G1_none) <= FLAT & rho_G1_sum < -FLAT ~ "diluted by growth",
      rho_G1_none >  FLAT & rho_G1_sum >  FLAT ~ "synthesised faster than bulk",
      rho_G1_none >  FLAT & abs(rho_G1_sum) <= FLAT ~ "scales with the cell",
      TRUE ~ "other / no clear trend"),
    is_marker = gene %in% prot_markers$gene,
    is_reporter = gene %in% reporters)

readr::write_csv(wide, res_path("g1_trends.csv"))

class_counts <- wide |> count(dataset, g1_class) |>
  group_by(dataset) |> mutate(frac = n / sum(n)) |> ungroup()

# --- the global picture, per normalisation ----------------------------------
global <- trends |>
  group_by(dataset, cell_norm) |>
  summarise(n = n(),
            rising  = mean(rho_G1 >  FLAT),
            falling = mean(rho_G1 < -FLAT),
            flat    = mean(abs(rho_G1) <= FLAT),
            median_rho = median(rho_G1), .groups = "drop")

rep_tbl <- trends |> filter(gene %in% reporters) |>
  select(dataset, cell_norm, gene, rho_G1, rho_cycle) |> arrange(gene, dataset, cell_norm)

message("09 done")
print(as.data.frame(global), digits = 2)
print(as.data.frame(rep_tbl), digits = 2)

# ===========================================================================
# Fig 15
# ===========================================================================
cls_levels <- c("degraded through G1", "diluted by growth",
                "synthesised faster than bulk", "scales with the cell",
                "other / no clear trend")
cls_cols <- c("degraded through G1" = "#e34948", "diluted by growth" = "#eda100",
              "synthesised faster than bulk" = "#2a78d6",
              "scales with the cell" = "#1baf7a",
              "other / no clear trend" = "#c3c2b7")

sc <- wide |> filter(dataset == "scSiS (ultra1+ultra2)") |>
  mutate(g1_class = factor(g1_class, levels = cls_levels))

lab <- sc |>
  filter(is_reporter |
           gene %in% canonical_symbol(c("TOP2A", "MKI67", "HIST1H1E", "PCNA",
                                        "CCNB1", "UBE2C", "CANX")))

fig15a <- ggplot(sc, aes(rho_G1_none, rho_G1_sum)) +
  geom_hline(yintercept = c(-FLAT, FLAT), colour = pal$grid, linetype = "22") +
  geom_vline(xintercept = c(-FLAT, FLAT), colour = pal$grid, linetype = "22") +
  geom_point(aes(colour = g1_class), size = 0.9, alpha = 0.55) +
  geom_point(data = lab, colour = pal$ink, size = 2.2) +
  ggrepel::geom_text_repel(data = lab, aes(label = gene), size = 3,
                           colour = pal$ink2, seed = 1, box.padding = 0.4,
                           min.segment.length = 0.2, max.overlaps = 20) +
  scale_colour_manual(values = cls_cols, drop = FALSE,
                      guide = guide_legend(override.aes = list(size = 2.6, alpha = 1))) +
  coord_equal(xlim = c(-1, 1), ylim = c(-1, 1)) +
  labs(subtitle = paste0("a  Every protein: trend across G1-1 -> G1-4, unnormalised (x) vs sum-normalised (y).  ",
                         nrow(sc), " proteins, scSiS"),
       x = "rho with G1 order — unnormalised (absolute amount)",
       y = "rho with G1 order — sum-normalised (fraction)") +
  theme_cc()

fig15b <- ggplot(class_counts, aes(frac, fct_rev(factor(g1_class, levels = cls_levels)),
                                   fill = factor(g1_class, levels = cls_levels))) +
  geom_col(width = 0.62) +
  geom_text(aes(label = n), hjust = -0.2, size = 3, colour = pal$ink2) +
  facet_wrap(~ dataset) +
  scale_fill_manual(values = cls_cols, guide = "none", drop = FALSE) +
  scale_x_continuous(labels = scales::percent, expand = expansion(mult = c(0, 0.14))) +
  labs(subtitle = "b  How the proteome splits", x = "of proteins tested", y = NULL) +
  theme_cc()

prof <- imap(datasets, function(path, dname) {
  map(c("none", "sum"), function(nrm) {
    b <- build_matrix(path, dname, cell_norm = nrm)
    pg <- b$pg_genes |> filter(gene %in% c(reporters, canonical_symbol(c("TOP2A", "HIST1H1E"))))
    map(seq_len(nrow(pg)), function(i) {
      v <- b$X[, pg$Protein.Group[i]]
      m <- tapply(expm1(v), b$cells$CC.Status, median)[cc_levels]
      tibble(dataset = dname, cell_norm = nrm, gene = pg$gene[i],
             state = factor(cc_levels, levels = cc_levels), fold = as.numeric(m / m[1]))
    }) |> bind_rows()
  }) |> bind_rows()
}) |> bind_rows()

fig15c <- prof |>
  filter(dataset == "scSiS (ultra1+ultra2)") |>
  ggplot(aes(state, fold, colour = gene, group = gene)) +
  geom_hline(yintercept = 1, colour = pal$axis, linetype = "22") +
  geom_line(linewidth = 0.9) + geom_point(size = 2) +
  facet_wrap(~ cell_norm, labeller = labeller(cell_norm = c(
    none = "unnormalised (absolute amount)", sum = "sum-normalised (fraction)"))) +
  scale_colour_manual(values = c(RFP_CDT1 = "#e34948", GFP_GMNN = "#1baf7a",
                                 TOP2A = "#2a78d6", `H1-4` = "#eda100")) +
  labs(subtitle = "c  Positive controls and the two decline mechanisms, linear fold vs G1-1",
       x = NULL, y = "median, relative to G1-1") +
  theme_cc() +
  theme(axis.text.x = element_text(angle = 35, hjust = 1))

fig15 <- plot_grid(
  draw_line_of_text("What happens to proteins across G1 — and is it dilution or degradation?",
                    13, pal$ink, "bold"),
  plot_grid(fig15a, plot_grid(fig15b, fig15c, nrow = 1, rel_widths = c(1, 1.15)),
            ncol = 1, rel_heights = c(1.5, 1)),
  draw_line_of_text(paste("Falls in BOTH = the amount really drops (degradation).",
                          "Flat unnormalised but falling under sum = the cell grew around it (dilution)."),
                    8, pal$muted),
  ncol = 1, rel_heights = c(0.05, 1, 0.03)
)

ggsave(fig_path("fig15_g1_trends.png"), fig15,
       width = 11, height = 12, dpi = 200, bg = pal$surface)

message("fig15 written")
