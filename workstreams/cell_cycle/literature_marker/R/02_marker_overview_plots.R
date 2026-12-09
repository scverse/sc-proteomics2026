# ---------------------------------------------------------------------------
# 02_marker_overview_plots.R   (run after 01_marker_overview.R)
# Figures for the curated cell-cycle marker overview.
# Colours: reference categorical slots 1-2 (blue/orange) + the blue sequential
# ramp. Only 2 categorical slots are on screen at once, and the first three
# slots of this palette are documented as all-pairs CVD-safe in both modes.
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(stringr); library(purrr)
  library(ggplot2); library(forcats); library(cowplot)
})
# cowplot, not patchwork: patchwork 1.1.2 + ggplot2 3.5.2 break on guide layout
# ("'==' only defined for equally-sized data frames").
theme_set(theme_grey())          # cowplot changes the default theme on attach

# see the note in 01: org.Hs.eg.db masks these once 03 has been sourced
select <- dplyr::select
rename <- dplyr::rename
count  <- dplyr::count

source("R/config.R")

pal <- list(
  s1      = "#2a78d6",  # categorical slot 1 - blue
  s2      = "#eb6834",  # categorical slot 2 - orange
  seq     = c("#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95"),
  surface = "#fcfcfb", ink = "#0b0b0b", ink2 = "#52514e",
  muted   = "#898781", grid = "#e1e0d9", axis = "#c3c2b7"
)

theme_cc <- function(base_size = 11) {
  theme_minimal(base_size = base_size) +
    theme(
      plot.background   = element_rect(fill = pal$surface, colour = NA),
      panel.background  = element_rect(fill = pal$surface, colour = NA),
      panel.grid.minor  = element_blank(),
      panel.grid.major  = element_line(colour = pal$grid, linewidth = 0.3),
      axis.line         = element_blank(),
      axis.ticks        = element_blank(),
      axis.text         = element_text(colour = pal$muted),
      axis.title        = element_text(colour = pal$ink2),
      plot.title        = element_text(colour = pal$ink, face = "bold", size = base_size + 2),
      plot.subtitle     = element_text(colour = pal$ink2, size = base_size - 1),
      plot.caption      = element_text(colour = pal$muted, size = base_size - 2, hjust = 0),
      legend.position   = "top",
      legend.title       = element_blank(),
      legend.text       = element_text(colour = pal$ink2),
      strip.text        = element_text(colour = pal$ink2, face = "bold")
    )
}

# 00_marker_table.R already emits short, stable set labels; kept as a hook in
# case a longer source label reappears.
short_set <- function(x) x

# --- Fig 1: set sizes, split into unique vs shared ---------------------------
fig1_df <- marker_membership |>
  left_join(select(marker_sharing, Marker, n_sets), by = "Marker") |>
  mutate(status = if_else(n_sets == 1, "unique to this set", "shared with >=1 other set")) |>
  count(Marker_set, Modality, status) |>
  mutate(
    set = fct_reorder(short_set(Marker_set), n, sum),
    status = factor(status, levels = c("unique to this set", "shared with >=1 other set"))
  )

fig1 <- ggplot(fig1_df, aes(n, set, fill = status)) +
  geom_col(width = 0.62, colour = pal$surface, linewidth = 0.7,     # 2px surface gap
           position = position_stack(reverse = TRUE)) +
  geom_text(
    data = count(fig1_df, set, wt = n, name = "total"),
    aes(total, set, label = total), inherit.aes = FALSE,
    hjust = -0.35, size = 3.1, colour = pal$ink2
  ) +
  scale_fill_manual(values = c("unique to this set" = pal$s1,
                               "shared with >=1 other set" = pal$s2)) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.10))) +
  labs(
    title = "How much of each marker set is its own?",
    subtitle = "829 unique markers across 9 sets; 668 (81%) appear in one set only",
    x = "markers", y = NULL
  ) +
  theme_cc()

ggsave(fig_path("fig1_set_sizes.png"), fig1, width = 9, height = 4.6, dpi = 200)

# --- Fig 2: pairwise overlap (Jaccard) --------------------------------------
fig2_df <- set_overlap |>
  filter(Marker_set_a != Marker_set_b) |>              # drop the trivial diagonal
  mutate(across(c(Marker_set_a, Marker_set_b), short_set)) |>
  mutate(label = if_else(n_shared > 0, as.character(n_shared), ""))

lvl <- fig1_df |> distinct(set) |> pull(set) |> levels()

fig2 <- fig2_df |>
  mutate(a = factor(Marker_set_a, levels = lvl),
         b = factor(Marker_set_b, levels = rev(lvl))) |>
  ggplot(aes(a, b, fill = jaccard)) +
  geom_tile(colour = pal$surface, linewidth = 0.8) +
  geom_text(aes(label = label, colour = jaccard > 0.12), size = 3, show.legend = FALSE) +
  scale_colour_manual(values = c(`FALSE` = pal$ink, `TRUE` = pal$surface)) +
  scale_fill_gradientn(colours = pal$seq, limits = c(0, max(fig2_df$jaccard)),
                       name = "Jaccard") +
  labs(title = "Pairwise marker overlap between sets",
       subtitle = "cell = number of shared markers; fill = Jaccard index",
       x = NULL, y = NULL) +
  theme_cc() +
  theme(axis.text.x = element_text(angle = 35, hjust = 1),
        panel.grid.major = element_blank(),
        legend.position = "right", legend.title = element_text(colour = pal$ink2))

ggsave(fig_path("fig2_set_overlap.png"), fig2, width = 8.5, height = 6.2, dpi = 200)

# --- Fig 3: markers whose sets disagree about where in the cycle they sit ----
# Includes SOFT disagreements (1 phase apart) as well as the hard ones, so the
# panel now covers every shared marker whose resources do not fully agree.
conflict_markers <- discordance |> filter(max_shift >= 1)

conflict_levels <- c("adjacent phase (soft)", "two phases apart",
                     "opposite side of the cycle")

# The 5 Whitfield sets are one resource split by phase, and the phase is already
# the x axis - naming them separately would double-encode it. Roll up to resource
# for the per-resource summary in fig3b.
resource_of <- function(x) {
  case_when(
    str_detect(x, "^Whitfield") ~ "Whitfield",
    str_detect(x, "^Tirosh")    ~ "Tirosh / Seurat",
    str_detect(x, "^Herr")      ~ "Herr",
    str_detect(x, "^Ly ")       ~ "Ly",
    str_detect(x, "^Leduc")     ~ "Leduc",
    str_detect(x, "^Aviner")    ~ "Aviner",
    TRUE                        ~ x
  )
}

fig3_df <- phase_calls |>
  semi_join(conflict_markers, by = "Marker") |>
  left_join(select(conflict_markers, Marker, max_shift, conflict), by = "Marker") |>
  mutate(
    conflict = factor(conflict, levels = conflict_levels),
    Marker   = fct_reorder(Marker, phase_pos, .fun = min)   # staircase by first call
  )

# 9 resources carry phase calls - too many for one shape scale, so identity moves
# to fig3b panel c and the CSVs, and the dot encodes the substantive contrast
# (protein- vs RNA-derived call) redundantly in colour AND shape.
fig3 <- ggplot(fig3_df, aes(phase, Marker)) +
  geom_line(aes(group = Marker), colour = pal$axis, linewidth = 0.7) +
  geom_point(aes(fill = Modality, shape = Modality), size = 2.9,
             colour = pal$surface, stroke = 0.7) +          # surface ring on overlaps
  # wrap the strip label: it is drawn rotated, so short lines are what fits the
  # 3-row "opposite side" panel
  facet_grid(conflict ~ ., scales = "free_y", space = "free_y",
             labeller = label_wrap_gen(width = 9)) +
  scale_fill_manual(values = c(Protein = pal$s1, RNA = pal$s2)) +
  scale_shape_manual(values = c(Protein = 21, RNA = 24)) +
  guides(fill = guide_legend(override.aes = list(size = 3.2))) +
  labs(
    title = "Markers that different resources place in different parts of the cycle",
    subtitle = paste0("each dot = one resource's phase call; grey line spans the disagreement (",
                      nrow(conflict_markers), " of ", nrow(discordance),
                      " markers that are in >=2 sets with a phase call)"),
    x = "harmonised cell-cycle phase", y = NULL,
    caption = "Panels = how far apart the calls are on the G1 -> G1/S -> S -> G2 -> G2/M -> M/G1 circle (it wraps, so 3 steps is the maximum).\nWhich resource made which call: fig3b panel c and results/marker_phase_discordance.csv."
  ) +
  theme_cc() +
  theme(panel.grid.major.y = element_line(colour = pal$grid, linewidth = 0.3),
        axis.text.y = element_text(size = 6.5),
        # the rotated strip has to fit inside a 3-row panel
        strip.text.y = element_text(size = 7))

ggsave(fig_path("fig3_phase_conflicts.png"), fig3,
       width = 9, height = 1.6 + 0.135 * n_distinct(fig3_df$Marker), dpi = 200,
       limitsize = FALSE)

# --- Fig 3b: the same disagreement, condensed to three summaries -------------
sev_levels <- c("concordant", conflict_levels)
# ordinal blue ramp (steps 250/350/450/600 - nothing lighter than 250 on light)
sev_cols <- setNames(c("#86b6ef", "#5598e7", "#2a78d6", "#184f95"), sev_levels)

# (a) how the shared markers split by severity
figA_df <- discordance |>
  count(conflict) |>
  mutate(conflict = factor(conflict, levels = sev_levels),
         frac = n / sum(n))

figA <- ggplot(figA_df, aes(n, fct_rev(conflict), fill = conflict)) +
  geom_col(width = 0.62) +
  geom_text(aes(label = sprintf("%d  (%.0f%%)", n, 100 * frac)),
            hjust = -0.15, size = 3.1, colour = pal$ink2) +
  scale_fill_manual(values = sev_cols, guide = "none") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.18))) +
  labs(subtitle = paste0("a  How far apart the calls are (", nrow(discordance),
                         " markers in >=2 sets with a phase call)"),
       x = "markers", y = NULL) +
  theme_cc(base_size = 10)

# (b) which phase pairs the resources argue about
phase_pairs <- phase_calls |>
  distinct(Marker, phase) |>
  group_by(Marker) |>
  filter(n_distinct(phase) >= 2) |>
  reframe({
    p  <- as.character(phase)
    p  <- unique(p)[order(match(unique(p), phase_levels))]   # keep cycle order
    cb <- combn(p, 2)
    tibble(a = cb[1, ], b = cb[2, ])
  }) |>
  count(a, b, name = "n") |>
  mutate(a = factor(a, levels = phase_levels),
         b = factor(b, levels = rev(phase_levels)),
         light_text = n > max(n) * 0.55)

figB <- ggplot(phase_pairs, aes(a, b, fill = n)) +
  geom_tile(colour = pal$surface, linewidth = 0.8) +
  geom_text(aes(label = n, colour = light_text), size = 3, show.legend = FALSE) +
  scale_colour_manual(values = c(`FALSE` = pal$ink, `TRUE` = pal$surface)) +
  scale_fill_gradientn(colours = pal$seq, name = "markers") +
  scale_x_discrete(drop = TRUE) +          # G1 is never the later call, M/G1
  scale_y_discrete(drop = TRUE) +          # never the earlier one - drop them
  labs(subtitle = "b  Which pair of phases is being argued about",
       x = "earlier phase call", y = "later phase call") +
  theme_cc(base_size = 10) +
  theme(panel.grid.major = element_blank(),
        axis.text.x = element_text(angle = 35, hjust = 1),
        legend.position = "bottom", legend.title = element_text(colour = pal$ink2),
        legend.key.height = unit(4, "pt"), legend.key.width = unit(28, "pt"))

# (c) which resource is the one out of step
res_calls <- phase_calls |>
  mutate(resource = resource_of(Marker_set)) |>
  distinct(Marker, resource, phase_pos)

figC_df <- res_calls |>
  inner_join(res_calls, by = "Marker", suffix = c("", "_o")) |>
  filter(resource != resource_o) |>
  group_by(Marker, resource) |>
  summarise(shift = max(circ_dist(phase_pos, phase_pos_o)), .groups = "drop") |>
  group_by(resource) |>
  summarise(n_shared = n(), n_conflict = sum(shift >= 1),
            frac = n_conflict / n_shared, .groups = "drop")

figC <- ggplot(figC_df, aes(frac, fct_reorder(resource, frac),
                            fill = n_shared >= 10)) +
  geom_col(width = 0.62) +
  geom_text(aes(label = sprintf("%d/%d", n_conflict, n_shared)),
            hjust = -0.15, size = 3.1, colour = pal$ink2) +
  # a resource sharing <10 markers cannot support a rate - drawn recessive
  scale_fill_manual(values = c(`TRUE` = pal$s1, `FALSE` = pal$axis), guide = "none") +
  scale_x_continuous(labels = scales::percent, limits = c(0, 1.02),
                     expand = expansion(mult = c(0, 0.02))) +
  labs(subtitle = "c  Share of a resource's calls that clash with another resource",
       x = "of the markers it shares (grey: <10 shared, rate not meaningful)",
       y = NULL) +
  theme_cc(base_size = 10)

# composition helpers (cowplot)
draw_line_of_text <- function(txt, size, colour, face = "plain") {
  ggdraw() +
    draw_label(txt, x = 0.012, hjust = 0, size = size, colour = colour,
               fontface = face)
}

fig3b <- plot_grid(
  draw_line_of_text("Where the marker resources disagree about the cell cycle - condensed",
                    13, pal$ink, "bold"),
  plot_grid(figA,
            plot_grid(figB, figC, nrow = 1, rel_widths = c(1.15, 1)),
            ncol = 1, rel_heights = c(1, 2.4)),
  draw_line_of_text(paste("Same data as fig3. Phase distance is circular:",
                          "3 steps (opposite side) is the maximum possible."),
                    8, pal$muted),
  ncol = 1, rel_heights = c(0.075, 1, 0.045)
)

ggsave(fig_path("fig3b_phase_conflicts_condensed.png"), fig3b,
       width = 10, height = 7.6, dpi = 200, bg = pal$surface)

# --- Fig 4: where each set's markers sit on the cycle ------------------------
fig4_df <- phase_calls |>
  mutate(set = factor(short_set(Marker_set), levels = lvl)) |>
  count(set, phase)

fig4 <- ggplot(fig4_df, aes(phase, set, size = n, colour = n)) +
  geom_point() +
  geom_text(aes(label = n), nudge_y = 0.28, colour = pal$ink2, size = 3,
            show.legend = FALSE) +
  scale_size_area(max_size = 11, guide = "none") +
  scale_colour_gradientn(colours = pal$seq[-1], guide = "none") +
  labs(title = "Phase composition of each marker set",
       subtitle = "peco is omitted: it is a continuous cyclic ranking, not a phase-labelled set",
       x = "harmonised cell-cycle phase", y = NULL) +
  theme_cc()

ggsave(fig_path("fig4_phase_composition.png"), fig4, width = 8.5, height = 5, dpi = 200)

message("figures written to ", FIGURES)
