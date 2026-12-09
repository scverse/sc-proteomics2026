# ---------------------------------------------------------------------------
# 04_marker_behaviour_plots.R   (run after 03_marker_behaviour_in_data.R)
# Colours: reference categorical slots 1-2 (blue/orange, documented all-pairs
# CVD-safe) and the blue<->red diverging pair with a neutral grey midpoint.
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(stringr); library(purrr)
  library(ggplot2); library(forcats); library(cowplot)
})
# cowplot, not patchwork: patchwork 1.1.2 + ggplot2 3.5.2 break on guide layout
theme_set(theme_grey())          # cowplot changes the default theme on attach
select <- dplyr::select

source("R/config.R")

# Seven proteomics resources now - too many for a categorical scatter scale, so
# points are coloured by the source's trust level (3 slots) and set identity
# lives in the facets / stacked bars.
trust_levels <- c("High", "Medium-high", "Medium")
trust_cols   <- c(High = "#2a78d6", `Medium-high` = "#eb6834", Medium = "#1baf7a")
as_trust <- function(x) factor(x, levels = trust_levels)

pal <- list(s1 = "#2a78d6", s2 = "#eb6834", s3 = "#1baf7a",
            div_lo = "#2a78d6", div_mid = "#f0efec", div_hi = "#e34948",
            surface = "#fcfcfb", ink = "#0b0b0b", ink2 = "#52514e",
            muted = "#898781", grid = "#e1e0d9", axis = "#c3c2b7")

theme_cc <- function(base_size = 11) {
  theme_minimal(base_size = base_size) +
    theme(
      plot.background  = element_rect(fill = pal$surface, colour = NA),
      panel.background = element_rect(fill = pal$surface, colour = NA),
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(colour = pal$grid, linewidth = 0.3),
      axis.ticks = element_blank(),
      axis.text  = element_text(colour = pal$muted),
      axis.title = element_text(colour = pal$ink2),
      plot.title    = element_text(colour = pal$ink, face = "bold", size = base_size + 2),
      plot.subtitle = element_text(colour = pal$ink2, size = base_size - 1),
      plot.caption  = element_text(colour = pal$muted, size = base_size - 2, hjust = 0),
      legend.position = "top", legend.title = element_blank(),
      legend.text = element_text(colour = pal$ink2),
      strip.text  = element_text(colour = pal$ink2, face = "bold")
    )
}

# --- Fig 5: coverage --------------------------------------------------------
fig5_df <- coverage_markers |>
  count(marker_set, dataset, detected) |>
  mutate(detected = factor(if_else(detected, "quantified", "not quantified"),
                           levels = c("quantified", "not quantified")))

fig5 <- ggplot(fig5_df, aes(n, fct_rev(dataset), fill = detected)) +
  geom_col(width = 0.6, colour = pal$surface, linewidth = 0.7,
           position = position_stack(reverse = TRUE)) +
  geom_text(aes(label = n), position = position_stack(reverse = TRUE, vjust = 0.5),
            colour = pal$surface, size = 3.2) +
  facet_wrap(~marker_set, ncol = 1, scales = "free_y") +
  scale_fill_manual(values = c(quantified = pal$s1, `not quantified` = pal$s2)) +
  labs(title = "How much of each proteomics marker set is actually measured?",
       x = "markers", y = NULL) +
  theme_cc()

ggsave(fig_path("fig5_marker_coverage.png"), fig5,
       width = 8, height = 1.2 + 1.05 * n_distinct(fig5_df$marker_set), dpi = 200)

# --- Fig 6: profile heatmap along the cycle (scSiS) -------------------------
ord <- behaviour |>
  filter(dataset == "scSiS (ultra1+ultra2)", fdr_kw < 0.05) |>
  distinct(marker_set, Marker, obs_angle, amplitude)

fig6_df <- profiles |>
  filter(dataset == "scSiS (ultra1+ultra2)") |>
  inner_join(ord, by = c("marker_set", "Marker")) |>
  mutate(Marker = fct_reorder(paste0(Marker, "  (", expected, ")"), obs_angle))

# symmetric limits so the neutral midpoint really is z = 0
lim6 <- max(abs(fig6_df$med))

fig6 <- ggplot(fig6_df, aes(CC.Status, Marker, fill = med)) +
  geom_tile(colour = pal$surface, linewidth = 0.5) +
  facet_grid(marker_set ~ ., scales = "free_y", space = "free_y") +
  scale_fill_gradient2(low = pal$div_lo, mid = pal$div_mid, high = pal$div_hi,
                       midpoint = 0, limits = c(-lim6, lim6),
                       name = "median z") +
  labs(title = "Marker profiles along the FUCCI cycle - scSiS, ultra1+ultra2",
       subtitle = "significant cyclers only (BH < 0.05), ordered by preferred phase; label shows the expected phase\nfill = median z of the protein within its machine, so row heights are comparable",
       x = NULL, y = NULL,
       caption = "The axis wraps: G1-1 cells are freshly post-mitotic, so mitotic proteins are high at BOTH ends.") +
  theme_cc(base_size = 9) +
  theme(panel.grid.major = element_blank(),
        legend.position = "right", legend.title = element_text(colour = pal$ink2),
        axis.text.y = element_text(size = 6.5))

ggsave(fig_path("fig6_marker_profiles.png"), fig6,
       width = 8, height = 2.2 + 0.135 * nrow(ord), dpi = 200, limitsize = FALSE)

# --- Fig 7: agreement with the published phase ------------------------------
fig7_df <- behaviour |>
  filter(!is.na(angle_offset)) |>
  mutate(call = factor(call, levels = c("cycles as expected", "cycles, shifted",
                                        "cycles, opposite phase", "flat (no cycle signal)")))

fig7 <- ggplot(fig7_df, aes(angle_offset, amplitude, colour = as_trust(Trust_level))) +
  geom_vline(xintercept = c(60, 120), colour = pal$axis, linetype = "22") +
  geom_point(aes(alpha = fdr_kw < 0.05), size = 2.6) +
  ggrepel::geom_text_repel(
    # the 8 strongest disagreements per dataset (amplitude is in z units now,
    # so pick by rank rather than by an absolute cut-off)
    data = fig7_df |>
      filter(fdr_kw < 0.05, angle_offset > 60) |>
      group_by(dataset) |> slice_max(amplitude, n = 8) |> ungroup(),
    aes(label = Marker), size = 2.6, colour = pal$muted, seed = 1,
    box.padding = 0.3, min.segment.length = 0.3, show.legend = FALSE) +
  facet_wrap(~dataset) +
  scale_colour_manual(values = trust_cols, name = NULL) +
  scale_alpha_manual(values = c(`FALSE` = 0.25, `TRUE` = 1),
                     labels = c("not significant", "BH < 0.05")) +
  scale_x_continuous(breaks = c(0, 60, 120, 180)) +
  labs(title = "Does each marker peak where its paper says it should?",
       subtitle = "x = circular offset between measured preferred phase and published phase; colour = trust level of the source",
       x = "offset from published phase (degrees on the 6-state circle)",
       y = "amplitude (z units, max - min state median)") +
  theme_cc()

ggsave(fig_path("fig7_expected_vs_observed.png"), fig7, width = 10, height = 5.4, dpi = 200)

# --- Fig 8: do the two machines agree? --------------------------------------
fig8 <- ggplot(machine_check, aes(ultra1, ultra2, colour = as_trust(Trust_level))) +
  geom_abline(slope = 1, intercept = 0, colour = pal$axis, linetype = "22") +
  geom_hline(yintercept = 0, colour = pal$grid) +
  geom_vline(xintercept = 0, colour = pal$grid) +
  geom_point(size = 2.6) +
  ggrepel::geom_text_repel(
    data = slice_max(machine_check, abs(delta), n = 6),
    aes(label = Marker), size = 2.7, colour = pal$muted, seed = 1,
    box.padding = 0.3, show.legend = FALSE) +
  scale_colour_manual(values = trust_cols, name = NULL) +
  coord_equal() +
  labs(title = "Marker behaviour is consistent across the two instruments",
       subtitle = sprintf("Spearman rho with the FUCCI score, computed separately per machine (r = %.2f, n = %d)",
                          cor(machine_check$ultra1, machine_check$ultra2), nrow(machine_check)),
       x = "rho with FUCCI score - ultra1", y = "rho with FUCCI score - ultra2") +
  theme_cc()

ggsave(fig_path("fig8_machine_consistency.png"), fig8, width = 7.2, height = 6.4, dpi = 200)

# --- Fig 9: per list, how many markers agree with the MS data? --------------
# Denominator is the FULL published list (38 / 73), not just the tested markers,
# so "we could not read it" is visible instead of silently dropped.
beh_one <- behaviour |>                       # 1 row per marker (best gene match)
  group_by(dataset, marker_set, Marker) |>
  slice_min(fdr_kw, n = 1, with_ties = FALSE) |>
  ungroup() |>
  select(dataset, marker_set, Marker, call)

fig9_df <- coverage_markers |>
  left_join(beh_one, by = c("dataset", "marker_set", "Marker")) |>
  mutate(
    reason = case_when(
      !detected                                 ~ "not quantified",
      is.na(call)                               ~ "too few cells / states to test",
      call == "cycles (no expectation to test)" ~ "no published phase to test",
      call == "flat (no cycle signal)"          ~ "no cycle signal (flat)",
      call == "cycles as expected"              ~ "same direction",
      TRUE                                      ~ "different direction"
    ),
    verdict = case_when(
      reason == "same direction"      ~ "same direction as the paper",
      reason == "different direction" ~ "different direction",
      TRUE                            ~ "not readable in this data"
    ),
    verdict = factor(verdict, levels = c("same direction as the paper",
                                         "different direction",
                                         "not readable in this data"))
  )

verdict_cols <- c("same direction as the paper" = pal$div_lo,
                  "different direction"         = pal$div_hi,
                  "not readable in this data"   = "#c3c2b7")

fig9a_df <- fig9_df |> count(marker_set, dataset, verdict)

fig9a <- ggplot(fig9a_df, aes(n, fct_rev(dataset), fill = verdict)) +
  geom_col(width = 0.6, colour = pal$surface, linewidth = 0.7,
           position = position_stack(reverse = TRUE)) +
  geom_text(aes(label = n, colour = verdict == "not readable in this data"),
            position = position_stack(reverse = TRUE, vjust = 0.5),
            size = 3.2, show.legend = FALSE) +
  facet_wrap(~ marker_set, ncol = 1, scales = "free_y") +
  scale_fill_manual(values = verdict_cols) +
  scale_colour_manual(values = c(`FALSE` = pal$surface, `TRUE` = pal$ink)) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.02))) +
  labs(subtitle = "a  Every marker in the list, against our data",
       x = "markers", y = NULL) +
  theme_cc(base_size = 10)

# what the grey bucket is actually made of
reason_levels <- c("no cycle signal (flat)", "too few cells / states to test",
                   "not quantified", "no published phase to test")
# ordinal blue ramp (steps 250/350/450/600)
reason_cols <- setNames(c("#86b6ef", "#5598e7", "#2a78d6", "#184f95"), reason_levels)

fig9b_df <- fig9_df |>
  filter(verdict == "not readable in this data") |>
  count(marker_set, dataset, reason) |>
  mutate(reason = droplevels(factor(reason, levels = reason_levels)))

fig9b <- ggplot(fig9b_df, aes(n, fct_rev(dataset), fill = reason)) +
  geom_col(width = 0.6, colour = pal$surface, linewidth = 0.7,
           position = position_stack(reverse = TRUE)) +
  geom_text(aes(label = n), position = position_stack(reverse = TRUE, vjust = 0.5),
            size = 3.2, colour = pal$surface, show.legend = FALSE) +
  facet_wrap(~ marker_set, ncol = 1, scales = "free_y") +
  scale_fill_manual(values = reason_cols, drop = TRUE) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.02))) +
  labs(subtitle = "b  Why a marker was not readable",
       x = "markers", y = NULL) +
  theme_cc(base_size = 10)

draw_line_of_text <- function(txt, size, colour, face = "plain") {
  ggdraw() +
    draw_label(txt, x = 0.012, hjust = 0, size = size, colour = colour,
               fontface = face)
}

n_sets9 <- n_distinct(fig9_df$marker_set)

fig9 <- plot_grid(
  draw_line_of_text("Do the published markers move the way their paper says, in our data?",
                    13, pal$ink, "bold"),
  plot_grid(fig9a, fig9b, ncol = 1, rel_heights = c(1, 1)),
  draw_line_of_text(paste("\"different direction\" = cycles significantly (BH < 0.05) but peaks",
                          ">60 degrees away from the published phase on the 6-state circle."),
                    8, pal$muted),
  draw_line_of_text(paste("Only the two proteomics-native lists can be tested;",
                          "the RNA lists have no protein-level expectation to check here."),
                    8, pal$muted),
  ncol = 1, rel_heights = c(0.075, 1, 0.035, 0.035)
)

ggsave(fig_path("fig9_direction_agreement.png"), fig9,
       width = 9.5, height = 1.6 + 1.7 * n_sets9, dpi = 200, bg = pal$surface,
       limitsize = FALSE)

readr::write_csv(fig9_df |> count(marker_set, Resource_ID, Trust_level, dataset,
                                  verdict, reason),
                 res_path("proteomics_direction_agreement.csv"))

message("figures 5-9 written")
