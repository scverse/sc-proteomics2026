# Figure 2, panels A, E, F redrawn at publication size from the source tables.
# Run from the cell_cycle/ folder:  source("neural_network/rewritten_for_preprint/make_figure2_AEF.R")
suppressMessages({library(ggplot2); library(dplyr); library(readr); library(cowplot); library(stringr)})
rep <- "neural_network/original/results"
out <- "figure2"
if (!exists("BASE")) BASE <- 14; if (!exists("SAVE")) SAVE <- TRUE; tx <- function(pt) pt / ggplot2::.pt   # pt -> geom_text size (mm)
th <- theme_classic(base_size = BASE) + theme(plot.title = element_text(face = "bold", size = BASE + 1))

# ---- A: uniqueness of marker sets (results_extended/fig20) ----
u <- read_csv("literature_marker/results_extended/fig20_set_uniqueness.csv", show_col_types = FALSE) |>
  mutate(set = recode(set, "Kelly PsP (R03)" = "Kelly", "Brunner + Aviner (R01+R02)" = "Brunner + Aviner", "Lane (R15)" = "Lane"), set = factor(set, levels = rev(unique(set))),
         status = factor(status, levels = c("also in another set here", "unique to this set")))
tot <- u |> group_by(set) |> summarise(n_total = first(n_total), pu = n[status == "unique to this set"] / n_total)
pA <- ggplot(u, aes(n, set, fill = status)) + geom_col(width = .6) +
  geom_text(data = tot, aes(x = n_total, y = set, label = sprintf("%d (%.0f%%)", n_total, 100 * pu)), inherit.aes = FALSE, hjust = -.1, size = tx(BASE * .95)) +
  scale_fill_manual(values = c("unique to this set" = "#2878d6", "also in another set here" = "#ec6a34"),
                    breaks = c("unique to this set", "also in another set here"), labels = c("unique", "shared"), name = NULL) +
  scale_x_continuous(expand = expansion(mult = c(0, .3))) +
  labs(x = "markers", y = NULL, title = "Markers unique to each set (% unique)") + th +
  theme(legend.position = "top")

# ---- E: cross-dataset transfer (per-dataset standardisation) ----
tm <- read_csv(file.path(rep, "transfer_metrics.csv"), show_col_types = FALSE) |>
  filter(scaling == "per-dataset") |> select(direction, model, seed, balanced_accuracy)
tg <- read_csv(file.path(rep, "transfer_general.csv"), show_col_types = FALSE) |>
  filter(str_detect(vocabulary, "full")) |>
  transmute(direction, model = "V5 protein-set (own panel)", seed, balanced_accuracy)
e <- bind_rows(tm, tg) |>
  mutate(model = recode(model, "V1 dense MLP" = "V1 dense neural network")) |>
  group_by(direction, model) |> summarise(m = mean(balanced_accuracy), s = sd(balanced_accuracy), .groups = "drop") |>
  mutate(model = factor(model, levels = c("Logistic regression", "V1 dense neural network", "V5 protein-set (own panel)")),
         direction = factor(direction, levels = c("scSIS → Brunner", "Brunner → scSIS")))
pE <- ggplot(e, aes(m, direction, fill = model)) +
  geom_col(position = position_dodge(.8), width = .75) +
  geom_errorbar(aes(xmin = pmax(m - s, 0), xmax = m + s), position = position_dodge(.8), width = .25, na.rm = TRUE) +
  geom_vline(xintercept = 1/3, linetype = 2, colour = "grey40") +
  scale_y_discrete(limits = rev) +
  scale_fill_manual(values = c("#5b4fd6", "#1f8f7a", "#c98a3b"), name = NULL) +
  scale_x_continuous(limits = c(0, .75), breaks = c(0, .25, .5, .75), expand = c(0, 0)) +
  labs(x = "Balanced accuracy", y = NULL, title = "Cross-dataset transfer") + th +
  theme(legend.position = "top", legend.direction = "vertical")

# ---- F: state effects of shared proteins ----
f <- read_csv(file.path(rep, "state_effects_shared.csv"), show_col_types = FALSE)
sp <- function(x, y, xl, yl, ttl) {
  r <- cor(f[[x]], f[[y]], method = "spearman", use = "complete.obs")
  ggplot(f, aes(.data[[x]], .data[[y]])) + geom_hline(yintercept = 0, colour = "grey60") + geom_vline(xintercept = 0, colour = "grey60") +
    geom_point(alpha = .3, size = .9, colour = "#4b3fd0", stroke = 0) +
    coord_cartesian(xlim = quantile(f[[x]], c(.005, .995), na.rm = TRUE), ylim = quantile(f[[y]], c(.005, .995), na.rm = TRUE)) +
    labs(x = xl, y = yl, title = sprintf("%s: ρ = %.2f", ttl, r)) + th + theme(plot.title = element_text(size = BASE, face = "bold"))
}
pF1 <- sp("G2_minus_G1__scSIS", "G2_minus_G1__Brunner", "scSIS (log10 difference)", "Brunner (log10 difference)", "G2 − G1")
pF2 <- sp("S_minus_G__scSIS", "S_minus_G__Brunner", "scSIS (log10 difference)", "Brunner (log10 difference)", "S − mean(G1, G2)")
pF <- plot_grid(pF1, pF2, nrow = 1)

if (SAVE) ggsave(file.path(out, "panel_A.png"), pA, width = 7, height = 3.5, dpi = 600)
if (SAVE) ggsave(file.path(out, "panel_E.png"), pE, width = 7, height = 3.8, dpi = 600)
if (SAVE) ggsave(file.path(out, "panel_F.png"), pF, width = 10, height = 4.4, dpi = 600)
if (SAVE) print(e)
