# Figure 2C and 2D: heatmaps drawn from the REAL values produced by Clara's original code
# (multinominal_regression/rewritten_for_preprint/clara_signature_and_heatmaps.R -> C_values_from_code.csv, D_values_from_code.csv).
# Run clara_signature_and_heatmaps.R first. Run from the cell_cycle/ folder.
suppressMessages({library(ggplot2); library(dplyr)})
out <- "figure2"; cdir <- "multinominal_regression/rewritten_for_preprint"; if (!exists("BASE")) BASE <- 14; if (!exists("SAVE")) SAVE <- TRUE; tx <- function(pt) pt / ggplot2::.pt
lv <- c("G1-1", "G1-2", "G1-3", "G1-4", "S-trans", "S&G2")
rd <- function(f, cols) read.csv(file.path(cdir, f), check.names = FALSE) |>
  mutate(signature = factor(signature, rev(lv)), state = factor(state, cols))
est_C <- rd("C_values_from_code.csv", lv); est_D <- rd("D_values_from_code.csv", c("G1", "G1/S", "G2", "G2/M"))
hm <- function(d, title, sub, xl, yl, lim) ggplot(d, aes(state, signature, fill = value)) + geom_tile() +
  scale_fill_gradient2(low = "#0000ff", mid = "white", high = "#ff3b1d", midpoint = 0, limits = lim, na.value = "grey92", name = "Mean\nsignature\nscore") +
  scale_x_discrete(expand = c(0, 0)) + scale_y_discrete(expand = c(0, 0), drop = FALSE) +
  labs(title = title, subtitle = sub, x = xl, y = yl) + theme_classic(base_size = BASE) +
  theme(plot.title = element_text(face = "bold", size = BASE + 1), plot.subtitle = element_text(size = BASE),
        axis.text.x = element_text(angle = 45, hjust = 1))
pC <- hm(est_C, "Validation of cell-cycle protein signatures", "Independent label-free proteomics dataset",
         "True FUCCI cell-cycle state", "Protein signature", range(est_C$value, na.rm = TRUE))
pD <- hm(est_D, "External validation of cell-cycle protein signatures", "Brunner et al. single-cell proteomics dataset",
         "Brunner cell-cycle label", "FUCCI-derived protein signature", range(est_D$value, na.rm = TRUE))
if (SAVE) ggsave(file.path(out, "panel_C.png"), pC, width = 7.5, height = 5, dpi = 600)
if (SAVE) ggsave(file.path(out, "panel_D.png"), pD, width = 7.5, height = 5, dpi = 600)
