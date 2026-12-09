# Assemble Figure 2 (panels A-F) at final print size with one shared font size.
# Run from the cell_cycle/ folder:  source("figure2/assemble_figure2.R")
# C and D use the real values from multinominal_regression/rewritten_for_preprint (run clara_signature_and_heatmaps.R first).
suppressMessages({library(ggplot2); library(cowplot)})
BASE <- 8; SAVE <- FALSE            # 8 pt text at the final width below
W <- 7.5; H <- 8.3                  # inches (~190 mm wide; adjust to the journal)
d <- "figure2/"
stamp <- function(s) message(format(Sys.time(), "%H:%M:%S"), "  ", s)
for (script in c("neural_network/rewritten_for_preprint/make_figure2_AEF.R", "ANOVA_signatures/rewritten_for_preprint/make_figure2_B.R", "figure2/make_figure2_CD.R")) { source(script, local = FALSE); stamp(paste("sourced", script)) }
if (!exists("DPI")) DPI <- 600
pA <- pA + theme(plot.title = element_text(size = BASE + 1, face = "bold"), legend.text = element_text(size = BASE - 1), legend.key.size = unit(.3, "cm"), legend.margin = margin(0, 0, 0, 0))
pC <- pC + labs(title = "Validation of cell-cycle signatures", subtitle = "Independent label-free dataset")
pD <- pD + labs(title = "External validation of signatures", subtitle = "Brunner et al. single-cell dataset")
pE <- pE + theme(legend.text = element_text(size = BASE - 1), legend.key.size = unit(.3, "cm"), plot.margin = margin(5.5, 16, 5.5, 5.5))
AX <- theme(axis.title = element_text(size = BASE + 3), axis.text = element_text(size = BASE + 1))
pA <- pA + AX; pC <- pC + AX; pD <- pD + AX; pE <- pE + AX; pF1 <- pF1 + AX; pF2 <- pF2 + AX
LM <- function(p, l = 24) p + theme(plot.margin = margin(5.5, 5.5, 5.5, l))
pC <- pC + labs(x = "True cell-cycle state", y = "Protein signature")   # same axis labels in c and d
pD <- pD + labs(x = "True cell-cycle state", y = "Protein signature")
pF1 <- pF1 + scale_x_continuous(breaks = c(-.1, 0, .1)) + labs(x = "scSIS (log10 diff.)", y = "Brunner (log10 diff.)")
pF2 <- pF2 + scale_x_continuous(breaks = c(-.05, 0, .05)) + labs(x = "scSIS (log10 diff.)")
pC <- LM(pC); pD <- LM(pD); pF1 <- LM(pF1); pA <- LM(pA, 14)
pE <- pE + theme(plot.margin = margin(5.5, 16, 5.5, 24))
pF <- plot_grid(pF1 + theme(plot.title = element_text(size = BASE - .5, face = "bold")),
                pF2 + theme(plot.title = element_text(size = BASE - .5, face = "bold"), plot.margin = margin(5.5, 14, 5.5, 5.5)) + labs(y = NULL), nrow = 1, rel_widths = c(1.1, 1))
left  <- plot_grid(pA, pB, ncol = 1, rel_heights = c(1.37, 6.93), labels = c("a", "b"), label_size = 22)
right <- plot_grid(pC, pD, pE, pF, ncol = 1, rel_heights = c(2.64, 2.07, 1.8, 1.8), labels = c("c", "d", "e", "f"), label_size = 22)
fig <- plot_grid(left, right, nrow = 1, rel_widths = c(1, 1.08))
stamp("composed")
stamp("saving png"); ggsave(paste0(d, "Figure2_panel.png"), fig, width = W, height = H, dpi = DPI, bg = "white")
ggsave(paste0(d, "Figure2_panel.pdf"), fig, width = W, height = H, device = cairo_pdf, bg = "white")
stamp("saved")
