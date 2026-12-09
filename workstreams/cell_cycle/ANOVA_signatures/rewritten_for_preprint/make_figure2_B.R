# Figure 2B: top-8 ANOVA signature proteins per phase, drawn along FUCCI pseudotime.
# Re-implementation in R of Zixiang's notebook (results_zixiang.ipynb): same filtering, normalisation,
# per-machine z-score, ANOVA, effect-size ranking, LOWESS (frac 0.35) and per-curve min-max scaling.
# Run from the cell_cycle/ folder.
suppressMessages({library(arrow); library(dplyr); library(tidyr); library(ggplot2); library(cowplot)})
out <- "ANOVA_signatures/rewritten_for_preprint"; if (!exists("BASE")) BASE <- 14; if (!exists("SAVE")) SAVE <- TRUE; tx <- function(pt) pt / ggplot2::.pt   # pt -> geom_text size (mm)
cache <- file.path(out, "B_anova_cache.rds")
if (file.exists(cache)) { cc <- readRDS(cache); top <- cc$top; meta <- cc$meta; Zsel <- cc$Zsel; ph <- cc$ph; n_sig <- cc$n_sig; cat("loaded cached ANOVA (", n_sig, "proteins q<0.05 )
")
} else {
d <- read_parquet("literature_marker/data/Protein_scSiS_ultra1+ultra2_Filtered.parquet")
meta <- d |> distinct(Run, .keep_all = TRUE) |> select(Run, Machine, CC.Status, cc_score_fucci)
genes <- d |> distinct(Protein.Group, .keep_all = TRUE) |> select(Protein.Group, Genes)
W <- d |> distinct(Run, Protein.Group, .keep_all = TRUE) |> mutate(v = 10^Log10.Abundance) |>
  select(Run, Protein.Group, v) |> pivot_wider(names_from = Protein.Group, values_from = v, values_fill = 0)
M <- as.matrix(W[, -1]); rownames(M) <- W$Run
meta <- meta[match(rownames(M), meta$Run), ]
keep <- meta$CC.Status %in% c("G1-2", "G1-3", "S-trans", "S&G2")      # drops G1-1 (M/G1) and G1-4 (G0/G1)
M <- M[keep, ]; meta <- meta[keep, ]
meta$phase <- ifelse(meta$CC.Status %in% c("G1-2", "G1-3"), "G1", meta$CC.Status)
cat("cells:", nrow(M), " proteins:", ncol(M), "\n")
# scanpy normalize_total(target_sum=None) -> median total; log1p
tot <- rowSums(M); M <- log1p(M / tot * median(tot))
# z-score per protein within machine (population SD, as numpy)
Z <- M
for (m in unique(meta$Machine)) { i <- meta$Machine == m
  mu <- colMeans(M[i, , drop = FALSE]); sdv <- sqrt(colMeans(sweep(M[i, , drop = FALSE], 2, mu)^2)); sdv[sdv == 0] <- 1
  Z[i, ] <- sweep(sweep(M[i, , drop = FALSE], 2, mu), 2, sdv, "/") }
# one-way ANOVA per protein, BH-FDR
ph <- factor(meta$phase, levels = c("G1", "S-trans", "S&G2"))
# closed-form one-way ANOVA (identical to aov, much faster)
gm <- colMeans(Z); ng <- as.numeric(table(ph)); N <- nrow(Z)
ssb <- Reduce(`+`, lapply(seq_along(ng), function(k) ng[k] * (colMeans(Z[ph == levels(ph)[k], , drop = FALSE]) - gm)^2))
sst <- colSums(sweep(Z, 2, gm)^2); Fv <- (ssb / 2) / ((sst - ssb) / (N - 3))
p <- pf(Fv, 2, N - 3, lower.tail = FALSE)
q <- p.adjust(p, "BH"); cat("q<0.05:", sum(q < .05, na.rm = TRUE), "(notebook: 821)\n")
mu <- sapply(levels(ph), function(l) colMeans(Z[ph == l, , drop = FALSE]))
sig <- tibble(pg = colnames(Z), q = q, G1 = mu[, 1], St = mu[, 2], SG = mu[, 3]) |> filter(q < .05) |>
  mutate(eG1 = G1 - (St + SG)/2, eSt = St - (G1 + SG)/2, eSG = SG - (G1 + St)/2,
         dom = c("G1", "S-trans", "S&G2")[max.col(cbind(G1, St, SG))]) |> left_join(genes, by = c("pg" = "Protein.Group")) |> mutate(Genes = ifelse(nchar(Genes) > 14, paste0(sub(";.*", "", Genes), "…"), Genes))
top <- bind_rows(sig |> filter(dom == "G1") |> arrange(desc(eG1)) |> head(8),
                 sig |> filter(dom == "S-trans") |> arrange(desc(eSt)) |> head(8),
                 sig |> filter(dom == "S&G2") |> arrange(desc(eSG)) |> head(8))
Zsel <- Z[, top$pg, drop = FALSE]; n_sig <- sum(q < .05, na.rm = TRUE)
write.csv(tibble(Protein.Group = colnames(Z), F = Fv, p = p, q_BH = q, mean_G1 = mu[, 1], mean_Strans = mu[, 2], mean_SG2 = mu[, 3]) |>
            left_join(genes, by = "Protein.Group"), file.path(out, "B_anova_results_all_proteins.csv"), row.names = FALSE)
saveRDS(list(top = top, meta = meta, Zsel = Zsel, ph = ph, n_sig = n_sig), cache)   # delete this file to recompute
}
cat("top-8 per phase:\n"); print(top[, c("dom", "Genes")], n = 24)
pt <- meta$cc_score_fucci
curves <- lapply(seq_len(nrow(top)), function(k) {
  s <- lowess(pt, Zsel[, k], f = .35); y <- (s$y - min(s$y)) / (max(s$y) - min(s$y) + 1e-8)
  tibble(row = k, gene = top$Genes[k], dom = top$dom[k], x = s$x, y = y) }) |> bind_rows() |>
  mutate(off = -(row - 1) * 1.25, dom = factor(dom, levels = c("G1", "S-trans", "S&G2")))
lab <- curves |> distinct(row, gene, off)
ph_lab <- curves |> group_by(dom) |> summarise(yc = mean(range(off)) + .5, .groups = "drop")
xr <- range(pt); cols <- c(G1 = "#1f77b4", "S-trans" = "#ff7f0e", "S&G2" = "#2ca02c")
pR <- ggplot(curves, aes(x, off + y, group = row, colour = dom, fill = dom)) +
  geom_ribbon(aes(ymin = off, ymax = off + y), alpha = .25, colour = NA) + geom_line(linewidth = .8, show.legend = FALSE) +
  geom_hline(yintercept = c(-8 * 1.25 + 1.1, -16 * 1.25 + 1.1), linetype = 2, colour = "grey60") +
  geom_text(data = lab, aes(x = xr[1] - .01, y = off + .4, label = gene), inherit.aes = FALSE, hjust = 1, size = tx(BASE * .8)) +
  geom_text(data = ph_lab, aes(x = xr[2] + .02, y = yc, label = dom), inherit.aes = FALSE, hjust = 0, fontface = "bold", size = tx(BASE * .95)) +
  scale_x_continuous(limits = c(xr[1] - .22, xr[2] + .17), breaks = pretty(xr, 5)) +
  scale_colour_manual(values = cols) + scale_fill_manual(values = cols) +
  guides(fill = "none", colour = "none") + labs(x = "FUCCI pseudotime", y = NULL) +
  theme_classic(base_size = BASE) + theme(axis.line.y = element_blank(), axis.text.y = element_blank(), axis.ticks.y = element_blank(), axis.title = element_text(size = BASE + 3), axis.text.x = element_text(size = BASE + 1))
dens <- meta |> mutate(phase = factor(phase, levels = levels(ph)))
n <- table(dens$phase)
pD <- ggplot(dens, aes(cc_score_fucci, colour = phase, fill = phase)) +
  geom_density(alpha = .15, linewidth = 1, adjust = 1) +
  scale_colour_manual(values = cols, labels = sprintf("%s (n=%d)", names(n), n), name = NULL) +
  scale_fill_manual(values = cols, guide = "none") +
  scale_x_continuous(limits = c(xr[1] - .22, xr[2] + .17)) + labs(x = NULL, y = "Density") +
  theme_classic(base_size = BASE) + theme(legend.position = "top", legend.key.size = unit(.3, "cm"), legend.text = element_text(size = BASE - 1), axis.text.x = element_blank(), axis.ticks.x = element_blank(), axis.line.x = element_blank(), axis.title.y = element_text(size = BASE + 3), axis.text.y = element_text(size = BASE + 1))
pB <- plot_grid(pD, pR, ncol = 1, align = "v", axis = "lr", rel_heights = c(1.3, 6))
if (SAVE) ggsave(file.path(out, "panel_B.png"), pB, width = 7.5, height = 11, dpi = 600)
if (SAVE) saveRDS(top[, c("dom", "Genes")], file.path(out, "B_top8_genes.rds"))
