# ---------------------------------------------------------------------------
# lib_score_genes.R
# Shared machinery for the score_genes work (05 and 06). Sourcing this defines:
#   cc_levels, state_angle, expected_angle_of
#   canonical_symbol(), score_genes(), build_matrix(), auc_rank(),
#   preferred_phase(), circ_diff()
#   pal, theme_cc(), draw_line_of_text(), datasets
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(org.Hs.eg.db)          # first: AnnotationDbi masks dplyr::select
  library(arrow); library(dplyr); library(tidyr); library(purrr)
  library(stringr); library(tibble); library(ggplot2); library(forcats)
  library(cowplot)
})
select <- dplyr::select
rename <- dplyr::rename
count  <- dplyr::count
first  <- dplyr::first          # S4Vectors::first has no numeric method
theme_set(theme_grey())          # cowplot changes the default theme on attach

cc_levels   <- c("G1-1", "G1-2", "G1-3", "G1-4", "S-trans", "S&G2")
state_angle <- setNames(seq(0, 300, by = 60), cc_levels)      # G1-1 = 0 deg

# where on the measured circle each harmonised phase should peak (same model as 03)
expected_angle_of <- c(G1 = 120, `G1/S` = 210, S = 270,
                       G2 = 300, `G2/M` = 320, `M/G1` = 350)

datasets <- list(
  `scSiS (ultra1+ultra2)` = "data/Protein_scSiS_ultra1+ultra2_Filtered.parquet",
  `labelFree (ultra2)`    = "data/Protein_labelFree_Filtered.parquet"
)

# --- canonical gene symbols -------------------------------------------------
alias2eg <- as.list(org.Hs.egALIAS2EG)
eg2sym   <- unlist(as.list(org.Hs.egSYMBOL))

canonical_symbol <- function(x) {
  u <- unique(x)
  hits <- alias2eg[u]
  res <- map2_chr(u, hits, \(orig, eg) {
    if (is.null(eg) || length(eg) == 0) return(orig)
    s <- unique(eg2sym[eg])
    if (length(s) == 1) s else orig
  })
  unname(setNames(res, u)[x])
}

# --- circular helpers -------------------------------------------------------
circ_diff <- function(a, b) { d <- abs((a - b) %% 360); pmin(d, 360 - d) }

preferred_phase <- function(med) {
  w <- med - min(med)
  if (sum(w) == 0) return(c(angle = NA_real_, conc = 0))
  th <- state_angle * pi / 180
  x <- sum(w * cos(th)); y <- sum(w * sin(th))
  c(angle = (atan2(y, x) * 180 / pi) %% 360,
    conc  = sqrt(x^2 + y^2) / sum(w))
}

auc_rank <- function(value, positive) {
  n1 <- sum(positive); n0 <- sum(!positive)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  (sum(rank(value)[positive]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# ===========================================================================
# scanpy.tl.score_genes, ported
# ===========================================================================
# Reference implementation (scanpy 1.9/1.10, _score_genes):
#   obs_avg = mean expression of every gene in gene_pool, over all cells
#   n_items = round(len(obs_avg) / (n_bins - 1))
#   obs_cut = obs_avg.rank(method='min') // n_items
#   for each bin occupied by a gene of gene_list:
#       take that bin's genes, subsample ctrl_size, drop gene_list members,
#       add to the control set
#   score = mean(X[, gene_list]) - mean(X[, control])
#
# ctrl_size = Inf uses every gene in the occupied bins, which removes the
# sampling entirely - R's RNG cannot reproduce pandas' .sample() draw anyway.
score_genes <- function(X, gene_list, ctrl_size = 50, n_bins = 25,
                        gene_pool = colnames(X), seed = 0) {
  gene_list <- intersect(gene_list, colnames(X))
  gene_pool <- intersect(gene_pool, colnames(X))
  if (length(gene_list) == 0)
    return(list(score = rep(NA_real_, nrow(X)), raw_mean = rep(NA_real_, nrow(X)),
                n_genes = 0L, n_control = 0L))

  obs_avg <- colMeans(X[, gene_pool, drop = FALSE], na.rm = TRUE)
  obs_avg <- obs_avg[is.finite(obs_avg)]

  n_items <- max(1, round(length(obs_avg) / (n_bins - 1)))
  obs_cut <- rank(obs_avg, ties.method = "min") %/% n_items   # pandas rank(min)

  set.seed(seed)
  control <- character(0)
  for (cut in sort(unique(obs_cut[gene_list]))) {
    r_genes <- names(obs_cut)[obs_cut == cut]
    if (ctrl_size < length(r_genes)) r_genes <- sample(r_genes, ctrl_size)
    control <- union(control, setdiff(r_genes, gene_list))
  }

  list(
    score     = rowMeans(X[, gene_list, drop = FALSE]) -
                rowMeans(X[, control,   drop = FALSE]),
    raw_mean  = rowMeans(X[, gene_list, drop = FALSE]),
    n_genes   = length(gene_list),
    n_control = length(control)
  )
}

# ===========================================================================
# build the cell x protein matrix the way Brunner fed scanpy
# ===========================================================================
# Log10.Abundance is UNNORMALISED (precursor L/H ratio intensities x one global
# factor), so we go back to linear intensity, zero-fill the missing values, and
# log(x + 1) - the three steps in their Methods. The only addition is a single
# GLOBAL scalar (median non-zero intensity -> 1) so the +1 pseudocount sits in a
# sensible place; one number for the whole dataset, never per cell.
#
# cell_norm applies a PER-CELL scale factor before the log, on the linear scale:
#   "none"   - as Brunner's Methods describe (their input was already DIA-NN
#              normalised, ours is not)
#   "median" - divide each cell by its own median detected intensity
#   "sum"    - divide each cell by its own total intensity (relative abundance /
#              composition; scanpy's normalize_total)
build_matrix <- function(path, name, cell_norm = c("none", "median", "sum")) {
  cell_norm <- match.arg(cell_norm)
  d <- read_parquet(path) |>
    select(Run, Machine, CC.Status, cc_score_fucci, fsc_w = `FSC-W`, nProt,
           Protein.Group, Genes, Log10.Abundance) |>
    filter(is.finite(Log10.Abundance))

  cells <- d |>
    distinct(Run, Machine, CC.Status, cc_score_fucci, fsc_w, nProt) |>
    mutate(dataset = name, CC.Status = factor(CC.Status, levels = cc_levels)) |>
    arrange(Run)

  lin <- d |>
    mutate(intensity = 10^Log10.Abundance) |>
    group_by(Run, Protein.Group) |>
    summarise(intensity = max(intensity), .groups = "drop")

  if (cell_norm != "none") {
    lin <- lin |>
      group_by(Run) |>
      mutate(intensity = intensity /
               if (cell_norm == "median") median(intensity) else sum(intensity)) |>
      ungroup()
  }

  scale_factor <- median(lin$intensity)                      # ONE global number

  X <- lin |>
    mutate(intensity = intensity / scale_factor) |>
    pivot_wider(names_from = Protein.Group, values_from = intensity,
                values_fill = 0) |>                          # missing -> 0
    arrange(Run)

  stopifnot(identical(X$Run, cells$Run))
  m <- as.matrix(X[, -1, drop = FALSE])
  rownames(m) <- X$Run
  m <- log1p(m)                                              # log(x + 1)

  pg_genes <- d |>
    distinct(Protein.Group, Genes) |>
    separate_longer_delim(Genes, delim = ";") |>
    mutate(gene = canonical_symbol(trimws(Genes))) |>
    distinct(Protein.Group, gene) |>
    filter(Protein.Group %in% colnames(m))

  list(X = m, cells = cells, pg_genes = pg_genes)
}

# --- shared plot chrome -----------------------------------------------------
pal <- list(s1 = "#2a78d6", s2 = "#eb6834", s3 = "#1baf7a", s4 = "#eda100",
            s5 = "#e87ba4", s6 = "#008300",
            seq = c("#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95"),
            surface = "#fcfcfb", ink = "#0b0b0b", ink2 = "#52514e",
            muted = "#898781", grid = "#e1e0d9", axis = "#c3c2b7")

# categorical slots 1-6 in the documented order, keyed by harmonised phase
phase_cols <- c(G1 = pal$s1, `G1/S` = pal$s2, S = pal$s3,
                G2 = pal$s4, `G2/M` = pal$s5, `M/G1` = pal$s6)

theme_cc <- function(base_size = 10) {
  theme_minimal(base_size = base_size) +
    theme(
      plot.background  = element_rect(fill = pal$surface, colour = NA),
      panel.background = element_rect(fill = pal$surface, colour = NA),
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(colour = pal$grid, linewidth = 0.3),
      axis.ticks = element_blank(),
      axis.text  = element_text(colour = pal$muted),
      axis.title = element_text(colour = pal$ink2),
      plot.subtitle = element_text(colour = pal$ink2, size = base_size),
      legend.position = "top", legend.title = element_blank(),
      legend.text = element_text(colour = pal$ink2),
      strip.text  = element_text(colour = pal$ink2, face = "bold")
    )
}

draw_line_of_text <- function(txt, size, colour, face = "plain") {
  ggdraw() + draw_label(txt, x = 0.012, hjust = 0, size = size,
                        colour = colour, fontface = face)
}
