# ---------------------------------------------------------------------------
# 12_brunner_pseudotime.R
# A per-cell cell-cycle position for the Brunner 2022 cells on the SAME circle
# as our FUCCI states, the normalisation-stable cyclic protein set it is built
# from, and an honest accounting of how far the two datasets can be aligned.
#   fig16-18
#   fucci_cyclic_proteins.csv, brunner_pseudotime.csv,
#   brunner_fucci_alignment.csv, overlapping_classifiers.csv
#
# ---------------------------------------------------------------------------
# WHY THE PSEUDOTIME IS PROJECTED, NOT FITTED. Three routes were tried first
# and all fail on the Brunner data:
#
#   1. Unsupervised PCA is a depth readout. PC1 has rho = 0.99 with n_genes,
#      PC2 is acquisition batch (F = 703). No cycle in the top PCs.
#   2. Batch is CONFOUNDED WITH GROUP. Every G1 cell is from 20201121 and every
#      G2 cell from 20201113, so "G1 cell" and "run on the 21st" cannot be told
#      apart. Only batch 20201010 holds more than one group -- G1/S (41),
#      G2/M (32), unsynchronised (65). That is the ONLY unconfounded contrast
#      in the dataset and the only honest validation available.
#   3. After batch- and depth-correction the unsynchronised cells carry no
#      cyclic structure of their own (top PC = 5% of variance).
#
# So the circle is defined by OUR FUCCI cells and Brunner cells are projected
# onto it. Both datasets then sit on one circle by construction, which is what
# aligning two pseudotimes actually requires.
#
#   a. cc_score_fucci is a monotone 0->1 FUCCI pseudotime. Rank-map it to
#      0-300 deg -- the span our 6 states cover. Mitosis is not sampled, so the
#      last 60 deg of the circle is empty on our side. This matters, see below.
#   b. Per protein, c1 = cor(z, cos(theta)), c2 = cor(z, sin(theta)).
#      (c1, c2) is its place on the cell-cycle plane, amp = sqrt(c1^2 + c2^2)
#      how cyclic it is. This is the tricycle construction.
#
# ---------------------------------------------------------------------------
# THE NORMALISATION-STABILITY FILTER -- the step that makes this work.
#
# Run raw, the plane is not a circle but a single axis. Under cell_norm =
# "none", 1797 of 2012 cyclic proteins point the same way (~180 deg); under
# "sum", 529 of 776 pile up at ~0 deg. Those are the SAME artefact seen from
# two sides: the per-cell loading / cell-size trend, which "none" leaves in and
# "sum" over-corrects into its mirror image. It is why a naive transfer test
# gave 77% cross-dataset agreement under "none" and a significantly
# WORSE-than-chance 32% under "sum" -- the artefact simply flips sign.
#
# Genuine cyclic proteins do not move: GFP_GMNN sits at 227 deg under both,
# RRM2 at 233/231, ANLN 260/253, TOP2A 284/269. So keep only proteins whose
# preferred angle agrees between the two normalisations to within 30 deg. That
# leaves 145 proteins, and it recovers BOTH FUCCI reporters in the right place
# (GFP_GMNN 227 deg = S-trans, RFP_CDT1 94 deg = G1-3) plus CCNE1 at 66 deg
# (G1-2), which is the strongest positive control available here.
#
# ---------------------------------------------------------------------------
# WHAT IS AND IS NOT SUPPORTED -- read before using any of this.
#
#   GROUP level, yes. The two batch-clean anchors land 24-26 deg (G1/S) and
#   28-32 deg (G2/M) from where the FUCCI circle predicts, and identically
#   under both normalisations. The curated mitotic panel separates them at
#   AUC 0.91 within that batch, depth-corrected. The ordering is real.
#
#   PER CELL, only roughly. Within-group angular concentration is 0.17-0.26,
#   a circular SD near 100 deg -- one to two FUCCI states. A single cell's
#   angle is a soft position, never a stage call.
#
#   ABSOLUTE position, no. The observed G1/S -> G2/M arc is +163 deg where the
#   circle predicts +115: a 13 h arrest pushes cells past where a freely
#   cycling cell ever sits. The G1 and G2 groups each own an acquisition day,
#   so their angles carry an unmeasurable batch offset and are NOT evidence.
#
#   PER-PROTEIN TRANSFER, no -- and this is the main negative result.
#   Once the loading artefact is filtered out, the FUCCI angle predicts the
#   direction of the Brunner G1/S vs G2/M move for 16 of 32 proteins, exactly
#   chance (p = 1). The reason is structural rather than technical: our FUCCI
#   axis is informative over G1 -> S/G2 (0-300 deg) and Brunner's only clean
#   contrast sits at 225 vs 340 deg, i.e. at the edge of and beyond our
#   coverage. We have almost no proteins peaking near 340 deg because we never
#   sample mitosis. The two datasets are complementary, not redundant: FUCCI
#   resolves G1 well and M not at all, Brunner resolves M well and G1 not at
#   all. Closing that gap needs M-phase cells on our side, not more analysis.
#
#   The usable product is therefore fucci_cyclic_proteins.csv -- 145 proteins
#   that cycle in our data and are robust to the normalisation choice that has
#   dogged this project -- not a cross-validated classifier set.
# ---------------------------------------------------------------------------

source("R/lib_score_genes.R")
source("R/00_marker_table.R")
source("R/config.R")
suppressPackageStartupMessages({library(readr); library(splines)})

BR_MATRIX <- "data/Brunner_2022/20210919_DIANN_SingleCellOutput.pg_matrix_cellcyclepred.tsv"
BR_META   <- "data/Brunner_2022/brunner2022_sample_annotation.csv"

MIN_GENES_CELL <- 600     # Brunner's own cell filter
MIN_COMPL      <- 0.15    # Brunner's own protein filter
MIN_AMP        <- 0.25    # cyclic amplitude in FUCCI, under BOTH normalisations
MAX_DANG       <- 30      # normalisation-stability tolerance, degrees
MIN_CELLS_GENE <- 30
MIN_AUC        <- 0.30    # 2*|AUC-0.5| for a protein to count as moving

FUCCI_NORMS <- c("sum", "none")
PRIMARY     <- "sum"      # project default; "none" agrees to within ~7 deg
CLEAN_BATCH <- 20201010   # the only batch holding more than one group

# Where each Brunner group should sit on our FUCCI circle (G1-1 = 0 deg).
# From the Methods, verbatim: "A second set of G1/S phase and G2/M phase
# blocked cells was washed and cultured for 7 h or 2.5 h to enrich early G2 and
# G1 phase HeLa cells." So thymidine-blocked + 7 h -> G2, and nocodazole-
# blocked + 2.5 h -> G1, i.e. freshly post-mitotic = our G1-1.
br_expected_angle <- c(G1 = 15, `G1/S` = 225, `G2 (early)` = 300, `G2/M` = 340)

circ_med  <- function(a) { a <- a[is.finite(a)]; if (!length(a)) return(NA_real_)
  (atan2(mean(sin(a*pi/180)), mean(cos(a*pi/180))) * 180/pi) %% 360 }
circ_conc <- function(a) { a <- a[is.finite(a)]; if (!length(a)) return(NA_real_)
  sqrt(mean(cos(a*pi/180))^2 + mean(sin(a*pi/180))^2) }
circ_sd   <- function(a) { R <- circ_conc(a)                      # degrees
  if (!is.finite(R) || R <= 0) return(NA_real_); sqrt(-2*log(R)) * 180/pi }
state_of  <- function(ang) cc_levels[round((ang %% 360)/60) %% 6 + 1]

# Residualise on depth. A cell with 900 proteins and one with 1800 are not
# comparable, and with 51% of the matrix missing anything that zero-fills
# becomes a depth readout.
resid_depth <- function(v, depth) {
  ok <- is.finite(v)
  if (sum(ok) < MIN_CELLS_GENE) return(rep(NA_real_, length(v)))
  r <- rep(NA_real_, length(v))
  r[ok] <- resid(lm(v[ok] ~ ns(depth[ok], 3)))
  s <- sd(r, na.rm = TRUE)
  if (!is.finite(s) || s == 0) return(rep(NA_real_, length(v)))
  r / s
}

# ===========================================================================
# 1. Brunner matrix
# ===========================================================================
# No per-cell normalisation. Brunner ran DIA-NN 1.8 with cross-run
# normalisation on (their Methods; never disabled), so one is already applied.
# Adding ours on top double-normalises: with it the two batch-clean groups
# collapse from 156 deg apart to 29, i.e. indistinguishable. Missing stays NA.
br_load <- function() {
  raw <- read_tsv(BR_MATRIX, show_col_types = FALSE, progress = FALSE)
  M <- as.matrix(raw[, -1]); rownames(M) <- raw$Genes
  colnames(M) <- sub("\\.d$", "", sub(".*[\\\\/]", "", colnames(M)))
  M <- t(M)                                                    # cells x genes

  meta <- read_csv(BR_META, show_col_types = FALSE)
  meta <- meta[match(rownames(M), meta$run_name), ]
  meta$n_genes <- rowSums(!is.na(M))

  keep <- meta$n_genes >= MIN_GENES_CELL
  M <- M[keep, ]; meta <- meta[keep, ]
  M <- M[, colMeans(!is.na(M)) >= MIN_COMPL, drop = FALSE]

  X <- log2(M / median(M, na.rm = TRUE))
  colnames(X) <- canonical_symbol(colnames(X))
  X <- X[, !duplicated(colnames(X)), drop = FALSE]

  # batch-centred, then depth-residualised. Centring per batch is the only way
  # to stop the angle being a batch readout; it costs us the two groups that
  # own a batch outright, which is why validation uses CLEAN_BATCH only.
  Z <- X
  for (b in unique(meta$acquisition_date)) {
    k <- meta$acquisition_date == b
    Z[k, ] <- sweep(Z[k, ], 2, apply(Z[k, ], 2, median, na.rm = TRUE), "-")
  }
  Z <- apply(Z, 2, resid_depth, depth = meta$n_genes)
  rownames(Z) <- rownames(X)          # apply() drops them; run_name lives here

  list(X = X, Z = Z, meta = meta)
}

# ===========================================================================
# 2. The FUCCI cell-cycle plane, from our own ground truth
# ===========================================================================
fucci_plane <- function(cell_norm) {
  d <- read_parquet(datasets[[1]]) |>
    select(Run, Machine, CC.Status, cc_score_fucci, Protein.Group, Genes,
           Log10.Abundance) |>
    filter(is.finite(Log10.Abundance))

  if (cell_norm != "none") {
    d <- d |> group_by(Run) |>
      mutate(Log10.Abundance = Log10.Abundance -
               if (cell_norm == "median") median(Log10.Abundance)
               else log10(sum(10^Log10.Abundance))) |>
      ungroup()
  }
  g <- d |>
    group_by(Machine, Protein.Group) |>
    mutate(z = (Log10.Abundance - mean(Log10.Abundance)) / sd(Log10.Abundance)) |>
    ungroup() |> filter(is.finite(z)) |>
    separate_longer_delim(Genes, delim = ";") |>
    mutate(gene = trimws(Genes),
           # the FUCCI reporters are their own symbols; canonicalising drops them
           gene = ifelse(gene %in% c("RFP_CDT1", "GFP_GMNN"), gene,
                         canonical_symbol(gene))) |>
    group_by(Run, gene) |>
    summarise(z = mean(z), cc = first(cc_score_fucci), st = first(CC.Status),
              .groups = "drop")

  cells <- g |> distinct(Run, cc, st) |> arrange(Run)
  cells$theta <- 300 * (rank(cells$cc) - 0.5) / nrow(cells)

  W <- g |> select(Run, gene, z) |>
    pivot_wider(names_from = gene, values_from = z) |> arrange(Run)
  stopifnot(identical(W$Run, cells$Run))
  Z <- as.matrix(W[, -1])
  Z <- Z[, colSums(is.finite(Z)) >= MIN_CELLS_GENE, drop = FALSE]

  th <- cells$theta * pi / 180
  c1 <- apply(Z, 2, \(v) cor(v, cos(th), use = "complete.obs"))
  c2 <- apply(Z, 2, \(v) cor(v, sin(th), use = "complete.obs"))

  list(cells = cells,
       plane = tibble(gene = colnames(Z), c1 = c1, c2 = c2,
                      amp = sqrt(c1^2 + c2^2),
                      pref_angle = (atan2(c2, c1) * 180 / pi) %% 360,
                      n_cells_fucci = colSums(is.finite(Z))))
}

# ===========================================================================
# 3. Project Brunner onto the plane
# ===========================================================================
project_brunner <- function(br, plane) {
  g  <- intersect(plane$gene, colnames(br$Z))
  p  <- plane[match(g, plane$gene), ]
  Zg <- br$Z[, g, drop = FALSE]

  xy <- t(vapply(seq_len(nrow(Zg)), function(i) {
    ok <- is.finite(Zg[i, ])
    if (sum(ok) < 10) return(c(NA_real_, NA_real_, NA_real_))
    c(sum(p$c1[ok] * Zg[i, ok]) / sum(p$amp[ok]),
      sum(p$c2[ok] * Zg[i, ok]) / sum(p$amp[ok]), sum(ok))
  }, numeric(3)))

  tibble(run_name = rownames(Zg), x = xy[, 1], y = xy[, 2],
         n_genes_used = xy[, 3],
         angle_raw = (atan2(xy[, 2], xy[, 1]) * 180 / pi) %% 360) |>
    bind_cols(br$meta |> select(group_token, treatment, cell_cycle_state,
                                acquisition_date, n_genes))
}

# One global rotation, fitted so the two batch-clean anchors sit as close as a
# single rotation can put them to where the circle says they belong. One
# parameter, fitted on the only unconfounded contrast; G1 and G2 never touch it.
calibrate <- function(pr) {
  a <- pr |> filter(acquisition_date == CLEAN_BATCH,
                    cell_cycle_state %in% c("G1/S", "G2/M"))
  obs <- c(`G1/S` = circ_med(a$angle_raw[a$cell_cycle_state == "G1/S"]),
           `G2/M` = circ_med(a$angle_raw[a$cell_cycle_state == "G2/M"]))
  exp <- br_expected_angle[names(obs)]
  dl  <- (exp - obs) %% 360
  rot <- (atan2(mean(sin(dl*pi/180)), mean(cos(dl*pi/180))) * 180/pi) %% 360
  list(rot = rot, obs = obs,
       arc_obs = (obs[["G2/M"]] - obs[["G1/S"]]) %% 360,   # SIGNED, must be +ve
       arc_exp = (exp[["G2/M"]] - exp[["G1/S"]]) %% 360)
}

# ===========================================================================
# 4. run
# ===========================================================================
message("loading Brunner ...")
br <- br_load()
message("  ", nrow(br$meta), " cells x ", ncol(br$X), " proteins")

planes <- lapply(setNames(FUCCI_NORMS, FUCCI_NORMS), function(nrm) {
  message("FUCCI plane [", nrm, "] ..."); fucci_plane(nrm)$plane })

# --- the normalisation-stability filter ------------------------------------
stable <- planes[[1]] |>
  select(gene, c1, c2, amp_sum = amp, angle_sum = pref_angle, n_cells_fucci) |>
  inner_join(planes[[2]] |> select(gene, amp_none = amp, angle_none = pref_angle),
             by = "gene") |>
  mutate(angle_shift = circ_diff(angle_sum, angle_none)) |>
  filter(amp_sum >= MIN_AMP, amp_none >= MIN_AMP, angle_shift <= MAX_DANG) |>
  mutate(peak_state = state_of(angle_sum)) |>
  arrange(desc(amp_sum))

cyclic_out <- stable |>
  left_join(markers_all |> filter(!is.na(phase)) |>
              mutate(gene = canonical_symbol(Marker)) |> group_by(gene) |>
              summarise(published_phase = paste(sort(unique(as.character(phase))),
                                                collapse = "/"),
                        published_in = paste(sort(unique(Resource_ID)), collapse = ", "),
                        .groups = "drop"), by = "gene") |>
  mutate(status = ifelse(is.na(published_in), "not in any published set",
                         "already published")) |>
  select(gene, peak_state, angle_sum, angle_none, angle_shift, amp_sum, amp_none,
         n_cells_fucci, published_phase, published_in, status)
write_csv(cyclic_out, res_path("fucci_cyclic_proteins.csv"))

# --- project, on the stable set only ---------------------------------------
runs <- lapply(setNames(FUCCI_NORMS, FUCCI_NORMS), function(nrm) {
  pl  <- planes[[nrm]] |> filter(gene %in% stable$gene)
  pr  <- project_brunner(br, pl); cal <- calibrate(pr)
  pr  <- pr |> mutate(angle = (angle_raw + cal$rot) %% 360,
                      pseudotime = angle / 360, fucci_norm = nrm)
  list(pr = pr, cal = cal)
})

anchor_tbl <- bind_rows(lapply(FUCCI_NORMS, function(nrm) {
  runs[[nrm]]$pr |> group_by(cell_cycle_state) |>
    # spread BEFORE angle: summarise() evaluates sequentially, so computing
    # angle first would measure the spread of a single scalar
    summarise(n_cells = n(), conc = circ_conc(angle), circ_sd_deg = circ_sd(angle),
              angle = circ_med(angle), .groups = "drop") |>
    mutate(expected = unname(br_expected_angle[cell_cycle_state]),
           offset = circ_diff(angle, expected),
           batch_clean = cell_cycle_state %in% c("G1/S", "G2/M"),
           fucci_norm = nrm) |>
    select(cell_cycle_state, n_cells, angle, expected, offset, conc,
           circ_sd_deg, batch_clean, fucci_norm) }))

pseudotime_out <- runs[[PRIMARY]]$pr |>
  select(run_name, group_token, treatment, cell_cycle_state, acquisition_date,
         n_genes, n_genes_used, x, y, angle, pseudotime) |>
  left_join(runs[["none"]]$pr |> select(run_name, angle_check_none = angle),
            by = "run_name") |>
  mutate(peak_state_nearest = state_of(angle))

write_csv(pseudotime_out, res_path("brunner_pseudotime.csv"))
write_csv(anchor_tbl,     res_path("brunner_fucci_alignment.csv"))

# ===========================================================================
# 5. Does the FUCCI angle predict the Brunner move? (it does not -- see header)
# ===========================================================================
k <- which(br$meta$acquisition_date == CLEAN_BATCH &
           br$meta$cell_cycle_state %in% c("G1/S", "G2/M"))
Zk <- apply(br$X[k, , drop = FALSE], 2, resid_depth, depth = br$meta$n_genes[k])
is_g2m <- br$meta$cell_cycle_state[k] == "G2/M"

brunner_auc <- tibble(gene = colnames(Zk),
  auc_g2m = apply(Zk, 2, function(v) {
    ok <- is.finite(v)
    if (sum(ok & is_g2m) < 10 || sum(ok & !is_g2m) < 10) return(NA_real_)
    auc_rank(v[ok], is_g2m[ok]) }),
  n_brunner = colSums(is.finite(Zk)))

overlapping <- cyclic_out |>
  inner_join(brunner_auc, by = "gene") |> filter(is.finite(auc_g2m)) |>
  mutate(
    # the FUCCI angle predicts which way the protein must move between the two
    # batch-clean groups: expected sign = cos(a - 340) - cos(a - 225)
    exp_sign = sign(cos((angle_sum - br_expected_angle[["G2/M"]])*pi/180) -
                    cos((angle_sum - br_expected_angle[["G1/S"]])*pi/180)),
    obs_sign = sign(auc_g2m - 0.5),
    auc_strength = abs(auc_g2m - 0.5) * 2,
    moves_in_brunner = auc_strength >= MIN_AUC,
    agrees = moves_in_brunner & exp_sign == obs_sign,
    direction = ifelse(auc_g2m > 0.5, "up in G2/M", "down in G2/M")) |>
  arrange(desc(agrees), desc(amp_sum * auc_strength))
write_csv(overlapping, res_path("overlapping_classifiers.csv"))

mv <- overlapping |> filter(moves_in_brunner)
bt <- binom.test(sum(mv$agrees), nrow(mv), 0.5)

# ===========================================================================
# 6. figures
# ===========================================================================
grp_cols <- c(G1 = pal$s1, `G1/S` = pal$s2, `G2 (early)` = pal$s4,
              `G2/M` = pal$s5, `Not assigned` = pal$muted)
pr <- runs[[PRIMARY]]$pr |>
  mutate(cell_cycle_state = factor(cell_cycle_state, levels = names(grp_cols)))
cent <- pr |> filter(cell_cycle_state != "Not assigned") |>
  group_by(cell_cycle_state) |>
  summarise(x = median(x, na.rm = TRUE), y = median(y, na.rm = TRUE), .groups = "drop")

p16 <- ggplot(pr, aes(x, y, colour = cell_cycle_state)) +
  geom_hline(yintercept = 0, colour = pal$axis, linewidth = 0.3) +
  geom_vline(xintercept = 0, colour = pal$axis, linewidth = 0.3) +
  geom_point(alpha = 0.6, size = 1.4) +
  geom_point(data = cent, size = 5.5, shape = 21, fill = NA, stroke = 1.5) +
  scale_colour_manual(values = grp_cols) + coord_equal() + theme_cc() +
  labs(x = "cell-cycle plane, cos component", y = "sin component",
       subtitle = paste0("Brunner cells on the plane our FUCCI cells define (",
         nrow(stable), " normalisation-stable proteins)\nrings = group medians; ",
         "only the batch 20201010 groups (G1/S, G2/M) are unconfounded"))

# G1-1 straddles the wrap (-30..30), so it is drawn as two rects or the axis
# clips it away and the leftmost state silently disappears
bands <- tibble(state = factor(cc_levels, levels = cc_levels),
                lo = state_angle - 30, hi = state_angle + 30) |>
  mutate(lo = pmax(lo, 0)) |>
  bind_rows(tibble(state = factor("G1-1", levels = cc_levels), lo = 330, hi = 360))
p17 <- ggplot() +
  geom_rect(data = bands, aes(xmin = lo, xmax = hi, ymin = -Inf, ymax = Inf,
                              fill = state), alpha = 0.15) +
  scale_fill_manual(values = c(pal$seq, pal$s6)[1:6], guide = "none") +
  geom_density(data = pr |> filter(cell_cycle_state != "Not assigned"),
               aes(angle, colour = cell_cycle_state), linewidth = 0.9, bw = 20) +
  geom_vline(data = tibble(a = unname(br_expected_angle)), aes(xintercept = a),
             linetype = "22", colour = pal$ink2, linewidth = 0.4) +
  scale_colour_manual(values = grp_cols) +
  scale_x_continuous(breaks = state_angle, labels = cc_levels, limits = c(0, 360)) +
  theme_cc() +
  labs(x = "position on the FUCCI cycle — the axis WRAPS, 360 deg is 0 deg",
       y = "density",
       subtitle = paste0("dashed = where each drug group should sit. G1/S and G2/M land ",
         round(anchor_tbl$offset[anchor_tbl$fucci_norm == PRIMARY &
               anchor_tbl$cell_cycle_state == "G1/S"]), " and ",
         round(anchor_tbl$offset[anchor_tbl$fucci_norm == PRIMARY &
               anchor_tbl$cell_cycle_state == "G2/M"]),
         " deg away;\nG1 and G2 each own their acquisition day, so their position is not evidence."))

# the filter itself: artefact clusters move between normalisations, real
# cyclic proteins do not
both <- planes[[1]] |> select(gene, angle_sum = pref_angle, amp_sum = amp) |>
  inner_join(planes[[2]] |> select(gene, angle_none = pref_angle, amp_none = amp),
             by = "gene") |>
  filter(amp_sum >= MIN_AMP | amp_none >= MIN_AMP) |>
  mutate(kept = gene %in% stable$gene)
lab <- both |> filter(gene %in% c("GFP_GMNN","RFP_CDT1","RRM2","TOP2A","CCNB1",
                                  "ANLN","CCNE1","PCLAF","KIFC1","TPX2","NUCKS1","H1-4"))
p18 <- ggplot(both, aes(angle_sum, angle_none)) +
  geom_abline(slope = 1, intercept = 0, colour = pal$axis, linewidth = 0.4) +
  geom_point(aes(colour = kept), alpha = 0.55, size = 1.4) +
  ggrepel::geom_text_repel(data = lab, aes(label = gene), size = 2.8,
                           colour = pal$ink, max.overlaps = 30,
                           segment.colour = pal$axis) +
  scale_colour_manual(values = c(`TRUE` = pal$s1, `FALSE` = pal$muted),
    labels = c(`TRUE` = paste0("stable, kept (", nrow(stable), ")"),
               `FALSE` = "shifts with normalisation - loading artefact")) +
  scale_x_continuous(breaks = state_angle, labels = cc_levels, limits = c(0, 360)) +
  scale_y_continuous(breaks = state_angle, labels = cc_levels, limits = c(0, 360)) +
  coord_equal() + theme_cc() +
  labs(x = "preferred angle under sum normalisation",
       y = "preferred angle under no normalisation",
       subtitle = "Proteins off the diagonal are the per-cell loading trend seen from two sides;\nboth FUCCI reporters and the canonical cyclins stay put.")

ggsave(fig_path("fig16_brunner_cellcycle_plane.png"), p16, width = 7.4, height = 6.4, dpi = 200)
ggsave(fig_path("fig17_brunner_angle_vs_fucci_states.png"), p17, width = 9, height = 5, dpi = 200)
ggsave(fig_path("fig18_normalisation_stable_cyclic.png"), p18, width = 7.6, height = 7, dpi = 200)

# ===========================================================================
message("\n12 done.")
message(nrow(stable), " normalisation-stable cyclic proteins (of ",
        nrow(planes[[1]]), " tested)")
for (nrm in FUCCI_NORMS) {
  cl <- runs[[nrm]]$cal
  message("[FUCCI ", nrm, "] signed arc G1/S -> G2/M = +", round(cl$arc_obs),
          " deg (circle predicts +", round(cl$arc_exp), ")")
}
print(as.data.frame(anchor_tbl |> mutate(across(where(is.numeric), \(v) round(v, 2)))))
message("\nper-protein transfer: ", sum(mv$agrees), "/", nrow(mv), " agree (",
        round(100*mean(mv$agrees)), "%), binomial p = ", signif(bt$p.value, 3),
        " -- chance. See the header for why.")
