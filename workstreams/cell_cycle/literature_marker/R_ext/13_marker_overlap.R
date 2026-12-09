# ---------------------------------------------------------------------------
# R_ext/13_marker_overlap.R
#
# How much do the published marker sets actually agree with each other? This is
# the whole marker-overlap family and it lives here, not in R/, because it runs
# on the EXTENDED marker table: the curated xlsx plus the markers and phase
# corrections read back out of the primary papers
# (data/marker_extensions.csv, one PMCID + verbatim quote per row).
#
#   fig19  all 7 protein resources
#   fig20  the independent, well-powered protein resources (>= MIN_SET markers,
#          Brunner and Aviner pooled)
#   fig21  the RNA resources
#   fig22  fig20 repeated on the AS-COMPILED table - the before/after control
#   fig23  protein against RNA, pooled by modality
#   *b     the uniqueness panel on its own
#   *c     same phase / adjacent / two apart / three apart
#
# Two facts drive the design, both verified against the papers in
# marker_source_verification.md:
#   - R01 Brunner's panel was SELECTED FROM Aviner's data (top 60 per phase by
#     z-scored fold change, filtered to >=70% quantification), so R01 and R02
#     are one measurement and are pooled before any agreement is counted.
#   - R15 Lane's phase labels were a blanket "G1 -> S" on a study that measured
#     G1->S AND S->G2. The corrections are in the extension file; fig22 shows
#     what the numbers looked like before them.
#
# Marker-table only - no measured data, so nothing here depends on the per-cell
# normalisation, which is why it gets its own results dir instead of living
# under results/ or results_sum/. Driver: run_all.R
# ---------------------------------------------------------------------------

source("R/lib_score_genes.R")
source("R/00_marker_table.R")
source("R/config.R")

CORE <- c("R01", "R02", "R03", "R15")

# canonical symbols, so an alias in one list still matches the other
mk_all <- markers_all |>
  transmute(set = paste0(Marker_set, " (", Resource_ID, ")"),
            rid = Resource_ID, modality = Modality, Marker,
            phase = as.character(phase), phase_pos,
            gene = canonical_symbol(Marker)) |>
  distinct()

prot_all <- mk_all |> filter(modality == "Protein")
rna_rids <- mk_all |> filter(modality == "RNA") |> pull(rid) |> unique()

# ---------------------------------------------------------------------------
# Extensions read back from the primary papers (marker_source_verification.md).
# `correct` rows overwrite a phase the compilation got wrong; `add` rows are
# markers the paper names that the compilation missed. A blank phase means the
# paper gives no single peak (e.g. a trough, or two peaks) - the marker still
# counts for overlap but never for a phase call.
# fig19, fig20, fig21 and fig23 use the EXTENDED table - it is the best current
# knowledge of what each paper actually says. fig22 deliberately keeps the
# AS-COMPILED table, so the before/after contrast stays visible. The curated
# xlsx itself is never modified.
# ---------------------------------------------------------------------------
EXT_FILE <- "data/marker_extensions.csv"
PHASE_POS <- setNames(seq_along(names(expected_angle_of)) - 1L, names(expected_angle_of))

apply_extensions <- function(d, path = EXT_FILE) {
  if (!file.exists(path)) { message("no extension file, skipping"); return(d) }
  e <- readr::read_csv(path, show_col_types = FALSE, progress = FALSE) |>
    mutate(phase = ifelse(phase == "" | is.na(phase), NA_character_, phase),
           phase_pos = unname(PHASE_POS[phase]),
           gene = canonical_symbol(Marker))

  set_of <- d |> distinct(rid, set, modality)
  e <- e |> select(-Marker_set) |> left_join(set_of, by = c("Resource_ID" = "rid")) |>
    transmute(set, rid = Resource_ID, modality, Marker, phase, phase_pos, gene, action)

  # corrections replace the existing row for that resource+marker
  keys <- e |> filter(action == "correct") |> transmute(rid, gene)
  d2 <- d |> anti_join(keys, by = c("rid", "gene"))

  bind_rows(d2, e |> select(-action)) |> distinct()
}

mk_ext <- apply_extensions(mk_all)

# Brunner's panel was SELECTED FROM Aviner's data (top 60 per phase by z-scored
# fold change, filtered to >=70% quantification in their cells), so R01 and R02
# are one measurement, not two. Counting them as two agreeing resources would
# double-count it. merge_sources() collapses them into a single resource for
# the focused analysis; fig19 keeps them apart to show the sets as published.
merge_sources <- function(d, rids, label) {
  d |> mutate(set = ifelse(rid %in% rids, label, set),
              rid = ifelse(rid %in% rids, paste(rids, collapse = "+"), rid)) |>
    distinct()
}

BA_LABEL   <- "Brunner + Aviner (R01+R02)"
ext_merged <- merge_sources(mk_ext, c("R01", "R02"), BA_LABEL)   # extended, pooled
mk_merged  <- merge_sources(mk_all, c("R01", "R02"), BA_LABEL)   # as compiled, pooled

# a resource needs this many markers before an overlap statement means anything
MIN_SET <- 15

# max disagreement between two phase calls, in steps on the 6-position circle
sev_levels <- c("same phase", "adjacent (1 step)", "two phases apart",
                "three apart (opposite side)")
sev_cols <- setNames(c(pal$s3, pal$s4, pal$s2, "#e34948"), sev_levels)

step_spread <- function(pos) {
  pos <- pos[!is.na(pos)]
  if (length(pos) < 2) return(NA_integer_)
  g <- expand.grid(i = pos, j = pos)
  max(pmin(abs(g$i - g$j) %% 6, 6 - abs(g$i - g$j) %% 6))
}

# ===========================================================================
make_overlap <- function(rids, tag, title, note, c_min_sets = 2,
                         stem = "proteomics_overlap", data = mk_all) {

  prot <- data |> filter(rid %in% rids)
  set_levels <- prot |> count(set, sort = TRUE) |> pull(set)
  prot <- prot |> mutate(set = factor(set, levels = set_levels))
  short <- setNames(sub("^(.*) \\((R\\d+)\\)$", "\\2 \\1", set_levels), set_levels)

  per_gene <- prot |>
    group_by(gene) |>
    summarise(n_sets = n_distinct(set), n_phases = n_distinct(phase), .groups = "drop")
  shared_genes <- per_gene |> filter(n_sets >= 2) |> pull(gene)

  # --- a: pairwise overlap --------------------------------------------------
  memb <- split(prot$gene, prot$set)

  pairs <- expand.grid(a = set_levels, b = set_levels, stringsAsFactors = FALSE) |>
    as_tibble() |>
    mutate(ia = match(a, set_levels), ib = match(b, set_levels)) |>
    filter(ia > ib) |>
    mutate(shared  = map2_int(a, b, \(x, y) length(intersect(memb[[x]], memb[[y]]))),
           union_n = map2_int(a, b, \(x, y) length(union(memb[[x]], memb[[y]]))),
           jaccard = shared / union_n,
           a = factor(a, levels = set_levels),
           b = factor(b, levels = rev(set_levels)))

  fig_a <- ggplot(pairs, aes(a, b)) +
    geom_tile(aes(fill = jaccard), colour = pal$surface, linewidth = 1) +
    geom_text(aes(label = shared, colour = jaccard > 0.06), size = 3.6, fontface = "bold") +
    scale_fill_gradientn(colours = pal$seq, limits = c(0, max(pairs$jaccard)),
                         name = "Jaccard") +
    scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = pal$ink2), guide = "none") +
    scale_x_discrete(labels = short) + scale_y_discrete(labels = short) +
    labs(subtitle = paste0("a  Markers in both resources (fill = Jaccard) — ",
                           n_distinct(prot$gene), " unique markers in total"),
         x = NULL, y = NULL) +
    theme_cc() +
    theme(axis.text.x = element_text(angle = 30, hjust = 1),
          panel.grid.major = element_blank(),
          legend.position = "right", legend.title = element_text(colour = pal$ink2))

  # --- b: uniqueness --------------------------------------------------------
  lab_shared <- "also in another set here"
  own <- prot |>
    mutate(status = ifelse(gene %in% shared_genes, lab_shared, "unique to this set")) |>
    count(set, status) |>
    mutate(status = factor(status, levels = c("unique to this set", lab_shared)))
  totals <- own |> group_by(set) |> summarise(n = sum(n), .groups = "drop")

  # the in-bar label only fits if the blue segment is wide enough; for a 6- or
  # 1-marker resource it would overflow into the count, so drop it there
  frac_lab <- own |>
    filter(status == "unique to this set") |>
    left_join(totals, by = "set", suffix = c("_u", "_t")) |>
    mutate(lab = sprintf("%.0f%% unique", 100 * n_u / n_t)) |>
    filter(n_u >= 0.18 * max(totals$n))

  mk_b <- function(sub) {
    ggplot(own, aes(n, fct_rev(set), fill = status)) +
      # reverse = TRUE so "unique" is the leftmost segment, which is what the
      # in-bar percentage label sits on
      geom_col(width = 0.68, position = position_stack(reverse = TRUE)) +
      geom_text(data = totals, aes(x = n, y = fct_rev(set), label = n), inherit.aes = FALSE,
                hjust = -0.3, size = 3, colour = pal$ink2) +
      geom_text(data = frac_lab, aes(x = 0.6, y = fct_rev(set), label = lab), inherit.aes = FALSE,
                hjust = 0, size = 2.9, colour = "white", fontface = "bold") +
      scale_fill_manual(values = setNames(c(pal$s1, pal$s2),
                                          c("unique to this set", lab_shared))) +
      scale_y_discrete(labels = short) +
      scale_x_continuous(expand = expansion(mult = c(0, 0.12))) +
      labs(subtitle = sub, x = "markers", y = NULL) +
      theme_cc()
  }

  # A shared marker is counted once per resource that claims it, so the orange
  # segments sum to more than the number of distinct shared markers (panel c).
  # Say so, or the two panels look inconsistent.
  n_entries <- sum(own$n[own$status == lab_shared])
  share_note <- sprintf(
    "orange counts each marker once per resource: %d entries = %d distinct shared markers",
    n_entries, length(shared_genes))

  fig_b <- mk_b("b  Markers unique to a single resource")   # share_note goes in the footer

  # --- c: the shared markers and their phase calls --------------------------
  # with many sets the full list is unreadable, so c_min_sets raises the bar
  c_genes <- per_gene |> filter(n_sets >= c_min_sets) |> pull(gene)

  ord <- per_gene |> filter(gene %in% c_genes) |>
    arrange(desc(n_sets), n_phases, gene) |> pull(gene)

  dots <- prot |> filter(gene %in% c_genes) |>
    mutate(gene = factor(gene, levels = rev(ord)),
           phase = factor(phase, levels = names(phase_cols)))

  conflict <- per_gene |> filter(gene %in% c_genes) |>
    mutate(gene = factor(gene, levels = rev(ord)),
           lab = ifelse(n_phases > 1, paste0(n_phases, " phases"), ""))

  fig_c <- ggplot(dots, aes(set, gene)) +
    geom_hline(yintercept = seq_along(ord), colour = pal$grid, linewidth = 0.3) +
    geom_point(aes(colour = phase), size = 3.6) +
    geom_text(data = conflict, aes(x = length(set_levels) + 0.6, y = gene, label = lab),
              inherit.aes = FALSE, hjust = 0, size = 2.8, colour = pal$s2) +
    scale_colour_manual(values = phase_cols, drop = TRUE, name = NULL) +
    scale_x_discrete(labels = short, expand = expansion(add = c(0.6, 2.2))) +
    labs(subtitle = if (c_min_sets > 2)
           paste0("c  The ", length(c_genes), " markers claimed by ", c_min_sets,
                  " or more of these resources (of ", length(shared_genes),
                  " claimed by ≥2) — and the phase each assigns")
         else
           paste0("c  The only ", length(c_genes),
                  " markers two or more of these resources both call markers — and the phase each assigns"),
         x = NULL, y = NULL) +
    theme_cc() +
    theme(axis.text.x = element_text(angle = 30, hjust = 1),
          panel.grid.major.y = element_blank())

  # draw_label does not wrap, so long footers have to be split by hand
  foot <- strwrap(paste0(share_note, ". ", note), width = 165)
  fig <- plot_grid(
    draw_line_of_text(title, 13, pal$ink, "bold"),
    plot_grid(fig_a, fig_b, nrow = 1, rel_widths = c(1.15, 1)),
    fig_c,
    plot_grid(plotlist = lapply(foot, draw_line_of_text, size = 8, colour = pal$muted),
              ncol = 1),
    ncol = 1, rel_heights = c(0.05, 1, 1.1, 0.03 * length(foot)))

  # panel c grows with the number of shared markers, so the page has to as well
  ggsave(fig_path(paste0(tag, "_", stem, ".png")), fig,
         width = 12, height = 10.5 + max(0, (length(c_genes) - 22) * 0.22),
         dpi = 200, limitsize = FALSE, bg = pal$surface)

  # --- the uniqueness panel on its own --------------------------------------
  fig_solo <- plot_grid(
    draw_line_of_text("How much of each marker set is unique to it", 13, pal$ink, "bold"),
    mk_b(paste0("orange = the marker is also claimed by another of these ",
                length(set_levels), " resources")),
    draw_line_of_text(share_note, 8, pal$muted),
    ncol = 1, rel_heights = c(0.10, 1, 0.07))

  ggsave(fig_path(paste0(tag, "b_marker_uniqueness.png")), fig_solo,
         width = 8.5, height = 1.4 + 0.62 * length(set_levels), dpi = 200,
         bg = pal$surface)

  # --- tables ---------------------------------------------------------------
  overlap_tbl <- prot |>
    filter(gene %in% shared_genes) |>
    group_by(gene) |>
    summarise(n_sets = n_distinct(set),
              resources = paste(sort(unique(rid)), collapse = ", "),
              calls = paste(sort(paste0(phase, " [", rid, "]")), collapse = " ; "),
              phases = paste(sort(unique(phase[!is.na(phase)])), collapse = " / "),
              n_phases = n_distinct(phase[!is.na(phase)]),
              max_shift = step_spread(phase_pos),
              .groups = "drop") |>
    mutate(severity = case_when(is.na(max_shift) ~ NA_character_,
                                max_shift == 0 ~ sev_levels[1],
                                max_shift == 1 ~ sev_levels[2],
                                max_shift == 2 ~ sev_levels[3],
                                TRUE           ~ sev_levels[4]),
           phase_agreement = ifelse(n_phases <= 1, "agree", "conflict")) |>
    arrange(desc(max_shift), desc(n_sets), gene)

  # --- severity: same phase / adjacent / 2 or 3 apart -----------------------
  sev <- overlap_tbl |>
    filter(!is.na(severity)) |>
    count(severity) |>
    mutate(severity = factor(severity, levels = sev_levels),
           frac = n / sum(n)) |>
    tidyr::complete(severity, fill = list(n = 0L, frac = 0))

  fig_sev <- ggplot(sev, aes(severity, frac, fill = severity)) +
    geom_col(width = 0.66) +
    geom_text(aes(label = ifelse(n > 0, sprintf("%d\n%.0f%%", n, 100 * frac), "0")),
              vjust = -0.25, size = 3.2, colour = pal$ink2, lineheight = 0.95) +
    scale_fill_manual(values = sev_cols, guide = "none") +
    scale_y_continuous(labels = scales::percent,
                       expand = expansion(mult = c(0, 0.20))) +
    labs(subtitle = paste0("How far apart are the phase calls, for the ", sum(sev$n),
                           " markers claimed by two or more of these ", length(set_levels),
                           " resources?"),
         x = NULL, y = "of shared markers") +
    theme_cc() +
    theme(axis.text.x = element_text(size = 9, colour = pal$ink2))

  fig_sev <- plot_grid(
    draw_line_of_text("Do the resources that share a marker agree on its phase?",
                      13, pal$ink, "bold"),
    fig_sev,
    draw_line_of_text(paste("Steps on the harmonised circle G1 → G1/S → S → G2 → G2/M → M/G1.",
                            "Adjacent = the same rise described with a different bin edge."),
                      8, pal$muted),
    ncol = 1, rel_heights = c(0.09, 1, 0.06))

  ggsave(fig_path(paste0(tag, "c_phase_call_distance.png")), fig_sev,
         width = 7.5, height = 5, dpi = 200, bg = pal$surface)

  readr::write_csv(overlap_tbl, res_path(paste0(tag, "_set_overlap.csv")))
  readr::write_csv(pairs |> select(set_a = a, set_b = b, shared, union_n, jaccard),
                   res_path(paste0(tag, "_set_overlap_pairs.csv")))
  readr::write_csv(own |> left_join(totals, by = "set", suffix = c("", "_total")),
                   res_path(paste0(tag, "_set_uniqueness.csv")))

  message(tag, ": ", length(shared_genes), " of ", n_distinct(prot$gene),
          " markers in >1 resource; ",
          sum(overlap_tbl$phase_agreement == "conflict", na.rm = TRUE),
          " of those disagree on phase")
  list(tbl = overlap_tbl, pairs = pairs, uniq = own, sev = sev)
}

# ===========================================================================
all7 <- make_overlap(
  unique(prot_all$rid), "fig19",
  "Overlap between the proteomics marker sets only (RNA resources excluded)",
  paste("Includes the markers and phase corrections read back out of the primary papers (data/marker_extensions.csv).",
        "A row of one colour in c = the resources agree on the phase; two colours = they do not."),
  data = mk_ext)

# the focused view: independent resources only, Brunner and Aviner merged, and
# only those big enough to carry an overlap statement
ext_sizes <- ext_merged |> filter(modality == "Protein") |> count(rid, name = "n_markers")
message("extended protein set sizes:"); print(as.data.frame(ext_sizes))
ext_keep <- ext_sizes |> filter(n_markers >= MIN_SET) |> pull(rid)

core3 <- make_overlap(
  ext_keep, "fig20",
  "Overlap between the independent well-powered proteomics resources",
  paste("Brunner (R01) and Aviner (R02) are pooled: Brunner's panel was selected from Aviner's fold-change data, so they are one measurement.",
        "Includes the paper-verified extensions. Ly (10 markers), Herr (6) and Leduc (1) are still too few to support an overlap statement."),
  data = ext_merged)

# RNA resources, for the same treatment. peco (R10) carries no discrete phase,
# so it contributes to the overlap but never to a phase call.
rna <- make_overlap(
  rna_rids, "fig21", data = mk_ext,
  "Overlap between the RNA marker sets (Tirosh/Seurat, the five Whitfield phase sets, peco)",
  paste("Whitfield's five sets are one resource split by phase, yet 48 of its 727 genes sit in two of them —",
        "the bin-edge ambiguity exists inside a single curation. Tirosh/Seurat has no G1 set; peco carries no phase (grey)."),
  c_min_sets = 3, stem = "rna_overlap")

# ===========================================================================
# fig22 - the same focused view BEFORE the papers were re-read, kept so the
# effect of the corrections stays visible (compare fig22c with fig20c)
# ===========================================================================
core_asis <- make_overlap(
  c("R01+R02", "R03", "R15"), "fig22",
  "The same three resources as first compiled, before re-reading the papers",
  paste("Comparison figure for fig20. Lane still carries the blanket \"G1 -> S\" label here, which is what makes CCNB1 an",
        "opposite-side conflict; the paper itself puts it in S -> G2. See marker_source_verification.md."),
  data = mk_merged, stem = "proteomics_overlap_as_compiled")

# ===========================================================================
# fig23 - protein vs RNA: do the two modalities agree where they overlap?
# ===========================================================================
# Pooled by modality, because the question is about mRNA-vs-protein timing, not
# about any one resource. For each marker the distance is the CLOSEST protein-
# RNA call pair: "do the modalities agree at all?" Within-modality disagreement
# is already covered by fig19-21.
cross <- mk_ext |>
  filter(!is.na(phase)) |>
  group_by(gene) |>
  summarise(
    prot_calls = paste(sort(unique(phase[modality == "Protein"])), collapse = " / "),
    rna_calls  = paste(sort(unique(phase[modality == "RNA"])), collapse = " / "),
    n_prot = n_distinct(rid[modality == "Protein"]),
    n_rna  = n_distinct(rid[modality == "RNA"]),
    pp = list(unique(phase_pos[modality == "Protein"])),
    rp = list(unique(phase_pos[modality == "RNA"])),
    .groups = "drop") |>
  mutate(where = case_when(n_prot > 0 & n_rna > 0 ~ "both modalities",
                           n_prot > 0 ~ "protein only", TRUE ~ "RNA only"))

both <- cross |>
  filter(where == "both modalities") |>
  mutate(min_shift = map2_int(pp, rp, function(a, b) {
           g <- expand.grid(i = a, j = b)
           min(as.integer(pmin(abs(g$i - g$j) %% 6, 6 - abs(g$i - g$j) %% 6)))
         }),
         severity = factor(case_when(min_shift == 0 ~ sev_levels[1],
                                     min_shift == 1 ~ sev_levels[2],
                                     min_shift == 2 ~ sev_levels[3],
                                     TRUE           ~ sev_levels[4]),
                           levels = sev_levels)) |>
  select(-pp, -rp)

readr::write_csv(both |> arrange(desc(min_shift), gene),
                 res_path("fig23_protein_vs_rna.csv"))

# separate bars, not a stack: the protein-only and shared segments are too
# narrow next to 665 RNA-only markers for in-bar labels to fit
f23a <- cross |> count(where) |>
  mutate(where = factor(where, levels = c("RNA only", "both modalities", "protein only"))) |>
  ggplot(aes(n, where, fill = where)) +
  geom_col(width = 0.6) +
  geom_text(aes(label = n), hjust = -0.25, size = 3.2, colour = pal$ink2) +
  scale_fill_manual(values = c("protein only" = pal$s1, "both modalities" = pal$s6,
                               "RNA only" = pal$s2), guide = "none") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(subtitle = paste0("a  Where each phase-labelled marker lives (",
                         nrow(cross), " unique markers)"), x = "markers", y = NULL) +
  theme_cc()

f23b <- both |> count(severity, .drop = FALSE) |>
  mutate(frac = n / sum(n)) |>
  ggplot(aes(severity, frac, fill = severity)) +
  geom_col(width = 0.66) +
  geom_text(aes(label = sprintf("%d\n%.0f%%", n, 100 * frac)), vjust = -0.25,
            size = 3.2, colour = pal$ink2, lineheight = 0.95) +
  scale_fill_manual(values = sev_cols, guide = "none") +
  scale_y_continuous(labels = scales::percent, expand = expansion(mult = c(0, 0.22))) +
  labs(subtitle = paste0("b  Closest protein-vs-RNA phase call, for the ", nrow(both),
                         " markers claimed by both modalities"),
       x = NULL, y = "of shared markers") +
  theme_cc() + theme(axis.text.x = element_text(size = 9, colour = pal$ink2))

disagree <- both |> filter(min_shift >= 1) |> arrange(min_shift, gene)

f23c <- disagree |>
  select(gene, min_shift, Protein = prot_calls, RNA = rna_calls) |>
  tidyr::pivot_longer(c(Protein, RNA), names_to = "modality", values_to = "calls") |>
  mutate(gene = factor(gene, levels = rev(disagree$gene))) |>
  ggplot(aes(modality, gene)) +
  geom_hline(yintercept = seq_len(nrow(disagree)), colour = pal$grid, linewidth = 0.3) +
  geom_text(aes(label = calls, colour = modality), size = 2.9, fontface = "bold") +
  scale_colour_manual(values = c(Protein = pal$s1, RNA = pal$s2), guide = "none") +
  scale_x_discrete(expand = expansion(add = 0.6)) +
  labs(subtitle = paste0("c  The ", nrow(disagree),
                         " markers where no protein call matches any RNA call"),
       x = NULL, y = NULL) +
  theme_cc() + theme(panel.grid.major.y = element_blank())

fig23 <- plot_grid(
  draw_line_of_text("Do the protein and RNA resources agree where they claim the same marker?",
                    13, pal$ink, "bold"),
  plot_grid(f23a, f23b, nrow = 1, rel_widths = c(1, 1.1)),
  f23c,
  draw_line_of_text(paste("Distance is the closest protein-RNA pair, so a marker counts as agreeing if ANY",
                          "of its protein calls matches ANY of its RNA calls. mRNA leads protein, so an",
                          "adjacent offset is the expected result, not an error."),
                    8, pal$muted),
  ncol = 1, rel_heights = c(0.06, 0.75, 1 + max(0, (nrow(disagree) - 20) * 0.03), 0.06))

ggsave(fig_path("fig23_protein_vs_rna.png"), fig23,
       width = 11, height = 6 + 0.20 * nrow(disagree), dpi = 200,
       limitsize = FALSE, bg = pal$surface)

message("fig23: ", nrow(both), " markers in both modalities, ",
        nrow(disagree), " with no matching call")

print(as.data.frame(core3$tbl))
cat("\n--- fig20c: independent proteomics, extended ---\n"); print(as.data.frame(core3$sev))
cat("\n--- fig22c: the same, as first compiled ---\n"); print(as.data.frame(core_asis$sev))
cat("\n--- fig19c: all 7 protein resources, extended ---\n"); print(as.data.frame(all7$sev))
cat("\n--- fig23: protein vs RNA ---\n"); print(as.data.frame(both |> count(severity, .drop=FALSE)))
cat("\n--- fig20 uniqueness ---\n"); print(as.data.frame(core3$uniq))
cat("\n--- phase-call distance, RNA ---\n"); print(as.data.frame(rna$sev))
cat("\n--- phase-call distance, all 7 proteomics as published ---\n"); print(as.data.frame(all7$sev))
cat("\n--- uniqueness, 3 independent proteomics ---\n"); print(as.data.frame(core3$uniq))
