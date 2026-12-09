# ---------------------------------------------------------------------------
# 10_marker_trace_atlas.R
# A per-marker reference atlas: the measured trace of EVERY protein marker in
# the proteomics lists, averaged per FUCCI state, as a multi-page PDF.
#
# One panel per marker, grouped into pages by marker set. Each panel carries
#   - the median z-score per cell-cycle state in both datasets
#   - a shaded band at the part of the cycle where the publication says the
#     marker should be HIGH (drawn on the circular axis, so a G2/M expectation
#     wraps past S&G2 back onto G1-1)
#   - both normalisations: sum (solid, the current default) and unnormalised
#     (dotted). A marker that only "works" in one of the two is flagged by the
#     gap between the lines - see 09_g1_trends.R for that distinction.
#
# This is a look-up figure, not a test; the scoring lives in 03/06/08.
# ---------------------------------------------------------------------------

source("R/lib_score_genes.R")
source("R/00_marker_table.R")
source("R/config.R")

NORMS      <- c("sum", "none")     # first one is drawn as the solid line
MIN_CELLS  <- 5                    # cells per state needed to plot a point
PER_PAGE   <- 12                   # 4 x 3
PAGE_W     <- 11.7                 # A4 landscape
PAGE_H     <- 8.3

reporters <- c("RFP_CDT1", "GFP_GMNN")

# --- the markers ------------------------------------------------------------
prot <- markers_all |>
  filter(Modality == "Protein") |>
  transmute(set = paste0(Marker_set, " (", Resource_ID, ")"),
            Resource_ID, Marker,
            source_phase = Source_phase_or_state,
            phase = as.character(phase),
            gene = canonical_symbol(Marker)) |>
  distinct()

set_levels <- prot |> count(set, sort = TRUE) |> pull(set)
ph_levels  <- names(expected_angle_of)

wanted <- unique(c(prot$gene, reporters))

# --- median trace per state, per dataset, per normalisation -----------------
# Same normalisation ladder as 03: optional per-cell scale on the linear scale,
# then z per protein group per machine, then the median per state. Missing
# values stay missing (no zero fill) - a trace is a statement about the cells
# where the protein was actually seen.
state_profile <- function(path, dname, nrm) {
  d <- read_parquet(path) |>
    select(Run, Machine, CC.Status, Protein.Group, Genes, Log10.Abundance) |>
    filter(is.finite(Log10.Abundance))

  if (nrm != "none") {
    d <- d |> group_by(Run) |>
      mutate(Log10.Abundance = Log10.Abundance -
               if (nrm == "median") median(Log10.Abundance, na.rm = TRUE)
               else log10(sum(10^Log10.Abundance, na.rm = TRUE))) |>
      ungroup()
  }

  d |>
    group_by(Machine, Protein.Group) |>
    mutate(z = (Log10.Abundance - mean(Log10.Abundance, na.rm = TRUE)) /
                sd(Log10.Abundance, na.rm = TRUE)) |>
    ungroup() |>
    filter(is.finite(z)) |>
    separate_longer_delim(Genes, delim = ";") |>
    mutate(gene = canonical_symbol(trimws(Genes))) |>
    filter(gene %in% wanted) |>
    mutate(CC.Status = factor(CC.Status, levels = cc_levels)) |>
    group_by(gene, CC.Status) |>
    summarise(med = median(z), n = n(), .groups = "drop") |>
    filter(n >= MIN_CELLS) |>
    mutate(dataset = dname, cell_norm = nrm,
           x = as.integer(CC.Status))
}

traces <- imap(datasets, function(path, dname) {
  map(NORMS, \(n) state_profile(path, dname, n)) |> bind_rows()
}) |> bind_rows() |>
  mutate(dataset = factor(dataset, levels = names(datasets)),
         cell_norm = factor(cell_norm, levels = NORMS))

readr::write_csv(traces |> select(dataset, cell_norm, gene, state = CC.Status, x, n, med),
                 res_path("marker_state_traces.csv"))

# --- one row per panel ------------------------------------------------------
# a marker in three lists gets three panels, one on each list's pages
detected <- traces |> distinct(gene, dataset) |> mutate(seen = TRUE)

# cells behind each trace. A marker can clear "detected" on a handful of cells,
# so every panel states its support: a two-point line off 6 cells is not a trend.
support <- traces |>
  filter(cell_norm == NORMS[1]) |>
  group_by(gene, dataset) |>
  summarise(n = sum(n), .groups = "drop") |>
  pivot_wider(names_from = dataset, values_from = n) |>
  transmute(gene,
            support = paste0("sc ", coalesce(.data[[names(datasets)[1]]], 0L),
                             " · lf ", coalesce(.data[[names(datasets)[2]]], 0L)))

panels <- prot |>
  mutate(phase = factor(phase, levels = ph_levels),
         set   = factor(set, levels = set_levels),
         # where on the circle the paper says it peaks; the axis is 1..6 with
         # 60 deg per state, so an angle past 330 deg wraps back onto G1-1
         exp_x = unname(expected_angle_of[as.character(phase)]) / 60 + 1) |>
  left_join(detected |> filter(dataset == names(datasets)[1]) |>
              transmute(gene, in_sc = seen), by = "gene") |>
  left_join(detected |> filter(dataset == names(datasets)[2]) |>
              transmute(gene, in_lf = seen), by = "gene") |>
  mutate(in_sc = coalesce(in_sc, FALSE), in_lf = coalesce(in_lf, FALSE)) |>
  left_join(support, by = "gene") |>
  # published phase first, then measured markers before unquantified ones, so
  # the empty panels collect at the end of each phase block
  arrange(set, phase, desc(in_sc | in_lf), gene) |>
  mutate(label = paste0(gene, "   •   ", phase),
         sub   = ifelse(as.character(phase) == source_phase, "",
                        paste0('"', str_trunc(source_phase, 34), '"')))

# --- page rendering ---------------------------------------------------------
ds_cols <- setNames(c(pal$s1, pal$s2), names(datasets))

draw_page <- function(pp, header, page_no, page_tot) {
  pp <- pp |> mutate(panel = factor(label, levels = label))

  dat <- pp |> select(panel, gene, phase) |>
    inner_join(traces, by = "gene", relationship = "many-to-many")

  # expectation band: half a state either side of the published peak angle,
  # duplicated at the wrap so a G2/M marker is flagged at BOTH ends of the axis
  band <- pp |> select(panel, phase, exp_x) |>
    mutate(lo = exp_x - 0.5, hi = exp_x + 0.5)
  band <- bind_rows(band,
                    band |> filter(hi > 6.5) |> mutate(lo = lo - 6, hi = hi - 6),
                    band |> filter(lo < 0.5) |> mutate(lo = lo + 6, hi = hi + 6)) |>
    mutate(lo = pmax(lo, 0.4), hi = pmin(hi, 6.6)) |>
    filter(hi > lo)

  miss <- pp |> filter(!in_sc & !in_lf) |> select(panel)
  note <- pp |> filter(nzchar(sub)) |> select(panel, sub)
  supp <- pp |> filter(in_sc | in_lf, !is.na(support)) |> select(panel, support)

  g <- ggplot(dat, aes(x, med)) +
    geom_rect(data = band, inherit.aes = FALSE,
              aes(xmin = lo, xmax = hi, ymin = -Inf, ymax = Inf, fill = phase),
              alpha = 0.18) +
    geom_hline(yintercept = 0, colour = pal$axis, linewidth = 0.3) +
    geom_line(aes(colour = dataset, linetype = cell_norm,
                  group = interaction(dataset, cell_norm)), linewidth = 0.55) +
    geom_point(aes(colour = dataset, group = interaction(dataset, cell_norm)),
               size = 0.7) +
    geom_text(data = note, inherit.aes = FALSE, aes(label = sub),
              x = 3.5, y = Inf, vjust = 1.4, size = 2.1, colour = pal$muted) +
    geom_text(data = miss, inherit.aes = FALSE, label = "not quantified",
              x = 3.5, y = 0, size = 2.6, colour = pal$muted, fontface = "italic") +
    geom_text(data = supp, inherit.aes = FALSE, aes(label = support),
              x = 6.5, y = -Inf, hjust = 1, vjust = -0.6, size = 1.9,
              colour = pal$muted) +
    facet_wrap(~ panel, ncol = 4, nrow = 3, drop = FALSE) +
    scale_x_continuous(breaks = seq_along(cc_levels), labels = cc_levels,
                       limits = c(0.4, 6.6), expand = c(0, 0)) +
    scale_colour_manual(values = ds_cols, drop = FALSE) +
    scale_fill_manual(values = phase_cols, drop = FALSE, guide = "none") +
    scale_linetype_manual(values = c(sum = "solid", none = "22"), drop = FALSE,
                          labels = c(sum = "sum-normalised (fraction)",
                                     none = "unnormalised (amount)")) +
    labs(x = NULL, y = "median z-score") +
    theme_cc(9) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 6),
          panel.spacing = grid::unit(0.7, "lines"),
          strip.text = element_text(size = 8),
          legend.position = "bottom", legend.box = "horizontal")

  plot_grid(
    draw_line_of_text(header, 12, pal$ink, "bold"),
    draw_line_of_text(paste0("shaded = the part of the cycle where the ",
                             "publication says this marker is HIGH   |   page ",
                             page_no, " of ", page_tot), 8, pal$muted),
    g, ncol = 1, rel_heights = c(0.045, 0.03, 1))
}

# --- assemble the document --------------------------------------------------
pages <- list()

# page 1: the FUCCI reporters, as the positive control for reading the rest
rep_pp <- tibble(
  gene = reporters,
  phase = factor(c("G1", "S"), levels = ph_levels),
  label = c("RFP_CDT1   •   accumulates through G1, destroyed at G1/S",
            "GFP_GMNN   •   flat in G1, rises through S/G2"),
  sub = "", exp_x = c(180, 285) / 60 + 1,
  in_sc = TRUE, in_lf = TRUE) |>
  left_join(support, by = "gene")

pages[[1]] <- draw_page(rep_pp,
  "Marker trace atlas - positive controls: the FUCCI reporters themselves", 1, 1)

for (s in set_levels) {
  pp <- panels |> filter(set == s)
  chunks <- split(pp, ceiling(seq_len(nrow(pp)) / PER_PAGE))
  for (i in seq_along(chunks)) {
    pages[[length(pages) + 1]] <- draw_page(
      chunks[[i]], paste0(s, " - ", nrow(pp), " markers"), i, length(chunks))
  }
}

out <- fig_path("marker_trace_atlas.pdf")
# cairo_pdf, not pdf(): the source-phase strings carry arrows ("Mitosis -> G1/S")
# that the base pdf device cannot encode on Windows
cairo_pdf(out, width = PAGE_W, height = PAGE_H, onefile = TRUE)
walk(pages, print)
invisible(dev.off())

message("10 done: ", out, " - ", length(pages), " pages, ",
        nrow(panels), " marker panels over ", length(set_levels), " sets")
