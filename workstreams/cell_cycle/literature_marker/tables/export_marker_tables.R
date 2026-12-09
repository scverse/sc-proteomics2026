# Export the two marker tables behind Figure 2a, for upload as supplementary tables.
# Run from literature_marker/ (project root of this folder).
#   Table S_a1: all markers of the three independent proteomic sets shown in panel a
#               (Kelly, Brunner+Aviner pooled, Lane), on the paper-corrected (extended) table.
#   Table S_a2: the 19 markers shared by >= 2 of those sets, with the phase call of every set.
# Uses the pipeline's own objects (R_ext/13_marker_overlap.R) but redirects ALL its outputs into a throw-away
# folder, so results_extended/ is not touched.  Run from the project root.
tmp <- "tables/_ext_tmp"
.cfg_results <- tmp
suppressMessages(source("R_ext/13_marker_overlap.R"))
cat("\next_merged columns:\n"); print(names(ext_merged))
cat("ext_keep:", ext_keep, "\n")

# ---- tables ----
suppressMessages({library(dplyr); library(tidyr)})
dir.create("tables", showWarnings = FALSE)
lab <- c("R01+R02" = "Brunner + Aviner (pooled)", "R03" = "Kelly", "R15" = "Lane")
a <- ext_merged |> filter(modality == "Protein", rid %in% ext_keep) |>
  transmute(gene, marker_as_listed = Marker, resource = unname(lab[rid]), resource_id = rid, phase = phase) |>
  distinct() |>
  group_by(gene) |> mutate(n_resources = n_distinct(resource_id), shared = n_resources > 1) |> ungroup() |>
  arrange(desc(shared), gene, resource)
write.csv(a, "tables/TableS_panel_a_all_markers.csv", row.names = FALSE)
cat("all markers:", nrow(a), "entries,", n_distinct(a$gene), "distinct genes,", n_distinct(a$gene[a$shared]), "shared\n")
b <- a |> filter(shared) |> select(gene, resource, phase) |>
  group_by(gene, resource) |> summarise(phase = paste(unique(phase), collapse = " / "), .groups = "drop") |>
  pivot_wider(names_from = resource, values_from = phase) |>
  left_join(read.csv("results_extended/fig20_set_overlap.csv") |> select(gene, n_sets, phase_agreement, severity), by = "gene") |>
  arrange(desc(n_sets), severity, gene)
write.csv(b, "tables/TableS_panel_a_19_shared_markers.csv", row.names = FALSE, na = "")
print(as.data.frame(b))
unlink(tmp, recursive = TRUE)

# ---- TSV of the 19 shared markers: corrected phase + raw label as compiled from the paper (xlsx "Source_phase_or_state") ----
tmp <- "tables/_ext_tmp"; .cfg_results <- tmp
suppressMessages(source("R_ext/13_marker_overlap.R")); unlink(tmp, recursive = TRUE)
raw <- markers_all |> filter(Modality == "Protein", Resource_ID %in% c("R01", "R02", "R03", "R15")) |>
  transmute(gene = canonical_symbol(Marker), rid = Resource_ID, raw = trimws(Source_phase_or_state)) |> distinct() |>
  mutate(set = ifelse(rid == "R03", "Kelly", ifelse(rid == "R15", "Lane", "BA"))) |>
  group_by(gene, set) |> summarise(raw = paste(unique(ifelse(set == "BA", paste0(rid, ": ", raw), raw)), collapse = " | "), .groups = "drop") |>
  pivot_wider(names_from = set, values_from = raw)
tsv <- b |> left_join(raw, by = "gene") |> transmute(
  Gene = gene,
  Found_in = paste0(ifelse(!is.na(Kelly.x), "Kelly; ", ""), ifelse(!is.na(`Brunner + Aviner (pooled)`), "Brunner + Aviner; ", ""), ifelse(!is.na(Lane.x), "Lane; ", "")) |> sub(pattern = "; $", replacement = ""),
  Phase_Kelly = Kelly.x, Phase_Brunner_Aviner = `Brunner + Aviner (pooled)`, Phase_Lane = Lane.x,
  Published_label_Kelly = Kelly.y, Published_label_Brunner_Aviner = BA, Published_label_Lane = Lane.y) |> arrange(Gene)
write.table(tsv, "tables/TableS_panel_a_19_shared_markers.tsv", sep = "\t", quote = FALSE, row.names = FALSE, na = "")
print(as.data.frame(tsv))
