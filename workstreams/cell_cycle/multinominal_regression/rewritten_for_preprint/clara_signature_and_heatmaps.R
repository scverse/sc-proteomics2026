# Figure 2c / 2d from Clara's ORIGINAL code (results_others/clara/Mixedmodel.R, Test_LF.R, Brunner_Validation.R).
# Logic is unchanged; only paths, a use-before-define fix (protein_lookup) and caching are added.
# Step 1 (slow, cached): multinomial regression  CellCycle ~ Machine + FSC_W + protein_z  per protein (>=90% coverage),
#   state effects = mean predicted-probability change from protein_z = -1 -> +1; each FDR<0.05 protein is assigned to its
#   strongest state; top 10 per state = `signature` (60 proteins).
# Step 2: c = mean signature score (mean per-protein z of Log10.Abundance) in the label-free set per FUCCI state.
# Step 3: d = same score on Brunner (log2 intensity, z per protein) per Brunner label.
# Run from the cell_cycle/ folder.
suppressMessages({library(arrow); library(dplyr); library(tidyr); library(nnet); library(purrr); library(tibble)})
out <- "multinominal_regression/rewritten_for_preprint"
sigfile <- file.path(out, "clara_signature_top10_per_state.csv"); cache <- file.path(out, "clara_state_effects_cache.rds")
lv <- c("G1-1", "G1-2", "G1-3", "G1-4", "S-trans", "S&G2")

if (!file.exists(sigfile)) {
  prot <- read_parquet("literature_marker/data/Protein_scSiS_ultra1+ultra2_Filtered.parquet")
  cell_meta <- prot |> select(Run, Machine, Well, CC.Status, cc_score_fucci, `FSC-W`) |> distinct()
  protein_wide <- prot |> select(Run, Protein.Group, Log10.Abundance) |> group_by(Run, Protein.Group) |>
    summarise(Log10.Abundance = mean(Log10.Abundance, na.rm = TRUE), .groups = "drop") |>
    pivot_wider(names_from = Protein.Group, values_from = Log10.Abundance)
  dat <- cell_meta |> rename(FSC_W = `FSC-W`) |> left_join(protein_wide, by = "Run") |>
    mutate(CellCycle = factor(CC.Status, levels = lv), Machine = factor(Machine))
  meta_cols <- c("Run", "Machine", "Well", "CC.Status", "CellCycle", "cc_score_fucci", "FSC_W")
  protein_cols <- setdiff(names(dat), meta_cols)
  coverage <- sapply(dat[, protein_cols], function(x) mean(!is.na(x)))
  proteins_keep <- names(coverage[coverage >= 0.90]); cat("proteins >=90% coverage:", length(proteins_keep), "(Clara: 2548)\n")
  protein_lookup <- prot |> select(Protein.Group, Genes) |> distinct(Protein.Group, .keep_all = TRUE)

  test_protein <- function(protein, data) {
    d <- data |> filter(!is.na(.data[[protein]]), !is.na(CellCycle), !is.na(Machine), !is.na(FSC_W))
    class_n <- table(d$CellCycle); if (any(class_n < 15)) return(NULL)
    d$protein_z <- as.numeric(scale(d[[protein]]))
    m0 <- nnet::multinom(CellCycle ~ Machine + FSC_W, data = d, trace = FALSE)
    m1 <- nnet::multinom(CellCycle ~ Machine + FSC_W + protein_z, data = d, trace = FALSE)
    ll0 <- logLik(m0); ll1 <- logLik(m1); LR <- 2 * (as.numeric(ll1) - as.numeric(ll0)); dfd <- attr(ll1, "df") - attr(ll0, "df")
    tibble(Protein = protein, n_cells = nrow(d), LR = LR, df = dfd, p_value = pchisq(LR, dfd, lower.tail = FALSE)) }
  get_state_effects <- function(protein, data) {
    d <- data |> filter(!is.na(.data[[protein]]), !is.na(CellCycle), !is.na(Machine), !is.na(FSC_W))
    if (nrow(d) < 100) return(NULL)
    if (is.na(sd(d[[protein]])) || sd(d[[protein]]) == 0) return(NULL)
    d$protein_z <- as.numeric(scale(d[[protein]]))
    m <- tryCatch(nnet::multinom(CellCycle ~ Machine + FSC_W + protein_z, data = d, trace = FALSE), error = function(e) NULL)
    if (is.null(m)) return(NULL)
    lo <- d; lo$protein_z <- -1; hi <- d; hi$protein_z <- 1
    ml <- colMeans(predict(m, newdata = lo, type = "probs")); mh <- colMeans(predict(m, newdata = hi, type = "probs"))
    tibble(Protein = protein, CellCycle = names(ml), Prob_low = as.numeric(ml), Prob_high = as.numeric(mh), Delta_probability = as.numeric(mh - ml)) }

  if (file.exists(cache)) { cc <- readRDS(cache); protein_results <- cc$pr; state_effects <- cc$se } else {
    t0 <- Sys.time(); cat("fitting", length(proteins_keep), "proteins ...\n")
    protein_results <- map_dfr(proteins_keep, test_protein, data = dat) |> mutate(FDR = p.adjust(p_value, "BH")) |> arrange(desc(LR))
    cat("LR tests done", format(Sys.time() - t0), "\n")
    state_effects <- map_dfr(proteins_keep, get_state_effects, data = dat)
    cat("state effects done", format(Sys.time() - t0), "\n")
    saveRDS(list(pr = protein_results, se = state_effects), cache) }
  state_effects <- state_effects |> left_join(protein_lookup, by = c("Protein" = "Protein.Group")) |>
    left_join(protein_results |> select(Protein, LR, FDR), by = "Protein")
  protein_assignment <- state_effects |> filter(FDR < 0.05) |> group_by(Protein) |>
    slice_max(Delta_probability, n = 1, with_ties = FALSE) |> ungroup() |> rename(Assigned_state = CellCycle, Best_delta = Delta_probability)
  top_assigned <- protein_assignment |> group_by(Assigned_state) |> slice_max(Best_delta, n = 10, with_ties = FALSE) |> ungroup()
  signature <- top_assigned |> select(Protein, Genes, Assigned_state, Best_delta) |> distinct()
  write.csv(signature, sigfile, row.names = FALSE)
}
signature <- read.csv(sigfile); print(table(signature$Assigned_state))

# ---------------- c: label-free validation (Test_LF.R) ----------------
lf <- read_parquet("literature_marker/data/Protein_labelFree_Filtered.parquet")
lf_sig <- lf |> filter(Protein.Group %in% signature$Protein) |>
  select(Run, Well, CC.Status, cc_score_fucci, `FSC-W`, Protein.Group, Log10.Abundance) |>
  group_by(Run, Well, CC.Status, cc_score_fucci, `FSC-W`, Protein.Group) |> summarise(abundance = mean(Log10.Abundance, na.rm = TRUE), .groups = "drop") |>
  group_by(Protein.Group) |> mutate(abundance_z = as.numeric(scale(abundance))) |> ungroup() |>
  left_join(signature |> select(Protein, Assigned_state, Best_delta), by = c("Protein.Group" = "Protein"))
Cmat <- lf_sig |> group_by(Run, CC.Status, Assigned_state) |> summarise(s = mean(abundance_z, na.rm = TRUE), .groups = "drop") |>
  group_by(CC.Status, Assigned_state) |> summarise(value = mean(s, na.rm = TRUE), .groups = "drop") |>
  transmute(signature = factor(Assigned_state, lv), state = factor(CC.Status, lv), value)
write.csv(Cmat, file.path(out, "C_values_from_code.csv"), row.names = FALSE)
cat("\nC (rows signature, cols true state):\n"); print(round(xtabs(value ~ signature + state, Cmat), 2))
cat("label-free detected signature proteins:", sum(signature$Protein %in% unique(lf$Protein.Group)), "/", nrow(signature), "\n")

# ---------------- d: Brunner validation (Brunner_Validation.R, signature-only heatmap) ----------------
bp <- "literature_marker/data/Brunner_2022/"
brunner_pg <- read.delim(paste0(bp, "20210919_DIANN_SingleCellOutput.pg_matrix.tsv"), check.names = FALSE)
brunner_meta <- read.csv(paste0(bp, "brunner2022_sample_annotation.csv"))
sample_cols <- names(brunner_pg)[6:ncol(brunner_pg)]
bl <- brunner_pg |> filter(Protein.Group %in% signature$Protein) |> select(Protein.Group, Genes, all_of(sample_cols)) |>
  pivot_longer(all_of(sample_cols), names_to = "Raw_run", values_to = "Intensity") |>
  mutate(run_name = sub("\\.d$", "", sub("^.*\\\\", "", Raw_run)))
cat("run-name match:", mean(bl$run_name %in% brunner_meta$run_name), "\n")
bl <- bl |> left_join(brunner_meta, by = "run_name") |> mutate(log2_abundance = if_else(Intensity > 0, log2(Intensity), NA_real_)) |>
  group_by(Protein.Group) |> mutate(abundance_z = as.numeric(scale(log2_abundance))) |> ungroup() |>
  left_join(signature |> select(Protein, Assigned_state), by = c("Protein.Group" = "Protein"))
Dmat <- bl |> group_by(run_name, cell_cycle_state, Assigned_state) |> summarise(s = mean(abundance_z, na.rm = TRUE), .groups = "drop") |>
  mutate(cell_cycle_state = ifelse(cell_cycle_state == "G2 (early)", "G2", cell_cycle_state)) |>   # our annotation file calls Brunner's G2 "G2 (early)"; Clara's levels expect "G2"
  filter(is.finite(s), cell_cycle_state != "Not assigned", !is.na(cell_cycle_state)) |>
  group_by(cell_cycle_state, Assigned_state) |> summarise(value = mean(s), .groups = "drop") |>
  transmute(signature = factor(Assigned_state, lv), state = factor(cell_cycle_state, c("G1", "G1/S", "G2", "G2/M")), value)
# G1-3: none of its 7 signature proteins is in the Brunner matrix -> no score; keep the row as NA so it is shown empty
Dmat <- Dmat |> complete(signature, state)
write.csv(Dmat, file.path(out, "D_values_from_code.csv"), row.names = FALSE)
cat("\nD (rows signature, cols Brunner state):\n"); print(round(xtabs(value ~ signature + state, Dmat), 2))
