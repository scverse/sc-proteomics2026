#Mixedmodel_TestonLF_collapsed

# ============================================================
# VALIDATE CELL-CYCLE SIGNATURES IN LABEL-FREE DATA
# ============================================================

setwd("/lisc/data/work/radiology/CM/Proteomics_hackathon")

library(arrow)
library(dplyr)
library(tidyr)
library(ggplot2)


# ============================================================
# 1. LOAD LABEL-FREE DATA + SIGNATURES
# ============================================================

lf <- read_parquet(
  "Protein_labelFree_Filtered.parquet"
)

fucci_lf <- read.csv(
  "INX_Tube_002CC_fucci_score.csv",
  check.names = FALSE
)

signature1 <- read.csv(
  "signature_4state.csv"
)

signature2 <- read.csv(
  "signature2_top10_per_state.csv"
)

names(lf)
dim(lf)

# ============================================================
# 2. FUCCI GROUND TRUTH
# ============================================================

fucci_lf <- fucci_lf %>%
  mutate(
    CellCycle = case_when(
      
      Label %in% c(
        "RFP1",
        "RFP2"
      ) ~ "Early G1",
      
      Label %in% c(
        "RFP3",
        "RFP4"
      ) ~ "Late G1",
      
      Label == "BOTH" ~ "S-trans",
      
      Label == "GFP" ~ "S&G2",
      
      TRUE ~ NA_character_
    ),
    
    CellCycle = factor(
      CellCycle,
      levels = c(
        "Early G1",
        "Late G1",
        "S-trans",
        "S&G2"
      )
    )
  )

table(fucci_lf$CellCycle)