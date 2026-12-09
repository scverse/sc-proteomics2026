"""Lay out the hackathon summary report (run once; later scripts fill the sections)."""
import storyteller as sty

r = sty.Report.open(
    "reports/hackathon",
    title="Predicting cell-cycle state from single-cell proteomics",
    subtitle="Summary of an individual hackathon project, 4–5 September 2026",
)
r.pending("overview", "The project at a glance", note="Question, data, and the path through the hackathon")
r.pending("data", "Data", note="scSIS (FUCCI-sorted) and Brunner 2022 (drug-synchronised HeLa)")
r.pending("evolution", "How the model architecture evolved", note="V1 → V5 sketches and side branches")
r.pending("reported", "Results as recorded during the hackathon", note="Metrics from the notebooks")
r.pending("benchmark", "Controlled re-benchmark on scSIS", note="All versions, same folds, same inputs")
r.pending("transfer", "Cross-dataset generalisation", note="scSIS ↔ Brunner")
r.pending("limits", "Limitations and next steps")
r.pending("methods", "Methods")
r.pending("files", "Files in this archive", note="Notebooks and scripts, with links")
