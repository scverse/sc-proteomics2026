"""Diagnostic: V5 on the notebooks' exact split (seed 42) over 5 training seeds, with the notebook's
selection rule (0.5 S recall + 0.5 macro-F1 - 2 MSE) and with macro-F1 - 2 MSE and patience 50."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).parent))
import bench_lib as bl

torch.set_num_threads(8)
d = bl.load_scsis(); y, t, X = d["y"], d["time"], d["X_notebook"]
train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
tr, va = train_test_split(train_idx, test_size=0.2, stratify=y[train_idx], random_state=42)
vocab, M = bl.build_vocabulary(X, d["features"], tr)
data = bl.SetData(bl.build_records(X, M, 512), d["fsc"], tr)
rows = []
for select, patience in [("notebook", None), ("macro_f1", 50)]:
    for seed in range(5):
        torch.manual_seed(seed)
        p, _ = bl.train_hierarchical(data, len(vocab), y, t, tr, va, np.random.default_rng(seed), True,
                                     select=select, patience=patience)
        pred, tp = p(test_idx)
        rows.append({"selection": select, "seed": seed, "best_epoch": p.best_epoch, "epochs_run": p.epochs,
                     **bl.class_metrics(y[test_idx], pred), **bl.time_metrics(t[test_idx], tp)})
        print(rows[-1]["selection"], seed, p.best_epoch, p.epochs, round(rows[-1]["balanced_accuracy"], 3), flush=True)
pd.DataFrame(rows).to_csv("results/v5_diagnostic.csv", index=False)
