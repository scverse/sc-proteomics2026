"""Add V4 / V5 / V5 + full vocabulary trained with a stable selection rule (validation macro-F1, minus
2 x MSE for V5, patience 50) to the benchmark, on exactly the same folds and inputs as 02_benchmark.py.
Writes results/benchmark_stable_folds.csv and results/benchmark_stable_predictions.csv."""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import bench_lib as bl  # noqa: E402


def run_task(task):
    import torch
    from sklearn.model_selection import train_test_split
    torch.set_num_threads(2)
    rep, fold, input_name, train_idx, test_idx = task
    seed = 1000 * rep + fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = bl.load_scsis()
    y, t = d["y"], d["time"]
    tr, va = train_test_split(train_idx, test_size=0.2, stratify=y[train_idx], random_state=seed)
    X = d["X_notebook"] if input_name == "notebook" else bl.foldsafe_input(d["log10"], d["machine"], tr)
    rows, preds = [], []

    def record(model, pred, extra):
        rows.append({"repeat": rep, "fold": fold, "input": input_name, "model": model,
                     **bl.class_metrics(y[test_idx], pred), **extra})
        preds.append(pd.DataFrame({"repeat": rep, "fold": fold, "input": input_name, "model": model,
                                   "cell": test_idx, "true": y[test_idx], "pred": pred}))

    for full in [False, True]:
        vocab, M = bl.build_vocabulary(X, d["features"], tr, full=full)
        data = bl.SetData(bl.build_records(X, M, 512), d["fsc"], tr)
        for multitask in ([False, True] if not full else [True]):
            name = ("V5" if multitask else "V4") + (" + full vocabulary" if full else "") + " (stable selection)"
            t0 = time.time()
            p, _ = bl.train_hierarchical(data, len(vocab), y, t, tr, va, rng, multitask, select="macro_f1",
                                         patience=50)
            pred, tp = p(test_idx)
            record(name, pred, {"seconds": time.time() - t0, "best_epoch": p.best_epoch,
                                **(bl.time_metrics(t[test_idx], tp) if multitask else {})})
    print(f"done rep {rep} fold {fold} {input_name}", flush=True)
    return rows, pd.concat(preds)


if __name__ == "__main__":
    from sklearn.model_selection import RepeatedStratifiedKFold
    d = bl.load_scsis()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    tasks = [(k // 5, k % 5, inp, tr, te) for k, (tr, te) in enumerate(cv.split(np.zeros(len(d["y"])), d["y"]))
             for inp in ["notebook", "foldsafe"]]
    with Pool(4) as pool:
        results = pool.map(run_task, tasks, chunksize=1)
    pd.DataFrame([r for rows, _ in results for r in rows]).to_csv("results/benchmark_stable_folds.csv", index=False)
    pd.concat([p for _, p in results]).to_csv("results/benchmark_stable_predictions.csv", index=False)
    print("wrote results/benchmark_stable_folds.csv")
