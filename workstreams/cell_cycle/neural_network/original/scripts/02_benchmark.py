"""Controlled re-benchmark of every model version on scSIS.

Same folds for every model: 5-fold stratified CV repeated 3 times (15 test folds of 73 cells);
inside each training fold a stratified 20 % validation split drives early stopping and model selection.
Two inputs:
  notebook  - adata.X as used during the hackathon (ComBat with Label covariate, KNN imputation and
              scaling fitted on all 365 cells, including the test cells)
  foldsafe  - log10 intensities, per-cell median centred, per-instrument protein alignment and
              standardisation fitted on training cells only; missing values stay missing (0)
Writes results/benchmark_folds.csv and results/benchmark_predictions.csv.
Usage: python scripts/02_benchmark.py [--quick]
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import bench_lib as bl  # noqa: E402

OUT = Path("results")
N_SPLITS, N_REPEATS, WORKERS, THREADS = 5, 3, 4, 2


def run_task(task):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    torch.set_num_threads(THREADS)
    rep, fold, input_name, train_idx, test_idx = task
    seed = 1000 * rep + fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = bl.load_scsis()
    y, t = d["y"], d["time"]
    tr, va = train_test_split(train_idx, test_size=0.2, stratify=y[train_idx], random_state=seed)
    X = d["X_notebook"] if input_name == "notebook" else bl.foldsafe_input(d["log10"], d["machine"], tr)
    rows, preds = [], []

    def record(model, pred, extra=None, seconds=0.0):
        rows.append({"repeat": rep, "fold": fold, "input": input_name, "model": model, "seconds": seconds,
                     **bl.class_metrics(y[test_idx], pred), **(extra or {})})
        preds.append(pd.DataFrame({"repeat": rep, "fold": fold, "input": input_name, "model": model,
                                   "cell": test_idx, "true": y[test_idx], "pred": pred}))

    # baselines
    record("Majority class", np.full(len(test_idx), np.bincount(y[tr]).argmax()))
    t0 = time.time()
    lr = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X[tr], y[tr])
    record("Logistic regression", lr.predict(X[test_idx]), seconds=time.time() - t0)

    # V1
    t0 = time.time()
    p = bl.train_v1(X, y, tr, va, rng)
    record("V1 dense MLP", p(test_idx), seconds=time.time() - t0)

    # protein-set models with the notebooks' vocabulary (1,024 tokens, top 512 per cell)
    vocab, M = bl.build_vocabulary(X, d["features"], tr)
    data = bl.SetData(bl.build_records(X, M, 512), d["fsc"], tr)
    for name, cls in [("V2 protein-set", bl.ProteinEmbeddingMLP), ("V3 polarity pooling", bl.PolarityPoolingMLP)]:
        t0 = time.time()
        p = bl.train_flat_set(cls, data, len(vocab), y, tr, va, rng)
        record(name, p(test_idx), seconds=time.time() - t0)
    t0 = time.time()
    p, embed = bl.train_hierarchical(data, len(vocab), y, t, tr, va, rng, multitask=False)
    record("V4 S-aware hierarchy", p(test_idx)[0], seconds=time.time() - t0)
    record("V6 kNN on V4 encoder", bl.knn_on_embeddings(embed, y, tr, va, test_idx))
    t0 = time.time()
    p, _ = bl.train_hierarchical(data, len(vocab), y, t, tr, va, rng, multitask=True)
    pred, tp = p(test_idx)
    record("V5 multitask", pred, bl.time_metrics(t[test_idx], tp), seconds=time.time() - t0)

    # diagnostic: V5 with every protein in the vocabulary (still the top 512 per cell)
    vocab_f, M_f = bl.build_vocabulary(X, d["features"], tr, full=True)
    data_f = bl.SetData(bl.build_records(X, M_f, 512), d["fsc"], tr)
    t0 = time.time()
    p, _ = bl.train_hierarchical(data_f, len(vocab_f), y, t, tr, va, rng, multitask=True)
    pred, tp = p(test_idx)
    record("V5 + full vocabulary", pred, bl.time_metrics(t[test_idx], tp), seconds=time.time() - t0)
    print(f"done rep {rep} fold {fold} {input_name}", flush=True)
    return rows, pd.concat(preds)


def main():
    from sklearn.model_selection import RepeatedStratifiedKFold
    quick = "--quick" in sys.argv
    d = bl.load_scsis()
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)
    tasks = []
    for k, (train_idx, test_idx) in enumerate(cv.split(np.zeros(len(d["y"])), d["y"])):
        for input_name in ["notebook", "foldsafe"]:
            tasks.append((k // N_SPLITS, k % N_SPLITS, input_name, train_idx, test_idx))
    if quick:
        tasks = tasks[:1]
        rows, preds = run_task(tasks[0])
        print(pd.DataFrame(rows)[["model", "balanced_accuracy", "seconds"]].to_string())
        return
    OUT.mkdir(exist_ok=True)
    with Pool(WORKERS) as pool:
        results = pool.map(run_task, tasks, chunksize=1)
    pd.DataFrame([r for rows, _ in results for r in rows]).to_csv(OUT / "benchmark_folds.csv", index=False)
    pd.concat([p for _, p in results]).to_csv(OUT / "benchmark_predictions.csv", index=False)
    print("wrote results/benchmark_folds.csv")


if __name__ == "__main__":
    main()
