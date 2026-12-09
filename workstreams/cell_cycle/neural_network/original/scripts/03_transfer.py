"""Cross-dataset re-run: does a classifier trained on one dataset recognise states in the other?

Both datasets go through the same transform on the 1,453 shared protein groups: log10, per-cell median
centring, then standardisation. Two standardisations are compared:
  source-fitted  - statistics from the training dataset applied to the other (what the notebooks did)
  per-dataset    - each dataset standardised with its own statistics (label-free re-centring)
Models: logistic regression and the V1 MLP (5 seeds). Also measures how well state effects agree.
Writes results/transfer_metrics.csv and results/state_effects_shared.csv.
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
import bench_lib as bl  # noqa: E402

torch.set_num_threads(4)
s = ad.read_h5ad(bl.SCSIS)
b = ad.read_h5ad(bl.BRUNNER)
shared = s.var_names.intersection(b.var_names)
S = np.asarray(s[:, shared].layers["log10_intensity"], dtype=np.float32)
braw = np.asarray(b[:, shared].X, dtype=np.float32)
B = np.where(np.isfinite(braw) & (braw > 0), np.log10(np.where(braw > 0, braw, 1)), np.nan).astype(np.float32)
S -= np.nanmedian(S, axis=1, keepdims=True)
B -= np.nanmedian(B, axis=1, keepdims=True)
cls = list(bl.CLASS_NAMES)
ys = np.array([cls.index(x) for x in s.obs["state"].astype(str)])
yb = np.array([cls.index({"G1": "G1", "G1/S": "S", "G2": "G2", "G2/M": "G2"}[x]) for x in b.obs["state"].astype(str)])
print(f"shared proteins: {len(shared)}; missing scSIS {np.isnan(S).mean():.0%}, Brunner {np.isnan(B).mean():.0%}")


def zscore(X, ref):
    mu, sd = np.nanmean(ref, 0), np.nanstd(ref, 0)
    mu = np.nan_to_num(mu)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    Z = np.clip((X - mu) / sd, -10, 10)
    return np.nan_to_num(Z, nan=0.0).astype(np.float32)


rows = []
for direction, (Xs, ys_, Xt, yt) in {"scSIS → Brunner": (S, ys, B, yb), "Brunner → scSIS": (B, yb, S, ys)}.items():
    for scaling in ["source-fitted", "per-dataset"]:
        Zs = zscore(Xs, Xs)
        Zt = zscore(Xt, Xs if scaling == "source-fitted" else Xt)
        lr = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Zs, ys_)
        rows.append({"direction": direction, "scaling": scaling, "model": "Logistic regression", "seed": 0,
                     **bl.class_metrics(yt, lr.predict(Zt))})
        X = np.vstack([Zs, Zt])
        y = np.concatenate([ys_, yt])
        test = np.arange(len(ys_), len(y))
        for seed in range(5):
            torch.manual_seed(seed)
            tr, va = train_test_split(np.arange(len(ys_)), test_size=0.2, stratify=ys_, random_state=seed)
            pred = bl.train_v1(X, y, tr, va, np.random.default_rng(seed))(test)
            rows.append({"direction": direction, "scaling": scaling, "model": "V1 dense MLP", "seed": seed,
                         **bl.class_metrics(yt, pred)})
        print(direction, scaling, "done", flush=True)
pd.DataFrame(rows).to_csv("results/transfer_metrics.csv", index=False)

# state effects on shared proteins: G2 minus G1 and S minus G (mean centred log10), per dataset
eff = []
for name, X, y in [("scSIS", S, ys), ("Brunner", B, yb)]:
    with np.errstate(all="ignore"):
        g1, sph, g2 = (np.nanmean(X[y == k], 0) for k in range(3))
    eff.append(pd.DataFrame({"protein": shared, "dataset": name, "G2_minus_G1": g2 - g1,
                             "S_minus_G": sph - (g1 + g2) / 2}))
eff = pd.concat(eff).pivot(index="protein", columns="dataset")
eff.columns = [f"{a}__{b_}" for a, b_ in eff.columns]
eff = eff.dropna()
eff.to_csv("results/state_effects_shared.csv")
for k in ["G2_minus_G1", "S_minus_G"]:
    rho = spearmanr(eff[f"{k}__scSIS"], eff[f"{k}__Brunner"]).statistic
    print(f"{k}: Spearman rho between datasets = {rho:.3f} over {len(eff)} proteins")
