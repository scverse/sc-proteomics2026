"""Cross-dataset test of the general (panel-independent) model: V5 with stable selection, trained on the
full protein panel of one dataset and applied to the other dataset's panel by protein ID.

Both datasets: log10, per-cell median centring, standardised per dataset (label-free), missing -> 0 so
absent proteins drop out of the set. The cell-size input is set to 0 for both, because scSIS FSC-W and the
Brunner intensity sum measure different things. Two vocabularies: the notebooks' 1,024-protein cap and
the full vocabulary. 3 seeds each. Writes results/transfer_general.csv.
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
import bench_lib as bl  # noqa: E402

torch.set_num_threads(8)
s = ad.read_h5ad(bl.SCSIS)
b = ad.read_h5ad(bl.BRUNNER)
cls = list(bl.CLASS_NAMES)


def prep(log10):
    c = log10 - np.nanmedian(log10, axis=1, keepdims=True)
    mu, sd = np.nanmean(c, 0), np.nanstd(c, 0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    z = np.clip((c - np.nan_to_num(mu)) / sd, -10, 10)
    return np.nan_to_num(z, nan=0.0).astype(np.float32)


braw = np.asarray(b.X, dtype=np.float32)
D = {
    "scSIS": {"X": prep(np.asarray(s.layers["log10_intensity"], dtype=np.float32)),
              "features": s.var_names.astype(str).tolist(),
              "y": np.array([cls.index(x) for x in s.obs["state"].astype(str)])},
    "Brunner": {"X": prep(np.where(braw > 0, np.log10(np.where(braw > 0, braw, 1)), np.nan).astype(np.float32)),
                "features": b.var_names.astype(str).tolist(),
                "y": np.array([cls.index({"G1": "G1", "G1/S": "S", "G2": "G2", "G2/M": "G2"}[x])
                               for x in b.obs["state"].astype(str)])},
}
rows = []
for src, tgt in [("scSIS", "Brunner"), ("Brunner", "scSIS")]:
    S, T = D[src], D[tgt]
    n_s = len(S["y"])
    y = np.concatenate([S["y"], T["y"]])
    t = np.zeros(len(y), np.float32)  # no pseudo-time target in Brunner: train the state heads only
    test = np.arange(n_s, len(y))
    for full in [False, True]:
        for seed in range(3):
            torch.manual_seed(seed)
            tr, va = train_test_split(np.arange(n_s), test_size=0.2, stratify=S["y"], random_state=seed)
            vocab, M_s = bl.build_vocabulary(S["X"], S["features"], tr, full=full)
            M_t = bl.token_map(T["features"], vocab)
            rs, rt = bl.build_records(S["X"], M_s, 512), bl.build_records(T["X"], M_t, 512)
            rec = {k: np.concatenate([rs[k], rt[k]]) for k in rs}
            known = (rt["tok"][rt["mask"]] > 2).mean()
            data = bl.SetData(rec, np.zeros(len(y), np.float32), tr)
            p, _ = bl.train_hierarchical(data, len(vocab), y, t, tr, va, np.random.default_rng(seed), False,
                                         select="macro_f1", patience=50)
            pred, _ = p(test)
            rows.append({"direction": f"{src} → {tgt}", "vocabulary": "full" if full else "1,024 cap (notebooks)",
                         "seed": seed, "target_tokens_in_vocab": known, **bl.class_metrics(T["y"], pred)})
            print(rows[-1]["direction"], rows[-1]["vocabulary"], seed, round(rows[-1]["balanced_accuracy"], 3),
                  f"known tokens {known:.0%}", flush=True)
pd.DataFrame(rows).to_csv("results/transfer_general.csv", index=False)
