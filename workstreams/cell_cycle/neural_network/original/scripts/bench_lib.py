"""Shared data loading, input transforms and model re-implementations (V1-V6) for the re-benchmark.

The architectures, losses, optimisers and early-stopping rules follow the hackathon notebooks in
/data/output/folder (classifier.ipynb, classifier_v2..v6). Protein-set records are built with
vectorised code that reproduces the notebooks' `build_record` logic exactly.
"""
from collections import Counter
import copy

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error,
                             r2_score, recall_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
from torch import nn

SCSIS = "/data/output/folder/data/processed/scSIS.h5ad"
BRUNNER = "/data/output/folder/data/processed/brunner.h5ad"
CLASS_NAMES = np.array(["G1", "S", "G2"])
S_INDEX = 1
THRESHOLD = 1e-3


# ----------------------------------------------------------------------------- data

def load_scsis():
    a = ad.read_h5ad(SCSIS)
    y = np.array([list(CLASS_NAMES).index(s) for s in a.obs["state"].astype(str)], dtype=np.int64)
    return {
        "X_notebook": np.asarray(a.X, dtype=np.float32),            # ComBat + KNN-imputed + scaled on all cells
        "log10": np.asarray(a.layers["log10_intensity"], dtype=np.float32),  # raw log10, NaN = missing
        "y": y,
        "time": a.obs["cc_score_fucci"].to_numpy(np.float32),
        "fsc": a.obs["FSC_W"].to_numpy(np.float32),
        "machine": a.obs["Machine"].astype(str).to_numpy(),
        "features": a.var_names.astype(str).tolist(),
    }


def foldsafe_input(log10, machine, train_idx, clip=10.0):
    """Per-cell median centring, per-instrument per-protein median alignment and standardisation,
    with every statistic fitted on the training cells only. Missing values become exactly 0."""
    centred = log10 - np.nanmedian(log10, axis=1, keepdims=True)
    out = centred.copy()
    train_mask = np.zeros(len(log10), bool)
    train_mask[train_idx] = True
    for m in np.unique(machine):
        rows = machine == m
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shift = np.nanmedian(centred[rows & train_mask], axis=0)
        out[rows] -= np.nan_to_num(shift, nan=0.0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mu = np.nanmean(out[train_idx], axis=0)
            sd = np.nanstd(out[train_idx], axis=0)
    mu = np.nan_to_num(mu, nan=0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    z = np.clip((out - mu) / sd, -clip, clip)
    z[~np.isfinite(z)] = 0.0
    return z.astype(np.float32)


# ----------------------------------------------------------------------------- protein-set records

def build_vocabulary(X, features, train_idx, full=False, max_size=1024):
    """Notebook vocabulary: proteins counted once per feature column observed in training, sorted by
    (-count, name), capped at 1024. Because almost every column is observed, the count is ~1 for all
    proteins and the cap keeps roughly the alphabetically first 1024. `full=True` keeps every protein."""
    f2p = [tuple(p.strip() for p in f.split(";") if p.strip()) for f in features]
    counts = Counter()
    observed = np.abs(X[train_idx]).max(axis=0) > THRESHOLD
    for fi, proteins in enumerate(f2p):
        for p in proteins:
            counts[p] += int(observed[fi])
    ranked = sorted(counts, key=lambda p: (-counts[p], p))
    if not full:
        ranked = ranked[:max_size]
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2}
    vocab.update({p: i + 3 for i, p in enumerate(ranked)})
    return vocab, token_map(features, vocab)


def token_map(features, vocab):
    """Sparse (features x tokens) matrix: which vocabulary token(s) each feature column feeds. Lets a model
    trained on one protein panel read another panel by protein ID (unknown proteins -> [UNK])."""
    rows, cols = [], []
    for fi, f in enumerate(features):
        for p in (q.strip() for q in f.split(";") if q.strip()):
            rows.append(fi)
            cols.append(vocab.get(p, 1))
    return sp.coo_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(features), len(vocab))).tocsr()


def build_records(X, M, max_len=512):
    """Per cell: mean value per token over (feature, protein) pairs with |value| >= 1e-3, the number of
    pairs, and the top `max_len` tokens by |mean| (all tokens if max_len is None)."""
    finite = np.isfinite(X)
    keep = finite & (np.abs(np.where(finite, X, 0)) >= THRESHOLD)
    Xv = np.where(keep, X, 0).astype(np.float32)
    S = np.asarray((sp.csr_matrix(Xv) @ M).todense())
    N = np.asarray((sp.csr_matrix(keep.astype(np.float32)) @ M).todense())
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(N > 0, S / np.maximum(N, 1), 0)
    present = N > 0
    present[:, 0] = False
    length = present.sum(1).max() if max_len is None else max_len
    n = X.shape[0]
    tok = np.zeros((n, length), np.int64)
    val = np.zeros((n, length), np.float32)
    cnt = np.zeros((n, length), np.float32)
    msk = np.zeros((n, length), bool)
    for i in range(n):
        ids = np.flatnonzero(present[i])
        order = ids[np.argsort(-np.abs(mean[i, ids]), kind="stable")][:length]
        k = len(order)
        tok[i, :k], val[i, :k], cnt[i, :k], msk[i, :k] = order, mean[i, order], N[i, order], True
    return {"tok": tok, "val": val, "cnt": cnt, "mask": msk}


class SetData:
    """Tensors for the protein-set models with training-fitted normalisation."""

    def __init__(self, rec, fsc, train_idx):
        m = rec["mask"][train_idx]
        self.value_mean = float(rec["val"][train_idx][m].mean())
        self.value_std = max(float(rec["val"][train_idx][m].std()), 1e-6)
        self.count_scale = max(float(np.percentile(rec["cnt"][train_idx][m], 95)), 1.0)
        fsc_mu, fsc_sd = fsc[train_idx].mean(), max(fsc[train_idx].std(), 1e-6)
        self.tok = torch.from_numpy(rec["tok"])
        self.val = torch.from_numpy(rec["val"])
        self.cnt = torch.from_numpy(rec["cnt"])
        self.mask = torch.from_numpy(rec["mask"])
        self.fsc = torch.from_numpy(((fsc - fsc_mu) / fsc_sd).astype(np.float32))

    def batch(self, idx, augment=False):
        idx = torch.as_tensor(idx)
        tok, val, cnt, mask = self.tok[idx], self.val[idx].clone(), self.cnt[idx], self.mask[idx].clone()
        if augment:
            drop = torch.rand(mask.shape) < 0.15
            new = mask & ~drop
            empty = new.sum(1) == 0
            new[empty, 0] = mask[empty, 0]
            mask = new
            val = val + torch.randn_like(val) * 0.03
        val = torch.where(mask, (val - self.value_mean) / self.value_std, torch.zeros_like(val))
        cnt = torch.where(mask, torch.log1p(cnt) / np.log1p(self.count_scale), torch.zeros_like(cnt))
        tok = torch.where(mask, tok, torch.zeros_like(tok))
        return tok, val, cnt, mask, self.fsc[idx]


# ----------------------------------------------------------------------------- architectures

class CellCycleMLP(nn.Module):  # V1
    def __init__(self, d, n=3):
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.35),
                                     nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, n))

    def forward(self, x):
        return self.network(x)


def _mlp(d_in, dropout=0.35):
    return nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, 128), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout))


def _masked_mean(x, mask):
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp_min(1.0)


class ProteinEmbeddingMLP(nn.Module):  # V2
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.body = _mlp(129)
        self.head = nn.Linear(64, 3)

    def forward(self, tok, val, cnt, mask, fsc):
        e = self.emb(tok)
        pooled = _masked_mean(torch.cat([e, e * val.unsqueeze(-1)], -1), mask)
        return self.head(self.body(torch.cat([pooled, fsc.unsqueeze(-1)], -1)))


class PolarityPoolingMLP(nn.Module):  # V3
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.body = _mlp(64 * 5 + 1)
        self.head = nn.Linear(64, 3)

    def forward(self, tok, val, cnt, mask, fsc):
        e = self.emb(tok)
        pos, neg = val.clamp_min(0).unsqueeze(-1), (-val).clamp_min(0).unsqueeze(-1)
        m = mask.unsqueeze(-1)
        pooled = torch.cat([
            _masked_mean(e, mask), _masked_mean(e * pos, mask), _masked_mean(e * neg, mask),
            (e * pos).masked_fill(~m, float("-inf")).amax(1), (e * neg).masked_fill(~m, float("-inf")).amax(1),
        ], -1)
        return self.head(self.body(torch.cat([pooled, fsc.unsqueeze(-1)], -1)))


class ProteinEncoder(nn.Module):  # V4/V5 shared encoder
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.body = _mlp(193)

    def forward(self, tok, val, cnt, mask, fsc):
        e = self.emb(tok)
        rep = torch.cat([e, e * val.unsqueeze(-1), e * cnt.unsqueeze(-1)], -1)
        return self.body(torch.cat([_masked_mean(rep, mask), fsc.unsqueeze(-1)], -1))


class Hierarchical(nn.Module):  # V4 (time_head=False) and V5 (time_head=True)
    def __init__(self, vocab_size, time_head=False):
        super().__init__()
        self.encoder = ProteinEncoder(vocab_size)
        self.g_vs_s = nn.Linear(64, 2)
        self.g1_vs_g2 = nn.Linear(64, 2)
        self.time_head = (nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32), nn.GELU(), nn.Dropout(0.15),
                                        nn.Linear(32, 1)) if time_head else None)

    def forward(self, *inputs):
        h = self.encoder(*inputs)
        t = torch.sigmoid(self.time_head(h)).squeeze(-1) if self.time_head is not None else None
        return self.g_vs_s(h), self.g1_vs_g2(h), t


def hierarchical_predict(g, gg):
    p_s = torch.softmax(g, 1)[:, 1]
    return torch.where(p_s > 0.5, torch.full_like(p_s, S_INDEX, dtype=torch.long),
                       torch.where(gg.argmax(1) == 0, 0, 2)).numpy()


def hierarchical_loss(g, gg, y):
    loss = nn.functional.cross_entropy(g, (y == S_INDEX).long())
    gmask = y != S_INDEX
    if gmask.any():
        loss = loss + nn.functional.cross_entropy(gg[gmask], (y[gmask] == 2).long())
    return loss


# ----------------------------------------------------------------------------- training loops

def class_metrics(y, p):
    return {"balanced_accuracy": balanced_accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "accuracy": accuracy_score(y, p),
            **{f"recall_{c}": r for c, r in zip(CLASS_NAMES, recall_score(y, p, labels=[0, 1, 2], average=None,
                                                                          zero_division=0))}}


def _batches(idx, size, rng, shuffle):
    idx = np.array(idx)
    if shuffle:
        idx = rng.permutation(idx)
    return [idx[i:i + size] for i in range(0, len(idx), size)]


def train_v1(X, y, tr, va, rng):
    model = CellCycleMLP(X.shape[1])
    w = torch.tensor(len(tr) / (3 * np.bincount(y[tr], minlength=3)), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    best, best_f1, stale = None, -1, 0
    for epoch in range(150):
        model.train()
        for b in _batches(tr, 32, rng, True):
            x = Xt[b]
            keep = (torch.rand(x.shape) >= 0.15).float()
            x = x * keep + torch.randn_like(x) * 0.03 * keep
            opt.zero_grad()
            loss = crit(model(x), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            f1 = f1_score(y[va], model(Xt[va]).argmax(1).numpy(), average="macro")
        if f1 > best_f1 + 1e-5:
            best_f1, best, stale = f1, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= 25:
            break
    model.load_state_dict(best)
    model.eval()
    return lambda idx: model(Xt[idx]).argmax(1).numpy()


def _set_eval(model, data, idx, size=64):
    model.eval()
    outs = []
    with torch.no_grad():
        for b in [idx[i:i + size] for i in range(0, len(idx), size)]:
            outs.append(model(*data.batch(b)))
    return outs


def train_flat_set(cls, data, vocab_size, y, tr, va, rng):
    """V2 / V3 training: weighted CE, label smoothing, ReduceLROnPlateau, early stop on val loss."""
    model = cls(vocab_size)
    w = torch.tensor(len(tr) / (3 * np.bincount(y[tr], minlength=3)), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=8)
    yt = torch.from_numpy(y)
    best, best_loss, stale = None, np.inf, 0
    for epoch in range(150):
        model.train()
        for b in _batches(tr, 16, rng, True):
            opt.zero_grad()
            loss = crit(model(*data.batch(b, augment=True)), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        logits = torch.cat(_set_eval(model, data, va))
        vloss = float(crit(logits, yt[va]))
        sched.step(vloss)
        if vloss < best_loss:
            best_loss, best, stale = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= 25:
            break
    model.load_state_dict(best)
    return lambda idx: torch.cat(_set_eval(model, data, idx)).argmax(1).numpy()


def train_hierarchical(data, vocab_size, y, t, tr, va, rng, multitask, select="notebook", patience=None):
    """V4 (multitask=False): select on 0.5*S recall + 0.5*macro-F1, patience 18, 80 epochs.
    V5 (multitask=True): + 2 x MSE pseudo-time loss, objective also subtracts 2 x val MSE, patience 25, 150 epochs."""
    model = Hierarchical(vocab_size, time_head=multitask)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=2e-4)
    yt, tt = torch.from_numpy(y), torch.from_numpy(t)
    max_epochs, default_patience = (150, 25) if multitask else (80, 18)
    patience = patience or default_patience
    best, best_score, stale, best_epoch = None, -np.inf, 0, 0
    for epoch in range(max_epochs):
        model.train()
        for b in _batches(tr, 32, rng, True):
            opt.zero_grad()
            g, gg, tp = model(*data.batch(b, augment=True))
            loss = hierarchical_loss(g, gg, yt[b])
            if multitask:
                loss = loss + 2.0 * nn.functional.mse_loss(tp, tt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        outs = _set_eval(model, data, va)
        g = torch.cat([o[0] for o in outs]); gg = torch.cat([o[1] for o in outs])
        pred = hierarchical_predict(g, gg)
        f1 = f1_score(y[va], pred, average="macro", zero_division=0)
        s_rec = recall_score(y[va] == S_INDEX, pred == S_INDEX, zero_division=0)
        score = 0.5 * s_rec + 0.5 * f1 if select == "notebook" else f1
        if multitask:
            tp = torch.cat([o[2] for o in outs]).numpy()
            score -= 2.0 * float(np.mean((tp - t[va]) ** 2))
        if score > best_score:
            best_score, best, stale, best_epoch = score, copy.deepcopy(model.state_dict()), 0, epoch + 1
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best)

    def predict(idx):
        outs = _set_eval(model, data, idx)
        g = torch.cat([o[0] for o in outs]); gg = torch.cat([o[1] for o in outs])
        tp = torch.cat([o[2] for o in outs]).numpy() if multitask else None
        return hierarchical_predict(g, gg), tp

    def embed(idx):
        model.eval()
        with torch.no_grad():
            return torch.cat([model.encoder(*data.batch(b)) for b in
                              [idx[i:i + 64] for i in range(0, len(idx), 64)]]).numpy()

    predict.best_epoch, predict.epochs = best_epoch, epoch + 1
    return predict, embed


def knn_on_embeddings(embed, y, tr, va, te):
    """V6: distance-weighted kNN on the (frozen) V4 encoder output; k chosen on validation macro-F1."""
    sc = StandardScaler().fit(embed(tr))
    Etr, Eva, Ete = sc.transform(embed(tr)), sc.transform(embed(va)), sc.transform(embed(te))
    best_k, best_f1 = 11, -1
    for k in [3, 5, 7, 11, 15, 25]:
        f1 = f1_score(y[va], KNeighborsClassifier(k, weights="distance").fit(Etr, y[tr]).predict(Eva), average="macro")
        if f1 > best_f1:
            best_k, best_f1 = k, f1
    return KNeighborsClassifier(best_k, weights="distance").fit(Etr, y[tr]).predict(Ete)


def time_metrics(t, tp):
    return {"time_MAE": mean_absolute_error(t, tp), "time_R2": r2_score(t, tp),
            "time_spearman": spearmanr(t, tp).statistic}
