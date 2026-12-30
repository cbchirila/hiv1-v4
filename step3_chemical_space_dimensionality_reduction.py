#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STAGE 3 — chemical-space dimensionality-reduction analysis.

Curation is loaded from the saved Step 1 registry via step0e_molecular_registry.py.
Step 1 performs molecular standardization and deduplication;
inter-set overlaps are removed ONLY from the DrugCentral set.
Literature–Approved–ChEMBL overlaps are retained. No molecules are silently
removed for zero fingerprints (reported as QC only).

DR: PCA, t-SNE, UMAP, GTM; stratified hyperparameter search and full-data
refitting. All four methods use the same three experimental seeds for final
fits; grid search, primary figures and tie-breaking use the first seed.
Scores describe IN-SAMPLE neighbourhood preservation, not
out-of-sample generalisation. Q_NN(k) equals mean per-molecule P_NN@k.
Qlocal and Qglobal follow Orlov et al. (2025), equations 6–7.
LCMC means are separately named. Scagnostics are intentionally omitted.
"""

from __future__ import annotations
from step0l_checkpoint_signature import source_variants
from step0d_result_layout import result_root
from step0c_pipeline_config import SEEDS, DISTANCE_BLOCK_SIZE, MATRIX_MEMMAP_MIN_BYTES
import tempfile
import os
import csv
import psutil

import argparse
import hashlib
import pickle
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")


def log(msg=""):
    print(msg, flush=True)


try:
    from umap import UMAP
    HAS_UMAP = True
except Exception:
    UMAP = None
    HAS_UMAP = False

try:
    from openTSNE import TSNE as OTSNE
    HAS_OPENTSNE = True
except Exception:
    OTSNE = None
    HAS_OPENTSNE = False

try:
    from sklearn.manifold import TSNE as SKTSNE
    HAS_SKLEARN_TSNE = True
except Exception:
    SKTSNE = None
    HAS_SKLEARN_TSNE = False

HAS_TSNE = HAS_OPENTSNE or HAS_SKLEARN_TSNE

try:
    from ugtm import eGTM
    HAS_GTM = True
except Exception:
    eGTM = None
    HAS_GTM = False

log(f"[info] UMAP available: {HAS_UMAP}")
log(f"[info] openTSNE available: {HAS_OPENTSNE}")
log(f"[info] sklearn TSNE available: {HAS_SKLEARN_TSNE}")
log(f"[info] GTM available: {HAS_GTM}")


# =============================================================================
# CONFIGURATION
# =============================================================================


PALETTE = {
    "ChEMBL": "#74c476", "Approved": "#3182bd", "CM": "#de2d26",
    "AIM": "#984ea3", "Literature": "#de2d26", "DrugCentral": "#fdae6b",
}
GROUPS = ["ChEMBL", "DrugCentral", "Approved", "CM", "AIM"]
FOCAL_GROUPS = ["AIM", "CM", "Approved"]
GROUP_LABEL = {
    "ChEMBL": "ChEMBL (HIV)", "Approved": "Approved (HIV)",
    "CM": "Literature - CM (QSAR)", "AIM": "Literature - AIM (AI)",
    "DrugCentral": "DrugCentral",
}
GROUP_MARKER = {"ChEMBL": "o", "Approved": "s", "CM": "o", "AIM": "^", "DrugCentral": "x"}

KS_DEFAULT = (2, 5, 10, 20, 50)
KS = KS_DEFAULT          # updated in main() to include --k
K_MAIN = 20              # updated in main()
N_JOBS = 1               # updated in main()
TIE_SEED = SEEDS[0]       # fixed across methods for fair tie-breaking

ALL_REPS = ["ecfp4", "rdkit_fp", "maccs", "morgan_count"]
REP_BINARY = {"ecfp4": True, "rdkit_fp": True, "maccs": True, "morgan_count": False}

METHODS = ["pca", "tsne", "umap", "gtm"]
METHOD_COLOR = {"pca": "tab:blue", "tsne": "tab:cyan", "umap": "tab:green", "gtm": "tab:red"}

HEX_CMAP = "viridis"

GRID_FULL = {
    "tsne": {"perplexity": [1, 2, 4, 8, 16, 32, 64, 128],
             "exaggeration": [1, 2, 3, 4, 5, 6, 8, 16, 32]},
    "umap": {"n_neighbors": [2, 4, 6, 8, 16, 32, 64, 128, 256],
             "min_dist": [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.99]},
    "gtm": {"n_nodes": [225, 625, 1600], "n_basis_functions": [100, 400, 1225],
            "regularization": [1, 10, 100], "basis_widths": [0.1, 0.4, 0.8, 1.2]},
}
GRID_QUICK = {
    "tsne": {"perplexity": [8, 32], "exaggeration": [1, 4]},
    "umap": {"n_neighbors": [8, 32], "min_dist": [0.1, 0.8]},
    "gtm": {"n_nodes": [225], "n_basis_functions": [100],
            "regularization": [1, 10], "basis_widths": [0.4, 0.8]},
}


def save_figure(fig, path):
    """Save both publication-quality PNG and vector PDF; fail loudly if missing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    pdf_path = publication_pdf_path(path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, bbox_inches="tight")
    for item in (path, pdf_path):
        if not item.is_file() or item.stat().st_size == 0:
            raise RuntimeError(f"Figure was not saved: {item}")
    log(f"[figure saved] {path}")


RESULT_FOLDERS = ('01 - dataset', '02 - fingerprints', '03 - distance correlations', '04 - preprocessing', '05 - hyperparameter optimization', '06 - dimensionality reduction', '07 - benchmark', '08 - statistical analysis', '09 - publication figures', '10 - execution')


def result_dir(out, category, *parts):
    path = Path(out).joinpath(RESULT_FOLDERS[category - 1], *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def publication_pdf_path(path):
    path = Path(path)
    for parent in path.parents:
        if parent.name == "png" and parent.parent.name == RESULT_FOLDERS[8]:
            return (parent.parent / "pdf" / path.relative_to(parent)).with_suffix(".pdf")
    return path.with_suffix(".pdf")


def fig_dir(out, *parts):
    return result_dir(out, 9, "png", *parts)



def fmt_params(p):
    if not p:
        return ""
    return ", ".join(f"{k}={v}" for k, v in p.items() if k != "backend")


def tsne_backend():
    return "openTSNE" if HAS_OPENTSNE else ("sklearn" if HAS_SKLEARN_TSNE else "none")


# =============================================================================
# DATA LOADING, CURATION AND FEATURISATION
# =============================================================================


def load_sets(data_dir):
    from step0e_molecular_registry import analysis_registry
    df, report, overlap, removed = analysis_registry(data_dir)
    report["n_zero_fingerprint"] = 0
    info = {"curation_policy":"Step 1 saved registry", **overlap}
    return df, report, info, removed

def featurize(smiles):
    """All four representations (always all four, so that molecule filtering
    does not depend on --reps)."""
    molecules = [Chem.MolFromSmiles(s) for s in smiles]
    if any(m is None for m in molecules):
        raise ValueError("Invalid molecule encountered during featurisation.")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = {r: [] for r in ALL_REPS}
    for mol in molecules:
        arr = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), arr)
        out["ecfp4"].append(arr)

        arr = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(Chem.RDKFingerprint(mol, fpSize=2048), arr)
        out["rdkit_fp"].append(arr)

        arr = np.zeros(167, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), arr)
        out["maccs"].append(arr[1:])

        arr = np.zeros(2048, dtype=np.float32)
        for bit, count in gen.GetCountFingerprint(mol).GetNonzeroElements().items():
            arr[bit] = count
        out["morgan_count"].append(arr)

    return {r: np.asarray(v, dtype=np.float32) for r, v in out.items()}


def clip_counts(X, cmax):
    """Clip count vectors (used identically for Euclidean and Tanimoto)."""
    Xc = np.minimum(np.rint(X), cmax).astype(np.float32)
    frac = float((np.rint(X) > cmax).sum() / max(int((X > 0).sum()), 1))
    return Xc, frac


class Std:
    """Remove zero-variance columns and z-score (fitted on the full collection)."""

    def fit(self, X):
        self.keep = X.std(axis=0) > 0
        if not self.keep.any():
            raise ValueError("All fingerprint features have zero variance.")
        self.sc = StandardScaler().fit(X[:, self.keep])
        return self

    def transform(self, X):
        return self.sc.transform(X[:, self.keep]).astype(np.float32)


def l2norm(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(norms, 1e-12)).astype(np.float32)


def fingerprint_collisions(X):
    """Number of molecules whose (binary/clipped-count) vector is shared with
    at least one other molecule."""
    Xc = np.ascontiguousarray(X.astype(np.uint8))
    v = Xc.view(np.dtype((np.void, Xc.shape[1]))).ravel()
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    return int((cnt[inv] > 1).sum())


# =============================================================================
# DISTANCES AND RANKING
# =============================================================================

# Large scratch matrices are disk-backed; small grid matrices stay in RAM.
_SCRATCH = None
_MEMORY_LOG = None
_ACTIVE_MAPS = {}


def memory_report(stage):
    if _MEMORY_LOG is None:
        return
    rss = psutil.Process().memory_info().rss
    with _MEMORY_LOG.open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([stage, time.time(), rss, rss / 2**20])


def matrix(shape, dtype, zero=False):
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if _SCRATCH is None or size < MATRIX_MEMMAP_MIN_BYTES:
        return np.zeros(shape, dtype=dtype) if zero else np.empty(shape, dtype=dtype)
    fd, filename = tempfile.mkstemp(suffix=".dat", dir=_SCRATCH)
    os.close(fd)
    arr = np.memmap(filename, mode="w+", dtype=dtype, shape=shape)
    _ACTIVE_MAPS[filename] = arr
    if zero:
        for start in range(0, shape[0], DISTANCE_BLOCK_SIZE):
            arr[start:start+DISTANCE_BLOCK_SIZE] = 0
    return arr


def release_matrix(arr):
    if isinstance(arr, np.memmap):
        filename = arr.filename
        arr._mmap.close()
        _ACTIVE_MAPS.pop(filename, None)
        Path(filename).unlink(missing_ok=True)


def subset_matrix(D, indices):
    ids = np.asarray(indices)
    if ids.dtype == bool:
        ids = np.flatnonzero(ids)
    out = matrix((len(ids), len(ids)), D.dtype)
    for start in range(0, len(ids), DISTANCE_BLOCK_SIZE):
        end = min(start + DISTANCE_BLOCK_SIZE, len(ids))
        out[start:end] = D[np.ix_(ids[start:end], ids)]
    return out


def euclid32(A, B=None, chunk=DISTANCE_BLOCK_SIZE):
    A = np.asarray(A, dtype=np.float32)
    sym = B is None
    B = A if sym else np.asarray(B, dtype=np.float32)
    nA, d = A.shape
    D = matrix((nA, len(B)), np.float32)
    if d <= 32:
        # Bound the broadcast temporary even for 32-dimensional input.
        chunk = min(chunk, max(1, 2**24 // max(1, len(B)*d)))
        for start in range(0, nA, chunk):
            diff = A[start:start+chunk, None, :] - B[None, :, :]
            D[start:start+chunk] = np.sqrt((diff * diff).sum(-1))
    else:
        sqA = (A*A).sum(axis=1)
        sqB = (B*B).sum(axis=1)
        tol = 2e-6 * max(float(sqA.mean()), 1.0)
        for start in range(0, nA, chunk):
            end = min(start+chunk, nA)
            block = sqA[start:end,None] + sqB[None,:] - 2.0*(A[start:end] @ B.T)
            block[block < tol] = 0.0
            np.sqrt(block, out=block)
            D[start:end] = block
    if sym:
        np.fill_diagonal(D, 0.0)
    memory_report("euclidean distances")
    return D


def tanimoto_dist(X, binary=True, cmax=8):
    """Blockwise binary Tanimoto or integer-count min/max (Ruzicka)."""
    X = np.asarray(X, dtype=np.float32)
    n = len(X)
    Z = (X > 0).astype(np.float32) if binary else np.minimum(np.rint(X), cmax)
    sums = Z.sum(axis=1)
    D = matrix((n,n), np.float32, zero=True)
    if binary:
        for start in range(0,n,DISTANCE_BLOCK_SIZE):
            end = min(start+DISTANCE_BLOCK_SIZE,n)
            D[start:end] = Z[start:end] @ Z.T
    else:
        for t in range(1,cmax+1):
            Zt = (Z >= t).astype(np.float32)
            if not Zt.any():
                break
            for start in range(0,n,DISTANCE_BLOCK_SIZE):
                end = min(start+DISTANCE_BLOCK_SIZE,n)
                D[start:end] += Zt[start:end] @ Zt.T
    for start in range(0,n,DISTANCE_BLOCK_SIZE):
        end = min(start+DISTANCE_BLOCK_SIZE,n)
        inter = D[start:end]
        union = sums[start:end,None] + sums[None,:] - inter
        sim = np.divide(inter, union, out=np.zeros_like(inter, subok=False), where=union>0)
        D[start:end] = 1.0 - sim
    np.fill_diagonal(D,0.0)
    memory_report("tanimoto distances")
    return D


def rank_matrix(D, tie_seed=None, chunk=DISTANCE_BLOCK_SIZE):
    """Nearest-neighbour ranks. Rank 0 = self; 1..n-1 by increasing distance.
    Ties are resolved by a FIXED RANDOM permutation of the columns (identical
    for all calls with the same n), so ties are not broken by file/set order."""
    tie_seed = TIE_SEED if tie_seed is None else tie_seed
    D = np.asarray(D, dtype=np.float32)
    n = D.shape[0]
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("Distance matrix must be square.")
    perm = np.random.RandomState(tie_seed).permutation(n)
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n)
    ar = np.arange(n, dtype=np.int32)
    R = matrix((n, n), np.uint16 if n <= 65536 else np.int32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        rows = np.arange(e - s)
        block = D[s:e][:, perm]
        block[rows, inv[np.arange(s, e)]] = -np.inf
        order = perm[np.argsort(block, axis=1, kind="stable")]
        ranks = np.empty((e - s, n), dtype=np.int32)
        ranks[rows[:, None], order] = ar
        R[s:e] = ranks
    memory_report("ranks")
    return R


def tie_report(D, k, chunk=512):
    """Fraction of molecules whose k-th and (k+1)-th neighbours are tied."""
    n = D.shape[0]
    k = min(k, n - 2)
    flagged = 0
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        block = np.array(D[s:e], dtype=np.float32, copy=True)
        block[np.arange(e - s), np.arange(s, e)] = -np.inf
        part = np.sort(block, axis=1)
        flagged += int((part[:, k] == part[:, k + 1]).sum())
    return flagged / n


class Ref:
    def __init__(self, D, keep_D=True):
        self.n = D.shape[0]
        self.D = D if keep_D else None
        self.R = rank_matrix(D)
        if not keep_D:
            release_matrix(D)

    def close(self):
        release_matrix(self.R)
        release_matrix(self.D)
        self.R = self.D = None


# =============================================================================
# CO-RANKING MATRIX AND METRICS
# =============================================================================

def coranking(Rh, Rl, chunk=DISTANCE_BLOCK_SIZE):
    """Co-ranking matrix (self-comparisons excluded), int32."""
    n = Rh.shape[0]
    if Rl.shape != Rh.shape:
        raise ValueError("Rank matrices differ in shape.")
    m = n - 1
    Q = matrix((m, m), np.int32, zero=True)
    flat = Q.reshape(-1)
    for s in range(0, n, chunk):
        a = Rh[s:s + chunk].astype(np.int64)
        b = Rl[s:s + chunk].astype(np.int64)
        mask = (a > 0) & (b > 0)
        idx = (a[mask] - 1) * m + (b[mask] - 1)
        u, c = np.unique(idx, return_counts=True)
        flat[u] += c.astype(np.int32)
    memory_report("co-ranking")
    return Q


def metrics_from_Q(Q, ks=None):
    """Neighbourhood-preservation metrics.

    QNN@k  : mean fraction of the k nearest neighbours preserved (== P_NN@k;
             one quantity, not two independent metrics).
    LCMC@k : QNN(k) - k/(n-1)
    AUC_RNX_logK : area under R_NX(k) on a log-k scale (Lee et al.)
    Qlocal / Qglobal: QNN averages per Orlov equations 6–7;
             LCMC averages are separately exported.
    T@k, C@k : trustworthiness and continuity
    """
    ks = KS if ks is None else ks
    m = Q.shape[0]
    n = m + 1

    diag = np.zeros(m, dtype=np.int64)
    acc = 0
    for k in range(1, m + 1):
        acc += int(Q[k - 1, :k].sum(dtype=np.int64))
        if k > 1:
            acc += int(Q[:k - 1, k - 1].sum(dtype=np.int64))
        diag[k - 1] = acc

    kk = np.arange(1, m + 1)
    qnn = diag.astype(np.float64) / (kk * n)
    lcmc = qnn - kk / (n - 1)
    kmax = int(np.argmax(lcmc)) + 1

    # LCMC-corrected local/global quality components.  These are explicitly
    # defined as arithmetic means, not the weighted integrals used in every
    # published variant of LCMC local mean/LCMC global mean.  Report the convention in Methods.
    result = {"kmax": kmax, "Qnn_mean_allk": float(np.mean(qnn)),
              "LCMC_local_mean": float(np.mean(lcmc[:kmax])),
              "LCMC_global_mean": float(np.mean(lcmc[kmax:])) if kmax < m else np.nan,
              "Qlocal": float(np.mean(qnn[:kmax])),
              "Qglobal": float(np.mean(qnn[kmax-1:m-1])) if kmax < m else np.nan}

    if m >= 2:
        k2 = kk[:-1].astype(np.float64)
        rnx = ((n - 1) * qnn[:-1] - k2) / (n - 1 - k2)
        result["AUC_RNX_logK"] = float(np.sum(rnx / k2) / np.sum(1.0 / k2))
    else:
        result["AUC_RNX_logK"] = np.nan

    for k in ks:
        result[f"QNN@{k}"] = float(qnn[k - 1]) if k <= m else np.nan
        result[f"LCMC@{k}"] = float(lcmc[k - 1]) if k <= m else np.nan
        if k < m and (2 * n - 3 * k - 1) > 0:
            coef = 2.0 / (n * k * (2 * n - 3 * k - 1))
            w = np.arange(1, m - k + 1, dtype=np.float64)
            trust = (Q[k:, :k].sum(axis=1, dtype=np.float64) * w).sum()
            cont = (Q[:k, k:].sum(axis=0, dtype=np.float64) * w).sum()
            result[f"T@{k}"] = float(1.0 - coef * trust)
            result[f"C@{k}"] = float(1.0 - coef * cont)
        else:
            result[f"T@{k}"] = np.nan
            result[f"C@{k}"] = np.nan

    result["_qnn"] = qnn
    result["_lcmc"] = lcmc
    return result


def point_pnn(Rh, Rl, k):
    n = Rh.shape[0]
    k = min(int(k), n - 1)
    out = np.zeros(n, dtype=np.float32)
    if k < 1:
        return out
    for s in range(0, n, 1000):
        e = min(s + 1000, n)
        a, b = Rh[s:e], Rl[s:e]
        out[s:e] = ((a > 0) & (a <= k) & (b > 0) & (b <= k)).sum(axis=1) / k
    return out


def low_ranks_for(coords):
    D = euclid32(coords)
    try:
        return rank_matrix(D)
    finally:
        release_matrix(D)


def evaluate(ref, coords, ks=None, k_main=None, per_point=False, curves=False, keep_ranks=False):
    k_main = K_MAIN if k_main is None else k_main
    R_low = low_ranks_for(coords)
    Q = coranking(ref.R, R_low)
    result = metrics_from_Q(Q, ks=ks)
    release_matrix(Q)
    del Q
    if per_point:
        pp = point_pnn(ref.R, R_low, min(k_main, ref.n - 1))
        result["_pnn_point"] = pp
        key = f"QNN@{k_main}"
        if key in result and np.isfinite(result[key]) and abs(float(pp.mean()) - result[key]) > 1e-5:
            raise RuntimeError(f"mean per-point P_NN ({pp.mean():.6f}) != {key} ({result[key]:.6f})")
    if keep_ranks:
        result["_low_ranks"] = R_low
    else:
        release_matrix(R_low)
    del R_low
    if not curves:
        result.pop("_qnn", None)
        result.pop("_lcmc", None)
    return result


def pnn_from_ranks(Rh, coords, k=20):
    n = len(coords)
    k = min(int(k), n - 1)
    if k < 1:
        return 0.0
    R_low = low_ranks_for(coords)
    try:
        total = 0
        for start in range(0, n, DISTANCE_BLOCK_SIZE):
            a, b = Rh[start:start+DISTANCE_BLOCK_SIZE], R_low[start:start+DISTANCE_BLOCK_SIZE]
            total += int(((a > 0) & (a <= k) & (b > 0) & (b <= k)).sum())
        return float(total / n / k)
    finally:
        release_matrix(R_low)


def scalar_row(result):
    return {k: v for k, v in result.items() if not k.startswith("_")}


# =============================================================================
# EMBEDDING AND GRID SEARCH
# =============================================================================

def available(method):
    return {"pca": True, "tsne": HAS_TSNE, "umap": HAS_UMAP, "gtm": HAS_GTM}[method]


def combos(method, grid, n):
    if method == "umap":
        for nn in grid["n_neighbors"]:
            if 2 <= nn < n:
                for md in grid["min_dist"]:
                    yield {"n_neighbors": nn, "min_dist": md}
    elif method == "tsne":
        # exaggeration has a different meaning in openTSNE (main phase) and in
        # scikit-learn (early phase only); it is varied only with openTSNE.
        exag = grid["exaggeration"] if HAS_OPENTSNE else [1]
        for p in grid["perplexity"]:
            if 0 < p < n:
                for ex in exag:
                    yield {"perplexity": p, "exaggeration": ex}
    elif method == "gtm":
        for nodes in grid["n_nodes"]:
            for nb in grid["n_basis_functions"]:
                for reg in grid["regularization"]:
                    for w in grid["basis_widths"]:
                        yield {"n_nodes": nodes, "n_basis_functions": nb,
                               "regularization": reg, "basis_widths": w}


def embed(method, Xtr, params=None, seed=SEEDS[0]):
    params = params or {}
    Xtr = np.asarray(Xtr, dtype=np.float32)

    if method == "pca":
        return PCA(n_components=2, random_state=seed).fit_transform(Xtr)

    if method == "umap":
        if not HAS_UMAP:
            raise ImportError("UMAP is not installed.")
        nn = int(params["n_neighbors"])
        if not 2 <= nn < len(Xtr):
            raise ValueError(f"Invalid UMAP n_neighbors={nn} for n={len(Xtr)}.")
        model = UMAP(n_neighbors=nn, min_dist=float(params["min_dist"]), n_components=2,
                     metric="euclidean", random_state=seed, n_jobs=1)
        return np.asarray(model.fit_transform(Xtr))

    if method == "tsne":
        perplexity = float(params["perplexity"])
        if not 0 < perplexity < len(Xtr):
            raise ValueError(f"Invalid t-SNE perplexity={perplexity} for n={len(Xtr)}.")
        if HAS_OPENTSNE:
            model = OTSNE(n_components=2, perplexity=perplexity,
                          exaggeration=float(params.get("exaggeration", 1.0)),
                          initialization="pca", metric="euclidean",
                          n_jobs=N_JOBS, random_state=seed, verbose=False)
            return np.asarray(model.fit(Xtr))
        if HAS_SKLEARN_TSNE:
            kw = dict(n_components=2, perplexity=perplexity, early_exaggeration=12.0,
                      metric="euclidean", init="pca", learning_rate="auto",
                      random_state=seed, method="barnes_hut", n_jobs=N_JOBS)
            try:
                model = SKTSNE(max_iter=1000, **kw)
            except TypeError:
                model = SKTSNE(n_iter=1000, **kw)
            return model.fit_transform(Xtr)
        raise ImportError("Neither openTSNE nor scikit-learn TSNE is available.")

    if method == "gtm":
        if not HAS_GTM:
            raise ImportError("ugtm is not installed.")
        k = int(round(np.sqrt(params["n_nodes"])))
        m = int(round(np.sqrt(params["n_basis_functions"])))
        if k * k != params["n_nodes"] or m * m != params["n_basis_functions"]:
            raise ValueError("GTM n_nodes and n_basis_functions must be perfect squares.")
        model = eGTM(k=k, m=m, s=params["basis_widths"],
                     regul=params["regularization"], random_state=seed, model="means").fit(Xtr)
        return np.asarray(model.transform(Xtr))

    raise ValueError(f"Unknown embedding method: {method}")


def stratified_indices(groups, grid_n, seed):
    """Subsample for the grid search: ALL CM/AIM/approved molecules are kept;
    the remainder is filled proportionally from the large sets."""
    n = len(groups)
    if grid_n >= n:
        return np.arange(n)
    rng = np.random.RandomState(seed)
    fixed = np.where(np.isin(groups, FOCAL_GROUPS))[0]
    if len(fixed) >= grid_n:
        return np.sort(rng.choice(fixed, grid_n, replace=False))
    rest = np.where(~np.isin(groups, FOCAL_GROUPS))[0]
    take = grid_n - len(fixed)
    chosen = [fixed]
    for g in np.unique(groups[rest]):
        idx = np.where(groups == g)[0]
        kq = int(round(take * len(idx) / len(rest)))
        chosen.append(rng.choice(idx, min(kq, len(idx)), replace=False))
    selected = np.unique(np.concatenate(chosen))
    # Round-off of per-group quotas can otherwise yield fewer than grid_n rows.
    if len(selected) < grid_n:
        remaining = np.setdiff1d(np.arange(n), selected, assume_unique=True)
        selected = np.sort(np.r_[selected, rng.choice(remaining, grid_n - len(selected), replace=False)])
    return selected


def grid_search(method, Xsub, ref_sub, grid, k, csv_path, seed):
    rows = []
    if csv_path.exists():
        rows = pd.read_csv(csv_path).to_dict("records")
    combinations = list(combos(method, grid, len(Xsub)))
    log(f"\n--- Grid search {method.upper()}: {len(combinations)} combinations; k={k} ---")
    for i, params in enumerate(combinations, 1):
        if any(all(r.get(k)==v for k,v in params.items()) for r in rows): continue
        t0 = time.time()
        try:
            coords = embed(method, Xsub, params=params, seed=seed)
            score = pnn_from_ranks(ref_sub.R, coords, k=k)
        except Exception as exc:
            log(f"  [{i}/{len(combinations)}] {params} -> ERROR: {str(exc)[:160]}")
            continue
        rows.append({**params, "seed": seed, f"QNN@{k}": score, "seconds": time.time() - t0})
        tmp = csv_path.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp,index=False)
        tmp.replace(csv_path)
        log(f"  [{i}/{len(combinations)}] {params} QNN@{k}={score:.4f}")
    if rows:
        pd.DataFrame(rows).to_csv(csv_path, index=False)
    ranked = sorted(rows, key=lambda r: -r[f"QNN@{k}"])
    pkeys = list(combos(method, grid, len(Xsub)).__next__().keys()) if combinations else []
    return [({p: r[p] for p in pkeys}, r[f"QNN@{k}"]) for r in ranked]


# =============================================================================
# KENDALL TAU: EUCLIDEAN VS TANIMOTO DISTANCES
# =============================================================================

def sample_unique_pairs(n, n_pairs, rng):
    total = n * (n - 1) // 2
    n_pairs = min(int(n_pairs), total)
    if n_pairs == total:
        return np.triu_indices(n, k=1)
    idx = rng.choice(total, size=n_pairs, replace=False).astype(np.int64)
    i = np.floor((2 * n - 1 - np.sqrt((2 * n - 1) ** 2 - 8 * idx)) / 2).astype(np.int64)
    start = i * (2 * n - i - 1) // 2
    j = i + 1 + (idx - start)
    return i, j


def pair_tanimoto(X, I, J, binary, chunk=5000):
    V = (X > 0).astype(np.float32) if binary else np.asarray(X, dtype=np.float32)
    out = np.empty(len(I), dtype=np.float32)
    for s in range(0, len(I), chunk):
        a, b = V[I[s:s + chunk]], V[J[s:s + chunk]]
        inter = np.minimum(a, b).sum(axis=1)
        union = np.maximum(a, b).sum(axis=1)
        out[s:s + chunk] = 1.0 - np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return out


def pair_euclid(X, I, J, chunk=5000):
    out = np.empty(len(I), dtype=np.float32)
    for s in range(0, len(I), chunk):
        d = X[I[s:s + chunk]] - X[J[s:s + chunk]]
        out[s:s + chunk] = np.sqrt((d * d).sum(axis=1))
    return out


def stage_kendall(rep, X, Xn, Xs, I, J):
    """Kendall tau between Tanimoto distance and Euclidean distance computed on
    (i) the original/clipped vectors, (ii) L2-normalised and (iii) z-scored
    vectors. The same molecule pairs are used for every representation."""
    T = pair_tanimoto(X, I, J, REP_BINARY[rep])
    E = {"original": pair_euclid(X, I, J),
         "l2": pair_euclid(Xn, I, J),
         "zscore": pair_euclid(Xs, I, J)}
    taus = {k: float(stats.kendalltau(v, T)[0]) for k, v in E.items()}
    log(f"[kendall/{rep}] tau original={taus['original']:.4f}; L2={taus['l2']:.4f}; "
        f"z-score={taus['zscore']:.4f}; pairs={len(I)}")
    return ({"representation": rep, "tau_original": taus["original"], "tau_l2": taus["l2"],
             "tau_zscore": taus["zscore"], "n_pairs": len(I)},
            {"E": E, "T": T, "tau": taus})


# =============================================================================
# GEOMETRIC PRE-PROCESSING PROTOCOLS (non-linear projections + PCA)
# =============================================================================

def stage_protocols(rep, X, ref_tan, out, args):
    Xn = l2norm(X)
    d = X.shape[1]
    D = ref_tan.D

    u111 = np.ones(d, dtype=np.float32) / np.sqrt(d)
    medoid_index = int(np.argmin(D.sum(axis=1)))     # Tanimoto medoid
    umed = Xn[medoid_index]

    def gnomonic(Z, u):
        c = Z @ u
        valid = c > 1e-6
        G = np.full_like(Z, np.nan)
        G[valid] = Z[valid] / c[valid, None] - u
        return G

    def stereographic(Z, u):
        p = -u
        c = Z @ p
        den = 1.0 - c
        valid = np.abs(den) > 1e-6
        S = np.full_like(Z, np.nan)
        S[valid] = (Z[valid] - c[valid, None] * p) / den[valid, None]
        return S

    spaces = {
        "Norm": Xn,
        "Norm + gnomonic 111": gnomonic(Xn, u111),
        "Norm + stereographic 111": stereographic(Xn, u111),
        "Norm + gnomonic medoid": gnomonic(Xn, umed),
        "Norm + stereographic medoid": stereographic(Xn, umed),
    }

    rows, curves = [], {}

    def run(name, coords):
        valid = np.isfinite(coords).all(axis=1)
        if valid.sum() < 3:
            log(f"[protocols/{rep}] {name}: insufficient valid points")
            return
        if valid.all():
            reference = ref_tan
        else:
            reference = Ref(subset_matrix(D, valid), keep_D=False)
        try:
            res = evaluate(reference, coords[valid], curves=True)
        finally:
            if reference is not ref_tan:
                reference.close()
        rows.append({"representation": rep, "protocol": name, "dims": coords.shape[1],
                     "n_eval": int(valid.sum()), **scalar_row(res)})
        curves[name] = res
        log(f"[protocols/{rep}] {name:36s} QNN@{K_MAIN}={res[f'QNN@{K_MAIN}']:.4f} "
            f"AUC_RNX={res['AUC_RNX_logK']:.4f} LCMC_local_mean={res['LCMC_local_mean']:.4f}")

    for name, coords in spaces.items():
        run(name, coords)

    pca_inputs = {"PCA (naive, raw vectors)": X, "Norm + PCA": Xn}
    for name, coords in spaces.items():
        if name != "Norm":
            pca_inputs[name + " + PCA"] = coords

    for name, Z in pca_inputs.items():
        valid = np.isfinite(Z).all(axis=1)
        if valid.sum() < 3:
            continue
        c2 = np.full((len(Z), 2), np.nan, dtype=np.float32)
        c2[valid] = PCA(n_components=2, random_state=args.seeds[0]).fit_transform(Z[valid])
        run(name, c2)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out / f"protocols_table_{rep}.csv", index=False)
    return df_out, curves


# =============================================================================
# SCAGNOSTICS OMITTED
# =============================================================================

# =============================================================================
# PER-GROUP P_NN
# =============================================================================

def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def group_pnn_analysis(groups, pnn_points, rep, space, n_boot, seed):
    """Mean per-molecule P_NN per group with bootstrap 95% CI, plus Holm-corrected
    two-sided Mann-Whitney tests between AIM, CM and approved. Per-molecule
    values are not independent observations (neighbourhoods overlap), so the
    p-values are descriptive."""
    rng = np.random.RandomState(seed)
    rows, tests = [], []
    for method, v in pnn_points.items():
        for g in GROUPS:
            x = v[groups == g]
            if len(x) == 0:
                continue
            boots = [x[rng.randint(0, len(x), len(x))].mean() for _ in range(n_boot)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append({"representation": rep, "space": space, "method": method, "group": g,
                         "n": len(x), "mean_PNN": float(x.mean()), "median_PNN": float(np.median(x)),
                         "ci95_lo": float(lo), "ci95_hi": float(hi)})
        cur = []
        for a, b in [("AIM", "CM"), ("AIM", "Approved"), ("CM", "Approved")]:
            xa, xb = v[groups == a], v[groups == b]
            if len(xa) >= 3 and len(xb) >= 3:
                u, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
                cur.append({"representation": rep, "space": space, "method": method,
                            "group_a": a, "group_b": b, "n_a": len(xa), "n_b": len(xb),
                            "U": float(u), "p": float(p)})
        if cur:
            adj = holm([c["p"] for c in cur])
            for c, pa in zip(cur, adj):
                c["p_holm"] = float(pa)
            tests.extend(cur)
    return pd.DataFrame(rows), pd.DataFrame(tests)


# =============================================================================
# BENCHMARK: GRID SEARCH + FULL-DATA EMBEDDINGS (+ SEEDS)
# =============================================================================

def extended_dr_statistics(df, points, out, args):
    from itertools import combinations
    rng = np.random.default_rng(args.seeds[0])
    groups = df['group'].to_numpy()
    od = out / 'robustness'; od.mkdir(exist_ok=True)
    rows=[]; ranks=[]; summaries=[]; omnibus=[]
    for (method,seed),v in points.items():
        for g in GROUPS:
            x=v[groups==g]
            if len(x):
                ci=np.quantile([rng.choice(x,len(x),replace=True).mean() for _ in range(args.n_boot)],[.025,.975])
                summaries.append(dict(method=method,seed=seed,group=g,n=len(x),mean=x.mean(),lo=ci[0],hi=ci[1]))
        samples=[v[groups==g] for g in GROUPS if np.any(groups==g)]
        if len(samples)>1:
            try:
                h,p=stats.kruskal(*samples); omnibus.append(dict(method=method,seed=seed,H=h,p=p))
            except ValueError: pass
        for a,b in combinations(GROUPS,2):
            x,y=v[groups==a],v[groups==b]
            if min(len(x),len(y))<3: continue
            u,p=stats.mannwhitneyu(x,y,alternative='two-sided')
            delta=2*u/(len(x)*len(y))-1
            obs=abs(x.mean()-y.mean()); pool=np.r_[x,y]; hits=0
            for _ in range(999):
                z=rng.permutation(pool); hits+=abs(z[:len(x)].mean()-z[len(x):].mean())>=obs-1e-12
            rows.append(dict(method=method,seed=seed,group_a=a,group_b=b,cliffs_delta=delta,p=p,permutation_p=(hits+1)/1000))
    for (a,x),(b,y) in combinations(points.items(),2):
        for g in ['ALL']+GROUPS:
            mask=np.ones(len(groups),bool) if g=='ALL' else groups==g
            u,v=x[mask],y[mask]
            if len(u)<3: continue
            k=max(1,int(np.ceil(.1*len(u))))
            # Include all ties at the top-decile boundary.
            A=set(np.flatnonzero(u>=np.sort(u)[-k])); B=set(np.flatnonzero(v>=np.sort(v)[-k]))
            ranks.append(dict(method_a=a[0],seed_a=a[1],method_b=b[0],seed_b=b[1],group=g,spearman=stats.spearmanr(u,v).statistic,kendall=stats.kendalltau(u,v).statistic,top10_jaccard=len(A&B)/len(A|B),n_top_a=len(A),n_top_b=len(B)))
    t=pd.DataFrame(rows)
    if len(t):
        t['p_holm']=holm(t.p.to_numpy()); t['permutation_p_holm']=holm(t.permutation_p.to_numpy())
    t.to_csv(od/'all_group_effects.csv',index=False)
    pd.DataFrame(omnibus).to_csv(od/'kruskal_wallis.csv',index=False)
    pd.DataFrame(ranks).to_csv(od/'rank_stability.csv',index=False)
    pd.DataFrame(summaries).to_csv(od/'seed_group_bootstrap.csv',index=False)
    pd.DataFrame({'id':df.id,'group':groups,**{f'{m}_{seed}':v for (m,seed),v in points.items()}}).to_csv(od/'per_molecule_all_seeds.csv',index=False)
    (od/'README.txt').write_text('Exploratory molecule-level tests and bootstrap: overlapping neighborhoods and chemical series violate independence; no confirmatory inference. Jaccard includes boundary ties. Comparisons within each representation and preprocessing space.\n')

def stage_benchmark(rep, space, Xspace, ref, df, out, args, grid_idx):
    grid_dir = result_dir(out, 5, rep, space)
    dr_dir = result_dir(out, 6, rep, space)
    bench_dir = result_dir(out, 7, rep, space)
    stat_dir = result_dir(out, 8, rep, space)
    n = len(Xspace)
    k = args.k
    grid = GRID_QUICK if args.quick else GRID_FULL
    log(f"\n[benchmark/{rep}/{space}] n={n}; grid subsample={len(grid_idx)}; k={k}; "
        f"t-SNE backend={tsne_backend()}")
    log(f"[memory/{rep}] one n x n float32/int32 matrix = {n * n * 4 / 1e9:.2f} GB "
        f"(large matrices disk-backed)")

    ref_sub = Ref(subset_matrix(ref.D, grid_idx), keep_D=False)

    selected = {"pca": ({}, np.nan)}
    cached = {}
    for method in ["umap", "tsne", "gtm"]:
        if method in args.skip_methods or not available(method):
            log(f"  [skip] {method}")
            continue
        ranked = grid_search(method, Xspace[grid_idx], ref_sub, grid[method], k,
                             grid_dir / f"grid_{method}.csv", seed=args.seeds[0])
        if not ranked: raise RuntimeError(f"All grid fits failed for {method}")
        top = ranked[:max(1, args.refit_top)]
        best = None
        for params, sub_score in top:
            try:
                coords = embed(method, Xspace, params=params, seed=args.seeds[0])
                full_score = pnn_from_ranks(ref.R, coords, k)
            except Exception as exc:
                log(f"  [warning] refit {method} {params}: {str(exc)[:120]}")
                continue
            log(f"  refit {method} {params}: subsample={sub_score:.4f} full={full_score:.4f}")
            if best is None or full_score > best[2]:
                best = (params, sub_score, full_score, coords)
        if best is None:
            raise RuntimeError(f"All refits failed for {method}/{rep}/{space}")
        selected[method] = (best[0], best[1])
        cached[method] = best[3]
    ref_sub.close()
    del ref_sub

    coords_out, results, pnn_points, runs = {}, {}, {}, []
    seed_points = {}
    neighborhood_rows = []
    for method in METHODS:
        if method in args.skip_methods or not available(method) or method not in selected:
            continue
        params, sub_score = selected[method]
        for si, seed in enumerate(args.seeds):
            t0 = time.time()
            try:
                if si == 0 and method in cached:
                    coords = cached[method]
                else:
                    coords = embed(method, Xspace, params=params, seed=seed)
                coords = np.asarray(coords, dtype=np.float32)
                if coords.shape != (n, 2):
                    raise ValueError(f"Unexpected embedding shape {coords.shape}")
            except Exception as exc:
                raise RuntimeError(f"{method} seed {seed} failed") from exc
            fit_sec = time.time() - t0
            res = evaluate(ref, coords, per_point=True, curves=(si == 0), k_main=k, keep_ranks=True)
            seed_points[(method, seed)] = res["_pnn_point"]
            low_ranks = res.pop("_low_ranks")
            for kk in KS:
                if kk >= n: continue
                pp = point_pnn(ref.R, low_ranks, kk)
                jj = pp / (2-pp)
                for g in GROUPS:
                    mask = df["group"].values == g
                    if mask.any(): neighborhood_rows.append(dict(method=method,seed=seed,k=kk,group=g,mean_jaccard=float(jj[mask].mean()),mean_pnn=float(pp[mask].mean())))
            release_matrix(low_ranks)
            del low_ranks
            if si == 0:
                coords_out[method] = coords
                results[method] = res
                pnn_points[method] = res["_pnn_point"]
            full_score = res.get(f"QNN@{k}", np.nan)
            runs.append({"representation": rep, "space": space, "method": method, "seed": seed,
                         "params": json.dumps(params),
                         "backend": tsne_backend() if method == "tsne" else "",
                         f"grid_QNN@{k}_subsample": sub_score,
                         "delta_full_minus_subsample": full_score - sub_score
                         if np.isfinite(sub_score) else np.nan,
                         "fit_sec": fit_sec, "evaluation_type": "in_sample_selected_hyperparameters",
                         **scalar_row(res)})
            log(f"  {method.upper():5s} seed={seed} QNN@{k}={full_score:.4f} "
                f"T@{k}={res.get(f'T@{k}', np.nan):.4f} C@{k}={res.get(f'C@{k}', np.nan):.4f} "
                f"AUC_RNX={res['AUC_RNX_logK']:.4f}")

    if set(coords_out) != set(METHODS)-set(args.skip_methods):
        raise RuntimeError(f"Incomplete benchmark: {list(coords_out)}")
    extended_dr_statistics(df, seed_points, stat_dir, args)
    pd.DataFrame(neighborhood_rows).to_csv(stat_dir / "robustness" / "neighborhood_jaccard.csv", index=False)
    cdf = pd.DataFrame({"id": df["id"].values, "set": df["set"].values,
                        "group": df["group"].values, "smiles": df["smiles"].values})
    for m, c in coords_out.items():
        cdf[f"{m}_1"], cdf[f"{m}_2"], cdf[f"{m}_PNN"] = c[:, 0], c[:, 1], pnn_points[m]
    cdf.to_csv(dr_dir / "coordinates.csv", index=False)

    np.savez_compressed(bench_dir / "curves.npz",
                        **{f"{m}_{key}": r[key] for m, r in results.items() for key in ("_qnn", "_lcmc")})
    with open(grid_dir / "best_params.json", "w", encoding="utf-8") as f:
        json.dump({m: selected[m][0] for m in selected}, f, indent=2)

    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(bench_dir / "benchmark_runs.csv", index=False)
    grp_df, test_df = group_pnn_analysis(df["group"].values, pnn_points, rep, space,
                                         args.n_boot, args.seeds[0])
    grp_df.to_csv(stat_dir / "group_pnn_summary.csv", index=False)
    test_df.to_csv(stat_dir / "group_pnn_tests.csv", index=False)

    return {"best": {m: selected[m][0] for m in selected}, "coords": coords_out,
            "runs": runs_df, "pnn": pnn_points, "results": results,
            "group": grp_df, "tests": test_df}


# =============================================================================
# FIGURES
# =============================================================================

def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def scatter_sets(ax, coords, groups, title, s_bg=5, s_fg=26, show_legend=False):
    for g in GROUPS:
        mask = groups == g
        if not np.any(mask):
            continue
        bg = g in ("ChEMBL", "DrugCentral")
        ax.scatter(coords[mask, 0], coords[mask, 1], c=PALETTE[g], s=s_bg if bg else s_fg,
                   marker=GROUP_MARKER[g], alpha=0.30 if bg else 0.9,
                   edgecolors="none" if bg else "k", linewidths=0 if bg else 0.3,
                   label=f"{GROUP_LABEL.get(g, g)} (n={int(mask.sum())})")
    ax.set_title(title, fontsize=8, fontweight="bold")
    ax.tick_params(labelsize=7)
    _clean(ax)
    if show_legend:
        ax.legend(fontsize=6, frameon=False, loc="best", markerscale=1.2)


def _grid_axes(reps, methods, w=3.6, h=3.5):
    return plt.subplots(len(reps), len(methods), figsize=(w * len(methods), h * len(reps)),
                        squeeze=False)


def fig_maps_multi(rep_coords, groups, rep_params, path, title):
    reps = list(rep_coords)
    if not reps:
        return
    methods = list(next(iter(rep_coords.values())))
    fig, axes = _grid_axes(reps, methods)
    for i, rep in enumerate(reps):
        for j, m in enumerate(methods):
            ax = axes[i, j]
            if m not in rep_coords[rep]:
                ax.set_visible(False)
                continue
            sub = m.upper()
            p = fmt_params(rep_params.get(rep, {}).get(m, {}))
            if p:
                sub += f"\n{p}"
            scatter_sets(ax, rep_coords[rep][m], groups, sub, show_legend=(i == 0 and j == 0))
            if j == 0:
                ax.set_ylabel(rep, fontsize=11, fontweight="bold")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def fig_maps_pnn(rep_coords, rep_pnn, path, title):
    """2D embeddings coloured by per-molecule P_NN@k."""
    reps = list(rep_coords)
    if not reps:
        return
    methods = list(next(iter(rep_coords.values())))
    fig, axes = _grid_axes(reps, methods)
    last = None
    for i, rep in enumerate(reps):
        for j, m in enumerate(methods):
            ax = axes[i, j]
            if m not in rep_coords[rep]:
                ax.set_visible(False)
                continue
            c = rep_coords[rep][m]
            p = rep_pnn[rep][m]
            order = np.argsort(p)
            last = ax.scatter(c[order, 0], c[order, 1], c=p[order], s=4, cmap=HEX_CMAP,
                              vmin=0, vmax=1, linewidths=0)
            ax.set_title(m.upper() if i == 0 else "", fontsize=9, fontweight="bold")
            ax.tick_params(labelsize=7)
            _clean(ax)
            if j == 0:
                ax.set_ylabel(rep, fontsize=11, fontweight="bold")
    if last is not None:
        fig.colorbar(last, ax=axes.ravel().tolist(), label=f"P_NN@{K_MAIN} (per molecule)",
                     shrink=0.6, fraction=0.02, pad=0.02)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    save_figure(fig, path)
    plt.close(fig)


def fig_pnn_hex_multi(rep_coords, rep_pnn, path, title):
    reps = list(rep_coords)
    if not reps:
        return
    methods = list(next(iter(rep_coords.values())))
    fig, axes = _grid_axes(reps, methods)
    last = None
    for i, rep in enumerate(reps):
        for j, m in enumerate(methods):
            ax = axes[i, j]
            if m not in rep_coords[rep]:
                ax.set_visible(False)
                continue
            e = rep_coords[rep][m]
            last = ax.hexbin(e[:, 0], e[:, 1], C=rep_pnn[rep][m], reduce_C_function=np.mean,
                             gridsize=35, cmap=HEX_CMAP, vmin=0, vmax=1, mincnt=1)
            ax.set_title(m.upper() if i == 0 else "", fontsize=9, fontweight="bold")
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel(rep, fontsize=11, fontweight="bold")
    if last is not None:
        fig.colorbar(last, ax=axes.ravel().tolist(), label=f"Mean per-point P_NN@{K_MAIN}",
                     shrink=0.6, fraction=0.02, pad=0.02)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    save_figure(fig, path)
    plt.close(fig)


def fig_curves_multi(rep_results, path, title):
    reps = list(rep_results)
    if not reps:
        return
    titles = [f"Q_NN@k (= P_NN@k)", "Trustworthiness", "Continuity", "Q_NN(k)", "LCMC(k)"]
    fig, axes = plt.subplots(len(reps), 5, figsize=(18, 3.4 * len(reps)), squeeze=False)
    for i, rep in enumerate(reps):
        for method, res in rep_results[rep].items():
            col = METHOD_COLOR.get(method, "k")
            for j, metric in enumerate(["QNN", "T", "C"]):
                axes[i, j].plot(KS, [res.get(f"{metric}@{k}", np.nan) for k in KS], "-o",
                                color=col, label=method.upper(), markersize=3)
            if "_qnn" in res:
                kv = np.arange(1, len(res["_qnn"]) + 1)
                axes[i, 3].plot(kv, res["_qnn"], color=col, label=method.upper())
                axes[i, 4].plot(kv, res["_lcmc"], color=col, label=method.upper())
        axes[i, 3].set_xscale("log")
        axes[i, 4].set_xscale("log")
        axes[i, 0].set_ylabel(rep, fontsize=11, fontweight="bold")
        axes[i, 0].legend(fontsize=6, loc="best")
        if i == 0:
            for j, t in enumerate(titles):
                axes[i, j].set_title(t, fontsize=10)
        if i == len(reps) - 1:
            for j in range(3):
                axes[i, j].set_xlabel("k")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def fig_kendall_hex(rep_data, path, title):
    reps = list(rep_data)
    if not reps:
        return
    names = [("original", "Euclidean (original features)"), ("l2", "Euclidean (L2-normalised)"),
             ("zscore", "Euclidean (z-scored)")]
    fig, axes = plt.subplots(len(reps), 3, figsize=(14, 3.8 * len(reps)), squeeze=False)
    for i, rep in enumerate(reps):
        d = rep_data[rep]
        for j, (key, xl) in enumerate(names):
            ax = axes[i, j]
            ax.hexbin(d["E"][key], d["T"], gridsize=60, cmap=HEX_CMAP, bins="log", mincnt=1)
            ax.set_xlabel(xl, fontsize=8)
            ax.set_ylabel(f"{rep}\nTanimoto distance" if j == 0 else "Tanimoto distance", fontsize=9)
            ax.set_title(f"Kendall tau = {d['tau'][key]:.3f}", fontsize=9)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def fig_kendall_heatmap(kendall_df, path):
    """Heat map of Kendall tau: representation x Euclidean feature space."""
    if kendall_df.empty:
        return
    cols = ["tau_original", "tau_l2", "tau_zscore"]
    mat = kendall_df[cols].values
    fig, ax = plt.subplots(figsize=(5.2, 0.9 * len(kendall_df) + 1.6))
    im = ax.imshow(mat, cmap=HEX_CMAP, vmin=min(0.0, np.nanmin(mat)), vmax=1.0, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Original", "L2-normalised", "z-scored"], fontsize=9)
    ax.set_yticks(range(len(kendall_df)))
    ax.set_yticklabels(kendall_df["representation"], fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if mat[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Kendall tau (Euclidean vs Tanimoto distance)")
    ax.set_title("Kendall tau before / after L2-normalisation", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def fig_protocols_curves(rep_curves, path, title):
    reps = list(rep_curves)
    if not reps:
        return
    fig, axes = plt.subplots(len(reps), 4, figsize=(16, 3.6 * len(reps)), squeeze=False)
    titles = ["LCMC(k)", "Q_NN(k)", "Q_NN@k (= P_NN@k)", "Trustworthiness"]
    for i, rep in enumerate(reps):
        for name, res in rep_curves[rep].items():
            kv = np.arange(1, len(res["_qnn"]) + 1)
            axes[i, 0].plot(kv, res["_lcmc"], label=name, linewidth=1.2)
            axes[i, 1].plot(kv, res["_qnn"], label=name, linewidth=1.2)
            axes[i, 2].plot(KS, [res.get(f"QNN@{k}", np.nan) for k in KS], "-o", markersize=3, label=name)
            axes[i, 3].plot(KS, [res.get(f"T@{k}", np.nan) for k in KS], "-o", markersize=3, label=name)
        axes[i, 0].set_xscale("log")
        axes[i, 1].set_xscale("log")
        axes[i, 0].set_ylabel(rep, fontsize=11, fontweight="bold")
        if i == 0:
            for j, t in enumerate(titles):
                axes[i, j].set_title(t)
            axes[i, 0].legend(fontsize=5, loc="best")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def fig_protocols_ranked(protocols_df, path):
    """Ranked bars of the protocol comparison (Q_NN@k and AUC of R_NX)."""
    if protocols_df.empty:
        return
    reps = list(protocols_df["representation"].unique())
    metrics = [(f"QNN@{K_MAIN}", f"Q_NN@{K_MAIN} (= P_NN@{K_MAIN})"), ("AUC_RNX_logK", "AUC of R_NX (log k)")]
    fig, axes = plt.subplots(len(reps), 2, figsize=(11, 3.6 * len(reps)), squeeze=False)
    for i, rep in enumerate(reps):
        sub = protocols_df[protocols_df["representation"] == rep]
        for j, (col, lab) in enumerate(metrics):
            s = sub.sort_values(col, ascending=True)
            ax = axes[i, j]
            ax.barh(s["protocol"], s[col], color="tab:blue", alpha=0.85)
            ax.set_xlabel(lab, fontsize=9)
            ax.tick_params(labelsize=7)
            _clean(ax)
            if j == 0:
                ax.set_title(rep, fontsize=10, fontweight="bold", loc="left")
    fig.suptitle("Geometric pre-processing protocols (ranked)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def fig_metrics_bars(summary_df, path, space):
    """Bar plots (mean +/- SD over seeds) of Q_NN(=P_NN), LCMC, T, C, AUC_RNX, Qlocal, Qglobal."""
    if summary_df is None or summary_df.empty:
        return
    metrics = [f"QNN@{K_MAIN}", f"LCMC@{K_MAIN}", f"T@{K_MAIN}", f"C@{K_MAIN}",
               "AUC_RNX_logK", "Qlocal", "Qglobal", "LCMC_local_mean", "LCMC_global_mean"]
    labels = {f"QNN@{K_MAIN}": f"Q_NN@{K_MAIN} (= P_NN@{K_MAIN})", f"LCMC@{K_MAIN}": f"LCMC@{K_MAIN}",
              f"T@{K_MAIN}": f"Trustworthiness@{K_MAIN}", f"C@{K_MAIN}": f"Continuity@{K_MAIN}",
              "AUC_RNX_logK": "AUC R_NX (log k)", "Qlocal": "Qlocal (Orlov)", "Qglobal": "Qglobal (Orlov)", "LCMC_local_mean": "LCMC local mean", "LCMC_global_mean": "LCMC global mean"}
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    axes = axes.ravel()
    reps = list(summary_df["representation"].unique())
    methods = [m for m in METHODS if m in set(summary_df["method"])]
    x = np.arange(len(methods))
    width = 0.8 / max(len(reps), 1)
    for ax, metric in zip(axes, metrics):
        for i, rep in enumerate(reps):
            sub = summary_df[summary_df["representation"] == rep].set_index("method")
            mu = [sub.loc[m, f"{metric}_mean"] if m in sub.index else np.nan for m in methods]
            sd = [sub.loc[m, f"{metric}_sd"] if m in sub.index else np.nan for m in methods]
            ax.bar(x + (i - (len(reps) - 1) / 2) * width, mu, width, yerr=np.nan_to_num(sd),
                   label=rep, alpha=0.85, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in methods], rotation=15)
        ax.set_title(labels[metric], fontweight="bold", fontsize=10)
        _clean(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Neighbourhood-preservation metrics ({space} space; mean +/- SD over seeds)",
                 fontweight="bold")
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def fig_group_pnn(group_df, path, title):
    """Mean per-molecule P_NN per group and method with bootstrap 95% CI."""
    if group_df.empty:
        return
    reps = list(group_df["representation"].unique())
    methods = [m for m in METHODS if m in set(group_df["method"])]
    groups = [g for g in GROUPS if g in set(group_df["group"])]
    fig, axes = plt.subplots(1, len(reps), figsize=(5.2 * len(reps), 4.2), squeeze=False)
    x = np.arange(len(groups))
    width = 0.8 / max(len(methods), 1)
    for i, rep in enumerate(reps):
        ax = axes[0, i]
        for j, m in enumerate(methods):
            sub = group_df[(group_df["representation"] == rep) & (group_df["method"] == m)].set_index("group")
            mu = np.array([sub.loc[g, "mean_PNN"] if g in sub.index else np.nan for g in groups])
            lo = np.array([sub.loc[g, "ci95_lo"] if g in sub.index else np.nan for g in groups])
            hi = np.array([sub.loc[g, "ci95_hi"] if g in sub.index else np.nan for g in groups])
            ax.bar(x + (j - (len(methods) - 1) / 2) * width, mu, width,
                   yerr=[np.nan_to_num(mu - lo), np.nan_to_num(hi - mu)],
                   color=METHOD_COLOR.get(m), label=m.upper(), alpha=0.85, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=20, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(rep, fontweight="bold")
        _clean(ax)
        if i == 0:
            ax.set_ylabel(f"Mean P_NN@{K_MAIN} (95% bootstrap CI)")
            ax.legend(frameon=False, fontsize=7)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

def _versions():
    from importlib import metadata
    out = {"python": sys.version.split()[0]}
    for pkg in ["rdkit", "numpy", "scipy", "pandas", "scikit-learn", "umap-learn",
                "openTSNE", "ugtm", "matplotlib"]:
        try:
            out[pkg] = metadata.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def main():
    global _SCRATCH, _MEMORY_LOG
    try:
        with tempfile.TemporaryDirectory(prefix="step3-matrices-") as scratch:
            _SCRATCH = scratch
            try:
                run()
            finally:
                for arr in list(_ACTIVE_MAPS.values()):
                    release_matrix(arr)
    finally:
        _SCRATCH = _MEMORY_LOG = None


def run():
    global K_MAIN, KS, N_JOBS, TIE_SEED, _SCRATCH, _MEMORY_LOG

    ap = argparse.ArgumentParser(description="STAGE 3 - Dimensionality reduction and neighbourhood preservation")
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parent),
                    help="Directory containing results - step1 and its saved registry.")
    ap.add_argument("--out", default=str(result_root("3")))
    ap.add_argument("--reps", default="ecfp4,rdkit_fp,maccs,morgan_count")
    ap.add_argument("--ref-metric", choices=["tanimoto", "euclidean"], default="tanimoto")
    ap.add_argument("--space", choices=["std", "norm", "both"], default="both",
                    help="Input space for the embeddings: z-scored (std), L2-normalised (norm) or both. "
                         "Default both.")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--grid-n", type=int, default=2000)
    ap.add_argument("--refit-top", type=int, default=3,
                    help="Top-N grid configurations re-fitted on the full collection.")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, nargs=3, default=list(SEEDS),
                    metavar=("SEED1", "SEED2", "SEED3"),
                    help="Three distinct seeds shared by all methods; the first is used for grid search and primary plots.")
    ap.add_argument("--n-jobs", type=int, default=1, help="Threads for t-SNE (1 = reproducible).")
    ap.add_argument("--skip-methods", default="")
    ap.add_argument("--tau-pairs", type=int, default=200000)
    ap.add_argument("--count-tanimoto-max", type=int, default=8)
    ap.add_argument("--allow-count-mismatch", action="store_true",
                    help="Continue despite differences from the Step 1 report after loading; use only for diagnosis.")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()
    if len(set(args.seeds)) != 3 or any(not 0 <= v < 2**32 for v in args.seeds):
        ap.error("--seeds requires three distinct integers in [0, 2**32 - 1].")
    TIE_SEED = args.seeds[0]

    for name, lo in [("k", 1), ("grid_n", 3), ("tau_pairs", 1), ("count_tanimoto_max", 1),
                     ("refit_top", 1), ("n_boot", 10)]:
        if getattr(args, name) < lo:
            ap.error(f"--{name.replace('_', '-')} must be >= {lo}")

    args.skip_methods = [m.strip() for m in args.skip_methods.split(",") if m.strip()]
    if set(args.skip_methods) - set(METHODS):
        ap.error(f"Unknown methods in --skip-methods: {set(args.skip_methods) - set(METHODS)}")
    representations = [r.strip() for r in args.reps.split(",") if r.strip()]
    if not representations or set(representations) - set(ALL_REPS):
        ap.error(f"--reps must be a non-empty subset of {ALL_REPS}")

    missing = [m for m in METHODS if m not in args.skip_methods and not available(m)]
    if missing or ("tsne" not in args.skip_methods and not HAS_OPENTSNE):
        ap.error(f"Missing required DR dependencies: {missing}; openTSNE required for full grid.")
    log("[preflight] Required DR imports available; no R dependency.")
    if args.preflight_only: return
    K_MAIN = args.k
    KS = tuple(sorted(set(KS_DEFAULT) | {args.k}))
    N_JOBS = args.n_jobs

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for category in range(1, 11):
        result_dir(out, category)
    _MEMORY_LOG = result_dir(out, 10) / "memory_usage.csv"
    _MEMORY_LOG.write_text("stage,unix_time,rss_bytes,rss_mib\n", encoding="utf-8")
    memory_report("start")
    data_dir = Path(args.data_dir)

    # ---------------- curation ----------------
    df, report, curation_info, removed_molecules = load_sets(data_dir)
    # Capture Step 1 counts before updating the local QC report.
    expected = {str(name): int(count) for name, count in zip(report["set"], report["n_final"])}
    removed_molecules.to_csv(result_dir(out, 1) / "curation_removed_molecules.csv", index=False)

    log("\n== Fingerprint calculation ==")
    features = featurize(df["smiles"].tolist())

    invalid = np.zeros(len(df), dtype=bool)
    for r in ALL_REPS:                      # same filter irrespective of --reps
        invalid |= features[r].sum(axis=1) == 0
    if invalid.any():
        log(f"[warning] {int(invalid.sum())} molecules have an all-zero fingerprint "
            "in at least one representation. Retaining them to match Step 1; "
            "see n_zero_fingerprint for QC.")
        for set_name in report["set"]:
            report.loc[report["set"] == set_name, "n_zero_fingerprint"] = int(
                ((df["set"] == set_name) & invalid).sum())
    report["n_final"] = [int((df["set"] == s).sum()) for s in report["set"]]
    if len(df) < 3:
        sys.exit("[ERROR] Fewer than three valid molecules remain.")

    log("\n== Curation report ==")
    log(report.to_string(index=False))
    report.to_csv(result_dir(out, 1) / "dataset_curation_report.csv", index=False)
    observed = {str(name): int(count) for name, count in df.groupby("set").size().items()}
    discrepancies = {name: {"expected": expected.get(name), "observed": observed.get(name)}
                     for name in sorted(set(expected) | set(observed))
                     if expected.get(name) != observed.get(name)}
    with open(result_dir(out, 1) / "curation_validation.json", "w", encoding="utf-8") as fh:
        json.dump({"expected": expected, "observed": observed, "discrepancies": discrepancies,
                   "expected_source": str(result_root("1", data_dir) / '02 - curation audit' / 'dedup_log.csv'),
                   "dedup_key": "full (Step 1 registry)", "neutralize": True,
                   "priority": "only DrugCentral vs literature+approved+chembl"}, fh, indent=2)
    if discrepancies:
        log("[CURATION MISMATCH] " + json.dumps(discrepancies))
        log("Inspect the CSV reports under 01 - dataset/. ")
        if not args.allow_count_mismatch:
            sys.exit("[ERROR] Curation does not reproduce the Step 1 report counts; "
                     "analysis stopped to avoid inconsistent Stage 3 results. "
                     "Use --allow-count-mismatch ONLY for exploratory diagnosis.")
    df.to_csv(result_dir(out, 1) / "dataset_clean.csv", index=False)
    df["group"].value_counts().rename_axis("group").reset_index(name="n").to_csv(
        result_dir(out, 1) / "group_counts.csv", index=False)

    # count fingerprints: identical clipped vectors for Euclidean and Tanimoto
    qc_rows = []
    for r in ALL_REPS:
        frac_clipped = np.nan
        if not REP_BINARY[r]:
            features[r], frac_clipped = clip_counts(features[r], args.count_tanimoto_max)
        coll = fingerprint_collisions(features[r])
        qc_rows.append({"representation": r, "n_molecules": len(df),
                        "n_in_identical_fingerprint_groups": coll,
                        "fraction_counts_clipped": frac_clipped})
    pd.DataFrame(qc_rows).to_csv(result_dir(out, 2) / "fingerprint_qc.csv", index=False)

    groups = df["group"].values
    n = len(df)

    # shared across representations: Kendall pairs and the grid-search subsample
    I, J = sample_unique_pairs(n, args.tau_pairs, np.random.RandomState(args.seeds[0]))
    np.savez_compressed(result_dir(out, 3) / f"kendall_pairs_seed{args.seeds[0]}.npz",i=I,j=J)
    grid_idx = stratified_indices(groups, args.grid_n, args.seeds[0])

    spaces = ["std", "norm"] if args.space == "both" else [args.space]

    signature_parts = (
        json.dumps({k:v for k,v in vars(args).items() if k not in ("preflight_only",)}, sort_keys=True).encode(),
        pd.util.hash_pandas_object(df, index=True).values.tobytes(),
        json.dumps(_versions(), sort_keys=True, default=str).encode())
    checkpoint_keys = set()
    checkpoint_key = None
    for source in source_variants(Path(__file__)):
        signature = hashlib.sha256(source)
        for part in signature_parts:
            signature.update(part)
        if checkpoint_key is None:
            checkpoint_key = signature.hexdigest()
        checkpoint_keys.add(signature.hexdigest())
    def checkpoint(path, compute):
        if path.exists():
            with path.open("rb") as f: saved = pickle.load(f)
            if saved[0] in checkpoint_keys:
                log(f"[resume] {path}")
                return saved[1]
            raise ValueError(f'Incompatible checkpoint; preserved without recomputation: {path}. Use a separate output directory for changed inputs/settings.')
        value = compute()
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f: pickle.dump((checkpoint_key,value),f,protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)
        return value

    all_kendall, all_protocols, tie_rows = [], [], []
    plot_kendall, plot_protocols = {}, {}
    bench = {sp: {} for sp in spaces}
    all_runs, all_groups, all_tests = [], [], []

    for rep in representations:
        X = features[rep]
        protocol_dir = result_dir(out, 4, rep)
        checkpoint_dir = result_dir(out, 10, "checkpoints", rep)
        log(f"\n{'=' * 70}\nREPRESENTATION: {rep}; n={len(X)}; dimensions={X.shape[1]}\n{'=' * 70}")

        X_norm = l2norm(X)
        X_std = Std().fit(X).transform(X)

        t0 = time.time()
        if args.ref_metric == "tanimoto":
            D_ref = tanimoto_dist(X, binary=REP_BINARY[rep], cmax=args.count_tanimoto_max)
        else:
            D_ref = euclid32(X_std)
        reference = Ref(D_ref, keep_D=True)
        log(f"[reference/{rep}] ranks created in {time.time() - t0:.1f} s")
        tie_rows.append({"representation": rep, "ref_metric": args.ref_metric, "k": args.k,
                         "fraction_ties_at_kth_neighbour": tie_report(D_ref, args.k)})

        krow, kplot = stage_kendall(rep, X, X_norm, X_std, I, J)
        all_kendall.append(krow)
        sensitivity=[]
        for seed in args.seeds:
            ii,jj=sample_unique_pairs(n,args.tau_pairs,np.random.RandomState(seed))
            rr,_=stage_kendall(rep,X,X_norm,X_std,ii,jj);rr['seed']=seed;sensitivity.append(rr)
        pd.DataFrame(sensitivity).to_csv(result_dir(out, 3, rep) / 'kendall_seed_sensitivity.csv',index=False)
        pd.DataFrame([dict(row_index=i,dimensions=len(v),active=int(np.count_nonzero(v)),sha256=hashlib.sha256(v.astype('<f4').tobytes()).hexdigest()) for i,v in enumerate(X)]).to_csv(result_dir(out, 2, rep) / 'fingerprint_checksums.csv',index=False)
        plot_kendall[rep] = kplot

        if args.ref_metric == "tanimoto":
            tan_ref = reference
        else:
            tan_ref = Ref(tanimoto_dist(X, binary=REP_BINARY[rep], cmax=args.count_tanimoto_max),
                          keep_D=True)
        pdf, pcurves = checkpoint(checkpoint_dir / "protocols_checkpoint.pkl", lambda: stage_protocols(rep, X, tan_ref, protocol_dir, args))
        all_protocols.append(pdf)
        plot_protocols[rep] = pcurves
        if tan_ref is not reference:
            tan_ref.close()
            del tan_ref

        for sp in spaces:
            sp_dir = result_dir(out, 5, rep, sp)
            sp_checkpoint = result_dir(out, 10, "checkpoints", rep, sp)
            Xs = X_std if sp == "std" else X_norm
            marker = sp_checkpoint / "grid_signature.txt"
            if marker.exists():
                if marker.read_text() not in checkpoint_keys:
                    raise ValueError(f'Incompatible grid checkpoint; all files preserved: {marker}')
            elif any(sp_dir.glob("grid_*.csv")):
                raise ValueError(f'Existing grid results have no signature; all files preserved: {sp_dir}')
            else:
                marker.write_text(checkpoint_key)
            res = checkpoint(sp_checkpoint / "benchmark_checkpoint.pkl", lambda: stage_benchmark(rep, sp, Xs, reference, df, out, args, grid_idx))
            bench[sp][rep] = res
            all_runs.append(res["runs"])
            all_groups.append(res["group"])
            all_tests.append(res["tests"])

        reference.close()
        del reference, D_ref, X_norm, X_std
        memory_report(f"completed {rep}")

    # ---------------- tables ----------------
    pd.DataFrame(tie_rows).to_csv(result_dir(out, 3) / "reference_ties.csv", index=False)
    kendall_df = pd.DataFrame(all_kendall)
    kendall_df.to_csv(result_dir(out, 3) / "kendall_tau_summary.csv", index=False)
    if all_protocols:
        prot_df = pd.concat(all_protocols, ignore_index=True)
        prot_df.to_csv(result_dir(out, 4) / "protocols_summary.csv", index=False)
    else:
        prot_df = pd.DataFrame()

    runs = pd.concat(all_runs, ignore_index=True) if all_runs else pd.DataFrame()
    summary = pd.DataFrame()
    if not runs.empty:
        runs.to_csv(result_dir(out, 7) / "benchmark_runs_all.csv", index=False)
        num = [c for c in runs.columns if c not in ("seed",) and pd.api.types.is_numeric_dtype(runs[c])]
        g = runs.groupby(["representation", "space", "method"])[num]
        summary = pd.concat([g.mean().add_suffix("_mean"), g.std(ddof=1).add_suffix("_sd")],
                            axis=1).reset_index()
        summary.to_csv(result_dir(out, 7) / "benchmark_summary_mean_sd.csv", index=False)
    if all_groups:
        pd.concat(all_groups, ignore_index=True).to_csv(result_dir(out, 8) / "group_pnn_summary_all.csv", index=False)
        pd.concat(all_tests, ignore_index=True).to_csv(result_dir(out, 8) / "group_pnn_tests_all.csv", index=False)

    # ---------------- figures ----------------
    log("\n== Generating STAGE 3 figures ==")
    fig_kendall_hex(plot_kendall, fig_dir(out, "kendall") / "fig_kendall_hexbin.png",
                    "Kendall correlation: Euclidean vs Tanimoto distances")
    fig_kendall_heatmap(kendall_df, fig_dir(out, "kendall") / "fig_kendall_heatmap.png")
    fig_protocols_curves(plot_protocols, fig_dir(out, "protocols") / "fig_protocols_curves.png",
                         "Geometric pre-processing protocols")
    fig_protocols_ranked(prot_df, fig_dir(out, "protocols") / "fig_protocols_ranked.png")

    for sp in spaces:
        b = bench[sp]
        if not b:
            continue
        d = fig_dir(out, "benchmark", sp)
        coords = {r: b[r]["coords"] for r in b}
        pnn = {r: b[r]["pnn"] for r in b}
        fig_maps_multi(coords, groups, {r: b[r]["best"] for r in b}, d / "fig_maps_by_set.png",
                       f"Two-dimensional embeddings ({sp} space)")
        fig_maps_pnn(coords, pnn, d / "fig_maps_by_pnn.png",
                     f"Embeddings coloured by per-molecule P_NN@{K_MAIN} ({sp} space)")
        fig_pnn_hex_multi(coords, pnn, d / "fig_pnn_hexbin.png",
                          f"Per-point neighbourhood preservation ({sp} space)")
        fig_curves_multi({r: b[r]["results"] for r in b}, d / "fig_curves.png",
                         f"Neighbourhood-preservation curves ({sp} space)")
        if not summary.empty:
            fig_metrics_bars(summary[summary["space"] == sp], d / "fig_metrics_bars.png", sp)
        gdf = pd.concat([b[r]["group"] for r in b], ignore_index=True)
        fig_group_pnn(gdf, d / "fig_group_pnn.png", f"P_NN@{K_MAIN} by group ({sp} space)")

    # ---------------- figure manifest and validation ----------------
    figure_files = sorted(result_dir(out, 9, "png").rglob("*.png"))
    pd.DataFrame([{"figure": str(p.relative_to(out)),
                   "pdf": str(publication_pdf_path(p).relative_to(out)),
                   "png_bytes": p.stat().st_size,
                   "pdf_exists": publication_pdf_path(p).is_file()}
                  for p in figure_files],
                 columns=["figure", "pdf", "png_bytes", "pdf_exists"]).to_csv(
                     result_dir(out, 10) / "figures_manifest.csv", index=False)
    if not figure_files:
        raise RuntimeError("No figures generated; inspect preceding errors and dependencies.")
    log(f"[figures] {len(figure_files)} PNG figures and corresponding PDFs saved under "
        f"{result_dir(out, 9).resolve()}")

    # ---------------- run configuration ----------------
    cfg = {"args": {k: v for k, v in vars(args).items()},
           "n_total": int(n), "group_counts": {g: int((groups == g).sum()) for g in np.unique(groups)},
           "tsne_backend": tsne_backend(), "versions": _versions(), "tie_seed": TIE_SEED,
           "ks": list(KS), "curation": curation_info,
           "matrix_storage": {"distance_dtype": "float32 (unchanged)", "block_size": DISTANCE_BLOCK_SIZE, "memmap_min_bytes": MATRIX_MEMMAP_MIN_BYTES},
           "experimental_seeds": args.seeds, "grid_search_seed": args.seeds[0],
           "primary_projection_seed": args.seeds[0],
           "notes": "Q_NN@k equals mean per-molecule P_NN@k. LCMC_local_mean/LCMC_global_mean are "
                    "arithmetic means of LCMC before/after kmax (explicit convention). "
                    "Reported full-data performance is in-sample and is used in "
                    "hyperparameter selection; it is not unbiased generalization. "
                    "Scagnostics omitted; group tests exploratory."}
    with open(result_dir(out, 10) / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, default=str)

    log(f"\nCompleted. STAGE 3 results: {out.resolve()}")


if __name__ == "__main__":
    main()
