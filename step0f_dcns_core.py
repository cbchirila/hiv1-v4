
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
novelty_unified.py
==================
ONE script, ALL analyses run on ALL groups:

    AIM  and  CM   (Literature)      Approved (HIV)      ChEMBL (HIV)      DrugCentral

Every group is a QUERY and gets its own REFERENCE (see REF_POLICY below):
the reference of a set = the other sets, EXCEPT that ChEMBL and DrugCentral are
never used as pooled reference for each other. Direct pairwise novelty includes both directions.

Stages
------
0. Overlap report, then CRITICAL FILTER: keep ALL Literature; remove from
   Approved/ChEMBL/DrugCentral any InChIKey that also appears in Literature.
1. Pairwise novelty, every ordered pair of {Literature, Approved, ChEMBL, DrugCentral}
   excluding only self-set comparisons
2. DCNS for all 5 groups (+ ablation, pairwise tests with Holm correction)
3. Rare scaffolds for all 5 groups: enrichment, Fisher/permutation, RSSDS,
   properties, example scaffolds
4. Scaffold hierarchy + prospective OOD (IsolationForest, LOF) for all 5 groups
5. Rare-scaffold similarity network + Louvain communities (all groups)
6. DCMN multi-level density (molecule / scaffold / ring system), all groups

IMPORTANT NOTE ON COMPARABILITY
-------------------------------
AIM vs CM is the cleanest comparison (identical reference).  Between other
groups the references differ (by design, to avoid ChEMBL<->DrugCentral), so those
comparisons are indicative; edit REF_POLICY if you want a different design.

Usage
-----
  python novelty_unified.py --data-dir . --out "results - step5.0"
  python novelty_unified.py --skip network dcmn
  python novelty_unified.py --no-mcs            # faster RSSDS
"""

from __future__ import annotations
from step0d_result_layout import result_file
from step0c_pipeline_config import DEFAULT_SEED

import argparse
import traceback
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (AllChem, Crippen, Descriptors, Draw, Lipinski,
                        rdFMCS, rdMolDescriptors)
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

try:
    from rdkit.Chem import rdFingerprintGenerator
    _MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
except Exception:  # very old RDKit
    _MORGAN = None

try:
    import networkx as nx
    from networkx.algorithms import community as nx_comm
    HAS_NX = True
except ImportError:
    HAS_NX = False

# =============================================================================
# CONFIG
# =============================================================================
PALETTE = {
    "AIM": "#984ea3", "CM": "#de2d26", "literature": "#6a3d9a",
    "approved": "#3182bd", "chembl": "#74c476", "DrugCentral": "#fdae6b",
}
GROUP_ORDER = ["AIM", "CM", "approved", "chembl", "DrugCentral"]
GROUP_SET = {"AIM": "literature", "CM": "literature", "approved": "approved",
             "chembl": "chembl", "DrugCentral": "DrugCentral"}
SET_ORDER = ["literature", "approved", "chembl", "DrugCentral"]
SET_LABEL = {"literature": "Literature", "approved": "Approved",
             "chembl": "ChEMBL", "DrugCentral": "DrugCentral"}

# Reference used for each QUERY set (ChEMBL and DrugCentral never see each other).
REF_POLICY = {
    "literature": ["approved", "chembl", "DrugCentral"],
    "approved":   ["literature", "chembl", "DrugCentral"],
    "chembl":     ["literature", "approved"],
    "DrugCentral":     ["literature", "approved"],
}
FORBIDDEN = {frozenset(("chembl", "DrugCentral"))}

CALIBRATION_N = 800
K_NN = 10
RARITY_THRESHOLDS = [1, 2, 3, 5]
N_PERM = 500
RANDOM_STATE = DEFAULT_SEED
DCMN_WEIGHTS = (0.40, 0.35, 0.25)
STAGES = ["pairwise", "dcns", "rare", "hier_ood", "network", "dcmn"]


def log(msg=""):
    print(msg, flush=True)


def banner(title):
    log("\n" + "=" * 70)
    log(title)
    log("=" * 70)


def savefig(fig, path_no_ext, pdf=False):
    fig.savefig(f"{path_no_ext}.png", dpi=300, bbox_inches="tight")
    if pdf:
        fig.savefig(f"{path_no_ext}.pdf", bbox_inches="tight")
    plt.close(fig)
    log(f"  [ok] {Path(path_no_ext).name}.png")


def nz(x):
    try:
        x = float(x)
    except Exception:
        return None
    return None if np.isnan(x) else x


def mwu(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) > 5 and len(b) > 5:
        return float(stats.mannwhitneyu(a, b, alternative="two-sided")[1])
    return float("nan")


def is_forbidden(a, b):
    return frozenset((str(a).lower(), str(b).lower())) in FORBIDDEN


def holm(pvals):
    p = np.asarray(pvals, float)
    adj = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]
    m = len(order)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def pair_tests(vals: dict):
    """Mann-Whitney between all group pairs (ChEMBL-DrugCentral skipped) + Holm."""
    rows = []
    names = list(vals)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if is_forbidden(a, b):
                continue
            rows.append({"group_a": a, "group_b": b,
                         "n_a": len(vals[a]), "n_b": len(vals[b]),
                         "median_a": float(np.nanmedian(vals[a])) if len(vals[a]) else np.nan,
                         "median_b": float(np.nanmedian(vals[b])) if len(vals[b]) else np.nan,
                         "p_MWU": mwu(vals[a], vals[b])})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = holm(t["p_MWU"].values)
    return t


def present_sets(df):
    return [s for s in SET_ORDER if (df["set"] == s).any()]


def present_groups(df):
    return [g for g in GROUP_ORDER if (df["group"] == g).any()]


def ref_for_set(df, sname):
    return df[df["set"].isin(REF_POLICY[sname])]


def ref_desc(sname):
    return "+".join(SET_LABEL[s] for s in REF_POLICY[sname])


# =============================================================================
# DATA LOADING
# =============================================================================






def overlap_report(df, out):
    """Overlap of every unordered pair of sets."""
    log("\n--- Overlap (InChIKey) BEFORE filtering ---")
    keys = {s: set(df.loc[df["set"] == s, "inchikey"]) for s in SET_ORDER}
    rows = []
    for i, a in enumerate(SET_ORDER):
        for b in SET_ORDER[i + 1:]:
            inter = len(keys[a] & keys[b])
            log(f"  {SET_LABEL[a]} ∩ {SET_LABEL[b]}: {inter}")
            rows.append({"set_a": SET_LABEL[a], "set_b": SET_LABEL[b], "shared": inter})
    pd.DataFrame(rows).to_csv(result_file(out, '00 - dataset', "overlap_before_filtering.csv"), index=False)


# =============================================================================
# CHEMISTRY HELPERS (cached)
# =============================================================================
@lru_cache(maxsize=None)
def get_murcko(smi: str, generic: bool = False) -> str:
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None:
        return ""
    try:
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        if generic:
            sc = MurckoScaffold.MakeScaffoldGeneric(sc)
        return Chem.MolToSmiles(sc) if sc is not None else ""
    except Exception:
        return ""


@lru_cache(maxsize=None)
def ecfp4(smi: str):
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    if _MORGAN is not None:
        return _MORGAN.GetFingerprint(mol)
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def valid_fps(smiles, keys=None):
    fps, ks, idx = [], [], []
    for i, s in enumerate(smiles):
        fp = ecfp4(s)
        if fp is not None:
            fps.append(fp)
            idx.append(i)
            ks.append(keys[i] if keys is not None else None)
    return fps, np.array(ks, dtype=object), np.array(idx)


def fp_to_numpy(fp):
    arr = np.zeros(fp.GetNumBits(), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


@lru_cache(maxsize=None)
def get_ring_systems(smi):
    """Fused ring systems (rings sharing atoms are merged) as SMILES."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return tuple()
    try:
        systems = []
        for ring in mol.GetRingInfo().AtomRings():
            r = set(ring)
            for s in [s for s in systems if s & r]:
                r |= s
                systems.remove(s)
            systems.append(r)
        out = set()
        for atoms in systems:
            bonds = [b.GetIdx() for b in mol.GetBonds()
                     if b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in atoms]
            s_r = Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms),
                                           bondsToUse=bonds, canonical=True)
            if s_r:
                out.add(s_r)
        return tuple(sorted(out))
    except Exception:
        return tuple()


def mol_props(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return {
        "MW": Descriptors.MolWt(mol), "logP": Crippen.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol), "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol), "RotB": Lipinski.NumRotatableBonds(mol),
        "fsp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "BertzCT": Descriptors.BertzCT(mol),
        "nRings": rdMolDescriptors.CalcNumRings(mol),
        "nAroRings": rdMolDescriptors.CalcNumAromaticRings(mol),
    }


@lru_cache(maxsize=None)
def complexity_score(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return 0.0
    return (0.5 * np.log1p(Descriptors.BertzCT(mol))
            + 0.3 * (1 - rdMolDescriptors.CalcFractionCSP3(mol))
            + 0.2 * rdMolDescriptors.CalcNumRings(mol))


# =============================================================================
# CORE: nearest neighbour / density / DCNS
# =============================================================================
def nn_and_density(q_fps, q_keys, r_fps, r_keys, k=10):
    """
    S_NN (max Tanimoto) and local_sim (mean of top-k Tanimoto) of every query vs
    the reference. Reference entries with the SAME InChIKey as the query are excluded.
    """
    n = len(q_fps)
    nn = np.zeros(n)
    loc = np.zeros(n)
    if not r_fps or n == 0:
        return nn, loc
    r_keys = np.asarray(r_keys, dtype=object)
    for i, (fp, key) in enumerate(zip(q_fps, q_keys)):
        if fp is None:
            continue
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, r_fps), dtype=np.float64)
        sims = sims[r_keys != key]
        if sims.size == 0:
            continue
        nn[i] = sims.max()
        kk = min(k, sims.size)
        loc[i] = np.sort(sims)[-kk:].mean()
    return nn, loc


def dcns_score(nn_sim, local_sim, baseline, scaffold_novel,
               w_nn=1/3, w_dens=1/3, w_scaf=1/3):
    nn_term = 1.0 - np.clip(nn_sim, 0, 1)
    base = np.maximum(np.asarray(baseline, dtype=float), 1e-6)
    dens_term = np.clip(1.0 - np.asarray(local_sim) / base, 0, 1)
    scaf_term = np.asarray(scaffold_novel, dtype=float)
    return w_nn * nn_term + w_dens * dens_term + w_scaf * scaf_term


def pairwise_novelty(query_df, ref_df, query_name, ref_name, k=10):
    """S_NN, local density, scaffold novelty and DCNS of query vs reference."""
    ref_df = ref_df.drop_duplicates("inchikey").reset_index(drop=True)
    q_fps = [ecfp4(s) for s in query_df["smiles"]]
    q_keys = query_df["inchikey"].values
    r_fps, r_keys, _ = valid_fps(ref_df["smiles"].tolist(), ref_df["inchikey"].values)
    if not r_fps:
        return None
    nn_sim, loc_sim = nn_and_density(q_fps, q_keys, r_fps, r_keys, k)

    base_df = ref_df.iloc[np.random.default_rng(RANDOM_STATE).choice(len(ref_df), size=min(CALIBRATION_N, len(ref_df)), replace=False)]
    b_fps, b_keys, _ = valid_fps(base_df["smiles"].tolist(), base_df["inchikey"].values)
    _, loc_ref = nn_and_density(b_fps, b_keys, r_fps, r_keys, k)
    baseline = float(np.median(loc_ref)) if len(loc_ref) else 0.3

    q_scaf = [get_murcko(s) for s in query_df["smiles"]]
    r_scaf = {get_murcko(s) for s in ref_df["smiles"]} - {""}
    scaf_keys = {}
    for sm, key in zip(ref_df["smiles"], ref_df["inchikey"]):
        scaf_keys.setdefault(get_murcko(sm), set()).add(key)
    novel_scaf = np.array([bool(s) and not (scaf_keys.get(s,set()) - {key}) for s,key in zip(q_scaf,q_keys)])

    out = query_df.copy().reset_index(drop=True)
    out["query_set"] = query_name
    out["ref_set"] = ref_name
    out["scaffold"] = q_scaf
    out["S_NN"] = nn_sim
    out["local_sim"] = loc_sim
    out["scaffold_novel"] = novel_scaf.astype(int)
    out["DCNS"] = dcns_score(nn_sim, loc_sim, baseline, novel_scaf)
    out["baseline"] = baseline
    return out


def summarize_pair(res, label):
    if res is None or len(res) == 0:
        return []
    rows = []
    subsets = [("all", res)] + [(g, res[res["group"] == g]) for g in ("AIM", "CM")]
    for name, sub in subsets:
        if len(sub) == 0:
            continue
        rows.append({
            "query": label, "subset": name, "n": len(sub),
            "median_DCNS": float(sub["DCNS"].median()),
            "mean_DCNS": float(sub["DCNS"].mean()),
            "median_S_NN": float(sub["S_NN"].median()),
            "frac_novel_scaffold": float(sub["scaffold_novel"].mean()),
        })
    return rows


# =============================================================================
# STAGE 1 - PAIRWISE (all ordered pairs, excluding diagonal)
# =============================================================================
def stage_pairwise(df, out, k):
    banner("1. PAIRWISE NOVELTY (all ordered pairs, excluding diagonal)")
    od = out / "01 - pairwise novelty"
    od.mkdir(exist_ok=True)

    sets = {s: df[df["set"] == s] for s in present_sets(df)}
    names = list(sets)
    med = pd.DataFrame(np.nan, index=[SET_LABEL[s] for s in names],
                       columns=[SET_LABEL[s] for s in names])
    summaries, p_values, pair_res = [], {}, {}

    for qn in names:
        for rn in names:
            if qn == rn:
                continue
            qdf, rdf = sets[qn], sets[rn]
            ql, rl = SET_LABEL[qn], SET_LABEL[rn]
            log(f"\n  {ql} -> {rl}  (n_query={len(qdf)}, n_ref={len(rdf)})")
            res = pairwise_novelty(qdf, rdf, ql, rl, k=k)
            if res is None:
                continue
            tag = f"{ql}_vs_{rl}"
            res.to_csv(od / f"scores_{tag}.csv", index=False)
            pair_res[tag] = res
            med.loc[ql, rl] = float(res["DCNS"].median())
            rows = summarize_pair(res, tag)
            summaries.extend(rows)
            for r in rows:
                log(f"    {r['subset']:5s} n={r['n']:5d}  median_DCNS={r['median_DCNS']:.3f}  "
                    f"median_S_NN={r['median_S_NN']:.3f}  novel_scaf={r['frac_novel_scaffold']:.1%}")
            if qn == "literature":
                p = mwu(res.loc[res.group == "AIM", "DCNS"], res.loc[res.group == "CM", "DCNS"])
                p_values[f"p_MWU_AIMvsCM_Lit_to_{rl}"] = nz(p)
                log(f"    AIM vs CM (Mann-Whitney): p={p:.4g}")

    pd.DataFrame(summaries).to_csv(od / "pairwise_novelty_summary.csv", index=False)
    med.to_csv(od / "median_DCNS_matrix.csv")

    # Heatmap: rows = query, cols = reference
    fig, ax = plt.subplots(figsize=(6.2, 5))
    im = ax.imshow(np.ma.masked_invalid(med.values), cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(med.columns)))
    ax.set_xticklabels(med.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(med.index)))
    ax.set_yticklabels(med.index)
    for i in range(med.shape[0]):
        for j in range(med.shape[1]):
            v = med.values[i, j]
            ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center",
                    color="white" if (not np.isnan(v) and v < np.nanmean(med.values)) else "black")
    ax.set_xlabel("Reference")
    ax.set_ylabel("Query")
    ax.set_title("Median DCNS (query → reference)", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    savefig(fig, str(od / "fig_median_dcns_matrix"), pdf=True)

    # Histogram grid
    tags = list(pair_res)
    if tags:
        ncol = 4
        nrow = int(np.ceil(len(tags) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.0 * nrow), squeeze=False)
        for ax in axes.ravel():
            ax.set_visible(False)
        for ax, tag in zip(axes.ravel(), tags):
            ax.set_visible(True)
            res = pair_res[tag]
            if res["group"].isin(["AIM", "CM"]).any():
                for g in ("AIM", "CM"):
                    sub = res.loc[res["group"] == g, "DCNS"]
                    if len(sub):
                        ax.hist(sub, bins=12, alpha=0.65, color=PALETTE[g], label=g,
                                density=True, edgecolor="white")
                ax.legend(frameon=False, fontsize=7)
            else:
                g = res["group"].iloc[0]
                ax.hist(res["DCNS"], bins=15, alpha=0.75, color=PALETTE.get(g, "#555"),
                        density=True, edgecolor="white")
            ax.set_title(tag.replace("_vs_", " → "), fontsize=9, fontweight="bold")
            ax.set_xlabel("DCNS", fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Pairwise DCNS distributions", fontweight="bold")
        fig.tight_layout()
        savefig(fig, str(od / "fig_pairwise_dcns_grid"), pdf=True)
    return p_values


# =============================================================================
# STAGE 2 - DCNS for all groups
# =============================================================================
def stage_dcns(df, out, k):
    banner("2. DCNS - ALL GROUPS (each set vs its own reference)")
    od = out / "02 - DCNS"
    od.mkdir(exist_ok=True)

    parts = []
    for s in present_sets(df):
        ref = ref_for_set(df, s)
        q = df[df["set"] == s]
        if len(ref) == 0 or len(q) == 0:
            continue
        log(f"  {SET_LABEL[s]} (n={len(q)}) vs [{ref_desc(s)}] (n={len(ref)})")
        res = pairwise_novelty(q, ref, SET_LABEL[s], ref_desc(s), k=k)
        if res is not None:
            parts.append(res)
    if not parts:
        return {}
    allres = pd.concat(parts, ignore_index=True)
    allres.to_csv(od / "dcns_scores_all_groups.csv", index=False)
    groups = [g for g in GROUP_ORDER if (allres["group"] == g).any()]
    vals = {g: allres.loc[allres["group"] == g, "DCNS"].values for g in groups}

    for g in groups:
        log(f"  {g:9s} n={len(vals[g]):5d}  median DCNS={np.median(vals[g]):.3f}")
    tests = pair_tests(vals)
    tests.to_csv(od / "dcns_pairwise_tests.csv", index=False)
    p_aimcm = mwu(vals.get("AIM", []), vals.get("CM", []))
    log(f"  AIM vs CM (same reference): Mann-Whitney p={p_aimcm:.4g}")

    # Fisher on novel scaffolds AIM vs CM
    n_a = int((allres.group == "AIM").sum())
    n_c = int((allres.group == "CM").sum())
    nov_a = int(allres.loc[allres.group == "AIM", "scaffold_novel"].sum())
    nov_c = int(allres.loc[allres.group == "CM", "scaffold_novel"].sum())
    p_fish = np.nan
    if n_a and n_c:
        p_fish = stats.fisher_exact([[nov_a, n_a - nov_a], [nov_c, n_c - nov_c]])[1]
        log(f"  Novel scaffolds AIM={nov_a}/{n_a}  CM={nov_c}/{n_c}  Fisher p={p_fish:.4g}")

    # Ablation
    s_nn = allres["S_NN"].values
    loc = allres["local_sim"].values
    nov = allres["scaffold_novel"].values.astype(bool)
    base = allres["baseline"].values
    variants = {
        "full_DCNS": allres["DCNS"].values,
        "no_density": dcns_score(s_nn, loc, base, nov, 0.5, 0.0, 0.5),
        "no_scaffold": dcns_score(s_nn, loc, base, nov, 0.5, 0.5, 0.0),
        "only_NN": 1.0 - s_nn,
        "only_density": np.clip(1.0 - loc / np.maximum(base, 1e-6), 0, 1),
        "only_scaffold": nov.astype(float),
    }
    grp = allres["group"].values
    ab_rows = []
    for name, sc in variants.items():
        p_ac = mwu(sc[grp == "AIM"], sc[grp == "CM"])
        for g in groups:
            ab_rows.append({"variant": name, "group": g, "median": float(np.median(sc[grp == g])),
                            "p_AIM_vs_CM": p_ac})
    ab = pd.DataFrame(ab_rows)
    ab.to_csv(od / "dcns_ablation.csv", index=False)

    # Figures
    fig, ax = plt.subplots(figsize=(8, 5))
    for g in groups:
        ax.hist(vals[g], bins=15, alpha=0.5, color=PALETTE[g], label=f"{g} (n={len(vals[g])})",
                density=True, edgecolor="white")
    ax.set_xlabel("DCNS")
    ax.set_ylabel("Density")
    ax.set_title("DCNS: all groups (each vs its own reference)", fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, str(od / "fig_dcns_distributions"), pdf=True)

    comps = [(1 - s_nn, "1 - S_NN"),
             (np.clip(1 - loc / np.maximum(base, 1e-6), 0, 1), "Density deficit"),
             (nov.astype(float), "Scaffold novelty")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (v, title) in zip(axes, comps):
        for g in groups:
            ax.hist(v[grp == g], bins=10, alpha=0.5, color=PALETTE[g], label=g,
                    density=True, edgecolor="white")
        ax.set_title(title, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("DCNS components", fontweight="bold", y=1.02)
    fig.tight_layout()
    savefig(fig, str(od / "fig_dcns_components"))

    # Additional noutate comparison: original three quantities, AIM vs CM only.
    lit = allres[allres["group"].isin(["CM", "AIM"])]
    if not lit.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, (column, heading) in zip(axes, [
            ("S_NN", "S_NN (max Tanimoto)"),
            ("local_sim", "Local density (mean top-k similarity)"),
            ("DCNS", "DCNS")]):
            arrays = [lit.loc[lit["group"] == g, column].dropna().to_numpy()
                      for g in ("CM", "AIM")]
            nonempty = [a for a in arrays if len(a)]
            if nonempty:
                edges = np.histogram_bin_edges(np.concatenate(nonempty), bins=12)
                for g, a in zip(("CM", "AIM"), arrays):
                    if len(a):
                        ax.hist(a, bins=edges, density=True, alpha=0.60,
                                color=PALETTE[g], label=f"{g} (n={len(a)})")
            ax.set_title(heading, fontweight="bold")
            ax.set_ylabel("Probability density")
            ax.legend(frameon=False, fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Novelty-score components: CM vs AIM", fontweight="bold")
        fig.tight_layout()
        savefig(fig, str(od / "fig_dcns_components_CM_AIM"), pdf=True)


    piv = ab.pivot(index="variant", columns="group", values="median").loc[list(variants)]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(piv))
    w = 0.8 / len(groups)
    for i, g in enumerate(groups):
        ax.bar(x + (i - (len(groups) - 1) / 2) * w, piv[g], w, label=g,
               color=PALETTE[g], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(piv.index, rotation=25, ha="right")
    ax.set_ylabel("Median score")
    ax.set_title("Ablation of DCNS terms", fontweight="bold")
    ax.legend(frameon=False, ncol=len(groups), fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, str(od / "fig_dcns_ablation"))

    summ = {f"median_DCNS_{g}": nz(np.median(vals[g])) for g in groups}
    summ.update({f"n_{g}": len(vals[g]) for g in groups})
    summ.update({
        "p_MWU_DCNS_AIMvsCM": nz(p_aimcm),
        "frac_novel_scaf_AIM": nov_a / n_a if n_a else None,
        "frac_novel_scaf_CM": nov_c / n_c if n_c else None,
        "p_Fisher_novel_scaffold_AIMvsCM": nz(p_fish),
    })
    return summ


# =============================================================================
# STAGE 3 - RARE SCAFFOLDS + RSSDS (all groups)
# =============================================================================
def rare_stats(query_scafs, bg_counts, thresholds):
    total_bg = sum(bg_counts.values())
    rows = []
    for th in thresholds:
        n_rare = sum(1 for s in query_scafs if bg_counts.get(s, 0) <= th)
        frac = n_rare / len(query_scafs) if query_scafs else 0.0
        bg_rare = sum(c for c in bg_counts.values() if c <= th)
        bg_frac = bg_rare / total_bg if total_bg else 0.0
        rows.append({
            "threshold": th, "n_query": len(query_scafs), "n_rare_mols": n_rare,
            "fraction_rare": frac,
            "n_unique_rare": len({s for s in query_scafs if bg_counts.get(s, 0) <= th}),
            "bg_fraction": bg_frac,
            "enrichment": frac / bg_frac if bg_frac > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def fisher_and_perm(query_scafs, bg_counts, th, n_perm=500, seed=DEFAULT_SEED):
    if not query_scafs or not bg_counts:
        return np.nan, np.nan, np.nan
    q_rare = sum(1 for s in query_scafs if bg_counts.get(s, 0) <= th)
    q_not = len(query_scafs) - q_rare
    bg_rare = sum(c for c in bg_counts.values() if c <= th)
    bg_not = sum(bg_counts.values()) - bg_rare
    oddsr, p_f = stats.fisher_exact([[q_rare, q_not], [bg_rare, bg_not]], alternative="greater")
    rng = np.random.default_rng(seed)
    labels = np.array([1 if c <= th else 0 for c in bg_counts.values()])
    expanded = np.repeat(labels, np.array(list(bg_counts.values())))
    obs = q_rare / len(query_scafs)
    null = np.array([rng.choice(expanded, size=len(query_scafs), replace=True).mean()
                     for _ in range(n_perm)])
    return oddsr, p_f, (np.sum(null >= obs) + 1) / (n_perm + 1)


def max_mcs_sim(q_scaf, known_scafs, known_fps, topn=25, timeout=2):
    """Max similarity of a scaffold to the known scaffolds (identical SMILES skipped).
    Top-N by Tanimoto are shortlisted, then MCS atom fraction is computed (topn=0 -> Tanimoto)."""
    qfp = ecfp4(q_scaf)
    if qfp is None or not known_fps:
        return 0.0
    sims = np.asarray(DataStructs.BulkTanimotoSimilarity(qfp, known_fps))
    same = np.array([ks == q_scaf for ks in known_scafs])
    sims = np.where(same, -1.0, sims)
    if sims.max() < 0:
        return 0.0
    if topn <= 0:
        return float(sims.max())
    qmol = Chem.MolFromSmiles(q_scaf)
    best = 0.0
    for j in np.argsort(sims)[::-1][:topn]:
        if sims[j] < 0:
            break
        kmol = Chem.MolFromSmiles(known_scafs[j])
        if kmol is None:
            continue
        try:
            m = rdFMCS.FindMCS([qmol, kmol], timeout=timeout, matchValences=True,
                               ringMatchesRingOnly=True, completeRingsOnly=True)
            if m.numAtoms > 0:
                best = max(best, m.numAtoms / max(qmol.GetNumAtoms(), 1))
        except Exception:
            continue
    return best


def minmax_dict(d):
    if not d:
        return {}
    v = np.array(list(d.values()), float)
    r = v.max() - v.min()
    return {k: ((x - v.min()) / r if r > 0 else 0.0) for k, x in d.items()}


def stage_rare(df, out, th, use_mcs, mcs_topn, rssds_max):
    banner("3. RARE SCAFFOLDS + RSSDS - ALL GROUPS")
    od = out / "03 - rare scaffolds"
    od.mkdir(exist_ok=True)

    d = df.copy()
    d["scaffold"] = [get_murcko(s) for s in d["smiles"]]
    d = d[d["scaffold"] != ""].reset_index(drop=True)
    groups = present_groups(d)
    if not groups:
        return {}

    bg_by_set = {s: Counter(ref_for_set(d, s)["scaffold"]) for s in present_sets(d)}
    scafs = {g: d.loc[d["group"] == g, "scaffold"].tolist() for g in groups}
    for g in groups:
        s = GROUP_SET[g]
        log(f"  {g:9s} n={len(scafs[g]):5d}  background=[{ref_desc(s)}] "
            f"unique scaffolds={len(bg_by_set[s])}")

    # ---- enrichment + Fisher + permutation ----
    enr_parts = []
    for g in groups:
        bg = bg_by_set[GROUP_SET[g]]
        st = rare_stats(scafs[g], bg, RARITY_THRESHOLDS)
        fr = []
        for t in RARITY_THRESHOLDS:
            o, pf, pp = fisher_and_perm(scafs[g], bg, t, N_PERM, RANDOM_STATE)
            fr.append({"threshold": t, "OR": o, "fisher_p": pf, "perm_p": pp})
        st = st.merge(pd.DataFrame(fr), on="threshold")
        st.insert(0, "Set", g)
        enr_parts.append(st)
    enrich = pd.concat(enr_parts, ignore_index=True)
    enrich.to_csv(od / "rare_scaffold_enrichment.csv", index=False, float_format="%.4f")
    log(enrich[["Set", "threshold", "n_rare_mols", "fraction_rare", "enrichment"]]
        .round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, ylab in zip(axes, ["fraction_rare", "enrichment"],
                                ["Fraction rare scaffolds", "Enrichment factor"]):
        for g in groups:
            sub = enrich[enrich["Set"] == g]
            ax.plot(sub["threshold"], sub[metric], "o-", color=PALETTE[g], label=g, lw=2)
        ax.set_xlabel("Rarity threshold (≤ k occurrences in reference)")
        ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Rare scaffold enrichment (each group vs its own reference)", fontweight="bold")
    fig.tight_layout()
    savefig(fig, str(od / "fig_rare_enrichment"))

    # ---- RSSDS ----
    rng = np.random.default_rng(RANDOM_STATE)
    rare_all, rare_used = {}, {}
    for g in groups:
        bg = bg_by_set[GROUP_SET[g]]
        rs = sorted({s for s in scafs[g] if bg.get(s, 0) <= th})
        rare_all[g] = rs
        if rssds_max is not None and len(rs) > rssds_max:
            rs = sorted(rng.choice(rs, size=rssds_max, replace=False).tolist())
        rare_used[g] = rs
        log(f"  Rare (≤{th}) scaffolds {g:9s}: {len(rare_all[g])}"
            + (f"  (RSSDS on random {len(rs)})" if len(rs) < len(rare_all[g]) else ""))

    union = sorted({s for rs in rare_used.values() for s in rs})
    comp_n = minmax_dict({s: complexity_score(s) for s in union})   # joint normalisation

    known_cache = {}
    def known_for(sname):
        if sname not in known_cache:
            bg = bg_by_set[sname]
            ks = [s for s, c in bg.items() if c > th]
            if len(ks) < 20:                       # reference too small -> use all scaffolds
                ks = list(bg)
            fps = [ecfp4(s) for s in ks]
            keep = [i for i, f in enumerate(fps) if f is not None]
            known_cache[sname] = ([ks[i] for i in keep], [fps[i] for i in keep])
        return known_cache[sname]

    log("  Computing RSSDS" + ("" if use_mcs else " (Tanimoto only, --no-mcs)") + " ...")
    w1, w2, w3 = 0.35, 0.40, 0.25
    rssds = {}
    for g in groups:
        sname = GROUP_SET[g]
        bg = bg_by_set[sname]
        ks, kf = known_for(sname)
        rows = []
        for s in rare_used[g]:
            freq = bg.get(s, 0)
            rarity = 1.0 - freq / (th + 1.0)
            mcs = max_mcs_sim(s, ks, kf, topn=mcs_topn if use_mcs else 0)
            rows.append({"scaffold": s, "freq_ref": freq, "rarity": rarity,
                         "mcs_sim_to_known": mcs, "mcs_novelty": 1 - mcs,
                         "complexity": comp_n[s],
                         "RSSDS": w1 * rarity + w2 * (1 - mcs) + w3 * comp_n[s]})
        rssds[g] = pd.DataFrame(rows)
        if len(rssds[g]):
            rssds[g].to_csv(od / f"rssds_{g}.csv", index=False)
            log(f"    {g:9s} median RSSDS={rssds[g]['RSSDS'].median():.3f}")

    vals = {g: rssds[g]["RSSDS"].values for g in groups if len(rssds[g])}
    pair_tests(vals).to_csv(od / "rssds_pairwise_tests.csv", index=False)
    p_rssds = mwu(vals.get("AIM", []), vals.get("CM", []))
    log(f"  RSSDS AIM vs CM: p={p_rssds:.4g}")

    if vals:
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        for g, v in vals.items():
            x = np.sort(v)
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post",
                    label=f"{g} (n={len(x)})", color=PALETTE[g], lw=2)
        ax.set_xlabel("Rare Scaffold Structural Divergence Score (RSSDS)")
        ax.set_ylabel("ECDF")
        ax.set_title("Structural divergence of rare scaffolds", fontweight="bold")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        savefig(fig, str(od / "fig_rssds_ecdf"), pdf=True)

    # ---- properties of molecules bearing rare scaffolds ----
    recs = []
    rare_sets = {g: set(rare_all[g]) for g in groups}
    for smi, grp, sc in zip(d["smiles"], d["group"], d["scaffold"]):
        if grp in rare_sets and sc in rare_sets[grp]:
            pr = mol_props(smi)
            if pr:
                pr.update({"group": grp, "smiles": smi, "scaffold": sc})
                recs.append(pr)
    prop_df = pd.DataFrame(recs)
    if len(prop_df):
        prop_df.to_csv(od / "rare_scaffold_molecules_props.csv", index=False)
        pg = [g for g in groups if (prop_df["group"] == g).sum() > 1]
        if len(pg) >= 2:
            props = ["MW", "logP", "TPSA", "fsp3", "BertzCT", "nRings"]
            fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
            for ax, p in zip(axes.ravel(), props):
                data = [prop_df.loc[prop_df["group"] == g, p].dropna().values for g in pg]
                parts = ax.violinplot(data, showmeans=True, showextrema=True)
                for i, pc in enumerate(parts["bodies"]):
                    pc.set_facecolor(PALETTE[pg[i]])
                    pc.set_alpha(0.7)
                ax.set_xticks(range(1, len(pg) + 1))
                ax.set_xticklabels(pg, fontsize=8)
                ax.set_title(p, fontweight="bold")
                ax.spines[["top", "right"]].set_visible(False)
            fig.suptitle("Properties of molecules bearing rare scaffolds", fontweight="bold")
            fig.tight_layout()
            savefig(fig, str(od / "fig_rare_props_violin"), pdf=True)

    # ---- example structures ----
    for g in groups:
        if len(rssds[g]):
            try:
                top = rssds[g].nlargest(8, "RSSDS")
                mols = [Chem.MolFromSmiles(s) for s in top["scaffold"]]
                legends = [f"RSSDS={r:.2f} freq={int(f)}"
                           for r, f in zip(top["RSSDS"], top["freq_ref"])]
                img = Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(250, 200),
                                           legends=legends)
                img.save(od / f"fig_top_{g}_rare_scaffolds.png")
            except Exception as e:
                log(f"  [warn] scaffold grid for {g} failed: {e}")

    summ = {"rare_threshold": th, "p_RSSDS_AIMvsCM": nz(p_rssds)}
    for g in groups:
        summ[f"n_rare_scaffolds_{g}"] = len(rare_all[g])
        summ[f"median_RSSDS_{g}"] = nz(rssds[g]["RSSDS"].median()) if len(rssds[g]) else None
        v = enrich.loc[(enrich["Set"] == g) & (enrich["threshold"] == th), "fraction_rare"].values
        summ[f"frac_rare_mols_{g}"] = float(v[0]) if len(v) else None
    return summ


# =============================================================================
# STAGE 4 - HIERARCHY + OOD (all groups)
# =============================================================================
def stage_hier_ood(df, out):
    banner("4. SCAFFOLD HIERARCHY + PROSPECTIVE OOD - ALL GROUPS")
    od = out / "04 - hierarchy and OOD"
    od.mkdir(exist_ok=True)

    d = df.copy()
    d["scaf_specific"] = [get_murcko(s) for s in d["smiles"]]
    d["scaf_generic"] = [get_murcko(s, generic=True) for s in d["smiles"]]
    groups = present_groups(d)

    rows = []
    for g in groups:
        s = GROUP_SET[g]
        ref = ref_for_set(d, s)
        ksp = set(ref["scaf_specific"]) - {""}
        kge = set(ref["scaf_generic"]) - {""}
        sub = d[d["group"] == g]
        spec = set(sub["scaf_specific"]) - {""}
        gen = set(sub["scaf_generic"]) - {""}
        nspec, ngen = spec - ksp, gen - kge
        depth = int(sum(1 for r in sub.itertuples()
                        if r.scaf_generic in kge and r.scaf_specific not in ksp))
        rows.append({
            "group": g, "reference": ref_desc(s), "n_mols": len(sub),
            "n_specific": len(spec), "n_generic": len(gen),
            "novel_specific": len(nspec), "novel_generic": len(ngen),
            "frac_novel_specific": len(nspec) / len(spec) if spec else 0,
            "frac_novel_generic": len(ngen) / len(gen) if gen else 0,
            "hierarchy_depth_new": depth,
            "frac_depth_new": depth / len(sub) if len(sub) else 0,
        })
        log(f"  {g:9s} novel specific={len(nspec)}/{len(spec)}  "
            f"novel generic={len(ngen)}/{len(gen)}  depth-new mols={depth}")
    hier = pd.DataFrame(rows)
    hier.to_csv(od / "scaffold_hierarchy_stats.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(hier))
    w = 0.38
    ax.bar(x - w / 2, hier["frac_novel_specific"], w, label="Novel specific scaffolds",
           color="#756bb1", alpha=0.9)
    ax.bar(x + w / 2, hier["frac_novel_generic"], w, label="Novel generic scaffolds",
           color="#fd8d3c", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(hier["group"])
    ax.set_ylabel("Fraction novel")
    ax.set_title("Scaffold hierarchy expansion (each group vs its own reference)",
                 fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, str(od / "fig_hierarchy_expansion"))

    # ---- OOD: one model per query set, trained on that set's reference ----
    log("  Training OOD models (IsolationForest + LOF), one per query set ...")
    valid = np.array([ecfp4(s) is not None for s in d["smiles"]])
    dv = d[valid].reset_index(drop=True)
    X = np.array([fp_to_numpy(ecfp4(s)) for s in dv["smiles"]])

    parts = []
    for s in present_sets(dv):
        ref_idx = np.where(dv["set"].isin(REF_POLICY[s]).values)[0]
        q_idx = np.where((dv["set"] == s).values)[0]
        if len(ref_idx) < 30 or len(q_idx) == 0:
            log(f"    [skip OOD] {SET_LABEL[s]}: reference too small ({len(ref_idx)})")
            continue
        iso = IsolationForest(n_estimators=300, contamination="auto",
                              random_state=RANDOM_STATE, n_jobs=-1).fit(X[ref_idx])
        lof = LocalOutlierFactor(n_neighbors=min(20, len(ref_idx) - 1),
                                 novelty=True, n_jobs=-1).fit(X[ref_idx])
        sub = dv.iloc[q_idx].copy()
        sub["OOD_score"] = -iso.decision_function(X[q_idx])     # higher = more OOD
        sub["LOF_score"] = -lof.score_samples(X[q_idx])
        sub["ood_reference"] = ref_desc(s)
        parts.append(sub)
        log(f"    {SET_LABEL[s]:10s} model trained on [{ref_desc(s)}] (n={len(ref_idx)})")
    if not parts:
        return {}
    ood = pd.concat(parts, ignore_index=True)
    ood.to_csv(od / "ood_scores.csv", index=False)

    pg = [g for g in GROUP_ORDER if (ood["group"] == g).any()]
    for g in pg:
        log(f"  {g:9s} n={int((ood.group == g).sum()):5d}  "
            f"median OOD={ood.loc[ood.group == g, 'OOD_score'].median():.3f}")
    aim_o = ood.loc[ood.group == "AIM", "OOD_score"]
    cm_o = ood.loc[ood.group == "CM", "OOD_score"]
    p_ood = mwu(aim_o, cm_o)
    log(f"  OOD AIM vs CM (same model): Mann-Whitney p={p_ood:.4g}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, col, title in zip(axes, ["OOD_score", "LOF_score"],
                              ["Isolation Forest OOD score", "Local Outlier Factor score"]):
        data = [ood.loc[ood["group"] == g, col].dropna().values for g in pg]
        parts_v = ax.violinplot(data, showmeans=True, showextrema=True)
        for i, pc in enumerate(parts_v["bodies"]):
            pc.set_facecolor(PALETTE[pg[i]])
            pc.set_alpha(0.75)
        ax.set_xticks(range(1, len(pg) + 1))
        ax.set_xticklabels(pg)
        ax.set_title(title, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Prospective OOD (model per set, trained on its own reference)",
                 fontweight="bold")
    fig.tight_layout()
    savefig(fig, str(od / "fig_ood_scores"), pdf=True)

    # Additional noutate comparison: the same OOD model, CM vs AIM only.
    lit_ood = ood[ood["group"].isin(["CM", "AIM"])]
    if not lit_ood.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, (column, heading) in zip(axes, [
            ("OOD_score", "Isolation Forest OOD"),
            ("LOF_score", "LOF OOD")]):
            arrays = [lit_ood.loc[lit_ood["group"] == g, column].dropna().to_numpy()
                      for g in ("CM", "AIM")]
            nonempty = [a for a in arrays if len(a)]
            if nonempty:
                edges = np.histogram_bin_edges(np.concatenate(nonempty), bins=12)
                for g, a in zip(("CM", "AIM"), arrays):
                    if len(a):
                        ax.hist(a, bins=edges, density=True, alpha=0.60,
                                color=PALETTE[g], label=f"{g} (n={len(a)})")
            ax.set_title(heading, fontweight="bold")
            ax.set_ylabel("Probability density")
            ax.legend(frameon=False, fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("OOD scores (trained on the common reference): CM vs AIM",
                     fontweight="bold")
        fig.tight_layout()
        savefig(fig, str(od / "fig_ood_scores_CM_AIM"), pdf=True)


    summ = {"p_OOD_AIMvsCM": nz(p_ood)}
    for g in groups:
        summ[f"frac_novel_specific_{g}"] = float(hier.loc[hier.group == g, "frac_novel_specific"].values[0])
        summ[f"frac_novel_generic_{g}"] = float(hier.loc[hier.group == g, "frac_novel_generic"].values[0])
    for g in pg:
        summ[f"median_OOD_{g}"] = nz(ood.loc[ood.group == g, "OOD_score"].median())
    return summ


# =============================================================================
# STAGE 5 - NETWORK + COMMUNITIES (all groups)
# =============================================================================
def stage_network(df, out, th, tc_threshold, net_max):
    banner("5. RARE-SCAFFOLD SIMILARITY NETWORK + COMMUNITIES - ALL GROUPS")
    if not HAS_NX:
        log("  [warn] networkx not installed -> skipped")
        return {}
    od = out / "05 - networks"
    od.mkdir(exist_ok=True)

    groups = present_groups(df)
    bg_by_set = {s: Counter(sc for sc in (get_murcko(x) for x in ref_for_set(df, s)["smiles"]) if sc)
                 for s in present_sets(df)}
    rng = np.random.default_rng(RANDOM_STATE)

    nodes = {}
    for g in groups:
        smiles = df.loc[df["group"] == g, "smiles"].tolist()
        if net_max is not None and len(smiles) > net_max:
            smiles = [smiles[i] for i in rng.choice(len(smiles), size=net_max, replace=False)]
        bg = bg_by_set[GROUP_SET[g]]
        for smi in smiles:
            sc = get_murcko(smi)
            if sc and bg.get(sc, 0) <= th:
                nodes.setdefault(sc, {x: 0 for x in groups})[g] += 1
    if len(nodes) < 5:
        log("  Too few rare scaffolds for a network")
        return {}
    log(f"  Rare scaffolds in network: {len(nodes)} (all eligible molecules; optional cap={net_max})")

    def dominant(c):
        m = max(c.values())
        w = [g for g in groups if c[g] == m]
        return w[0] if len(w) == 1 else "mixed"

    scafs = list(nodes)
    fps = {s: ecfp4(s) for s in scafs}
    G = nx.Graph()
    for s, c in nodes.items():
        G.add_node(s, dominant=dominant(c), size=sum(c.values()))
    for i, s1 in enumerate(scafs):
        if fps[s1] is None:
            continue
        others = [s for s in scafs[i + 1:] if fps[s] is not None]
        if not others:
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fps[s1], [fps[s] for s in others])
        for s2, tc in zip(others, sims):
            if tc >= tc_threshold:
                G.add_edge(s1, s2, weight=float(tc))
    log(f"  Edges (Tc ≥ {tc_threshold}): {G.number_of_edges()}")

    try:
        comms = list(nx_comm.louvain_communities(G, seed=RANDOM_STATE, weight="weight"))
    except Exception:
        comms = list(nx_comm.greedy_modularity_communities(G, weight="weight"))
    log(f"  Communities: {len(comms)}")

    rows = []
    for i, c in enumerate(comms):
        row = {"community": i, "size": len(c)}
        for g in groups:
            row[f"{g}_mols"] = sum(nodes[s][g] for s in c)
        counts = {g: row[f"{g}_mols"] for g in groups}
        row["dominant"] = dominant(counts)
        rows.append(row)
    cdf = pd.DataFrame(rows)
    cdf.to_csv(od / "scaffold_communities.csv", index=False)
    log(cdf.to_string(index=False))

    # Preserve the original full-network figure alongside the redesigned view.
    # Draw all eligible edges; scale the layout to avoid clipped components.
    fig, ax = plt.subplots(figsize=(16, 13))
    pos = nx.spring_layout(G, seed=RANDOM_STATE, k=0.6, iterations=150)
    colors = [PALETTE.get(G.nodes[n]["dominant"], "#999999") for n in G.nodes]
    sizes = [60 + 35 * G.nodes[n]["size"] for n in G.nodes]
    nx.draw_networkx_edges(G, pos, alpha=0.20, width=0.7, ax=ax)
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=sizes,
                           alpha=0.90, ax=ax)
    handles = [Patch(color=PALETTE[g], label=g) for g in groups]
    handles.append(Patch(color="#999999", label="mixed"))
    ax.legend(handles=handles, frameon=False, loc="lower left", ncol=3)
    ax.set_title(f"Rare scaffold similarity network (Tc >= {tc_threshold}) - "
                 f"{len(comms)} communities", fontweight="bold")
    ax.margins(0.14)
    ax.axis("off")
    fig.tight_layout()
    savefig(fig, str(od / "fig_rare_scaffold_network"), pdf=True)
    nx.write_graphml(G, od / "rare_scaffold_network.graphml")
    pd.DataFrame([{"source": a, "target": b, "tanimoto": d["weight"]}
                  for a, b, d in G.edges(data=True)]).to_csv(
                      od / "rare_scaffold_network_edges.csv", index=False)
    summ = {"network_nodes": G.number_of_nodes(), "network_edges": G.number_of_edges(),
            "network_communities": len(comms)}
    for g in groups + ["mixed"]:
        summ[f"communities_{g}_dominant"] = int((cdf["dominant"] == g).sum())
    return summ


# =============================================================================
# STAGE 6 - DCMN (all groups)
# =============================================================================
def knn_distance(q_fps, r_fps, k):
    """Mean Tanimoto distance (1 - Tc) to the k nearest reference entries."""
    out = np.full(len(q_fps), np.nan)
    if not r_fps:
        return out
    kk = min(k, len(r_fps))
    for i, fp in enumerate(q_fps):
        if fp is None:
            continue
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, r_fps))
        out[i] = 1.0 - np.sort(sims)[-kk:].mean()
    return out


def stage_dcmn(df, out, k):
    banner("6. DCMN (molecule / scaffold / ring system) - ALL GROUPS")
    od = out / "06 - DCMN"
    od.mkdir(exist_ok=True)

    parts = []
    for s in present_sets(df):
        ref = ref_for_set(df, s)
        q = df[df["set"] == s].copy().reset_index(drop=True)
        if len(ref) == 0 or len(q) == 0:
            continue
        log(f"  {SET_LABEL[s]} (n={len(q)}) vs [{ref_desc(s)}]")
        ref_fps = [f for f in (ecfp4(x) for x in ref["smiles"]) if f is not None]
        ref_scaf = sorted({get_murcko(x) for x in ref["smiles"]} - {""})
        ref_scaf_fps = [f for f in (ecfp4(x) for x in ref_scaf) if f is not None]
        ref_rings = sorted({r for x in ref["smiles"] for r in get_ring_systems(x)})
        ref_ring_fps = [f for f in (ecfp4(r) for r in ref_rings) if f is not None]

        q["scaffold"] = [get_murcko(x) for x in q["smiles"]]
        q["mol_dist"] = knn_distance([ecfp4(x) for x in q["smiles"]], ref_fps, k)
        q["scaf_dist"] = knn_distance([ecfp4(x) for x in q["scaffold"]], ref_scaf_fps, k)
        ring_d = []
        for x in q["smiles"]:
            rings = get_ring_systems(x)
            if not rings or not ref_ring_fps:
                ring_d.append(np.nan)
                continue
            dd = knn_distance([ecfp4(r) for r in rings], ref_ring_fps, k)
            ring_d.append(np.nanmean(dd) if np.isfinite(dd).any() else np.nan)
        q["ring_dist"] = ring_d
        q["dcmn_reference"] = ref_desc(s)
        parts.append(q)
    if not parts:
        return {}
    allq = pd.concat(parts, ignore_index=True)

    def norm(x):                 # min-max over the POOLED set of all groups
        x = np.asarray(x, float)
        m = np.isfinite(x)
        y = np.zeros_like(x)
        if m.sum() >= 2:
            y[m] = (x[m] - x[m].min()) / (x[m].max() - x[m].min() + 1e-12)
        return y

    w1, w2, w3 = DCMN_WEIGHTS
    allq["DCMN"] = (w1 * norm(allq["mol_dist"]) + w2 * norm(allq["scaf_dist"])
                    + w3 * norm(allq["ring_dist"]))
    allq.to_csv(od / "dcmn_scores_all_groups.csv", index=False)

    groups = [g for g in GROUP_ORDER if (allq["group"] == g).any()]
    vals = {g: allq.loc[allq["group"] == g, "DCMN"].dropna().values for g in groups}
    for g in groups:
        log(f"  {g:9s} n={len(vals[g]):5d}  median DCMN={np.median(vals[g]):.3f}")
    pair_tests(vals).to_csv(od / "dcmn_pairwise_tests.csv", index=False)
    p = mwu(vals.get("AIM", []), vals.get("CM", []))
    log(f"  AIM vs CM DCMN: Mann-Whitney p={p:.4g}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, col, title in zip(axes, ["DCMN", "scaf_dist", "ring_dist"],
                              ["DCMN (combined)", "Scaffold-level distance",
                               "Ring-system distance"]):
        for g in groups:
            v = allq.loc[allq["group"] == g, col].dropna()
            if len(v):
                ax.hist(v, bins=15, alpha=0.5, color=PALETTE[g], label=g, density=True)
        ax.set_xlabel(title)
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Multi-level novelty - all groups", fontweight="bold")
    fig.tight_layout()
    savefig(fig, str(od / "fig_dcmn_distributions"), pdf=True)

    summ = {f"median_DCMN_{g}": nz(np.median(vals[g])) for g in groups if len(vals[g])}
    summ["p_MWU_DCMN_AIMvsCM"] = nz(p)
    return summ


# =============================================================================
# MAIN
# =============================================================================



