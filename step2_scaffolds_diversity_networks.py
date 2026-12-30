#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze scaffold diversity, rare scaffolds, RSSDS and similarity networks.
Input: the curated Step 1 registry (no repeated molecular standardization).
Stages: scaffold, rare, network. Outputs are written to results - step2.
Usage: python step2_scaffolds_diversity_networks.py --check-only
       python step2_scaffolds_diversity_networks.py --stages scaffold
       python step2_scaffolds_diversity_networks.py
"""

from __future__ import annotations
from step0d_result_layout import result_file, result_root
from step0c_pipeline_config import DEFAULT_SEED

import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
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

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (AllChem, Crippen, Descriptors, Draw, Lipinski,
                        rdFMCS, rdMolDescriptors)
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

try:
    from rdkit.Chem import rdFingerprintGenerator
    _MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
except Exception:
    _MORGAN = None

try:
    import networkx as nx
    from networkx.algorithms import community as nx_comm
    HAS_NX = True
except ImportError:
    HAS_NX = False

STAGES = ("scaffold", "rare", "network")


# #############################################################################
# PART A - BEMIS-MURCKO ANALYSIS
# #############################################################################
# =============================================================================
# CONFIG
# =============================================================================
PALETTE = {
    "AIM": "#984ea3",
    "CM": "#de2d26",
    "Approved": "#3182bd",
    "ChEMBL": "#74c476",
    "DrugCentral": "#fdae6b",
}
GROUP_ORDER = ["AIM", "CM", "Approved", "ChEMBL", "DrugCentral"]
GROUP_LABEL = {
    "AIM": "Literature – AIM (AI)",
    "CM": "Literature – CM (QSAR)",
    "Approved": "Approved (HIV)",
    "ChEMBL": "ChEMBL (HIV)",
    "DrugCentral": "DrugCentral",
}
GROUP_SET = {
    "AIM": "Literature", "CM": "Literature",
    "Approved": "Approved", "ChEMBL": "ChEMBL", "DrugCentral": "DrugCentral",
}
SET_ORDER = ["Literature", "Approved", "ChEMBL", "DrugCentral"]
REF_POLICY = {
    "Literature": ["Approved", "ChEMBL", "DrugCentral"],
    "Approved":   ["Literature", "ChEMBL", "DrugCentral"],
    "ChEMBL":     ["Literature", "Approved"],
    "DrugCentral":     ["Literature", "Approved"],
}
RARITY_THRESHOLDS = [1, 2, 3, 5]
RANDOM_STATE = DEFAULT_SEED


def log(msg=""):
    print(msg, flush=True)


def savefig(fig, path_no_ext, pdf=False):
    fig.savefig(f"{path_no_ext}.png", dpi=300, bbox_inches="tight")
    if pdf:
        fig.savefig(f"{path_no_ext}.pdf", bbox_inches="tight")
    plt.close(fig)
    log(f"  [ok] {Path(path_no_ext).name}.png")


# =============================================================================
# DATA LOADING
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


def mol_props(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return {
        "MW": Descriptors.MolWt(mol),
        "logP": Crippen.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "RotB": Lipinski.NumRotatableBonds(mol),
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


MCS_INCOMPLETE=[]

def max_mcs_sim(q_scaf, known_scafs, known_fps, topn=100, timeout=2):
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
            if m.canceled:
                MCS_INCOMPLETE.append((q_scaf,known_scafs[j],topn,m.numAtoms))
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


# =============================================================================
# CORE ANALYSES
# =============================================================================
def compute_scaffold_stats(df):
    """1-4: scaffolds, unique counts, Sd, shared/unique vs references.
    Molecules that fail Murcko extraction keep an empty scaffold and are still counted
    so that Literature totals match the input set size.
    """
    d = df.copy()
    d["scaffold"] = [get_murcko(s) for s in d["smiles"]]
    n_empty = int((d["scaffold"] == "").sum())
    if n_empty:
        log(f"  [info] {n_empty} molecule(s) with empty Murcko scaffold (kept in counts)")

    known_scaf = set(d.loc[d["group"].isin(["Approved", "ChEMBL", "DrugCentral"]), "scaffold"]) - {""}
    app_scaf = set(d.loc[d["group"] == "Approved", "scaffold"]) - {""}
    chm_scaf = set(d.loc[d["group"] == "ChEMBL", "scaffold"]) - {""}
    drugcentral_scaf = set(d.loc[d["group"] == "DrugCentral", "scaffold"]) - {""}

    rows = []
    for g in [g for g in GROUP_ORDER if (d["group"] == g).any()]:
        sc = d.loc[d["group"] == g, "scaffold"]
        u = set(sc) - {""}          
        n = len(sc)                 
        n_u = len(u)
        sd = n_u / n if n else np.nan
        novel = u - known_scaf
        rows.append({
            "group": g,
            "n_molecules": n,
            "n_unique_scaffolds": n_u,
            "Sd": sd,
            "n_novel_vs_known": len(novel),
            "frac_novel_scaffolds": len(novel) / n_u if n_u else np.nan,
            "shared_Approved": len(u & app_scaf),
            "shared_ChEMBL": len(u & chm_scaf),
            "shared_DrugCentral": len(u & drugcentral_scaf),
        })
    stats_df = pd.DataFrame(rows)
    return d, stats_df


def frequency_table(d):
    rows=[]
    for g in GROUP_ORDER:
        q=d[(d.group==g)&(d.scaffold!='')]
        ref=d[d.set.isin(REF_POLICY[GROUP_SET[g]]) & (d.scaffold!='')].drop_duplicates('inchikey')
        bg=Counter(ref.scaffold); keys=set(ref.inchikey)
        for r in q.itertuples():
            rows.append(dict(group=g,inchikey=r.inchikey,scaffold=r.scaffold,
                             frequency=bg[r.scaffold]-int(r.inchikey in keys)))
    return pd.DataFrame(rows)


def rare_scaffold_analysis(d, th_list, n_perm, seed):
    freq=frequency_table(d); rows=[]; rng=np.random.default_rng(seed)
    for g in GROUP_ORDER:
        q=freq[freq.group==g]; ref=d[d.set.isin(REF_POLICY[GROUP_SET[g]]) & (d.scaffold!='')].drop_duplicates('inchikey')
        bg=Counter(ref.scaffold); b=np.array([bg[x]-1 for x in ref.scaffold]); a=q.frequency.to_numpy()
        for k in th_list:
            nq,nr=len(a),len(b); x=int((a<=k).sum()); y=int((b<=k).sum())
            fq=x/nq if nq else np.nan; fr=y/nr if nr else np.nan
            OR,p=stats.fisher_exact([[x,nq-x],[y,nr-y]],alternative='greater') if nq and nr else (np.nan,np.nan)
            # Conditional molecule-level reference resampling, not permutation.
            null=rng.binomial(nq,fr,size=n_perm) if nq and nr else []
            pm=(1+np.sum(null>=x))/(n_perm+1) if nq and nr else np.nan
            rows.append(dict(group=g,threshold=k,n_molecules=nq,n_rare_mols=x,n_nonrare_mols=nq-x,
                n_reference=nr,n_reference_rare=y,n_reference_nonrare=nr-y,n_absent=int((a==0).sum()),
                n_rare_shared=int(((a>=1)&(a<=k)).sum()),fraction_absent=float(np.mean(a==0)) if nq else np.nan,
                fraction_rare_shared=float(np.mean((a>=1)&(a<=k))) if nq else np.nan,
                fraction_rare=fq,bg_fraction=fr,enrichment=fq/fr if fr>0 else np.nan,OR=OR,fisher_p=p,
                resampling_p=pm,perm_p=pm,reference='+'.join(REF_POLICY[GROUP_SET[g]])))
    return pd.DataFrame(rows)


def compute_rssds(d, rarity_th, use_mcs, mcs_topn, rssds_max, seed):
    """8: RSSDS for rare scaffolds."""
    groups = [g for g in GROUP_ORDER if (d["group"] == g).any()]
    bg_by_set = {}
    for s in SET_ORDER:
        if (d["set"] == s).any():
            ref = d[d["set"].isin(REF_POLICY.get(s, []))].drop_duplicates("inchikey")
            bg_by_set[s] = Counter(x for x in ref["scaffold"] if x)

    rng = np.random.default_rng(seed)
    fq=frequency_table(d)
    rare_used = {}
    for g in groups:
        bg = bg_by_set.get(GROUP_SET[g], Counter())
        rs = sorted(set(fq.loc[(fq.group==g)&(fq.frequency<=rarity_th), "scaffold"]))
        if rssds_max > 0 and len(rs) > rssds_max:
            rs = sorted(rng.choice(rs, size=rssds_max, replace=False).tolist())
        rare_used[g] = rs

    union = sorted({sc for rs in rare_used.values() for sc in rs})
    comp_n = minmax_dict({sc: complexity_score(sc) for sc in union})

    known_cache = {}

    def known_for(sname):
        if sname not in known_cache:
            bg = bg_by_set.get(sname, Counter())
            ks = [sc for sc, c in bg.items() if c > rarity_th]
            if len(ks) < 20:
                ks = list(bg)
            fps = [ecfp4(sc) for sc in ks]
            keep = [i for i, f in enumerate(fps) if f is not None]
            known_cache[sname] = ([ks[i] for i in keep], [fps[i] for i in keep])
        return known_cache[sname]

    w1, w2, w3 = 0.35, 0.40, 0.25
    rssds_dict = {}
    for g in groups:
        sname = GROUP_SET[g]
        bg = bg_by_set.get(sname, Counter())
        ks, kf = known_for(sname)
        rows = []
        for sc in rare_used[g]:
            freq = int(fq.loc[(fq.group==g)&(fq.scaffold==sc), "frequency"].min())
            rarity = 1.0 - freq / (rarity_th + 1.0)
            mcs = max_mcs_sim(sc, ks, kf, topn=mcs_topn if use_mcs else 0)
            rows.append({
                "scaffold": sc, "freq_ref": freq, "rarity": rarity,
                "mcs_sim_to_known": mcs, "mcs_novelty": 1 - mcs,
                "complexity": comp_n.get(sc, 0.0), "complexity_raw": complexity_score(sc),
                "RSSDS": w1 * rarity + w2 * (1 - mcs) + w3 * comp_n.get(sc, 0.0),
            })
        rssds_dict[g] = pd.DataFrame(rows)
    return rssds_dict


def rare_molecule_props(d, rarity_th):
    """9: physicochemical descriptors of molecules with rare scaffolds."""
    groups = [g for g in GROUP_ORDER if (d["group"] == g).any()]
    bg_by_set = {}
    for s in SET_ORDER:
        if (d["set"] == s).any():
            ref = d[d["set"].isin(REF_POLICY.get(s, []))].drop_duplicates("inchikey")
            bg_by_set[s] = Counter(x for x in ref["scaffold"] if x)

    eligible=set(map(tuple,frequency_table(d).query("frequency <= @rarity_th")[["group","inchikey"]].to_numpy()))
    recs = []
    for _, row in d.iterrows():
        g = row["group"]
        if g not in groups:
            continue
        bg = bg_by_set.get(GROUP_SET[g], Counter())
        if (g,row["inchikey"]) in eligible:
            pr = mol_props(row["smiles"])
            if pr:
                pr.update({"group": g, "smiles": row["smiles"], "scaffold": row["scaffold"]})
                recs.append(pr)
    return pd.DataFrame(recs)


# =============================================================================
# FIGURES
# =============================================================================
def _scaffold_grid_canvas(sel, per_row=4, target_aspect=None):
    """Tight scaffold grid (WhatsApp style). Returns a PIL image (or None if empty).
    If target_aspect (width/height) is supplied, choose the column count automatically
    to approximate that ratio (e.g. 1.8 = landscape)."""
    from PIL import Image, ImageChops, ImageDraw, ImageFont
    import io
    from rdkit.Chem.Draw import rdMolDraw2D

    # ---------- compact grid settings ----------
    PER_ROW        = per_row
    BOND_LEN       = 28
    BOND_WIDTH     = 1.8
    ATOM_FONT      = 14
    CANVAS_MARGIN  = 12
    COL_GAP        = 28
    ROW_GAP        = 10
    LEGEND_GAP     = 4
    FONT_SIZE      = 16
    PAD            = 2
    SCALE          = 2
    DRAW_W, DRAW_H = 1800, 1500

    def render_fixed(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        d2d = rdMolDraw2D.MolDraw2DCairo(DRAW_W * SCALE, DRAW_H * SCALE)
        opt = d2d.drawOptions()
        opt.fixedBondLength = BOND_LEN * SCALE
        opt.bondLineWidth = BOND_WIDTH * SCALE
        opt.minFontSize = ATOM_FONT * SCALE
        opt.maxFontSize = ATOM_FONT * SCALE
        opt.prepareMolsBeforeDrawing = True
        opt.addStereoAnnotation = False
        d2d.DrawMolecule(mol)
        d2d.FinishDrawing()
        png = Image.open(io.BytesIO(d2d.GetDrawingText())).convert("RGB")

        # tight crop
        diff = ImageChops.difference(png, Image.new("RGB", png.size, "white"))
        bbox = diff.getbbox() or (0, 0, png.width, png.height)
        pad = PAD * SCALE
        bbox = (
            max(0, bbox[0] - pad),
            max(0, bbox[1] - pad),
            min(png.width, bbox[2] + pad),
            min(png.height, bbox[3] + pad),
        )
        return png.crop(bbox)

    crops, legends_clean = [], []
    for _, r in sel.iterrows():
        crop = render_fixed(r["scaffold"])
        if crop is None:
            continue
        crops.append(crop)
        legends_clean.append(
            f"{len(crops)}. Lit:{r['n_lit']} | App:{r['n_app']} | DrugCentral:{r['n_drugcentral']} | Ch:{r['n_chm']}"
        )

    n = len(crops)
    if n == 0:
        return None
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", FONT_SIZE * SCALE)
    except Exception:
        try:
            font = ImageFont.truetype("arial.ttf", FONT_SIZE * SCALE)
        except Exception:
            font = ImageFont.load_default()

    text_h = int(FONT_SIZE * SCALE * 1.35)
    tmp_draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    cell_w = [max(c.width, int(tmp_draw.textlength(legends_clean[i], font=font)))
              for i, c in enumerate(crops)]

    def layout(pr):
        n_rows = int(np.ceil(n / pr))
        row_idx = [list(range(r * pr, min((r + 1) * pr, n))) for r in range(n_rows)]
        row_h = [max(crops[i].height for i in idx) for idx in row_idx]
        row_w = [sum(cell_w[i] for i in idx) + (len(idx) - 1) * COL_GAP * SCALE for idx in row_idx]
        canvas_w = int(max(row_w) + 2 * CANVAS_MARGIN * SCALE)
        y_off = [CANVAS_MARGIN * SCALE + sum(row_h[:r]) + r * (LEGEND_GAP * SCALE + text_h + ROW_GAP * SCALE)
                 for r in range(n_rows)]
        canvas_h = int(y_off[-1] + row_h[-1] + LEGEND_GAP * SCALE + text_h + CANVAS_MARGIN * SCALE)
        return row_idx, row_h, row_w, canvas_w, canvas_h, y_off

    if target_aspect:
        # choose the column count closest to the target aspect ratio
        PER_ROW = min(range(1, n + 1),
                      key=lambda pr: abs(np.log((layout(pr)[3] / layout(pr)[4]) / target_aspect)))
    row_idx, row_h, row_w, canvas_w, canvas_h, y_off = layout(PER_ROW)

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)

    for r, idx in enumerate(row_idx):
        x = (canvas_w - row_w[r]) // 2
        y0 = y_off[r]
        for i in idx:
            crop = crops[i]
            px = x + (cell_w[i] - crop.width) // 2
            py = y0 + (row_h[r] - crop.height) // 2
            canvas.paste(crop, (px, py))

            cx = x + cell_w[i] // 2
            ty = y0 + row_h[r] + LEGEND_GAP * SCALE
            draw.text((cx, ty), legends_clean[i], fill="black", font=font, anchor="ma")
            x += cell_w[i] + COL_GAP * SCALE
    return canvas


def fig_combined_scaffolds(d, stats_df, path):
    """Fig 1 (path):          A = literature scaffolds found >=1x in reference sets, B/C = stats.
       Fig 2 (path+_unshared): literature scaffolds with 0 hits in all reference sets."""
    lit = d[d["group"].isin(["AIM", "CM"])].copy()
    if len(lit) == 0:
        return

    def counts(scaf, group_mask):
        return int((d.loc[group_mask, "scaffold"] == scaf).sum())

    # Shared scaffold = exact Murcko match in Approved, DrugCentral or ChEMBL
    ref_exact = set(d.loc[d["group"].isin(["Approved", "ChEMBL", "DrugCentral"]), "scaffold"]) - {""}

    # ---------- split: shared (>=1 in references) vs unshared (0) ----------
    rows = []
    for scaf in sorted(set(lit["scaffold"]) - {""}):
        n_lit = int((lit["scaffold"] == scaf).sum())
        n_app = counts(scaf, d["group"] == "Approved")
        n_drugcentral = counts(scaf, d["group"] == "DrugCentral")
        n_chm = counts(scaf, d["group"] == "ChEMBL")
        mol = Chem.MolFromSmiles(scaf)
        rows.append({
            "scaffold": scaf, "n_lit": n_lit, "n_app": n_app, "n_drugcentral": n_drugcentral, "n_chm": n_chm,
            "n_atoms": mol.GetNumAtoms() if mol is not None else 0,
            "is_shared": (n_app + n_drugcentral + n_chm) > 0,
        })
    all_df = pd.DataFrame(rows)
    shared_df = all_df[all_df["is_shared"]].sort_values("n_atoms", ascending=False)
    unshared_df = all_df[~all_df["is_shared"]].sort_values("n_atoms", ascending=False)

    shared_part = shared_df
    shared_sel = shared_df.reset_index(drop=True)
    unshared_sel = unshared_df.reset_index(drop=True)
    all_df.to_csv(Path(path).parent.parent / "figure2_scaffold_membership.csv", index=False)
    assert len(shared_sel) + len(unshared_sel) == len(all_df)
    log(f"  [info] Literature scaffolds: {len(all_df)} total | shared: {len(shared_sel)} | absent: {len(unshared_sel)}")

    # Check distinct versus per-method counts (a scaffold in both AIM and CM is counted twice in panel C)
    ref_scaf = ref_exact
    per_method = {}
    for g in ("AIM", "CM"):
        sc_g = set(lit.loc[lit["group"] == g, "scaffold"]) - {""}
        per_method[g] = sc_g & ref_scaf
    both = per_method["AIM"] & per_method["CM"]
    log(f"  [check] shared scaffolds -> AIM: {len(per_method['AIM'])} | CM: {len(per_method['CM'])} | "
        f"sum: {len(per_method['AIM']) + len(per_method['CM'])} | in both methods: {len(both)} "
        f"| distinct: {len(per_method['AIM'] | per_method['CM'])}")
    if both:
        log("  [check] scaffolds shared by AIM and CM: " + ", ".join(sorted(both)))

    col_aim = "#984ea3"
    col_cm  = "#e41a1c"
    cat_colors = {
        "Unshared with Reference": "#3d8794",
        "Shared with DrugCentral": "#fdae6b",
        "Shared with ChEMBL": "#74c476",
        "Shared with Approved": "#3182bd",
    }

    # =====================================================================
    # FIGURE 2: scaffolds with no reference match (0/0/0) - separate image
    # =====================================================================
    canvas_u = (_scaffold_grid_canvas(unshared_sel, target_aspect=1.8)   # landscape (~16:9)
                if len(unshared_sel) else None)
    if canvas_u is not None:
        FIG_W = 20.0   # larger width yields larger structures
        title_h = 0.9
        fig_h = FIG_W * canvas_u.height / canvas_u.width + title_h
        fig2 = plt.figure(figsize=(FIG_W, fig_h))
        ax_u = fig2.add_axes([0.01, 0.01, 0.98, 1 - title_h / fig_h - 0.01])
        ax_u.imshow(np.asarray(canvas_u), interpolation="lanczos")
        ax_u.axis("off")
        fig2.suptitle(f"Literature scaffolds absent from reference sets ({len(unshared_sel)})",
                      fontweight="bold", x=0.01, ha="left", fontsize=15,
                      y=1 - 0.15 / fig_h, va="top")
        fig2.savefig(path + "_unshared.png", dpi=300, bbox_inches="tight")
        fig2.savefig(path + "_unshared.pdf", bbox_inches="tight")
        plt.close(fig2)
        log(f"  [ok] {Path(path).name}_unshared.png ({len(unshared_sel)} scaffolds)")
    else:
        log("  [info] No unshared literature scaffolds -> no extra figure")

    # =====================================================================
    # FIGURE 1: A (shared scaffolds, >=1 hit) + B + C
    # =====================================================================
    canvas = _scaffold_grid_canvas(shared_sel, per_row=3)

    FIG_W = 22.0
    W_RATIOS = [3.6, 1.4]
    WSPACE = 0.06
    LEFT, RIGHT = 0.01, 0.99
    TOP_IN, BOT_IN = 0.7, 0.15      # margins (inches): top reserves space for panel A title
    # actual panel A width in inches, accounting for spacing and width ratios
    cell_w_in = (RIGHT - LEFT) * FIG_W / (len(W_RATIOS) + WSPACE * (len(W_RATIOS) - 1))
    a_w = cell_w_in * len(W_RATIOS) * W_RATIOS[0] / sum(W_RATIOS)
    if canvas is not None:
        # match panel A height to image aspect ratio to avoid vertical whitespace
        a_h = a_w * canvas.height / canvas.width
        fig_h = a_h + TOP_IN + BOT_IN
    else:
        fig_h = 12.0

    fig = plt.figure(figsize=(FIG_W, fig_h))
    gs = fig.add_gridspec(3, 2, width_ratios=W_RATIOS,
                          height_ratios=[1.0, 0.10, 1.0],
                          hspace=0.12, wspace=WSPACE,
                          left=LEFT, right=RIGHT,
                          top=1 - TOP_IN / fig_h, bottom=BOT_IN / fig_h)

    # A - compact grid
    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.set_title(f"A. Literature scaffolds shared with reference sets",
                   fontweight="bold", loc="left", fontsize=15)
    if canvas is not None:
        ax_a.imshow(np.asarray(canvas), interpolation="lanczos", aspect="auto")
    ax_a.axis("off")

    # B
    ax_b = fig.add_subplot(gs[0, 1])
    lit_stats = stats_df[stats_df["group"].isin(["AIM", "CM"])].set_index("group")
    groups = ["AIM", "CM"]
    vals = [lit_stats.loc[g, "Sd"] for g in groups]
    bars = ax_b.bar(range(2), vals, color=[col_aim, col_cm], edgecolor="k", width=0.55)
    ax_b.set_xticks(range(2))
    ax_b.set_xticklabels(groups, fontsize=12)
    ax_b.set_ylabel(r"Scaffold diversity ratio $S_d = U/N$", fontsize=11)
    ax_b.set_ylim(0, 1.2)
    ax_b.set_title("B. Scaffold diversity", fontweight="bold", loc="left", fontsize=13)
    for b, g in zip(bars, groups):
        r = lit_stats.loc[g]
        ax_b.text(b.get_x() + b.get_width() / 2, r["Sd"] + 0.04,
                  f"{r['Sd']:.2f}\n({int(r['n_unique_scaffolds'])}/{int(r['n_molecules'])})",
                  ha="center", va="bottom", fontsize=10)
    ax_b.spines[["top", "right"]].set_visible(False)

    # legend spacer
    ax_leg = fig.add_subplot(gs[1, 1])
    ax_leg.axis("off")

    # C
    ax_c = fig.add_subplot(gs[2, 1])
    cat_order = ["Unshared with Reference", "Shared with DrugCentral",
                 "Shared with ChEMBL", "Shared with Approved"]
    bottoms = np.zeros(2)
    abs_counts = {cat: [] for cat in cat_order}
    for cat in cat_order:
        heights = []
        for g in groups:
            scafs = set(lit.loc[lit["group"] == g, "scaffold"]) - {""}
            if cat == "Shared with Approved":
                n_c = len(scafs & set(d.loc[d["group"] == "Approved", "scaffold"]))
            elif cat == "Shared with ChEMBL":
                n_c = len(scafs & set(d.loc[d["group"] == "ChEMBL", "scaffold"])
                          - set(d.loc[d["group"] == "Approved", "scaffold"]))
            elif cat == "Shared with DrugCentral":
                n_c = len(scafs & set(d.loc[d["group"] == "DrugCentral", "scaffold"])
                          - set(d.loc[d["group"].isin(["Approved", "ChEMBL"]), "scaffold"]))
            else:
                n_c = len(scafs - ref_exact)
            abs_counts[cat].append(n_c)
            total_u = lit_stats.loc[g, "n_unique_scaffolds"]
            heights.append(100.0 * n_c / total_u if total_u else 0.0)
        ax_c.bar(range(2), heights, bottom=bottoms, color=cat_colors[cat],
                 label=cat, edgecolor="white", width=0.55)
        for i, h in enumerate(heights):
            if h >= 6:
                ax_c.text(i, bottoms[i] + h / 2, str(abs_counts[cat][i]),
                          ha="center", va="center", fontsize=9, fontweight="bold", color="white")
        bottoms += np.array(heights)

    ax_c.set_xticks(range(2))
    ax_c.set_xticklabels(groups, fontsize=12)
    ax_c.set_ylabel("Unique scaffolds (%)", fontsize=11)
    ax_c.set_ylim(0, 100)
    ax_c.set_title("C. Novelty vs. reference sets", fontweight="bold", loc="left", fontsize=13, pad=8)
    ax_c.spines[["top", "right"]].set_visible(False)

    handles, labels = ax_c.get_legend_handles_labels()
    # Place legend in its own row between B and C to avoid overlapping labels or titles
    ax_leg.legend(handles, labels, frameon=False, fontsize=8.5, loc="center", ncol=2,
                  columnspacing=1.2, handlelength=1.2, borderaxespad=0)

    fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)
    log(f"  [ok] {Path(path).name}.png (A/B/C, {len(shared_sel)} scaffolds in grid, {len(shared_part)} shared)")


def fig_cdp(df, path, n_ref=32, n_boot=200, seed=DEFAULT_SEED):
    """Consensus Diversity Plot (rarefied F50 + median intra-set Tc) for 4 fingerprints."""
    from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
    log("\n== CDP (rarefied F50 + median Tc) ==")
    fp_names = ["ecfp4", "rdkit_fp", "morgan_count", "maccs"]
    g2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def get_fps(smiles_list, fp_name):
        out = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                out.append(None)
                continue
            if fp_name == "ecfp4":
                fp = g2048.GetFingerprint(mol)
            elif fp_name == "rdkit_fp":
                fp = Chem.RDKFingerprint(mol, fpSize=2048)
            elif fp_name == "maccs":
                fp = MACCSkeys.GenMACCSKeys(mol)
            elif fp_name == "morgan_count":
                # Unary encoding: binary Tanimoto equals clipped count min-max Tanimoto.
                fp = DataStructs.ExplicitBitVect(2048 * 8)
                for bit, count in g2048.GetCountFingerprint(mol).GetNonzeroElements().items():
                    for j in range(min(int(count), 8)):
                        fp.SetBit(int(bit) * 8 + j)
            else:
                raise ValueError(f"Unknown fingerprint: {fp_name}")
            out.append(fp)
        return out

    def tanimoto_median(fps):
        valid = [f for f in fps if f is not None]
        if len(valid) < 2:
            return np.nan
        sims = []
        for i in range(len(valid)):
            for j in range(i + 1, len(valid)):
                sims.append(DataStructs.TanimotoSimilarity(valid[i], valid[j]))
        return float(np.median(sims)) if sims else np.nan

    def f50_of(scaffolds):
        if len(scaffolds) < 1:
            return np.nan
        sc = pd.Series([x for x in scaffolds if x], dtype=str).value_counts()
        if len(sc) == 0:
            return np.nan
        return float(int(np.searchsorted(np.cumsum(sc.values) / sc.sum(), 0.5) + 1) / len(sc))

    groups = [g for g in GROUP_ORDER if (df["group"] == g).any()]
    rng = np.random.default_rng(seed)
    plot_data = {fp: {} for fp in fp_names}
    audit=[]; qc=[]

    for g in groups:
        sub = df[df["group"] == g]
        n_g = len(sub)
        if n_g < 3:
            continue
        n_use = min(n_ref, n_g)
        scafs = [get_murcko(s) for s in sub["smiles"]]
        fps_dict = {fp: get_fps(sub["smiles"].tolist(), fp) for fp in fp_names}

        for fp, vectors in fps_dict.items():
            for smi,v in zip(sub.smiles,vectors):
                if v is not None: qc.append(dict(group=g,smiles=smi,fingerprint=fp,length=v.GetNumBits(),active=v.GetNumOnBits(),sha256=hashlib.sha256(v.ToBitString().encode()).hexdigest()))
        boot_f50, boot_tc = [], {fp: [] for fp in fp_names}
        for rep in range(n_boot):
            bi = rng.choice(n_g, n_use, replace=False)
            selected=[scafs[i] for i in bi]
            boot_f50.append(f50_of(selected))
            audit.append(dict(group=g,repeat=rep,m=n_use,Sd=len(set(selected)-{""})/n_use,F50_nonempty=boot_f50[-1]))
            for fp in fp_names:
                boot_tc[fp].append(tanimoto_median([fps_dict[fp][i] for i in bi]))

        f50_arr = np.array(boot_f50, float)
        f50_arr = f50_arr[np.isfinite(f50_arr)]
        f50_med = float(np.median(f50_arr)) if len(f50_arr) else np.nan
        f50_lo = float(np.percentile(f50_arr, 2.5)) if len(f50_arr) else np.nan
        f50_hi = float(np.percentile(f50_arr, 97.5)) if len(f50_arr) else np.nan

        for fp in fp_names:
            arr = np.array(boot_tc[fp], float)
            arr = arr[np.isfinite(arr)]
            tc_med = float(np.median(arr)) if len(arr) else np.nan
            tc_lo = float(np.percentile(arr, 2.5)) if len(arr) else np.nan
            tc_hi = float(np.percentile(arr, 97.5)) if len(arr) else np.nan
            plot_data[fp][g] = (tc_med, tc_lo, tc_hi, f50_med, f50_lo, f50_hi)

    od=Path(path).parent.parent
    pd.DataFrame(qc).to_csv(od/"fingerprint_qc.csv",index=False)
    pd.DataFrame(audit).to_csv(od/"rarefaction_Sd_F50.csv",index=False)
    pd.DataFrame(audit).groupby("group")[["Sd","F50_nonempty"]].quantile([.025,.5,.975]).to_csv(od/"rarefaction_percentiles.csv")
    cdp_rows = [
        dict(fingerprint=fp, group=g, tc_median=v[0], tc_p025=v[1],
             tc_p975=v[2], f50_median=v[3], f50_p025=v[4], f50_p975=v[5],
             n_subsamples=n_boot, subsample_size=min(n_ref, int((df["group"] == g).sum())), seed=seed)
        for fp in fp_names for g, v in plot_data[fp].items()
    ]
    pd.DataFrame(cdp_rows).to_csv(Path(path).parent.parent / "cdp_summary.csv", index=False)

    panel_titles = {"ecfp4": "(a) ECFP4", "rdkit_fp": "(b) RDKit-FP",
                    "morgan_count": "(c) Morgan counts", "maccs": "(d) MACCS"}
    xlab = {"ecfp4": "Median intra-set Tc (ECFP4)", "rdkit_fp": "Median intra-set Tc (RDKit-FP)",
            "morgan_count": "Median intra-set Tc (Morgan counts)", "maccs": "Median intra-set Tc (MACCS)"}
    style = {
        "CM": dict(c="#de2d26", marker="o", label="Literature – CM (QSAR)"),
        "AIM": dict(c="#984ea3", marker="^", label="Literature – AIM (AI)"),
        "Approved": dict(c="#3182bd", marker="s", label="Approved (HIV)"),
        "ChEMBL": dict(c="#74c476", marker="o", label="ChEMBL (HIV)"),
        "DrugCentral": dict(c="#fdae6b", marker="x", label="DrugCentral"),
    }

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    legend_handles = {}
    for ax, fp in zip(axes, fp_names):
        for g in groups:
            if g not in plot_data[fp]:
                continue
            tc, tc_lo, tc_hi, f50, f_lo, f_hi = plot_data[fp][g]
            if not np.isfinite(tc) or not np.isfinite(f50):
                continue
            st = style.get(g, dict(c="gray", marker="o", label=g))
            xerr = np.array([[max(0.0, tc - tc_lo)], [max(0.0, tc_hi - tc)]])
            yerr = np.array([[max(0.0, f50 - f_lo)], [max(0.0, f_hi - f50)]])
            eb = ax.errorbar(tc, f50, xerr=xerr, yerr=yerr, fmt=st["marker"], color=st["c"],
                             ecolor=st["c"], elinewidth=1.2, capsize=3, markersize=9,
                             markeredgecolor=st["c"], markerfacecolor=st["c"], zorder=3)
            legend_handles[g] = eb
        ax.set_title(panel_titles[fp], fontsize=11, fontweight="bold", loc="left")
        ax.set_xlabel(xlab[fp], fontsize=9)
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel(f"Scaffold diversity, F50 (n = {n_ref})", fontsize=10)
    handles = [legend_handles[g] for g in groups if g in legend_handles]
    labels = [style[g]["label"] for g in groups if g in legend_handles]
    fig.legend(handles, labels, loc="lower center", ncol=min(5, len(handles)),
               fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.10), markerscale=1.1)
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)
    log(f"  [ok] {Path(path).name}.png (CDP)")


def fig_rare_rssds_combined(enr_df, rssds_dict, path, group_col="group", palette=None, labels=None, guide=False):
    """Three-panel figure using results from the same analysis stage."""
    palette = PALETTE if palette is None else palette
    labels = GROUP_LABEL if labels is None else labels
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    groups = list(dict.fromkeys(enr_df[group_col]))
    for ax, metric, ylabel, title in zip(axes[:2],
            ["fraction_rare", "enrichment"],
            ["Fraction with absent or rare scaffolds", "Enrichment factor"],
            ["A. Rare scaffold frequency", "B. Rare scaffold enrichment"]):
        for g in groups:
            sub = enr_df[enr_df[group_col] == g].sort_values("threshold")
            ax.plot(sub["threshold"], sub[metric], "o-", color=palette[g],
                    label=labels.get(g, g), lw=2)
        ax.set_xlabel("Rarity threshold (≤ k occurrences in reference)", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
    axes[1].axhline(1.0, color="gray", ls="--", lw=0.8)
    ax = axes[2]
    for g, df in rssds_dict.items():
        if len(df):
            x = np.sort(df["RSSDS"].values)
            ax.step(x, np.arange(1, len(x)+1)/len(x), where="post",
                    label=f"{labels.get(g, g)} (n={len(x)})", color=palette[g], lw=2)
    ax.set_xlabel("Rare Scaffold Structural Divergence Score (RSSDS)", fontsize=9)
    ax.set_ylabel("ECDF")
    ax.set_title("C. Structural divergence", fontweight="bold")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
    savefig(fig, path, pdf=True)






def fig_rare_props(prop_df, path):
    """Violin plots of physicochemical properties for rare-scaffold molecules."""
    if len(prop_df) == 0:
        return
    groups = [g for g in GROUP_ORDER if (prop_df["group"] == g).sum() > 1]
    if len(groups) < 2:
        return
    props = ["MW", "logP", "TPSA", "fsp3", "BertzCT", "nRings"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, p in zip(axes.ravel(), props):
        data = [prop_df.loc[prop_df["group"] == g, p].dropna().values for g in groups]
        parts = ax.violinplot(data, showmeans=True, showextrema=True)
        for i, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(PALETTE[groups[i]])
            pc.set_alpha(0.7)
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels([GROUP_LABEL.get(g, g) for g in groups], fontsize=7, rotation=15)
        ax.set_title(p, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Physicochemical properties of molecules bearing rare scaffolds", fontweight="bold")
    fig.tight_layout()
    savefig(fig, path, pdf=True)


# #############################################################################
# PART B - NOVELTY: RARE AND NETWORK STAGES
# Stage-specific settings use the NC_ prefix.
# #############################################################################
NC_PALETTE = {
    "AIM": "#984ea3", "CM": "#de2d26", "Literature": "#6a3d9a",
    "Approved": "#3182bd", "ChEMBL": "#74c476", "DrugCentral": "#fdae6b",
}


NC_GROUP_ORDER = ["AIM", "CM", "Approved", "ChEMBL", "DrugCentral"]


NC_GROUP_SET = {"AIM": "Literature", "CM": "Literature", "Approved": "Approved",
             "ChEMBL": "ChEMBL", "DrugCentral": "DrugCentral"}


NC_SET_ORDER = ["Literature", "Approved", "ChEMBL", "DrugCentral"]


SET_LABEL = {"Literature": "Literature", "Approved": "Approved",
             "ChEMBL": "ChEMBL", "DrugCentral": "DrugCentral"}


NC_REF_POLICY = {
    "Literature": ["Approved", "ChEMBL", "DrugCentral"],
    "Approved":   ["Literature", "ChEMBL", "DrugCentral"],
    "ChEMBL":     ["Literature", "Approved"],
    "DrugCentral":     ["Literature", "Approved"],
}


FORBIDDEN = {frozenset(("ChEMBL", "DrugCentral"))}


NC_RARITY_THRESHOLDS = [1, 2, 3, 5]




NC_RANDOM_STATE = DEFAULT_SEED


def banner(title):
    log("\n" + "=" * 70)
    log(title)
    log("=" * 70)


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
    return frozenset((str(a), str(b))) in FORBIDDEN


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
    return [s for s in NC_SET_ORDER if (df["set"] == s).any()]


def present_groups(df):
    return [g for g in NC_GROUP_ORDER if (df["group"] == g).any()]


def ref_for_set(df, sname):
    return df[df["set"].isin(NC_REF_POLICY[sname])].drop_duplicates("inchikey")


def ref_desc(sname):
    return "+".join(SET_LABEL[s] for s in NC_REF_POLICY[sname])


def overlap_report(df, out):
    """Overlap of every pair of sets with Literature/Approved (ChEMBL-DrugCentral not reported)."""
    log("\n--- Overlap (InChIKey) in curated Step 1 registry ---")
    keys = {s: set(df.loc[df["set"] == s, "inchikey"]) for s in NC_SET_ORDER}
    rows = []
    for i, a in enumerate(NC_SET_ORDER):
        for b in NC_SET_ORDER[i + 1:]:
            if is_forbidden(a, b):
                continue
            inter = len(keys[a] & keys[b])
            log(f"  {SET_LABEL[a]} ∩ {SET_LABEL[b]}: {inter}")
            rows.append({"set_a": SET_LABEL[a], "set_b": SET_LABEL[b], "shared": inter})
    pd.DataFrame(rows).to_csv(out / "overlap_before_filtering.csv", index=False)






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
        s = NC_GROUP_SET[g]
        log(f"  {g:9s} n={len(scafs[g]):5d}  background=[{ref_desc(s)}] "
            f"unique scaffolds={len(bg_by_set[s])}")

    primary=out.parent / '01 - scaffold analysis'
    enrich=pd.read_csv(primary/'rare_scaffold_enrichment.csv').rename(columns={'group':'Set'})
    enrich.to_csv(od/'rare_scaffold_enrichment.csv',index=False)
    rssds={g:pd.read_csv(primary/f'rssds_{g}.csv') if (primary/f'rssds_{g}.csv').exists() else pd.DataFrame() for g in groups}
    rare_all={g:rssds[g].scaffold.tolist() if len(rssds[g]) else [] for g in groups}
    for g,z in rssds.items():
        if len(z): z.to_csv(od/f'rssds_{g}.csv',index=False)
    vals = {g: rssds[g]["RSSDS"].values for g in groups if len(rssds[g])}
    pair_tests(vals).to_csv(od / "rssds_pairwise_tests.csv", index=False)
    p_rssds = mwu(vals.get("AIM", []), vals.get("CM", []))
    log(f"  RSSDS AIM vs CM: p={p_rssds:.4g}")

    # Combined figure is generated once in scaffold_analysis.

    # ---- properties of molecules bearing rare scaffolds ----
    prop_df=pd.read_csv(primary/'rare_scaffold_molecules_props.csv') if (primary/'rare_scaffold_molecules_props.csv').exists() else pd.DataFrame()
    if len(prop_df):
        prop_df=prop_df.rename(columns={'MolLogP':'logP','Fsp3':'fsp3','nRings':'nRings'})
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
                    pc.set_facecolor(NC_PALETTE[pg[i]])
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
    rng = np.random.default_rng(NC_RANDOM_STATE)

    df=df.copy(); df["scaffold"]=[get_murcko(x) for x in df.smiles]
    eligible=set(map(tuple,frequency_table(df).query("frequency <= @th")[["group","scaffold"]].to_numpy()))
    nodes = {}
    for g in groups:
        smiles = df.loc[df["group"] == g, "smiles"].tolist()
        if len(smiles) > net_max:
            smiles = [smiles[i] for i in rng.choice(len(smiles), size=net_max, replace=False)]
        bg = bg_by_set[NC_GROUP_SET[g]]
        for smi in smiles:
            sc = get_murcko(smi)
            if sc and (g,sc) in eligible:
                nodes.setdefault(sc, {x: 0 for x in groups})[g] += 1
    if len(nodes) < 5:
        log("  Too few rare scaffolds for a network")
        return {}
    log(f"  Rare scaffolds in network: {len(nodes)} (max {net_max} molecules/group sampled)")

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
        comms = list(nx_comm.louvain_communities(G, seed=NC_RANDOM_STATE, weight="weight"))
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

    fig, ax = plt.subplots(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=NC_RANDOM_STATE, k=0.6)
    colors = [NC_PALETTE.get(G.nodes[n]["dominant"], "#999999") for n in G.nodes]
    sizes = [60 + 35 * G.nodes[n]["size"] for n in G.nodes]
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=sizes, alpha=0.85, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.25, width=0.8, ax=ax)
    handles = [Patch(color=NC_PALETTE[g], label=g) for g in groups] + [Patch(color="#999999", label="mixed")]
    ax.legend(handles=handles, frameon=False, loc="lower left")
    ax.set_title(f"Rare scaffold similarity network (Tc≥{tc_threshold}) - {len(comms)} communities",
                 fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    savefig(fig, str(od / "fig_rare_scaffold_network"), pdf=True)

    summ = {"network_nodes": G.number_of_nodes(), "network_edges": G.number_of_edges(),
            "network_communities": len(comms)}
    for g in groups + ["mixed"]:
        summ[f"communities_{g}_dominant"] = int((cdf["dominant"] == g).sum())
    return summ


# #############################################################################
# MAIN
# #############################################################################
def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return n


def revised_registry(data_dir):
    from step0e_molecular_registry import analysis_registry
    return analysis_registry(data_dir)[0]


def run_scaffold_stage(args, out):
    """Run scaffold analysis and generate its outputs."""
    od = out / "01 - scaffold analysis"
    od.mkdir(parents=True, exist_ok=True)
    fdir = od / "figures"
    fdir.mkdir(exist_ok=True)

    df = revised_registry(args.data_dir)
    df.to_csv(od / "dataset_filtered.csv", index=False)

    log("\n== 1-4. Scaffold counts, diversity Sd, shared/unique ==")
    d, stats_df = compute_scaffold_stats(df)
    frequency_table(d).to_csv(od/"scaffold_frequency_identity_excluded.csv",index=False)
    d.to_csv(od / "molecules_with_scaffolds.csv", index=False)
    stats_df.to_csv(od / "scaffold_diversity_stats.csv", index=False)
    log(stats_df.round(3).to_string(index=False))
    fig_combined_scaffolds(d, stats_df, str(fdir / "fig_scaffold_combined"))
    fig_cdp(df, str(fdir / "fig_cdp"), seed=args.seed)
    if not args.no_mcs:
        ref=d[d.set!='Literature'].drop_duplicates('inchikey'); bg=Counter(ref.scaffold)
        known=sorted(x for x,c in bg.items() if x and c>args.rarity_th)
        fps=[ecfp4(x) for x in known]; keep=[i for i,x in enumerate(fps) if x is not None];known=[known[i] for i in keep];fps=[fps[i] for i in keep]
        queries=sorted({x for x in d.loc[d.set=='Literature','scaffold'] if x and bg[x]<=args.rarity_th})
        rng=np.random.default_rng(args.seed); queries=rng.choice(queries,min(20,len(queries)),replace=False)
        rows=[]
        for q in queries:
            for top in (50,100,200,500):
                rows.append(dict(scaffold=q,topn=top,mcs_coverage=max_mcs_sim(q,known,fps,topn=top)))
        pd.DataFrame(rows).to_csv(od/'mcs_topn_sensitivity.csv',index=False)

    log("\n== 5-7. Rare scaffolds, enrichment, Fisher & permutation ==")
    enr_df = rare_scaffold_analysis(d, RARITY_THRESHOLDS, args.n_perm, args.seed)
    enr_df.to_csv(od / "rare_scaffold_enrichment.csv", index=False)
    enr_df[["group","threshold","n_molecules","n_absent","n_rare_shared","n_nonrare_mols"]].to_csv(od/"absent_vs_rare.csv",index=False)
    log(enr_df.round(3).to_string(index=False))
    # Combined figure is saved after RSSDS is calculated.

    log("\n== 8. RSSDS ==")
    rssds_dict = compute_rssds(d, args.rarity_th, not args.no_mcs,
                               args.sa_mcs_topn, args.sa_rssds_max, args.seed)
    raw=[v for z in rssds_dict.values() if len(z) for v in z.complexity_raw]
    (od/"rssds_parameters.json").write_text(json.dumps(dict(weights=[.35,.40,.25],complexity_min=min(raw) if raw else None,complexity_max=max(raw) if raw else None,topn=args.sa_mcs_topn,timeout=2,frequency_policy="minimum identity-excluded frequency per group/scaffold",candidate_policy="frequency > k; fallback all if fewer than 20",mcs=not args.no_mcs),indent=2))
    for g, rdf in rssds_dict.items():
        if len(rdf):
            rdf.to_csv(od / f"rssds_{g}.csv", index=False)
            log(f"  {g}: median RSSDS = {rdf['RSSDS'].median():.3f} (n={len(rdf)})")
    fig_rare_rssds_combined(enr_df, rssds_dict, str(fdir / "fig_rare_enrichment_rssds"), guide=False)

    log("\n== 9. Physicochemical descriptors of rare-scaffold molecules ==")
    prop_df = rare_molecule_props(d, args.rarity_th)
    if len(prop_df):
        prop_df.to_csv(od / "rare_scaffold_molecules_props.csv", index=False)
        fig_rare_props(prop_df, str(fdir / "fig_rare_props"))
        log(f"  Saved props for {len(prop_df)} molecules")
    return {"scaffold_stage": "done"}


def main():
    global NC_RANDOM_STATE
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--out", type=Path, default=result_root("2"))
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    ap.add_argument("--figure2-only", action="store_true", help="Regenerate Figure 2 from existing scaffold CSVs without MCS or other calculations")
    ap.add_argument("--check-only", action="store_true",
                    help="Validate dependencies and input files only")
    # shared settings
    ap.add_argument("--rarity-th", type=positive, default=2)
    ap.add_argument("--no-mcs", action="store_true",
                    help="Use Tanimoto instead of MCS for RSSDS (not allowed by the final protocol)")
    # scaffold (step2-bmf2)
    ap.add_argument("--sa-mcs-topn", type=int, default=100,
                    help="stage scaffold: MCS top-N (default 100)")
    ap.add_argument("--sa-rssds-max", type=int, default=0,
                    help="stage scaffold: maximum rare scaffolds for RSSDS (0 = all)")
    # rare / network (step2_1)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for rare/network")
    ap.add_argument("--n-perm", type=positive, default=1000, help="Resampling iterations for rare scaffolds")
    ap.add_argument("--mcs-topn", type=positive, default=100, help="stage rare: MCS top-N")
    ap.add_argument("--rssds-max", type=positive, default=300, help="stage rare: maximum RSSDS scaffolds")
    ap.add_argument("--net-max", type=positive, default=150)
    ap.add_argument("--tc-network", type=float, default=0.7)
    args = ap.parse_args()
    if args.sa_rssds_max != 0 or args.sa_mcs_topn != 100 or args.no_mcs: ap.error("Final protocol requires all rare scaffolds, top100 MCS and no --no-mcs")

    if not 0 <= args.tc_network <= 1:
        ap.error("--tc-network must be between 0 and 1")
    args.data_dir = args.data_dir.resolve()
    args.out = args.out.resolve()
    if args.figure2_only:
        od = args.out / "01 - scaffold analysis"
        d = pd.read_csv(od / "molecules_with_scaffolds.csv", keep_default_na=False)
        stats_df = pd.read_csv(od / "scaffold_diversity_stats.csv")
        for g in ("AIM", "CM"):
            q = d[d.group == g]
            r = stats_df.loc[stats_df.group == g].iloc[0]
            if len(q) != r.n_molecules or len(set(q.scaffold) - {""}) != r.n_unique_scaffolds:
                ap.error(f"Inconsistent scaffold statistics for {g}")
        fdir = od / "figures"
        fdir.mkdir(exist_ok=True)
        fig_combined_scaffolds(d, stats_df, str(fdir / "fig_scaffold_combined"))
        return 0
    files = ["results - step1/01 - dataset/ro5_physicochemical_descriptors.csv"]
    for name in files:
        if not (args.data_dir / name).is_file():
            ap.error(f"Missing input: {args.data_dir / name}")
    if "network" in args.stages and not HAS_NX:
        ap.exit(1, "Dependency error: networkx is required for the network stage\n"
                   "Run: python -m pip install networkx\n")

    np.random.seed(args.seed)
    NC_RANDOM_STATE = args.seed

    need_nc = any(s in args.stages for s in ("rare", "network"))
    df_nc = None
    if need_nc or args.check_only:
        raw = revised_registry(args.data_dir)
        df_nc = raw.copy()
        if set(NC_GROUP_ORDER) - set(df_nc["group"]):
            ap.error("All five groups must be present after filtering")
        print("\nInput validation OK. Groups in curated Step 1 registry:", flush=True)
        print(df_nc.groupby(["set", "group"]).size().to_string(), flush=True)
    if args.check_only:
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    nov = args.out / '02 - novelty'
    if need_nc:
        nov.mkdir(parents=True, exist_ok=True)
        overlap_report(raw, nov)
        df_nc.to_csv(nov / "dataset_after_filtering.csv", index=False)

    def version(p):
        try:
            return importlib.metadata.version(p)
        except Exception:
            return None
    pk = ["numpy", "pandas", "scipy", "matplotlib", "scikit-learn", "rdkit", "networkx"]
    config = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "cdp_morgan_counts": {"radius": 2, "features": 2048, "count_cap": 8, "similarity": "min-max Tanimoto"},
              "python": sys.version, "packages": {p: version(p) for p in pk},
              "input_sha256": {f: hashlib.sha256((args.data_dir / f).read_bytes()).hexdigest() for f in files},
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (result_file(args.out, '03 - execution', "run_parameters.json")).write_text(json.dumps(config, indent=2), encoding="utf-8")

    runners = {
        "scaffold": lambda: run_scaffold_stage(args, args.out),
        "rare": lambda: stage_rare(df_nc, nov, args.rarity_th, not args.no_mcs,
                                   args.mcs_topn, args.rssds_max),
        "network": lambda: stage_network(df_nc, nov, args.rarity_th, args.tc_network, args.net_max),
    }
    summary, status = {}, []
    stages=list(dict.fromkeys(args.stages))
    if "rare" in stages and "scaffold" not in stages: stages.insert(0,"scaffold")
    if "scaffold" in stages: stages.remove("scaffold"); stages.insert(0,"scaffold")
    for name in stages:
        started = time.time()
        try:
            result = runners[name]()
            summary.update(result or {})
            status.append({"stage": name, "status": "ok" if result else "no_results",
                           "seconds": time.time() - started})
        except Exception:
            error = traceback.format_exc()
            print(error, file=sys.stderr)
            (result_file(args.out, "03 - execution", f"error_{name}.txt")).write_text(error, encoding="utf-8")
            status.append({"stage": name, "status": "failed", "seconds": time.time() - started})
        (result_file(args.out, '03 - execution', "run_status.json")).write_text(json.dumps(status, indent=2), encoding="utf-8")
    pd.DataFrame(MCS_INCOMPLETE,columns=["query","candidate","topn","partial_atoms"]).to_csv(result_file(args.out, '04 - summary', "mcs_incomplete.csv"),index=False)
    pd.DataFrame([summary]).to_csv(result_file(args.out, '04 - summary', "summary_for_paper.csv"), index=False)

    bad = [s["stage"] for s in status if s["status"] != "ok"]
    if bad:
        print("Incomplete stages: " + ", ".join(bad), file=sys.stderr)
        return 1
    print(f"\nCompleted. Results: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
