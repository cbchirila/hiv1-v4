"""
Pipeline: deduplication -> six descriptors -> Ro5 classes -> statistics (section 3.1)

Run:   python step1_standardization_descriptors_ro5.py
Input files must be in the SAME directory as this script:
    123_cpds.smi, 32_appHIV.smi, 7530_chembl.smi, 4099_drugcentral.smi, CM_AIM.txt
Outputs are written to ./results - step1, including removed_compounds.csv and removal_summary.csv.

Requirements:  pip install rdkit pandas numpy scipy statsmodels matplotlib seaborn
"""
from step0d_result_layout import result_file, result_root
from step0c_pipeline_config import DEFAULT_SEED, write_seed_manifest
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Lipinski, rdMolDescriptors
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.stats import fisher_exact, kruskal, mannwhitneyu

import matplotlib.pyplot as plt
import seaborn as sns

RDLogger.DisableLog("rdApp.*")

# =============================================================================
# CONFIGURATION
# =============================================================================
HERE = Path(__file__).resolve().parent
OUT = result_root("1")
OUT.mkdir(exist_ok=True)

FILES = {                       # collection -> input file
    "Literature": "123_cpds.smi",
    "Approved": "32_appHIV.smi",
    "ChEMBL": "7530_chembl.smi",
    "DrugCentral": "4099_drugcentral.smi",
}
CM_AIM_FILE = "CM_AIM.txt"
SET_ORDER = ["Approved", "Literature", "ChEMBL", "DrugCentral"]
REFERENCE = "Literature"
DESCRIPTORS = ["MW", "SlogP", "HBD", "HBA", "TPSA", "NRotB"]
DEDUP_KEY = "full"              # "full" = complete InChIKey; "first_block" = connectivity block
EXTREME = ["EXbRo5", "PRo5"]
ALPHA = 0.05


def classify_ro5(p):
    """Table S2: mutually exclusive and exhaustive operational classes."""
    mw, lp, hbd, hba, tpsa, nrot = (float(p[d]) for d in DESCRIPTORS)
    if not np.isfinite([mw, lp, hbd, hba, tpsa, nrot]).all():
        raise ValueError("Non-finite descriptor in Table S2 classification")
    if mw <= 500:
        violations = sum((lp > 5, hbd > 5, hba > 10))
        return "Ro5" if violations <= 1 else "PRo5"
    if (mw <= 700 and 0 <= lp <= 7.5 and hbd <= 5 and hba <= 10
            and tpsa <= 200 and nrot <= 20):
        return "EXRo5"
    if (mw <= 1000 and -2 <= lp <= 10 and hbd <= 6 and hba <= 15
            and tpsa <= 250 and nrot <= 20):
        return "bRo5"
    # MW > 500 and at least one outer limit exceeded (OR).
    assert (mw > 1000 or lp < -2 or lp > 10 or hbd > 6 or hba > 15
            or tpsa > 250 or nrot > 20)
    return "EXbRo5"


def classification_self_test():
    cases = [
        ((500,5,5,10,200,20), "Ro5"),
        ((500,6,5,10,300,30), "Ro5"),
        ((500,6,6,10,100,10), "PRo5"),
        ((500,5,6,11,100,10), "PRo5"),
        ((500,6,5,11,100,10), "PRo5"),
        ((500,-3,5,10,100,10), "Ro5"),
        ((500.01,0,5,10,200,20), "EXRo5"),
        ((700,7.5,5,10,200,20), "EXRo5"),
        ((700.01,7.5,5,10,200,20), "bRo5"),
        ((650,-2,6,15,250,20), "bRo5"),
        ((1000,10,6,15,250,20), "bRo5"),
        ((1000.01,10,6,15,250,20), "EXbRo5"),
        ((650,-2.01,5,10,200,20), "EXbRo5"),
        ((650,10.01,5,10,200,20), "EXbRo5"),
        ((650,5,7,10,200,20), "EXbRo5"),
        ((650,5,5,16,200,20), "EXbRo5"),
        ((650,5,5,10,250.01,20), "EXbRo5"),
        ((650,5,5,10,200,21), "EXbRo5"),
    ]
    rows = []
    for values, expected in cases:
        d = dict(zip(DESCRIPTORS, values))
        actual = classify_ro5(d)
        if actual != expected:
            raise AssertionError((d, expected, actual))
        rows.append(dict(d, expected=expected, actual=actual, passed=True))
    return pd.DataFrame(rows)


# =============================================================================
# 1. Input parsing and standardization
# =============================================================================
_chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_uncharger = rdMolStandardize.Uncharger()


def read_smi(path):
    """Read first-column SMILES and an optional name; retain physical line and molecule-row numbers."""
    rows = []
    for line_number, ln in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = re.split(r"[\t ,;]+", ln, maxsplit=1)
        if parts[0].lower() in ("smiles", "canonical_smiles") and not rows:
            continue
        rows.append({"smiles": parts[0], "name": parts[1].strip() if len(parts) > 1 else "",
                     "input_row": len(rows) + 1, "input_line": line_number})
    df = pd.DataFrame(rows, columns=["smiles", "name", "input_row", "input_line"])
    df.index.name = "idx"
    return df


def standardize(smi):
    """Return (molecule, standardized SMILES, InChIKey), or None on failure."""
    result, _ = standardize_with_audit(smi)
    return result


def standardize_with_audit(smi):
    """Apply the original chemistry policy and identify the stage of any failure."""
    stage = "smiles_parsing"
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None, {"reason": "invalid_smiles", "failure_stage": stage,
                          "exception_type": "", "details": "RDKit could not parse the input SMILES."}
        stage = "largest_fragment_selection"
        mol = _chooser.choose(mol)
        stage = "uncharging"
        mol = _uncharger.uncharge(mol)
        stage = "sanitization"
        Chem.SanitizeMol(mol)
        stage = "inchikey_generation"
        key = Chem.MolToInchiKey(mol)
        if not key:
            return None, {"reason": "standardization_failed", "failure_stage": stage,
                          "exception_type": "", "details": "RDKit returned an empty InChIKey."}
        stage = "canonical_smiles_generation"
        smiles = Chem.MolToSmiles(mol)
    except Exception as exc:
        return None, {"reason": "invalid_smiles" if stage == "smiles_parsing" else "standardization_failed",
                      "failure_stage": stage, "exception_type": type(exc).__name__, "details": str(exc)}
    return (mol, smiles, key), None


def dedup_key(key):
    return key if DEDUP_KEY == "full" else key.split("-")[0]


# =============================================================================
# 2. CM / AIM
# =============================================================================
LABEL = re.compile(r"^(cm|aim)$", re.I)


def parse_cm_aim(path, lit):
    """
    Accept: (a) 'identifier <tab/space> CM|AIM' on each line;
             (b) sections: a 'CM' / 'AIM' / 'CM:' line followed by identifiers;
             (c) one label per line, in the same order as the .smi file.
    An identifier may be the name from the .smi file or a SMILES string.
    """
    lines = [l.strip() for l in Path(path).read_text(encoding="utf-8-sig").splitlines()
             if l.strip() and not l.strip().startswith("#")]
    toks = [[x for x in re.split(r"[\t ,;:]+", l) if x] for l in lines]
    method = pd.Series([None] * len(lit), index=lit.index, dtype=object)

    if len(toks) == len(lit) and all(len(t) == 1 and LABEL.match(t[0]) for t in toks):
        method[:] = [t[0].upper() for t in toks]
        print("CM_AIM.txt: positional labels (same order as the .smi file).")
        return method

    by_name = {str(n).strip().lower(): i for i, n in zip(lit.index, lit["name"]) if str(n).strip()}
    by_smi = {s: i for i, s in zip(lit.index, lit["smiles"])}
    by_key = {k: i for i, k in zip(lit.index, lit["inchikey"]) if isinstance(k, str)}

    def find(ids):
        for t in ids:
            if t.lower() in by_name:
                return by_name[t.lower()]
            if t in by_smi:
                return by_smi[t]
        for t in ids:
            if len(t) > 3:
                r = standardize(t)
                if r and r[2] in by_key:
                    return by_key[r[2]]
        return None

    section = None
    skipped = 0
    for t in toks:
        labs = [x for x in t if LABEL.match(x)]
        ids = [x for x in t if not LABEL.match(x)]
        i = find(ids) if ids else None
        if labs and i is None:           # section heading (e.g. "CM" or "CM compounds")
            section = labs[0].upper()
            continue
        label = labs[0].upper() if labs else section
        if i is None or label is None:
            skipped += 1                  # header or unrecognized line
            continue
        method[i] = label
    if skipped:
        print(f"CM_AIM.txt: {skipped} unrecognized lines (headers or unmatched identifiers).")
    return method


# =============================================================================
# 3. Descriptors
# =============================================================================
def descriptors(mol):
    return {
        "MW": Descriptors.MolWt(mol),
        "SlogP": Crippen.MolLogP(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "NRotB": Lipinski.NumRotatableBonds(mol),
    }


REMOVAL_COLUMNS = [
    "set", "source_file", "input_row", "input_line", "name", "smiles",
    "smiles_std", "inchikey", "method", "reason", "failure_stage",
    "exception_type", "details", "duplicate_of_input_row", "duplicate_of_input_line",
    "duplicate_of_name", "retained_set", "retained_source_file", "retained_input_row",
    "retained_input_line", "retained_name", "retained_smiles_std", "retained_inchikey",
    "matching_retained_sets", "n_matching_retained_records",
]


def build_dataset(return_removed=False):
    """Build the dataset; optionally return the per-record removal audit as a fourth item."""
    log, frames, kept_keys = [], [], {}
    removed, retained_records = [], {}

    def removal_record(row, set_name, source_file, reason, details, **extra):
        record = {"set": set_name, "source_file": source_file,
                  "input_row": int(row.input_row), "input_line": int(row.input_line),
                  "name": row["name"], "smiles": row.smiles,
                  "smiles_std": row.smiles_std or "", "inchikey": row.inchikey or "",
                  "method": row.method if pd.notna(row.method) else "",
                  "reason": reason, "details": details, "_dkey": dedup_key(row.inchikey) if row.inchikey else None}
        record.update(extra)
        removed.append(record)
    for s in ["Literature", "Approved", "ChEMBL", "DrugCentral"]:     # collection order matters for DrugCentral
        path = HERE / FILES[s]
        if not path.exists():
            sys.exit(f"Missing input file: {path}")
        raw = read_smi(path)
        n_raw = len(raw)

        if raw.empty:
            raise ValueError(f"No molecule records found in {path}")
        audited = raw["smiles"].map(standardize_with_audit)
        std = audited.map(lambda item: item[0])
        raw["ok"] = std.notna()
        raw["smiles_std"] = [x[1] if x else None for x in std]
        raw["inchikey"] = [x[2] if x else None for x in std]
        n_invalid = int((~raw["ok"]).sum())

        if s == REFERENCE:
            cm_path = HERE / CM_AIM_FILE
            raw["method"] = parse_cm_aim(cm_path, raw) if cm_path.exists() else None
            if not cm_path.exists():
                print(f"[!] {CM_AIM_FILE} is missing; CM vs AIM analysis is skipped.")
        else:
            raw["method"] = None

        for idx, row in raw.loc[~raw["ok"]].iterrows():
            failure = audited.loc[idx][1]
            removal_record(row, s, FILES[s], **failure)

        valid = raw[raw["ok"]].copy()
        valid["dkey"] = valid["inchikey"].map(dedup_key)
        before = len(valid)
        first_by_key = valid.drop_duplicates("dkey", keep="first").set_index("dkey")
        for _, row in valid.loc[valid.duplicated("dkey", keep="first")].iterrows():
            first = first_by_key.loc[row.dkey]
            removal_record(row, s, FILES[s], "intra_set_duplicate",
                           "Duplicate within this collection; the first input record was selected.",
                           duplicate_of_input_row=int(first.input_row),
                           duplicate_of_input_line=int(first.input_line), duplicate_of_name=first["name"])
        valid = valid.drop_duplicates("dkey", keep="first")
        n_intra = before - len(valid)

        n_shared = 0
        if s == "DrugCentral":                                          # exclude structures retained in the other collections
            shared = set().union(*[kept_keys[k] for k in ["Literature", "Approved", "ChEMBL"]])
            mask = valid["dkey"].isin(shared)
            n_shared = int(mask.sum())
            for _, row in valid.loc[mask].iterrows():
                removal_record(row, s, FILES[s], "shared_with_other_sets",
                               "DrugCentral record excluded because its deduplication key occurs in a retained Literature, Approved, or ChEMBL record.")
            valid = valid[~mask]
        kept_keys[s] = set(valid["dkey"])
        for _, row in valid.iterrows():
            retained_records.setdefault(row.dkey, []).append({
                "set": s, "source_file": FILES[s], "input_row": int(row.input_row),
                "input_line": int(row.input_line), "name": row["name"],
                "smiles_std": row.smiles_std, "inchikey": row.inchikey})

        # Calculate descriptors
        mols = [std.loc[idx][0] for idx in valid.index]
        d = pd.DataFrame([descriptors(m) for m in mols], index=valid.index)
        out = pd.concat([valid[["name", "smiles", "input_row", "input_line", "smiles_std", "inchikey", "method"]], d], axis=1)
        out.insert(0, "set", s)
        frames.append(out)
        log.append({"set": s, "n_input": n_raw, "n_invalid": n_invalid,
                    "n_intra_duplicates": n_intra, "n_removed_shared_with_other_sets": n_shared,
                    "n_final": len(out)})

    ds = pd.concat(frames, ignore_index=True)
    ds["ro5_class"] = ds.apply(classify_ro5, axis=1)

    log = pd.DataFrame(log)
    overlap = {
        "literature & approved": len(kept_keys["Literature"] & kept_keys["Approved"]),
        "literature & chembl": len(kept_keys["Literature"] & kept_keys["ChEMBL"]),
        "approved & chembl": len(kept_keys["Approved"] & kept_keys["ChEMBL"]),
    }
    for record in removed:
        matches = retained_records.get(record.pop("_dkey"), [])
        if matches:
            # Prefer the survivor in the same collection; otherwise resolve to a final reference record.
            representative = next((r for r in matches if r["set"] == record["set"]), matches[0])
            record.update({f"retained_{key}": value for key, value in representative.items()})
            record["matching_retained_sets"] = ";".join(dict.fromkeys(r["set"] for r in matches))
        record["n_matching_retained_records"] = len(matches)
    removal_audit = pd.DataFrame(removed).reindex(columns=REMOVAL_COLUMNS)
    for column in ["input_row", "input_line", "duplicate_of_input_row", "duplicate_of_input_line",
                   "retained_input_row", "retained_input_line", "n_matching_retained_records"]:
        removal_audit[column] = pd.array(removal_audit[column], dtype="Int64")
    if return_removed:
        return ds, log, overlap, removal_audit
    return ds, log, overlap


def export_removal_report(log, removed, output_dir):
    """Validate the audit against the curation totals before writing the reports."""
    expected_reasons = {
        "n_invalid": ("invalid_smiles", "standardization_failed"),
        "n_intra_duplicates": ("intra_set_duplicate",),
        "n_removed_shared_with_other_sets": ("shared_with_other_sets",),
    }
    if removed.duplicated(["set", "input_row"]).any():
        raise ValueError("A molecule record was assigned more than one removal reason.")
    for row in log.itertuples(index=False):
        subset = removed.loc[removed["set"].eq(row.set)]
        for column, reasons in expected_reasons.items():
            actual = int(subset.reason.isin(reasons).sum())
            if actual != getattr(row, column):
                raise ValueError(f"Removal audit mismatch for {row.set}: {column}={actual}, expected {getattr(row, column)}")
        if row.n_input != row.n_final + len(subset):
            raise ValueError(f"Input/final/removal counts do not balance for {row.set}")
    duplicates = removed.reason.isin(["intra_set_duplicate", "shared_with_other_sets"])
    if removed.loc[duplicates, "retained_inchikey"].isna().any():
        raise ValueError("A removed duplicate has no representative in the final dataset.")
    summary = removed.groupby(["set", "reason"], sort=False).size().reset_index(name="n_removed")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    removed.to_csv(result_file(output_dir, '02 - curation audit', "removed_compounds.csv"), index=False)
    summary.to_csv(result_file(output_dir, '02 - curation audit', "removal_summary.csv"), index=False)


# =============================================================================
# 4. Statistics
# =============================================================================
def cliffs_delta(x, y):
    u = mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1


def effect_label(d):
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def descriptor_tests(df, pairs, with_kruskal):
    from statsmodels.stats.multitest import multipletests

    rows = []
    for d in DESCRIPTORS:
        kw_p = np.nan
        if with_kruskal:
            kw_p = kruskal(*[df.loc[df["set"] == s, d].values for s in SET_ORDER]).pvalue
        for a, b, ga, gb in pairs:
            x, y = ga[d].values, gb[d].values
            u, p = mannwhitneyu(x, y, alternative="two-sided")
            delta = cliffs_delta(x, y)
            rows.append({"descriptor": d, "comparison": f"{a} vs {b}", "n1": len(x), "n2": len(y),
                         "median1": np.median(x), "median2": np.median(y), "U": u, "p_raw": p,
                         "cliffs_delta": delta, "effect": effect_label(delta), "kruskal_p": kw_p})
    res = pd.DataFrame(rows)
    res["p_BH"] = multipletests(res["p_raw"], method="fdr_bh")[1]
    res["significant"] = res["p_BH"] < ALPHA
    return res


def class_tests(pairs, classes):
    from statsmodels.stats.multitest import multipletests

    rows = []
    tests = [(c, lambda v, c=c: v == c) for c in classes]
    if any(c in classes for c in EXTREME):
        tests.append(("+".join(EXTREME), lambda v: v.isin(EXTREME)))
    for a, b, ga, gb in pairs:
        for label, f in tests:
            ka, kb = int(f(ga["ro5_class"]).sum()), int(f(gb["ro5_class"]).sum())
            odds, p = fisher_exact([[ka, len(ga) - ka], [kb, len(gb) - kb]], alternative="two-sided")
            rows.append({"comparison": f"{a} vs {b}", "class": label,
                         "count1": ka, "n1": len(ga), "pct1": 100 * ka / len(ga),
                         "count2": kb, "n2": len(gb), "pct2": 100 * kb / len(gb),
                         "odds_ratio": odds, "p_raw": p})
    res = pd.DataFrame(rows)
    res["p_BH"] = multipletests(res["p_raw"], method="fdr_bh")[1]
    res["significant"] = res["p_BH"] < ALPHA
    return res


def generate_figures(ds, sd=None, sc=None):
    """Combined figure: descriptors and Ro5 classes for all collections and CM vs AIM."""
    sns.set_style("whitegrid")
    sns.set_context("notebook", font_scale=0.9)
    plt.rcParams["font.family"] = "sans-serif"

    class_order = [c for c in ["Ro5", "EXRo5", "bRo5", "EXbRo5", "PRo5"] if c in ds["ro5_class"].unique()]
    cmap = plt.cm.Set2
    class_colors = {cls: cmap(i / max(len(class_order) - 1, 1)) for i, cls in enumerate(class_order)}

    # ==================== COMBINED FIGURE ====================
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 1],
                          width_ratios=[1, 1, 1, 1.45],
                          hspace=0.45, wspace=0.32,
                          left=0.05, right=0.93, top=0.94, bottom=0.06)

    # ----- A. Descriptors for all collections (rows 0-1) -----
    axes_a = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
    for ax, desc in zip(axes_a, DESCRIPTORS):
        set_colors = {
            "Approved": "#66c2a5",
            "Literature": "#d95f02",   # brown-orange (Literature)
            "ChEMBL": "#7570b3",
            "DrugCentral": "#e7298a",
        }
        sns.boxplot(data=ds, x="set", y=desc, order=SET_ORDER, ax=ax,
                    palette=set_colors, showfliers=False, width=0.58,
                    hue="set", legend=False, linewidth=0.75)
        sns.stripplot(data=ds, x="set", y=desc, order=SET_ORDER, ax=ax,
                      color="0.25", size=1.8, alpha=0.3, jitter=0.2)
        ax.set_title(desc, fontweight="bold", fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel(desc, fontsize=9)
        ax.tick_params(axis="x", labelsize=7, rotation=10)
        ax.tick_params(axis="y", labelsize=7)

    fig.text(0.28, 0.97, "A. Physicochemical descriptors (All sets)",
             fontsize=13, fontweight="bold", ha="center")

    # ----- B. Ro5 classes for all collections (upper right, two rows) -----
    ax_b = fig.add_subplot(gs[0:2, 3])
    counts = ds.groupby(["set", "ro5_class"]).size().unstack(fill_value=0)
    counts = counts.reindex(SET_ORDER).reindex(columns=class_order, fill_value=0)
    totals = counts.sum(axis=1)
    pct = counts.div(totals, axis=0) * 100

    bottom = np.zeros(len(SET_ORDER))
    for cls in class_order:
        vals = pct[cls].values
        ax_b.bar(SET_ORDER, vals, bottom=bottom,
                 color=class_colors[cls], edgecolor="white", linewidth=0.5,
                 width=0.62, label=cls)
        for i, (v, c) in enumerate(zip(vals, counts[cls].values)):
            if c > 0:  # show small percentages as well (including PRo5)
                label = f"{v:.1f}%\n(n={int(c)})" if v >= 1.5 else f"{v:.1f}%"
                ax_b.text(i, bottom[i] + max(v / 2, 0.4), label,
                          ha="center", va="center", fontsize=6.2, color="black")
        bottom += vals

    ax_b.set_ylabel("% of compounds", fontsize=10)
    ax_b.set_ylim(0, 110)
    ax_b.set_title("B. Ro5 classes (All sets)", fontweight="bold", fontsize=12, pad=10)
    ax_b.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
    ax_b.tick_params(axis="x", labelsize=8)
    ax_b.grid(axis="y", alpha=0.35)

    # ----- C. CM vs AIM descriptors (rows 2-3) -----
    lit = ds[ds["set"] == REFERENCE]
    cm_aim = lit[lit["method"].isin(["CM", "AIM"])].copy()
    has_cm_aim = len(cm_aim) >= 4 and cm_aim["method"].nunique() == 2

    if has_cm_aim:
        axes_c = [fig.add_subplot(gs[i, j]) for i in range(2, 4) for j in range(3)]
        for ax, desc in zip(axes_c, DESCRIPTORS):
            # shades of the Literature color (brown-orange #d95f02)
            cm_aim_colors = {
                "CM": "#a65c00",   # darker brown
                "AIM": "#e69f00",  # lighter orange
            }
            sns.boxplot(data=cm_aim, x="method", y=desc, order=["CM", "AIM"], ax=ax,
                        palette=cm_aim_colors,
                        showfliers=False, width=0.5, hue="method", legend=False, linewidth=0.75)
            sns.stripplot(data=cm_aim, x="method", y=desc, order=["CM", "AIM"], ax=ax,
                          color="0.25", size=2.4, alpha=0.4, jitter=0.12)
            ax.set_title(desc, fontweight="bold", fontsize=11)
            ax.set_xlabel("")
            ax.set_ylabel(desc, fontsize=9)
            ax.tick_params(axis="x", labelsize=8)
            ax.tick_params(axis="y", labelsize=7)

        fig.text(0.28, 0.49, "C. Physicochemical descriptors (CM vs AIM)",
                 fontsize=13, fontweight="bold", ha="center")

        # ----- D. Ro5 CM vs AIM -----
        ax_d = fig.add_subplot(gs[2:4, 3])
        counts_ca = cm_aim.groupby(["method", "ro5_class"]).size().unstack(fill_value=0)
        counts_ca = counts_ca.reindex(["CM", "AIM"]).reindex(columns=class_order, fill_value=0)
        totals_ca = counts_ca.sum(axis=1)
        pct_ca = counts_ca.div(totals_ca, axis=0) * 100

        bottom = np.zeros(2)
        for cls in class_order:
            vals = pct_ca[cls].values
            ax_d.bar(["CM", "AIM"], vals, bottom=bottom,
                     color=class_colors[cls], edgecolor="white", linewidth=0.5,
                     width=0.48, label=cls)
            for i, (v, c) in enumerate(zip(vals, counts_ca[cls].values)):
                if c > 0:
                    label = f"{v:.1f}%\n(n={int(c)})" if v >= 1.5 else f"{v:.1f}%"
                    ax_d.text(i, bottom[i] + max(v / 2, 0.4), label,
                              ha="center", va="center", fontsize=6.5, color="black")
            bottom += vals

        ax_d.set_ylabel("% of compounds", fontsize=10)
        ax_d.set_ylim(0, 110)
        ax_d.set_title("D. Ro5 classes (CM vs AIM)", fontweight="bold", fontsize=12, pad=10)
        ax_d.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
        ax_d.tick_params(axis="x", labelsize=9)
        ax_d.grid(axis="y", alpha=0.35)
    else:
        fig.text(0.28, 0.48, "(CM vs AIM omitted: insufficient labels)", fontsize=11, ha="center", color="gray")

    fig.savefig(result_file(OUT, '06 - figures', "fig_combined.png"), dpi=300, bbox_inches="tight")
    fig.savefig(result_file(OUT, '06 - figures', "fig_combined.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  -> fig_combined.png   (combined figure)")
    print(f"Figures saved to: {OUT}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curation-only", action="store_true",
                        help="Export the curated dataset and removal reports without statistical tests or figures.")
    args = parser.parse_args()
    classification_self_test().to_csv(result_file(OUT, '03 - Ro5 classification', "table_s2_boundary_tests.csv"), index=False)
    ds, log, overlap, removed = build_dataset(return_removed=True)
    export_removal_report(log, removed, OUT)
    ds.to_csv(result_file(OUT, '01 - dataset', "ro5_physicochemical_descriptors.csv"), index=False)
    log.to_csv(result_file(OUT, '02 - curation audit', "dedup_log.csv"), index=False)
    print(f"Removal audit: {len(removed)} excluded records; see removed_compounds.csv and removal_summary.csv.")
    if args.curation_only:
        print(log.to_string(index=False))
        print(f"Curation completed. Results are in: {OUT}")
        return
    from statsmodels.stats.multitest import multipletests

    for group in ["set", "method"]:
        sub = ds if group == "set" else ds[ds["set"] == REFERENCE]
        counts = pd.crosstab(sub[group], sub["ro5_class"]).reindex(columns=["Ro5", "EXRo5", "bRo5", "EXbRo5", "PRo5"], fill_value=0)
        counts.to_csv(result_file(OUT, "03 - Ro5 classification", f"ro5_counts_by_{group}.csv"))
        (100 * counts.div(counts.sum(axis=1), axis=0)).to_csv(result_file(OUT, "03 - Ro5 classification", f"ro5_percentages_by_{group}.csv"))
    print("\n=== Deduplication ===")
    print(log.to_string(index=False))
    print("Overlaps (after within-collection deduplication):", overlap)

    assert ds.ro5_class.notna().all()
    labels = ds.loc[ds.set == 'Literature', 'method']
    if not labels.isin(['CM', 'AIM']).all() or set(labels) != {'CM', 'AIM'}:
        raise ValueError('All literature records must have valid CM/AIM labels and both groups must be present')
    sets={k:set(v.inchikey) for k,v in ds.groupby('set')}
    pd.DataFrame({a:{b:len(x&y) for b,y in sets.items()} for a,x in sets.items()}).to_csv(result_file(OUT, '02 - curation audit', 'dataset_overlap_matrix.csv'))
    reg=ds.groupby('inchikey',sort=False).agg(smiles_std=('smiles_std','first'),memberships=('set',lambda x:';'.join(sorted(set(x))))).reset_index()
    reg.to_csv(result_file(OUT, '01 - dataset', 'unique_molecular_registry.csv'),index=False)
    ds[ds.set!='Literature'].drop_duplicates('inchikey').to_csv(result_file(OUT, '01 - dataset', 'combined_reference.csv'),index=False)
    ds[ds.inchikey.duplicated(False)].to_csv(result_file(OUT, '02 - curation audit', 'dataset_overlap_details.csv'),index=False)
    lit=ds[ds.set=='Literature'][['name','inchikey','method']].copy()
    for c in ['study_id','DOI','author','target','method_detail']:lit[c]=''
    lit.to_csv(result_file(OUT, '01 - dataset', 'literature_metadata_template.csv'),index=False)
    kw=pd.DataFrame([dict(descriptor=d,H=(r:=kruskal(*[ds.loc[ds.set==g,d] for g in SET_ORDER])).statistic,p_raw=r.pvalue) for d in DESCRIPTORS])
    kw['p_BH']=multipletests(kw.p_raw,method='fdr_bh')[1];kw['test_family']='F1';kw['underflow']=kw.p_raw==0
    from scipy.special import erfcx, logsumexp
    x=kw.H.to_numpy()/2
    kw["log_p_raw"]= -x+np.log(erfcx(np.sqrt(x))+2*np.sqrt(x/np.pi))
    order=np.argsort(kw.log_p_raw.to_numpy()); lp=kw.log_p_raw.to_numpy()[order]+np.log(len(kw)/np.arange(1,len(kw)+1)); adj=np.empty(len(kw));adj[order]=np.minimum(0,np.minimum.accumulate(lp[::-1])[::-1]);kw["log_p_BH"]=adj
    kw.to_csv(result_file(OUT, '04 - statistical analysis', 'stats_kruskal_wallis.csv'),index=False)
    # Descriptor summary
    summ = ds.groupby("set")[DESCRIPTORS].agg(["median"]).round(2)
    print("\n=== Medians ===\n", summ.to_string())

    classes = [c for c in ["Ro5", "EXRo5", "bRo5", "EXbRo5", "PRo5"] ]
    print("Class categories:", classes)
    print(ds.groupby(["set", "ro5_class"]).size().unstack(fill_value=0).to_string())

    groups = {s: ds[ds["set"] == s] for s in SET_ORDER}
    others = [s for s in ["Approved", "ChEMBL", "DrugCentral"]]
    main_pairs = [(REFERENCE, s, groups[REFERENCE], groups[s]) for s in others]

    # --- primary tests: Literature vs each reference collection ---
    sd = descriptor_tests(ds, main_pairs, with_kruskal=True)
    sd["test_family"]="F2"
    sd.to_csv(result_file(OUT, '04 - statistical analysis', "stats_descriptors.csv"), index=False)
    sc = class_tests(main_pairs, classes)
    sc["test_family"]="F4"
    sc.to_csv(result_file(OUT, '04 - statistical analysis', "stats_ro5_classes.csv"), index=False)
    print(f"\n=== Descriptors: {len(sd)} comparisons (BH across all) ===")
    print(sd.round(4).to_string(index=False))
    print(f"\n=== Ro5 classes: {len(sc)} Fisher tests (BH across all) ===")
    print(sc.round(4).to_string(index=False))

    # --- CM vs AIM (separate test families) ---
    lit = groups[REFERENCE]
    cm, aim = lit[lit["method"] == "CM"], lit[lit["method"] == "AIM"]
    print(f"\nLiterature: CM = {len(cm)}, AIM = {len(aim)}, unlabeled = {lit['method'].isna().sum()}")
    if len(cm) and len(aim):
        pairs = [("CM", "AIM", cm, aim)]
        sd2 = descriptor_tests(ds, pairs, with_kruskal=False)
        sc2 = class_tests(pairs, classes)
        sd2["test_family"]="F3"
        sd2.to_csv(result_file(OUT, '04 - statistical analysis', "stats_cm_vs_aim_descriptors.csv"), index=False)
        sc2["test_family"]="F5"
        sc2.to_csv(result_file(OUT, '04 - statistical analysis', "stats_cm_vs_aim_ro5_classes.csv"), index=False)
        print("\n=== CM vs AIM, descriptors ===")
        print(sd2.round(4).to_string(index=False))
        print("\n=== CM vs AIM, Ro5 classes ===")
        print(sc2.round(4).to_string(index=False))

    clean=ds.drop_duplicates('inchikey',keep='first')
    gg={g:clean[clean.set==g] for g in SET_ORDER}
    pp=[(REFERENCE,g,gg[REFERENCE],gg[g]) for g in others]
    descriptor_tests(clean,pp,True).to_csv(result_file(OUT, '05 - sensitivity', 'sensitivity_disjoint_descriptors.csv'),index=False)
    class_tests(pp,classes).to_csv(result_file(OUT, '05 - sensitivity', 'sensitivity_disjoint_classes.csv'),index=False)
    # Generate figures
    np.random.seed(DEFAULT_SEED)  # reproducible plot jitter only
    generate_figures(ds)
    write_seed_manifest(OUT, plot_seed=DEFAULT_SEED, analysis_deterministic=True)

    print(f"\nCompleted. Results are in: {OUT}")


if __name__ == "__main__":
    main()
