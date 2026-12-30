from step0d_result_layout import result_file, result_root
from pathlib import Path
import argparse
import runpy

import numpy as np
import pandas as pd
from rdkit import DataStructs
from scipy.stats import spearmanr


HERE = Path(__file__).resolve().parent
K = 10
TOLERANCE = 1e-10
REFERENCE_SETS = ("approved", "chembl", "DrugCentral")


def spearman(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def local_deficit(similarity, baseline):
    return np.clip(1 - similarity / max(baseline, 1e-6), 0, 1)


def main():
    parser = argparse.ArgumentParser(
        description="Verify k=10 and test local similarity using neighbors 2-10."
    )
    parser.add_argument(
        "--results", type=Path, default=result_root("5.0")
    )
    args = parser.parse_args()
    calibration = args.results / "07 - calibration"
    out = result_root("5.2")

    dataset_path = calibration / "dataset_clean.csv"
    scores_path = calibration / "dcns_reference_calibrated.csv"
    source_path = HERE / "step5.0_structural_novelty_dcns_calibration.py"
    for path in (dataset_path, scores_path, source_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

    cal = runpy.run_path(str(source_path))["CAL"]
    data = pd.read_csv(dataset_path).reset_index(drop=True)
    data["set"] = data["set"].replace({"random": "DrugCentral"})
    saved = pd.read_csv(scores_path)
    keys = data["inchikey"].astype(str).to_numpy()

    query = np.flatnonzero(data["set"].eq("literature"))
    ref = (
        data.loc[data["set"].isin(REFERENCE_SETS)]
        .drop_duplicates("inchikey")
        .index.to_numpy()
    )
    if not len(query) or len(ref) < K:
        raise ValueError("Check the literature molecules and the combined reference set.")

    ref_keys = keys[ref]
    saved_anchor_keys = saved.loc[
        saved["group"].eq("Reference"), "inchikey"
    ].astype(str)
    anchor_positions = pd.Index(ref_keys).get_indexer(saved_anchor_keys)
    if not len(anchor_positions) or np.any(anchor_positions < 0):
        raise ValueError("The saved anchors do not match the combined reference set.")

    anchors = ref[anchor_positions]
    indices = np.r_[query, anchors]
    fps = [cal.fp(smiles) for smiles in data["smiles_std"]]
    scaffolds = [cal.scaffold(smiles) for smiles in data["smiles_std"]]
    ref_fps = [fps[i] for i in ref]

    print(f"Queries: {len(query)}. Anchors: {len(anchors)}.", flush=True)
    neighbors = np.empty((len(indices), K))
    for row, i in enumerate(indices):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], ref_fps))
        eligible = sims[ref_keys != keys[i]]
        if len(eligible) < K:
            raise ValueError(f"{keys[i]} has fewer than {K} eligible neighbors.")
        nearest = np.partition(eligible, -K)[-K:]
        neighbors[row] = np.sort(nearest)[::-1]

    n = len(query)
    nn = neighbors[:n, 0]
    local_1_10 = neighbors.mean(axis=1)
    local_2_10 = neighbors[:, 1:].mean(axis=1)

    baseline_1_10 = float(np.median(local_1_10[n:]))
    baseline_2_10 = float(np.median(local_2_10[n:]))
    d_nn = 1 - nn
    d_scaf = cal.scaf_novelty(query, ref, scaffolds, keys.tolist())
    d_local_1_10 = local_deficit(local_1_10[:n], baseline_1_10)
    d_local_2_10 = local_deficit(local_2_10[:n], baseline_2_10)

    dcns_1_10 = (d_nn + d_local_1_10 + d_scaf) / 3
    dcns_2_10 = (d_nn + d_local_2_10 + d_scaf) / 3

    saved_queries = saved.loc[saved["set"].eq("literature")].copy()
    saved_queries["inchikey"] = saved_queries["inchikey"].astype(str)
    old = saved_queries.set_index("inchikey", verify_integrity=True).loc[keys[query]]
    group = old["group"].to_numpy()
    aim, cm = group == "AIM", group == "CM"
    if not aim.any() or not cm.any() or not (aim | cm).all():
        raise ValueError("Check the AIM and CM labels in the calibration export.")

    saved_d_nn = 1 - old["S_NN"].to_numpy()
    saved_d_local = old["density_deficit"].to_numpy()
    saved_d_scaf = old["scaffold_absent"].to_numpy()
    saved_baseline = old["density_baseline_reference"].to_numpy()
    saved_equal = (saved_d_nn + saved_d_local + saved_d_scaf) / 3

    checks = pd.DataFrame({
        "inchikey": keys[query],
        "group": group,
        "DCNS_equal_from_saved_components": saved_equal,
        "DCNS_equal_recomputed_k10": dcns_1_10,
        "DCNS_difference": dcns_1_10 - saved_equal,
        "D_NN_difference": d_nn - saved_d_nn,
        "D_local_difference": d_local_1_10 - saved_d_local,
        "D_scaf_difference": d_scaf - saved_d_scaf,
        "S_local_difference": (
            local_1_10[:n] - old["local_similarity_topk"].to_numpy()
        ),
        "baseline_saved": saved_baseline,
        "baseline_recomputed": baseline_1_10,
    })

    out.mkdir(parents=True, exist_ok=True)
    checks.to_csv(result_file(out, '01 - reconciliation', "primary_k_reconciliation.csv"), index=False)
    differences = checks.filter(regex="_difference$").to_numpy()
    if not (
        np.allclose(differences, 0, atol=TOLERANCE, rtol=0)
        and np.allclose(saved_baseline, baseline_1_10, atol=TOLERANCE, rtol=0)
    ):
        raise RuntimeError(
            "Verification at k=10 failed. See primary_k_reconciliation.csv."
        )

    per_molecule = pd.DataFrame({
        "inchikey": keys[query],
        "group": group,
        "D_NN": d_nn,
        "D_scaf": d_scaf,
        "S_local_1_10": local_1_10[:n],
        "S_local_2_10": local_2_10[:n],
        "D_local_1_10": d_local_1_10,
        "D_local_2_10": d_local_2_10,
        "DCNS_equal_1_10": dcns_1_10,
        "DCNS_equal_2_10": dcns_2_10,
        "DCNS_change_2_10_minus_1_10": dcns_2_10 - dcns_1_10,
    })
    for rank in range(K):
        per_molecule[f"Tanimoto_neighbor_{rank + 1}"] = neighbors[:n, rank]
    per_molecule.to_csv(result_file(out, '02 - molecular analysis', "local_excluding_nearest.csv"), index=False)

    summary = {
        "formulation": "Equal_raw",
        "n_queries": n,
        "n_AIM": int(aim.sum()),
        "n_CM": int(cm.sum()),
        "n_anchors": len(anchors),
        "n_reference": len(ref),
        "baseline_1_10": baseline_1_10,
        "baseline_2_10": baseline_2_10,
        "rho_D_NN_vs_D_local_1_10": spearman(d_nn, d_local_1_10),
        "rho_D_NN_vs_D_local_2_10": spearman(d_nn, d_local_2_10),
        "rho_DCNS_1_10_vs_2_10": spearman(dcns_1_10, dcns_2_10),
        "median_AIM_minus_CM_1_10": (
            np.median(dcns_1_10[aim]) - np.median(dcns_1_10[cm])
        ),
        "median_AIM_minus_CM_2_10": (
            np.median(dcns_2_10[aim]) - np.median(dcns_2_10[cm])
        ),
        "zero_D_local_fraction_1_10": np.mean(d_local_1_10 == 0),
        "zero_D_local_fraction_2_10": np.mean(d_local_2_10 == 0),
    }
    pd.DataFrame([summary]).to_csv(
        result_file(out, '03 - summary', "local_excluding_nearest_summary.csv"), index=False
    )
    print(f"Verification at k=10 passed for {n} molecules.", flush=True)
    print(f"Results: {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()