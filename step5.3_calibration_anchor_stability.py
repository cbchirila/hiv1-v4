from step0d_result_layout import result_file, result_root
from step0c_pipeline_config import ANCHOR_REPEATS, calibration_seed, repeated_seeds, write_seed_manifest
from pathlib import Path
import argparse
import runpy

import numpy as np
import pandas as pd
from rdkit import DataStructs
from scipy.stats import spearmanr


HERE = Path(__file__).resolve().parent
K = 10
N_ANCHORS = 800
REFERENCES = {
    "combined": ("approved", "chembl", "DrugCentral"),
    "approved": ("approved",),
    "chembl": ("chembl",),
    "DrugCentral": ("DrugCentral",),
}
COMPONENTS = ("D_NN", "D_local", "D_scaf")


def deficit(local, baseline):
    return np.clip(1 - local / max(baseline, 1e-6), 0, 1)


def neighbor_metrics(similarities):
    if not len(similarities):
        raise ValueError("The reference set is empty after excluding exact matches.")
    k = min(K, len(similarities))
    return float(similarities.max()), float(
        np.partition(similarities, -k)[-k:].mean()
    )


def midcdf(values, anchors):
    ordered = np.sort(anchors)
    left = np.searchsorted(ordered, values, side="left")
    right = np.searchsorted(ordered, values, side="right")
    return (0.5 + 0.5 * (left + right)) / (len(ordered) + 1)


def redundancy_weights(z):
    correlations = pd.DataFrame(z).corr(method="spearman").to_numpy()
    undefined = np.isnan(correlations)
    np.fill_diagonal(undefined, False)
    correlations = np.nan_to_num(correlations, nan=0.0)
    np.fill_diagonal(correlations, 1.0)
    inverse = 1 / np.abs(correlations).sum(axis=1)
    return inverse / inverse.sum(), undefined


def agreement(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def top_decile(values):
    count = max(1, int(np.ceil(0.10 * len(values))))
    return values >= np.sort(values)[-count]


def check_conventions(cal):
    # A and B have different keys and share a scaffold.
    # C has a singleton scaffold. D is acyclic.
    scaffolds = ["shared", "shared", "singleton", ""]
    keys = ["A", "B", "C", "D"]
    indices = np.arange(len(keys))
    actual = cal.scaf_novelty(indices, indices, scaffolds, keys)
    expected = np.array([0, 0, 1, 0])
    np.testing.assert_array_equal(actual, expected)

    # Test ECDF ties and the constant-component convention.
    anchors = np.column_stack([
        [0.0, 0.2, 0.2, 0.8],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.2, 0.2, 0.8],
    ])
    z = np.column_stack([
        midcdf(anchors[:, j], anchors[:, j]) for j in range(3)
    ])
    np.testing.assert_allclose(z[1], [0.5, 0.5, 0.5])
    np.testing.assert_allclose(z[:, 1], 0.5)
    weights, undefined = redundancy_weights(z)
    np.testing.assert_allclose(weights, [0.25, 0.50, 0.25])
    assert undefined[0, 1] and undefined[1, 2]

    return pd.DataFrame({
        "case": ["shared_A", "shared_B", "singleton", "acyclic"],
        "expected_D_scaf": expected,
        "observed_D_scaf": actual,
        "synthetic_midrank_D_NN": z[:, 0],
        "synthetic_midrank_constant_D_local": z[:, 1],
        "synthetic_midrank_D_scaf": z[:, 2],
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results", type=Path, default=result_root("5.0")
    )
    args = parser.parse_args()
    primary_seed = calibration_seed(args.results)
    seeds = repeated_seeds(ANCHOR_REPEATS, primary_seed)
    calibration = args.results / "07 - calibration"
    source_path = HERE / "step5.0_structural_novelty_dcns_calibration.py"
    dataset_path = calibration / "dataset_clean.csv"
    saved_path = calibration / "dcns_reference_calibrated.csv"

    for path in (source_path, dataset_path, saved_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

    cal = runpy.run_path(str(source_path))["CAL"]
    convention_checks = check_conventions(cal)
    data = pd.read_csv(dataset_path).reset_index(drop=True)
    data["set"] = data["set"].replace({"random": "DrugCentral"})
    saved = pd.read_csv(saved_path)
    keys = data["inchikey"].astype(str).tolist()
    key_array = np.asarray(keys)
    query = np.flatnonzero(data["set"].eq("literature"))
    labels = data.iloc[query]["group"].to_numpy()
    aim, cm = labels == "AIM", labels == "CM"
    if not aim.any() or not cm.any() or not (aim | cm).all():
        raise ValueError("The export must contain both AIM and CM queries.")

    fps = [cal.fp(smiles) for smiles in data["smiles_std"]]
    scaffolds = [cal.scaffold(smiles) for smiles in data["smiles_std"]]
    if any(fp is None for fp in fps):
        raise ValueError("At least one fingerprint could not be calculated.")

    seed_rows, anchor_rows, weight_rows = [], [], []
    identity_rows, policy_rows = [], []

    for name, sets in REFERENCES.items():
        ref = (
            data.loc[data["set"].isin(sets)]
            .drop_duplicates("inchikey")
            .index.to_numpy()
        )
        if len(ref) < 2:
            raise ValueError(f"Insufficient reference data: {name}")

        print(f"{name}: {len(ref)} reference molecules", flush=True)
        ref_fps = [fps[i] for i in ref]
        ref_keys = key_array[ref]
        scaffold_in_full_ref = {scaffolds[i] for i in ref if scaffolds[i]}
        q_scaf = cal.scaf_novelty(query, ref, scaffolds, keys)
        q_nn, q_local, matches = [], [], []
        retained_scores = {}

        for position, i in enumerate(query):
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], ref_fps))
            exact = ref_keys == keys[i]
            nn, local = neighbor_metrics(sims[~exact])
            q_nn.append(nn)
            q_local.append(local)
            matches.append(bool(exact.any()))
            if exact.any():
                retained_scores[position] = neighbor_metrics(sims)

        q_nn = np.asarray(q_nn)
        q_local = np.asarray(q_local)
        base_scores = base_top = None
        base_seed_baseline = None

        for seed in seeds:
            anchors = np.random.default_rng(seed).choice(
                ref, size=min(N_ANCHORS, len(ref)), replace=False
            )
            if seed == primary_seed and name == "combined":
                saved_keys = saved.loc[
                    saved["group"].eq("Reference"), "inchikey"
                ].astype(str)
                positions = pd.Index(ref_keys).get_indexer(saved_keys)
                if not len(positions) or np.any(positions < 0):
                    raise ValueError(
                        "The saved anchors do not match the combined reference set."
                    )
                anchors = ref[positions]

            a_nn, a_local = cal.nearest_metrics(anchors, ref, fps, keys, K)
            a_scaf = cal.scaf_novelty(anchors, ref, scaffolds, keys)
            baseline = float(np.median(a_local))
            d_local = deficit(q_local, baseline)
            q_components = np.column_stack([1 - q_nn, d_local, q_scaf])
            scores = q_components.mean(axis=1)
            top = top_decile(scores)

            if seed == primary_seed:
                base_scores, base_top = scores, top
                base_seed_baseline = baseline
                if name == "combined":
                    saved_baselines = saved.loc[
                        saved["set"].eq("literature"), "density_baseline_reference"
                    ].to_numpy()
                    if not len(saved_baselines):
                        raise ValueError("The saved baseline for the literature set is missing.")
                    np.testing.assert_allclose(
                        baseline, saved_baselines, atol=1e-10, rtol=0
                    )

            anchor_components = np.column_stack([
                1 - a_nn, deficit(a_local, baseline), a_scaf
            ])
            z = np.column_stack([
                midcdf(anchor_components[:, j], anchor_components[:, j])
                for j in range(3)
            ])
            weights, undefined = redundancy_weights(z)
            seed_rows.append({
                "reference": name,
                "anchor_seed": seed,
                "n_reference": len(ref),
                "n_anchors": len(anchors),
                "baseline": baseline,
                "baseline_change_vs_primary_seed": baseline - base_seed_baseline,
                "spearman_vs_primary_seed": agreement(base_scores, scores),
                "top_decile_jaccard_vs_primary_seed": (
                    (top & base_top).sum() / (top | base_top).sum()
                ),
                "top_set_size": int(top.sum()),
                "max_abs_score_change_vs_primary_seed": np.max(
                    np.abs(scores - base_scores)
                ),
                "median_AIM_minus_CM": (
                    np.median(scores[aim]) - np.median(scores[cm])
                ),
                "query_D_local_zero_fraction": np.mean(d_local == 0),
                "anchor_D_scaf_0": int((a_scaf == 0).sum()),
                "anchor_D_scaf_1": int((a_scaf == 1).sum()),
                "anchor_acyclic": sum(not scaffolds[i] for i in anchors),
            })
            for j, component in enumerate(COMPONENTS):
                weight_rows.append({
                    "reference": name,
                    "anchor_seed": seed,
                    "component": component,
                    "anchor_unique_values": np.unique(anchor_components[:, j]).size,
                    "undefined_correlations": int(undefined[j].sum()),
                    "redundancy_aware_weight": weights[j],
                })
            for i, scaf, local in zip(anchors, a_scaf, a_local):
                anchor_rows.append({
                    "reference": name,
                    "anchor_seed": seed,
                    "inchikey": keys[i],
                    "has_scaffold": bool(scaffolds[i]),
                    "D_scaf": int(scaf),
                    "S_local": local,
                })

        for position, i in enumerate(query):
            identity_rows.append({
                "reference": name,
                "inchikey": keys[i],
                "group": labels[position],
                "exact_match": matches[position],
            })
            if position not in retained_scores:
                continue

            nn_keep, local_keep = retained_scores[position]
            scaf_keep = int(
                bool(scaffolds[i]) and scaffolds[i] not in scaffold_in_full_ref
            )
            score_keep = (
                1 - nn_keep + deficit(local_keep, base_seed_baseline) + scaf_keep
            ) / 3
            policy_rows.append({
                "reference": name,
                "inchikey": keys[i],
                "group": labels[position],
                "D_NN_excluding_match": 1 - q_nn[position],
                "D_NN_retaining_match": 1 - nn_keep,
                "DCNS_excluding_match": base_scores[position],
                "DCNS_retaining_match": score_keep,
                "change_retaining_minus_excluding": (
                    score_keep - base_scores[position]
                ),
            })

    out = result_root("5.3")
    out.mkdir(parents=True, exist_ok=True)
    write_seed_manifest(out, primary_seed=primary_seed, anchor_seeds=seeds)
    pd.DataFrame(seed_rows).to_csv(result_file(out, '01 - anchor stability', "R23_anchor_sensitivity.csv"), index=False)
    pd.DataFrame(anchor_rows).to_csv(result_file(out, '01 - anchor stability', "R24_anchor_scaffolds.csv"), index=False)
    pd.DataFrame(weight_rows).to_csv(result_file(out, '02 - reference weights', "R26_reference_weights.csv"), index=False)
    convention_checks.to_csv(result_file(out, '03 - convention checks', "R24_R26_convention_checks.csv"), index=False)

    identity = pd.DataFrame(identity_rows)
    identity.to_csv(result_file(out, '04 - identity policy', "R22_exact_matches.csv"), index=False)
    identity.groupby(["reference", "group"], as_index=False).agg(
        n_queries=("exact_match", "size"),
        n_exact_matches=("exact_match", "sum"),
    ).to_csv(result_file(out, '04 - identity policy', "R22_exact_match_counts.csv"), index=False)
    pd.DataFrame(policy_rows, columns=[
        "reference", "inchikey", "group", "D_NN_excluding_match",
        "D_NN_retaining_match", "DCNS_excluding_match", "DCNS_retaining_match",
        "change_retaining_minus_excluding",
    ]).to_csv(result_file(out, '04 - identity policy', "R22_identity_policy_comparison.csv"), index=False)

    print(f"Completed. Results: {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()