from step0d_result_layout import result_file, result_root
from step0c_pipeline_config import calibration_seed, write_seed_manifest
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


HERE = Path(__file__).resolve().parent
OUT = result_root("5.1")
K = 10
N_BOOT = 2000

EQUAL = (1 / 3, 1 / 3, 1 / 3)

NAMED_WEIGHTS = {
    "Equal_raw": EQUAL,
    "NN_heavy": (0.60, 0.25, 0.15),
    "Local_heavy": (0.30, 0.55, 0.15),
    "Scaffold_heavy": (0.30, 0.25, 0.45),
}

DIVISIONS = 100

GRID = {
    f"Grid_{i}_{j}_{DIVISIONS - i - j}": (
        i / DIVISIONS,
        j / DIVISIONS,
        (DIVISIONS - i - j) / DIVISIONS,
    )
    for i in range(DIVISIONS + 1)
    for j in range(DIVISIONS + 1 - i)
    if (i, j, DIVISIONS - i - j) != (45, 35, 20)  # Exclude the retired configuration.
}

REFERENCES = {
    "combined": ("approved", "chembl", "DrugCentral"),
    "approved": ("approved",),
    "chembl": ("chembl",),
    "DrugCentral": ("DrugCentral",),
}


def top_decile(values):
    count = max(1, int(np.ceil(0.10 * len(values))))
    return values >= np.sort(values)[-count]


def rank_agreement(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def effect(values, aim, cm, boot_aim, boot_cm):
    a, c = values[aim], values[cm]
    differences = np.median(a[boot_aim], axis=1) - np.median(
        c[boot_cm], axis=1
    )
    signs = np.sign(a[:, None] - c[None, :])
    delta_boot = np.empty(len(boot_aim))

    for start in range(0, len(boot_aim), 128):
        batch = slice(start, start + 128)
        delta_boot[batch] = signs[
            boot_aim[batch, :, None], boot_cm[batch, None, :]
        ].mean(axis=(1, 2))

    diff_low, diff_high = np.quantile(differences, [0.025, 0.975])
    delta_low, delta_high = np.quantile(delta_boot, [0.025, 0.975])

    return {
        "median_AIM": np.median(a),
        "median_CM": np.median(c),
        "median_difference_AIM_minus_CM": np.median(a) - np.median(c),
        "median_difference_CI_low": diff_low,
        "median_difference_CI_high": diff_high,
        "cliffs_delta": signs.mean(),
        "cliffs_delta_CI_low": delta_low,
        "cliffs_delta_CI_high": delta_high,
    }


def main():
    candidates = [HERE / "step5.0_structural_novelty_dcns_calibration.py"]
    original = next((path for path in candidates if path.is_file()), None)
    if original is None:
        raise FileNotFoundError(
            "Place step5.0_structural_novelty_dcns_calibration.py in the same directory as this file."
        )

    print(f"Source script: {original.name}", flush=True)
    modules = runpy.run_path(str(original))
    if "STEP1" not in modules or "CAL" not in modules:
        raise ValueError(
            f"{original.name} must provide STEP1 and CAL."
        )

    cal = modules["CAL"]

    from step0e_molecular_registry import dcns_registry
    data, _, _ = dcns_registry(HERE)
    data = data.reset_index(drop=True)
    query = np.flatnonzero(data["set"].eq("literature"))
    labels = data.iloc[query]["method"].to_numpy()
    if not np.isin(labels, ["AIM", "CM"]).all():
        raise ValueError("Check the labels in CM_AIM.txt.")

    aim = np.flatnonzero(labels == "AIM")
    cm = np.flatnonzero(labels == "CM")
    if len(aim) == 0 or len(cm) == 0:
        raise ValueError("The analysis requires both AIM and CM compounds.")

    keys = data["inchikey"].astype(str).tolist()
    fingerprints = [cal.fp(s) for s in data["smiles_std"]]
    scaffolds = [cal.scaffold(s) for s in data["smiles_std"]]

    seed = calibration_seed(result_root("5.0"))
    rng = np.random.default_rng(seed + 911)
    boot_aim = rng.integers(len(aim), size=(N_BOOT, len(aim)))
    boot_cm = rng.integers(len(cm), size=(N_BOOT, len(cm)))
    rows = []
    molecular_tables = []

    for reference_name, sets in REFERENCES.items():
        ref = (
            data.loc[data["set"].isin(sets)]
            .drop_duplicates("inchikey")
            .index.to_numpy()
        )
        if len(ref) < 2:
            raise ValueError(f"Insufficient reference data: {reference_name}")

        anchors = np.random.default_rng(seed).choice(
            ref, size=min(800, len(ref)), replace=False
        )
        print(f"{reference_name}: {len(ref)} reference molecules", flush=True)

        indices = np.r_[query, anchors]
        nn, local = cal.nearest_metrics(indices, ref, fingerprints, keys, K)
        scaffold = cal.scaf_novelty(indices, ref, scaffolds, keys)
        baseline = float(np.median(local[len(query):]))
        raw = np.column_stack(
            (1 - nn, np.clip(1 - local / max(baseline, 1e-6), 0, 1), scaffold)
        )

        calibrated = np.empty_like(raw)
        for j in range(3):
            values = np.sort(raw[len(query):, j])
            lower = np.searchsorted(values, raw[:, j], side="left")
            upper = np.searchsorted(values, raw[:, j], side="right")
            calibrated[:, j] = (0.5 + 0.5 * (lower + upper)) / (len(anchors) + 1)

        correlations = (
            pd.DataFrame(calibrated[len(query):])
            .corr(method="spearman")
            .fillna(0)
            .to_numpy(copy=True)
        )
        np.fill_diagonal(correlations, 1)
        inverse = 1 / np.abs(correlations).sum(axis=1)
        redundancy = inverse / inverse.sum()

        d = raw[:len(query)]
        z = calibrated[:len(query)]
        scores = {
            name: (d @ weights, weights, "D")
            for name, weights in {**NAMED_WEIGHTS, **GRID}.items()
        }
        scores.update({
            "Equal_cal": (z @ EQUAL, EQUAL, "Z"),
            "Redundancy_cal": (z @ redundancy, redundancy, "Z"),
            "Geometric_cal": (
                np.exp(np.log(z).mean(axis=1)), (np.nan,) * 3, "Z"
            ),
        })

        equal = scores["Equal_raw"][0]
        equal_top = top_decile(equal)

        for name, (values, weights, scale) in scores.items():
            top = top_decile(values)
            rows.append({
                "reference": reference_name,
                "formulation": name,
                "component_scale": scale,
                "w_NN": weights[0],
                "w_local": weights[1],
                "w_scaf": weights[2],
                "n_reference": len(ref),
                "n_anchors": len(anchors),
                "n_AIM": len(aim),
                "n_CM": len(cm),
                "baseline": baseline,
                "spearman_vs_equal_raw": rank_agreement(values, equal),
                "top_decile_jaccard_vs_equal_raw": (
                    (top & equal_top).sum() / (top | equal_top).sum()
                ),
                **effect(values, aim, cm, boot_aim, boot_cm),
            })

        molecular_tables.append(pd.DataFrame({
            "reference": reference_name,
            "inchikey": np.asarray(keys)[query],
            "group": labels,
            "D_NN": d[:, 0],
            "D_local": d[:, 1],
            "D_scaf": d[:, 2],
            **{
                name: values
                for name, (values, _, _) in scores.items()
                if not name.startswith("Grid_")
            },
        }))

    OUT.mkdir(parents=True, exist_ok=True)
    write_seed_manifest(OUT, calibration_seed=seed, bootstrap_seed=seed + 911)
    summary = pd.DataFrame(rows)
    summary.to_csv(result_file(OUT, '01 - weight sensitivity', "weight_sensitivity.csv"), index=False)
    summary.loc[~summary["formulation"].str.startswith("Grid_")].to_csv(
        result_file(OUT, '03 - statistical analysis', "R25_AIM_CM.csv"), index=False
    )
    pd.concat(molecular_tables, ignore_index=True).to_csv(
        result_file(OUT, '02 - molecular scores', "molecular_scores.csv"), index=False
    )
    print(f"Completed. Results are in {OUT}", flush=True)


if __name__ == "__main__":
    main()