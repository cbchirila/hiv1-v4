# Reproducing manuscript v16

**Assessing Structural Diversity and Molecular Novelty Through Chemical Space Analysis**

This repository contains the analysis pipeline and a frozen ICHT data snapshot supporting manuscript version 16. The snapshot fixes the external ChEMBL cohort and supplies selected author results for validation and figure reconstruction. It does not replace the scientific calculations in a new full run.

Use **`reproducibility/run_v16.py`** for the manuscript workflow. It calls the existing scripts without changing formulas, weights, seeds, standardization or scientific defaults. Its only dataset-selection override is `--curated` for Step 5.4, pointing to the supplied frozen cohort. CPU Step 6.2 and GPU Step 6.2g are alternatives; Step 7 receives the matching output directory.

## 1. Repository contents and original inputs

Keep the 27 root-level Python files together. The five original study inputs are already included:

| File | Purpose |
| --- | --- |
| `123_cpds.smi` | Literature-derived anti-HIV compounds |
| `32_appHIV.smi` | Approved anti-HIV drugs |
| `7530_chembl.smi` | HIV-associated ChEMBL reference collection |
| `4099_drugcentral.smi` | DrugCentral reference collection |
| `CM_AIM.txt` | Literature compound method labels |

The sole DrugCentral calculation input is **`4099_drugcentral.smi`**. The unused `drugcentral.smi` has been removed. Its former SHA-256 digest remains only as a launcher receipt marker to preserve verified completion records; the data file is neither required nor recreated.

Additional materials:

| Path | Purpose |
| --- | --- |
| `snapshots/ICHT_v16_snapshot.zip` | Frozen external cohort, provenance, selected reference tables, coordinates and data checkpoints |
| `snapshots/ICHT_v16_snapshot_manifest.json` | Archive/member SHA-256 digests, byte sizes and expected cohort counts |
| `snapshots/ICHT_v16_snapshot.sha256` | Archive checksum |
| `reproducibility/run_v16.py` | Verify/extract the snapshot and orchestrate the existing analyses |
| `reproducibility/render_saved_figures_v16.py` | Reconstruct the v16 layouts of S2, S5, S6 and S8 from saved values |
| `reproducibility/checkpoint_data_reader.py` | Data-type-restricted reader for the supplied figure checkpoints |
| `checkpoint_source_compatibility.json` | Verified historical source aliases for checkpoint compatibility |
| `.gitignore` / `.gitattributes` | Exclude generated/bulk data and preserve source bytes used by checkpoint signatures |

The archive was assembled from the author-supplied `Supporting_Data_and_Code_v16.zip`, the original ICHT Step 5.4 provenance tables, and the original patent-reference retry records. Existing scientific data members are copied byte-for-byte, not recalculated or reformatted. The full SureChEMBL library, full raw ChEMBL API responses and full intermediate fingerprint caches are not redistributed here.

### Preserve source bytes when publishing or transferring

Before a new run or after obtaining a GitHub clone, verify the approved v16 source/input files using standard Python; no scientific dependencies are needed:

```bash
python reproducibility/verify_source_integrity.py
```

This read-only check verifies the 27 root scripts against the existing checkpoint registry, the original inputs, dependency locks and publication controls. A full `run_v16.py` invocation and its `--verify-only` mode perform this check automatically. A mismatch stops before extraction or analysis; results, logs, receipts and checkpoints are preserved. `--prepare-only` remains a snapshot-extraction operation, and `--dry-run` prints commands without launching analyses.

Keep **`.gitattributes` and `.gitignore`** with the files. All 48 checksum-protected text files in this release use LF line endings, so ordinary LF normalization during upload leaves their approved bytes unchanged. Upload the complete current bundle, including the updated compatibility registry and integrity manifest, rather than mixing revisions. Existing CRLF-based completion receipts remain supported through verified historical source/input digests; aliases are disabled when current scientific sources or inputs differ from their approved bytes. Do not edit saved checkpoint signatures or regenerate the integrity manifest to hide a mismatch. Place additional utilities under `reproducibility/`.

After copying the complete approved bundle into the intended Git working copy, review and stage it with:

```bash
python reproducibility/verify_source_integrity.py
git add -- .gitattributes .gitignore
git -c core.autocrlf=false add -A
git diff --cached --stat
```

Review staged changes before committing and pushing. SVN commits and GitHub publication are separate actions. After publication, check a fresh Git clone with `verify_source_integrity.py` and `run_v16.py --verify-only` before using existing progress. A format mismatch never authorizes recalculation or deletion of saved results.

## 2. Prepare the recorded RDKit environments

The recorded analysis and patent-reference environments are distinct. CPU/GPU is a compute-backend choice, not a reason to use different RDKit versions for the same reference.

| Profile | RDKit | Default folder | Use |
| --- | --- | --- | --- |
| `analysis` | `2026.9.2` | `env4` | Steps 0a–6.1 and Step 7; based on the analysis locks and recorded Step 3 environment |
| `patent-v16` | `2026.9.1` | `env4_patent_v16` | Step 6.2 CPU or Step 6.2g GPU, matching the native `2026.09.1` recorded for the original patent reference |

Leading-zero month formatting (`2026.09.1` versus `2026.9.1`) identifies the same version. Patch releases `.1` and `.2` remain incompatible for reuse of an RDKit-dependent reference. The original PyCUDA version was not recorded; it is not fabricated here. Prepare compatible NVIDIA drivers, CUDA and PyCUDA separately inside the selected patent environment when using GPU. No CUDA context is created by the environment check, and there is no automatic CPU fallback.

Python **3.11** is required for analysis environments. Create the profiles using the immutable locks:

Linux:

```bash
bash setup_env4.sh --profile analysis
bash setup_env4.sh --profile patent-v16
source env4/bin/activate
```

Windows Command Prompt:

```bat
setup_env4.bat --profile analysis
setup_env4.bat --profile patent-v16
env4\Scripts\activate.bat
```

The default analysis locks remain unchanged. Patent locks under `reproducibility/environments/` retain those dependency pins and change only RDKit to `2026.9.1`; they are derived installation profiles, **not recovered complete locks of the original GPU environment**. The preserved snapshot records remain the provenance authority. Native-library builds, historical package differences and the original seven unresolved patent rows must still be considered when comparing a new full run.

**An existing environment is verified, never upgraded, reinstalled or deleted by setup.** A missing dependency or mismatched RDKit stops setup with the existing directory preserved. `--update-lock` is not supported by this v16 setup. To keep an existing `env4` used by old checkpoints, create analysis elsewhere and select its interpreter explicitly:

```bash
python3.11 reproducibility/environment_v16.py setup --profile analysis --env env4_analysis_v16
python3.11 reproducibility/environment_v16.py setup --profile patent-v16 --env /path/to/original/environment --check-only
```

On Windows, pass the same options through `setup_env4.bat`. `--plan` reports setup actions without creating directories or installing packages. New environments are installed from the selected lock and checked strictly; existing environments are checked for Python/RDKit and required imports without replacing packages. The original launcher still checks the full installed-package fingerprint when considering saved completion receipts.

The manuscript driver chooses the analysis interpreter from the active Python, or `--analysis-python`. The patent interpreter defaults to `env4_patent_v16`, or `--patent-python`. The start scripts default to `env4` and `env4_patent_v16`. `V16_ANALYSIS_PYTHON` and `V16_PATENT_PYTHON` can supply these paths; `V16_BOOTSTRAP_PYTHON` selects only the standard-library Python used to launch a start/setup script.

Read-only checks before any scientific execution:

```bash
python reproducibility/run_v16.py --backend cpu --check-environments
python reproducibility/run_v16.py --backend gpu --check-environments
python step0b_verify_env4.py --profile analysis
```

`--check-environments` probes only the environments required by the selected steps, reads saved Step 3/reference version metadata, and exits without extraction, downloads, installations or analyses. For Step 7 alone, even with `--backend gpu`, CUDA and the patent interpreter are not required because Step 7 reads completed patent results.

### Resume an existing CPU or GPU checkpoint

Preserve the **original interpreter path and installed environment**, full result trees, logs and receipts. Checkpoint version matching does not waive host, path, Python patch release, package, input, argument or output checks. Do not upgrade RDKit in place or edit checkpoint version fields to bypass a mismatch.

For an original GPU reference recorded with RDKit `2026.09.1`:

```bash
python reproducibility/run_v16.py --backend gpu --from-step 6.2g --through-step 6.2g --patent-profile patent-v16 --patent-python /original/env4/bin/python --check-environments
```

If an existing CPU reference is explicitly recorded with RDKit `2026.09.2`, select the matching interpreter/profile rather than changing the cache:

```bash
python reproducibility/run_v16.py --backend cpu --from-step 6.2 --through-step 6.2 --patent-profile analysis --patent-python /original/env4/bin/python --check-environments
```

Use the corresponding `...\Scripts\python.exe` path on Windows. The `.2` CPU example resumes that existing reference; it does not assert that its membership equals the original `.1` patent snapshot. Remove `--check-environments` only when intentionally starting/resuming calculations. Reference metadata are read from committed CSV.GZ blocks without recovery, truncation or modification. An unreadable or mismatched existing reference stops before any selected scientific step. Full-library and reference-membership checks in the scientific scripts remain unchanged.

## 3. Verify and prepare the frozen snapshot

After environment activation, the commands below work on both operating systems.

Verify the archive and every member without extracting files or running analyses:

```bash
python reproducibility/run_v16.py --verify-only
```

Extract reference materials, still without running analyses:

```bash
python reproducibility/run_v16.py --prepare-only
```

Files are extracted under `snapshots/ICHT_v16/`. Existing matching files are kept. If an extracted file differs, preparation stops and preserves it. SHA-256 digests are recorded in the external manifest.

The fixed Step 5.4 input is:

```text
snapshots/ICHT_v16/data/results - step5.4/01 - dataset/curated_external.csv
```

Its six accompanying CSV files retain input/endpoint selection audits, endpoint candidates, the complete curated export and final dataset counts. This reference tree is separate from the working `results - step...` directories. **Do not copy the selected reference outputs over a partial working run:** the archive is not a complete resumable cache tree.

## 4. Run the manuscript workflow

Inspect the CPU plan without extraction, downloads or execution:

```bash
python reproducibility/run_v16.py --backend cpu --dry-run
```

Run the full CPU workflow:

```bash
python reproducibility/run_v16.py --backend cpu
```

For the GPU patent route used by the saved ICHT patent analysis:

```bash
python reproducibility/run_v16.py --backend gpu --dry-run
python reproducibility/run_v16.py --backend gpu
```

The order is:

```text
0a -> 1 -> 2 -> 3 -> 4 -> 5.0 -> 5.1 -> 5.2 -> 5.3 -> 5.4
   -> 6.1 -> [6.2 CPU OR 6.2g GPU] -> 7
```

Only one patent backend runs. Step 5.4 receives `--curated` automatically and does not recollect the external cohort from the live ChEMBL API. Step 7 receives `--step62 "results - step6.2g"` for the GPU route; the CPU route uses its default Step 6.2 directory.

Start at a later step or stop after a selected step when its prerequisites are available:

```bash
python reproducibility/run_v16.py --from-step 5.4 --through-step 5.4 --dry-run
python reproducibility/run_v16.py --backend gpu --from-step 6.2g
python reproducibility/run_v16.py --backend gpu --from-step 7
```

These commands execute calculations unless `--dry-run`, `--verify-only` or `--prepare-only` is present. A full reference-library scan is a substantial computation. No measured hardware minimum or runtime estimate is asserted by this bundle; plan storage and compute resources for the bulk library and generated caches.

`start.bat` and `start.sh` now delegate to the same frozen v16 driver, preserving the `[starting step] [cpu|gpu] [--dry-run]` interface and selecting the recorded environment profiles. They do not silently recollect the external cohort from the live ChEMBL API. The standalone Step 5.4 script retains its explicit API functionality. Keep a consistent invocation route and interpreter paths when resuming: changed command-line arguments or environments can legitimately prevent receipt reuse.

## 5. What is downloaded and what is generated

Step 0a uses the configured SureChEMBL release directory:

<https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/2026-10-06/>

It downloads missing/empty files next to the root scripts, retains existing nonempty final files and resumes `.part` files. The release directory contained:

```text
compounds.parquet
patents.parquet
patent_compound_map.parquet
fpsim2_fingerprints.h5
biomedical_entities.parquet
biomedical_locations.parquet
biomedical_types.parquet
fields.parquet
```

Step 6.1 consumes the fingerprint index and patent mapping/title tables. Steps 6.2/6.2g consume `compounds.parquet`. The other prefetched tables are not direct inputs of the default scientific analyses.

No additional molecular data are downloaded by the frozen `run_v16.py` workflow. The general-purpose Step 5.4 API route, when explicitly used instead, obtains activity records for 11 targets and writes 22 CSV files, 11 target-metadata JSON files and `target_ids.json`. The API route is not used to replace the supplied ICHT cohort.

All `results - step...` tables, projections and caches in a new full run are generated by the analysis scripts. Their upstream dependencies are:

| Step | Scientific inputs |
| --- | --- |
| 1 | The five original study input files |
| 2, 3, 4 | Step 1 curated registry and audit |
| 5.0 | Step 1 registry |
| 5.1–5.3 | Step 1/5.0 data, calibration and manifests |
| 5.4 | Frozen ICHT external cohort and Step 1 registry |
| 6.1 | Step 1 literature cohort and prefetched SureChEMBL index/patent tables |
| 6.2 / 6.2g | SureChEMBL compounds, Step 5.0 query dataset and conventional scores; optional Step 6.1 coverage |
| 7 | Step 1 registry, Step 5.0 settings/scores and the selected patent backend output |

## 6. Expected reference results and comparison

`snapshots/ICHT_v16/metadata/reference_summary.json` records the cohort checks. The saved Step 1 registry contains **11,722 collection entries**: 123 literature compounds, 32 approved drugs, 7,521 ChEMBL entries and 4,046 DrugCentral entries. Literature labels are **47 AIM and 76 CM**. The frozen external cohort contains **29,267 entries across 11 targets**; per-target counts are in the summary and the preserved CSV audit.

The primary DCNS is the equal-weight mean of nearest-neighbor dissimilarity, the reference-calibrated local deficit and scaffold absence. Primary settings include seed 42, k=10 and up to 800 calibration anchors; the repeated projection seeds are 42, 123 and 456. Existing scripts retain their own prescribed bootstrap, permutation, projection and reference policies. Full saved settings and versions are retained with the author results.

Compare a new run to the supplied corresponding tables, rather than to filenames alone. Useful references include:

- `data/results - step1/01 - dataset/ro5_physicochemical_descriptors.csv`;
- `data/results - step3/07 - benchmark/benchmark_summary_mean_sd.csv`;
- the Step 5.0 calibration, diagnostic and novelty tables;
- the Step 5.4 dataset, structural evaluation and complementarity tables;
- the saved Step 6.2g comparison tables and manifest.

Identity columns, cohort sizes, target selection and method settings should agree. Compare floating-point results at the precision reported in the article and use the explicit numerical cross-checks in the scripts; do not require byte-identical figures or stochastic arrays across different native environments. The existing Eq. (4) consistency checks, where implemented, retain their encoded tolerances; this packaging adds no new scientific acceptance threshold.

The saved patent analysis used **28,536,765 unique standardized reference structures** from **31,602,833 input rows**. Seven unresolved native/time-out rows remained excluded after retries; they were not relabeled as chemically invalid. The original slow/retry/unresolved records are included in `metadata/patent_reference_exclusions/`. The saved manifest retains both its completion status and its provisional-reference qualification. A new native-library build or timeout outcome can alter this reference; identical full-library results must not be claimed without checking the same reference membership and exclusions. No exclusion policy is silently changed by this bundle.

## 7. Figures in manuscript v16

The scientific output groups correspond to:

| Output in the article/supplement | Main generating steps |
| --- | --- |
| Main Figure 1 | 1 |
| Main Figures 2–3; S1–S3 | 2 |
| Main Figures 4–5; S4–S8 | 3 |
| Main Figure 6; S9–S11 | 4 |
| Main Figures 7–12; S12–S20 | 5.0, with robustness/control outputs from 5.1–5.3 |
| Main Figures 13–14; S21–S30 | 5.4 |
| Main Figure 15; S31–S33 | 7 |
| S34–S35 | 6.1 |
| S36–S37 | 6.2/6.2g; the supplied author reference is the GPU run |

The saved-value renderer reproduces the v16 editorial layouts of **S2, S5A–D, S6 and S8A–B**, without fitting models, recomputing novelty scores or rebuilding distances:

```bash
python reproducibility/run_v16.py --prepare-only
python reproducibility/render_saved_figures_v16.py
```

Outputs are written to `reproduced_v16/figures/`; `reproduced_v16/render_validation.json` records input digests and saved-value checks. Plot exports use 400 dpi for raster content; S2 is drawn natively at 3000 × 2600 pixels, exceeding 400 ppi at a seven-inch width. No 200 dpi manuscript export is used.

To render those panels from a newly completed working run instead of the author snapshot:

```bash
python reproducibility/render_saved_figures_v16.py --data-dir . --out reproduced_v16_new_run
```

The pipeline's native figure filenames/layouts and the publication's final numbering are not always identical. The accompanying v16 manuscript/supplement remain the references for final captions and presentation. The saved-value renderer does not claim to rebuild every final Word/PDF page or every editorial figure layout; fonts and drawing-library versions may affect image appearance while the plotted values remain fixed.

## 8. Resuming and protecting existing work

See [README_checkpoint_resume.md](README_checkpoint_resume.md). Verified completion receipts skip finished analyses. Steps 3/6.2/6.2g can resume compatible checkpoints; incompatible grids/checkpoints are preserved and cause a stop. Steps without checkpoint-aware resume do not automatically overwrite existing results lacking a matching completion record.

Keep the compatibility JSON with the original root-level scripts. Adding helper scripts under `reproducibility/` leaves the root scientific source inventory unchanged. The supplied `.gitattributes` preserves scientific source/input bytes and appropriate shell-script line endings; do not renormalize these sources without checking the compatibility registry. Verify source digests on the actual clone before relying on historical checkpoint aliases. Moving results to different paths, machines or environments is not certified merely by providing this snapshot.

## 9. Provenance, citation and limits

The frozen cohort originates from ChEMBL; the patent reference uses SureChEMBL. Retain the supplied provenance and consult the upstream data documentation and terms. Cite the accompanying manuscript using its final bibliographic details when available. This README does not assign a new license or DOI to upstream databases or the source code; publication metadata and an author-approved source-code license are separate author decisions.

Preparation of this bundle did not refit embeddings, models, clusters or novelty scores, and did not rebuild the full patent reference. Packaging tests check checksums, extraction, command construction and saved-value figure reconstruction. They are not a claim that a complete fresh CPU/GPU analysis has already been rerun on every supported platform.

See [reproducibility/VALIDATION.md](reproducibility/VALIDATION.md) and its JSON report for the packaging checks, figure-only environment and reference PNG digests.
