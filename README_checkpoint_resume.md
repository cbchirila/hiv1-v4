# Starting and resuming the pipeline

Use [README.md](README.md) for the frozen-data manuscript v16 workflow. `start.bat` and `start.sh` now call the same `reproducibility/run_v16.py` driver, use the frozen ICHT cohort and route the analysis and patent steps to their selected RDKit environments.

| Windows command | Behavior |
| --- | --- |
| `start.bat --dry-run` | Print the complete CPU plan; no execution, downloads or environment checks |
| `start.bat` | Frozen v16 CPU workflow through Step 7 |
| `start.bat 1 gpu` | Start at Step 1; select GPU Step 6.2g, then Step 7 |
| `start.bat 6.2g --dry-run` | Print the GPU patent/Step 7 plan only |
| `start.bat 6.2g` | Start/resume 6.2g, then run Step 7 using GPU outputs |
| `start.bat 7 gpu` | Step 7 only, reading `results - step6.2g` |
| `start.bat 7` | Step 7 only, reading `results - step6.2` |

On Linux, use the same arguments after `bash start.sh`. CPU and GPU are alternatives; a GPU failure does not trigger an automatic CPU recomputation. Prepare a compatible CUDA/PyCUDA environment separately for the GPU route.

Analysis steps use `step0n_run_module.py`. Logs and completion receipts are stored in `logs`. Finished steps are skipped only when code, environment, inputs and the output inventory match a valid completion receipt. Previous logs are appended to; a failed invocation does not delete completion records.

Steps 3, 6.2 and 6.2g can resume their own checkpoints. For other steps, existing outputs without a verifiable completion receipt stop the launcher rather than being assumed complete or overwritten. If command-line arguments differ, a receipt may correctly stop matching; do not bypass this check without establishing why the inputs/settings differ.

Keep `checkpoint_source_compatibility.json` next to the root scripts. It contains verified source-name revisions for `step0_` -> `common_` -> `step0a`–`step0n`; it contains no molecular database. Subsequent source changes disable historical aliases for the changed source. Original data, parameter and package-version checks remain active.

Step 3 preserves incompatible checkpoints and grid results. Steps 6.2/6.2g select the compatible fingerprint cache with the most committed rows and keep other cache folders. CPU and GPU outputs remain separate.

For a complete working-run transfer, keep the full result trees, numerical filename indexes, manifests, shards, checkpoints, logs and receipts. The selected reference exports in `snapshots/ICHT_v16/` are not a substitute for these full resumable trees. Path, machine or software-environment changes can require a separate compatibility assessment.

## Source bytes and publication checks

Run `python reproducibility/verify_source_integrity.py` before using a transferred or freshly cloned copy with existing progress. Keep `.gitattributes` and `.gitignore` in the published repository. The verifier is read-only and the manuscript driver checks it before starting analyses. It rejects line-ending conversion as well as substantive source/input changes, preserving the existing strict checkpoint policy. Scientific calculation code is unchanged; verified launcher revisions are recorded in the source-compatibility registry. See README.md for publication through a Git client and verification of a fresh clone. Never delete or overwrite results to resolve a source-integrity error.

The unused `drugcentral.smi` has been removed; only `4099_drugcentral.smi` is used for DrugCentral calculations. The launcher retains the removed file's former digest as a receipt-only marker and records its previous source revision in the compatibility registry. This preserves existing verified completion receipts without recreating the file, changing dataset selection, or rewriting saved progress. All other source, input, environment and output checks remain active.

The portable v16 bundle uses LF for all integrity-protected text. The registry retains the pre-normalization source and input digests for existing receipts. Those historical input digests are used only after exact verification of all current root scripts and registered inputs; changed structures, dependency locks, settings, environments or outputs are not accepted as a formatting migration. Saved receipts and checkpoint files are never rewritten by this migration.

## RDKit environments and saved progress

The default `analysis` profile uses RDKit 2026.9.2 in `env4`; `patent-v16` uses 2026.9.1 in `env4_patent_v16`, matching native version 2026.09.1 in the original GPU reference. Both CPU Step 6.2 and GPU Step 6.2g use the selected patent profile. Step 7 uses the analysis interpreter and reads the selected backend output.

Setup verifies an existing environment without installing/upgrading packages. Keep original interpreter paths when resuming and pass `--analysis-python` / `--patent-python` explicitly as needed. For a CPU reference recorded with RDKit 2026.09.2, use `--patent-profile analysis` together with its original interpreter. Never relabel a `.1` cache as `.2` or edit saved signatures. The added preflight does not certify reuse after a machine/path/package change; the original strict receipt/cache checks remain active.

Use `python reproducibility/run_v16.py --backend gpu --from-step 6.2g --through-step 6.2g --patent-python /original/env4/bin/python --check-environments` to check a GPU resume without executing calculations. See README.md for CPU, Windows and fresh-install examples. The read-only metadata reader does not truncate uncommitted tails, repair caches or rewrite checkpoint files.
