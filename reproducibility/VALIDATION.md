# Packaging and saved-value validation

This bundle was checked without refitting scientific models or recomputing novelty scores.

- The snapshot archive and all 124 members passed SHA-256 verification.
- Nine temporary-fixture tests passed for verification, extraction, preservation of changed inputs, invalid archives/paths, CPU/GPU selection, frozen Step 5.4 input selection and read-only dry-run behavior.
- The full saved-value figure renderer completed 244 checks.
- The eight reconstructed PNGs for S2, S5A-D, S6 and S8A-B were byte-identical to the author-provided final v16 PNGs. Reference digests are recorded in validation_report.json.
- The selected S2 scaffold records matched the saved v16 selection.
- All existing root scientific scripts and original study input files were retained without byte changes.

The figure-only validation used Python 3.10.10, NumPy 1.26.4, pandas 2.2.3, Matplotlib 3.10.0 and RDKit 2025.03.3, matching the later editorial rendering workflow. This is separate from the recorded scientific analysis environments. Do not replace the analysis lock files with the figure-only environment in an attempt to alter or refit the study.

No complete fresh CPU/GPU pipeline, bulk patent scan or Linux dependency installation was executed during packaging. The checks above validate the frozen data, command construction and the specified saved-value figure exports, not all possible environments or a full new scientific run.

Publication integrity correction: `.gitattributes` and `.gitignore` are required release files. The publication preflight checks exact source/input bytes against `source_integrity_v16.json` and the existing checkpoint registry; converted files are rejected without writes. Earlier packaging checks above concern the approved author bundle, not GitHub copies whose line endings were subsequently changed. The new read-only guard does not change calculation methods or weaken checkpoint compatibility.

The publication correction passed nine source-integrity fixture tests and the nine existing bundle fixture tests. All 38 protected files and four historical source profiles were verified after local Git clones using `core.autocrlf=false`, `true` and `input`; a Git source archive also retained the approved bytes. Full-run guard ordering, read-only verification and publication ignore rules were checked. No scientific step was executed and no source, original input, frozen snapshot or saved result was changed. These local round-trip checks do not claim that a later remote upload has already been validated; check a fresh GitHub clone after publication.

Unused-input cleanup: `drugcentral.smi` was removed; the scientific DrugCentral input remains `4099_drugcentral.smi`. A digest-only legacy receipt marker and a verified pre-cleanup launcher profile preserve matching saved completion records. The current source manifest protects 37 files. Scientific step implementations, the original study inputs and the frozen ICHT snapshot are unchanged; no scientific analysis was executed.
