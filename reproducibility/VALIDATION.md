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
