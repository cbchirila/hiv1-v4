#!/usr/bin/env bash
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
cd -- "$(dirname -- "$0")"
PY="$PWD/env4/bin/python"
dry=0
positional=()
for arg in "$@"; do
  if [[ "$arg" == --dry-run ]]; then dry=1; else positional+=("$arg"); fi
done
[[ ${#positional[@]} -le 2 ]] || { echo 'Usage: bash start.sh [starting step] [cpu|gpu] [--dry-run]' >&2; exit 2; }
first=${positional[0]:-0.0}
backend=${positional[1]:-cpu}
[[ "$first" != 6.2g ]] || backend=gpu
if [[ "$first" == 6.2 && "$backend" == gpu ]]; then first=6.2g; fi
case "$first" in
0.0|1|2|3|4|5.0|5.1|5.2|5.3|5.4|6.1|6.2|6.2g|7) ;;
*) echo 'Invalid starting step' >&2; exit 2;;
esac
case "$backend" in cpu|gpu) ;; *) echo 'Backend must be cpu or gpu' >&2; exit 2;; esac
if [[ "$dry" == 0 ]]; then
  [[ -x "$PY" ]] || { echo 'ERROR: env4 not found. Run bash setup_env4.sh first.' >&2; exit 1; }
  "$PY" -m pip check
  "$PY" step0b_verify_env4.py
fi
run=0
step() {
  local id=$1 script=$2
  shift 2
  if [[ "$first" == "$id" ]]; then run=1; fi
  if [[ "$run" == 0 ]]; then return 0; fi
  if [[ "$dry" == 1 ]]; then
    printf '[PLAN] Step %s: %q ' "$id" "$script"
    if [[ $# -gt 0 ]]; then printf '%q ' "$@"; fi
    printf '\n'
    return 0
  fi
  echo "[$(date -Is)] Starting Step $id"
  if [[ "$id" == 0.0 ]]; then
    "$PY" -u "$script" "$@" || return $?
  else
    "$PY" -u step0n_run_module.py --log "logs/step${id}.log" --resume-existing "$script" "$@" || return $?
  fi
  echo "[$(date -Is)] Completed Step $id"
}
step 0.0 step0a_download_surechembl.py
step 1 step1_standardization_descriptors_ro5.py
step 2 step2_scaffolds_diversity_networks.py
step 3 step3_chemical_space_dimensionality_reduction.py
step 4 step4_clustering_bitbirch_isim_pac.py
step 5.0 step5.0_structural_novelty_dcns_calibration.py
step 5.1 step5.1_dcns_weight_sensitivity.py
step 5.2 step5.2_neighbor_verification_local_density.py
step 5.3 step5.3_calibration_anchor_stability.py
step 5.4 step5.4_external_validation_chembl.py
step 6.1 step6.1_patent_coverage_surechembl.py
if [[ "$backend" == gpu ]]; then
  step 6.2g step6.2g_patent_novelty_pdcns.py
  step 7 step7_dcns_ranking_patent_case_study.py --step62 'results - step6.2g'
else
  step 6.2 step6.2_patent_novelty_pdcns.py
  step 7 step7_dcns_ranking_patent_case_study.py
fi
if [[ "$dry" == 1 ]]; then echo 'Dry run completed. No commands were executed.'; else echo 'Pipeline completed.'; fi
