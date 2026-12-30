#!/usr/bin/env bash
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
cd -- "$(dirname -- "$0")"
boot=${V16_BOOTSTRAP_PYTHON:-}
if [[ -z "$boot" ]]; then
  if [[ -x "$PWD/env4/bin/python" ]]; then boot="$PWD/env4/bin/python";
  elif command -v python3.11 >/dev/null; then boot=$(command -v python3.11);
  else echo 'Python 3.11 is required; set V16_BOOTSTRAP_PYTHON to its executable.' >&2; exit 1; fi
fi
exec "$boot" "$PWD/reproducibility/environment_v16.py" setup "$@"
