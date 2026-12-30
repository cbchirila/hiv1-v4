#!/usr/bin/env bash
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
cd -- "$(dirname -- "$0")"
update_lock=0
case "${1:-}" in
  '') ;;
  --update-lock) update_lock=1 ;;
  --help)
    echo 'Usage: bash setup_env4.sh [--update-lock]'
    echo 'Default: install requirements-lock-linux.txt without replacing it.'
    echo '--update-lock: resolve current direct requirements and create/update the Linux lock.'
    exit 0 ;;
  *) echo 'Usage: bash setup_env4.sh [--update-lock]' >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Too many arguments' >&2; exit 2; }
if [[ "$update_lock" == 0 && ! -f requirements-lock-linux.txt ]]; then
  echo 'ERROR: requirements-lock-linux.txt missing. Run bash setup_env4.sh --update-lock once to create a Linux-specific lock.' >&2
  exit 1
fi
if ! command -v python3.11 >/dev/null; then
  echo 'Python 3.11 is required. On supported Debian/Ubuntu releases: sudo apt install python3.11 python3.11-venv' >&2
  exit 1
fi
python3.11 -m venv env4
PY="$PWD/env4/bin/python"
"$PY" -c 'import sys; assert sys.version_info[:2] == (3,11)'
"$PY" -m pip install --upgrade pip setuptools wheel
if [[ "$update_lock" == 1 ]]; then
  "$PY" -m pip install --upgrade -r requirements.txt
else
  "$PY" -m pip install -r requirements-lock-linux.txt
fi
"$PY" -m pip check
"$PY" step0b_verify_env4.py
if [[ "$update_lock" == 1 ]]; then
  "$PY" -m pip freeze > requirements-lock-linux.txt.tmp
  mv -- requirements-lock-linux.txt.tmp requirements-lock-linux.txt
fi
echo 'Environment ready. Activate with: source env4/bin/activate'
