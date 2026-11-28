#!/usr/bin/env bash
# Step 1: create the Python environment (.venv) and run the automatic tests. Run once.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    echo "python3 is missing. Install it with:  sudo apt install python3 python3-venv"; exit 1
fi
python3 - <<'PY' || exit 1
import sys
if sys.version_info < (3, 11):
    sys.exit(f"Python 3.11 or newer is needed; this is {sys.version.split()[0]}.")
PY
if ! python3 -c "import ensurepip, venv" >/dev/null 2>&1; then
    echo "The Python venv module is missing. Install it with:  sudo apt install python3-venv"; exit 1
fi

if [ ! -x .venv/bin/python ]; then
    echo "Creating the Python environment in .venv ..."
    python3 -m venv .venv
fi
echo "Installing the pinned packages (a few minutes the first time) ..."
.venv/bin/python -m pip install --upgrade pip >/dev/null
.venv/bin/python -m pip install -r requirements.txt
echo
echo "Checking that OpenDSS loads ..."
.venv/bin/python -c "import opendssdirect as dss; print('OpenDSS OK:', dss.Basic.Version().split(' revision')[0])"
echo
echo "Running the automatic tests ..."
.venv/bin/python -m pytest -q tests/test_eu.py   # European copy: original tests target the 3-bus feeder (EU_STUDY.md)
echo
echo "Setup finished. Next step:  ./2_quick_check.sh"
