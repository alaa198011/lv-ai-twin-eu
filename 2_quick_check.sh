#!/usr/bin/env bash
# Step 2: short run (about 15-30 min) that exercises every stage and level. Its numbers are NOT the study result.
# Options: --workers N   (default: CPU threads minus 2, at most 8)
#          --background  (keeps running after you close the terminal)
set -euo pipefail
source "$(dirname "$0")/_common.sh"
run_mode quick "$@"
