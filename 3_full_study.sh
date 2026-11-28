#!/usr/bin/env bash
# Step 3: the final study (1,960 test runs plus pilot and training; about 6-7 h on 4 cores, 3.5-4 h on 8; see README).
# Keep the laptop on mains power. Options: --workers N, --background (recommended; see README).
set -euo pipefail
source "$(dirname "$0")/_common.sh"
if [ -f results/final_study/CHECK_RESULTS.txt ] && grep -q "ALL CHECKS PASSED" results/final_study/CHECK_RESULTS.txt; then
    echo "results/final_study already holds a finished, checked study. Nothing to do."
    echo "To repeat the study from scratch, move that folder away first."; exit 0
fi
run_mode full "$@"
