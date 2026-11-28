#!/usr/bin/env bash
# Continue a run that was interrupted (power cut, closed terminal, Ctrl+C, crash).
# Finished runs are kept and skipped; a lock left by the stopped run is removed automatically.
#   ./4_resume.sh            continues the full study
#   ./4_resume.sh quick      continues the quick check
# Options as for the other launchers: --workers N, --background
set -euo pipefail
source "$(dirname "$0")/_common.sh"
mode=full
if [ "${1:-}" = "quick" ] || [ "${1:-}" = "full" ]; then mode="$1"; shift; fi
echo "Resuming the $mode run in results/$([ "$mode" = full ] && echo final_study || echo quick_check) ..."
run_mode "$mode" "$@"
