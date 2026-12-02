#!/usr/bin/env bash
# Held-out screws overnight (2026-12-01, the user): build D_overlay_offset_heldout, train GR00T on it
# (~4.7 h at 1.68 s/step), then the ACT baseline on the same set (~3.3 h). Robot idle, no policy
# servers, on the user's word:
#
#   SCREWS="Screw_0 Screw_2 ..." setsid nohup scripts/overnight_heldout.sh \
#       > ~/groot_runs/overnight_heldout_console.log 2>&1 &
set -uo pipefail
: "${SCREWS:?set SCREWS to the held-out screws}"
export SCREWS
HERE=$(cd "$(dirname "$0")/.." && pwd)
echo "$(date '+%F %T') overnight held-out: $SCREWS"
"$HERE/scripts/train_d_overlay_offset_heldout.sh"
echo "$(date '+%F %T') GR00T done; ACT next"
"$HERE/act/train_act_heldout.sh"
echo "$(date '+%F %T') overnight done"
