#!/bin/bash
# Run on the robot computer: installs the launcher, policies and configs into Berkeley-Humanoid-Lite. Starts nothing.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/package" && pwd)"; DST="${1:-$HOME/Berkeley-Humanoid-Lite}"
[ -f "$DST/run_locomotion_gamepad.py" ] || { echo "$DST is not the robot's Berkeley-Humanoid-Lite folder"; exit 1; }
cd "$SRC"; find . -type f ! -name '.*' ! -path '*/__pycache__/*' | while read -r f; do
  if cmp -s "$f" "$DST/$f"; then echo "up to date  $f"; continue; fi
  if [ -e "$DST/$f" ]; then cp -p "$DST/$f" "$DST/$f.backup_$(date +%Y%m%d_%H%M%S)"; echo "backed up   $f"; fi
  mkdir -p "$(dirname "$DST/$f")"; cp "$f" "$DST/$f"; echo "installed   $f"
done
echo "Done. Next: docs/run-on-robot.md"
