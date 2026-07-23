#!/usr/bin/env bash
# rescue_artifacts.sh — DONE (DESIGN §0A). Recorded here for provenance.
# The HIL-SERL prep artifacts were rescued from Trash into real_hil_rl/artifacts/
# (hilserl/ + banana_in_pot_hilserl/) and checksummed into artifacts/manifest.sha256.
# Large payloads (54MB buffer, 29MB classifier, videos) are git-ignored; the manifest
# + this script are committed. Re-running is a no-op unless the source Trash path exists.
set -euo pipefail
SRC="$HOME/.local/share/Trash/files/Put_right_banana_in_the_pot-20260707T103848Z-3-001"
DST="$(cd "$(dirname "$0")/.." && pwd)/artifacts"
if [[ ! -d "$SRC" ]]; then
  echo "Source Trash path gone (expected — already rescued). Verifying manifest instead."
  ( cd "$DST" && sha256sum -c manifest.sha256 )
  exit 0
fi
cp -a "$SRC/hilserl" "$DST/" 2>/dev/null || true
cp -a "$SRC/hf_upload" "$DST/" 2>/dev/null || true
echo "Rescued to $DST. Now run: (cd \"$DST\" && sha256sum -c manifest.sha256)"
