#!/usr/bin/env bash
# fetch_artifacts.sh — re-hydrate git-ignored artifact payloads from HF backups.
# Sources (DECISIONS.md "HF 실측"):
#   Bigenlight/banana_in_pot_hilserl        (model: classifier ckpt, urdf, FK, config)
#   Bigenlight/banana_in_pot_rl             (dataset, PRIVATE: 4D offline RL buffer backup)
#   Bigenlight/banana_in_pot_ee_lerobot_v3  (7D rebuild source)
# After fetching, verify: (cd artifacts && sha256sum -c manifest.sha256).
# TODO(M1): implement `huggingface-cli download` calls into artifacts/ subdirs.
set -euo pipefail
echo "TODO(M1): huggingface-cli download of the above repos into artifacts/."
echo "Manifest verify: (cd \"$(dirname \"$0\")/../artifacts\" && sha256sum -c manifest.sha256)"
exit 0
