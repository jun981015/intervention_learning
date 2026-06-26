#!/usr/bin/env bash
# Regenerate the gRPC python stubs from services.proto.
#
# Run from the repo root (the directory that contains `src/`):
#
#   bash src/hilrl/transport/make_proto.sh
#
# Requires the dev extra (grpcio-tools). Install with: `uv sync --extra dev`.
#
# The `-I src` import root makes the generated import line
# `from hilrl.transport import services_pb2` resolve correctly, so no manual
# import fix-up is needed.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

uv run python -m grpc_tools.protoc \
    -I src \
    --python_out=src \
    --grpc_python_out=src \
    src/hilrl/transport/services.proto

echo "Generated src/hilrl/transport/services_pb2.py and services_pb2_grpc.py"
