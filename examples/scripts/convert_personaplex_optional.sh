#!/usr/bin/env bash
set -euo pipefail

mlx-port inspect \
  --manifest examples/manifests/personaplex_7b_v1.yaml

mlx-port convert \
  --manifest examples/manifests/personaplex_7b_v1.yaml \
  --allow-gated
