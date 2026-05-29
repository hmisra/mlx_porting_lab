#!/usr/bin/env bash
set -euo pipefail

mlx-port convert-and-validate \
  --manifest examples/manifests/qwen2_0_5b.yaml
