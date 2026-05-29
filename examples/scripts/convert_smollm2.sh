#!/usr/bin/env bash
set -euo pipefail

mlx-port convert-and-validate \
  --manifest examples/manifests/smollm2_135m.yaml
