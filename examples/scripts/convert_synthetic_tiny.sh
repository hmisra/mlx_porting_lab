#!/usr/bin/env bash
set -euo pipefail

mlx-port convert-and-validate \
  --manifest examples/manifests/synthetic_tiny.yaml
