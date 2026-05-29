# Summary

<!-- What does this change do, and why? Link any related issues (e.g. "Closes #123"). -->

## Type of change

<!-- Check all that apply. -->

- [ ] Bug fix
- [ ] New feature
- [ ] New or updated adapter
- [ ] Refactor / internal cleanup
- [ ] Documentation
- [ ] Build / CI / tooling
- [ ] Other

## Checklist

- [ ] `ruff check .` passes
- [ ] `ruff format --check .` passes
- [ ] Lightweight tests pass (`python -m pytest tests/test_manifest.py tests/test_key_mapping.py tests/test_cli_smoke.py tests/test_parity_math.py tests/test_optional_personaplex_manifest.py tests/test_hidream_helpers.py -q`)
- [ ] Synthetic parity test run on Apple Silicon, if this touches the conversion pipeline or an adapter (`python -m pytest tests/test_synthetic_tiny_conversion.py -q`)
- [ ] Docs and/or CHANGELOG updated where relevant
- [ ] No large artifacts or generated files committed (weights, `artifacts/*`, `*.png`, tensor-key dumps, etc.)

## Notes for reviewers

<!-- Anything reviewers should focus on, known limitations, follow-ups, or manual test steps. -->
