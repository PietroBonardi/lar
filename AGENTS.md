# AGENTS.md

Project context and conventions for **LAR (`lift-area-ratio`)**.

## Overview

`lift-area-ratio` (`lar`) is a lightweight Python library implementing **Lift Area Ratio (LAR)**, a population-independent binary classification discrimination metric defined as the area between a model's Event Rate Ratio (ERR) lift curve and the random baseline (`err = 1`), normalized by the oracle curve.

## Repository Layout

- `lar/__init__.py` — public exports (`LiftAreaRatio`, `LARResult`)
- `lar/core.py` — core metric implementation (`LiftAreaRatio`, `LARResult`, plotting, summary, input validation)
- `tests/test_lar.py` — `pytest` unit test suite
- `example/demo.py` — synthetic good vs. weak model demo
- `pyproject.toml` — single source of truth for packaging, dependencies (`numpy`, `pandas`, `matplotlib`), dev extras (`pytest`), and pytest config (do not add `requirements.txt`)
- `.github/workflows/test.yaml` — CI test matrix (Python 3.10–3.13)
- `.github/workflows/publish.yaml` — PyPI publish workflow triggered on `v*` tags
- `.github/dependabot.yml` — monthly Dependabot updates for GitHub Actions

## Development & Verification

- Install editable with dev dependencies:
  ```bash
  pip install -e ".[dev]"
  ```
- Run tests:
  ```bash
  .venv/bin/pytest -v
  ```
- Run demo headlessly:
  ```bash
  MPLBACKEND=Agg .venv/bin/python example/demo.py
  ```

## Git & Release Workflow

- `main` is protected: always create a branch (`fix/...`, `feat/...`, `chore/...`, `docs/...`) and open a PR against `main`.
- After merge, switch back to `main`, pull with `--prune`, and delete the merged branch.
- Releases: bump `version` in `pyproject.toml`, merge to `main`, then push a matching `vX.Y.Z` tag to trigger PyPI publication.
