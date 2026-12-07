# Contributing to Experanto

## Code of Conduct

This project follows the [Contributor Covenant v3.0](https://www.contributor-covenant.org/version/3/0/code_of_conduct/). By participating, you are expected to uphold it.

## Setup

```bash
git clone https://github.com/sensorium-competition/experanto.git
cd experanto
pip install -e ".[dev]"
```

## Code Style

We use [black](https://black.readthedocs.io/), [isort](https://pycqa.github.io/isort/), and [pyright](https://github.com/microsoft/pyright) — all configured in `pyproject.toml`. Docstrings should follow NumPy style.

## Tests

Tests live in `tests/`. Synthetic data fixtures are created via context managers in `tests/create_*.py` — follow this pattern for new tests so no real data files are left on disk.

```bash
pytest                                       # all tests
pytest tests/test_sequence_interpolator.py  # single file
```

## Documentation

All sources are in the `docs/` folder. To build locally:

1. Install the documentation dependencies:
   ```bash
   pip install -e ".[docs]"
   ```

2. From inside the `docs/` folder:
   ```bash
   cd docs
   make clean html
   ```

3. Open `docs/build/html/index.html` in your browser.

## Branches and Releases

Experanto follows the [Gitflow workflow](https://www.atlassian.com/git/tutorials/comparing-workflows/gitflow-workflow). Development happens on `develop`, the default branch. `main` holds released code and changes only through release and hotfix merges. Every merge into `main` is tagged with its version (`v0.1.0`, `v0.2.0`, ...).

- For a feature or a fix, branch off `develop` and open the PR against `develop`. Merging needs one approving review.
- For a release, a maintainer branches `release/x.y.z` off `develop`, sets the version in `pyproject.toml`, and opens a PR against `main`. Merging needs two approving reviews. The maintainer then tags the merge commit `vx.y.z` and merges `main` back into `develop` through a PR.
- An urgent fix for released code goes on a `hotfix/x.y.z` branch off `main`. It is merged into `main` like a release, tagged, and then merged into `develop`.

Release and hotfix PRs are merged with a merge commit, not squashed, so that `main` and `develop` keep a shared history.

## Pull Requests

Before submitting a PR, please open an issue to discuss your proposed change. PRs that merely reorganize or copy existing code without clear motivation, or that don't align with the project's direction, will be closed without review. Maintainer time is limited — please use it respectfully.

- Keep PRs focused; one logical change per PR.
- All existing tests must pass; add tests for new behavior.
- Code style checks and type checking must pass.
- Keep documentation up to date — add, update, or remove docstrings and `docs/source/` pages to reflect your changes.