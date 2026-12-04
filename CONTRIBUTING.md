# Contributing

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pre-commit install
```

`pre-commit install` wires ruff and mypy into your commits. Both also run in CI,
together with the test suite and a coverage gate.

## Checks

```bash
make test        # pytest, with the coverage gate (70% of src/)
make lint        # ruff check .
make typecheck   # mypy src
```

Everything must be green before a pull request is reviewable. A change that
alters a number in the README must also update the table it appears in — the
project's whole point is that the documentation matches the measurements.

## Measuring a change

Numbers in the README, `PHASE1_RESULTS.md` and `docs/index.html` come from one
command:

```bash
make reproduce
```

It runs the report twice, compares the two JSON outputs byte for byte, and only
then writes `results/phase1_metrics.json`. If your change moves a number,
include the regenerated JSON in the pull request.

## Scope

This is a research repository, not a library with a compatibility promise.
Breaking changes to the experiment scripts are acceptable when they make the
evaluation more honest; they are not acceptable when they only make a result
look better.

## Releasing

A version bump marks a change in what the published measurements mean, not a
change in an API contract. To cut a release:

1. Bump `version` in `pyproject.toml` and `version` / `date-released` in
   `CITATION.cff`, and add a matching section to `CHANGELOG.md`.
2. Confirm the artefacts build and carry the marker this package is typed for:

   ```bash
   python -m build && python -c "import glob,zipfile;print([n for n in zipfile.ZipFile(glob.glob('dist/*.whl')[0]).namelist() if n.endswith('py.typed')])"
   ```

3. Tag the merge commit and publish the release:

   ```bash
   git tag -a v0.2.0 -m "v0.2.0" && git push origin v0.2.0
   gh release create v0.2.0 --title "v0.2.0" --notes-from-tag
   ```

4. Publishing to PyPI is automated by
   [`publish.yml`](.github/workflows/publish.yml), which runs on the release
   being published. It authenticates with the repository secret
   `PYPI_API_TOKEN` — a PyPI API token scoped to this one project, revocable
   from the project's *Publishing* settings. The one-time setup is to create
   such a token on PyPI and store it as an Actions secret named
   `PYPI_API_TOKEN`. The workflow can also be run manually from the Actions tab
   to publish an already-tagged release.

   Trusted publishing (OIDC, no stored token) was tried first and is preferable
   in principle; PyPI rejected the exchange with `invalid-publisher` on every
   attempt, so the workflow uses the token instead. If a trusted publisher is
   later registered and verified, drop the `password:` input and restore
   `id-token: write` on the publishing job.

## Attribution

Commit messages and pull request descriptions should describe the work. Do not
add tool or assistant attribution lines to commits, pull requests, code, or
documentation.
