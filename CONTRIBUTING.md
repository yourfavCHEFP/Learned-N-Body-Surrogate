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

## Attribution

Commit messages and pull request descriptions should describe the work. Do not
add tool or assistant attribution lines to commits, pull requests, code, or
documentation.
