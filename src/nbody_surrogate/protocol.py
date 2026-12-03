"""Phase 1 protocol: honest split, train-only normalisation, integrator labels,
and a max-over-time energy metric.

Phase 0 made the documentation match the code. Phase 1 makes the *evaluation*
measure what it claims to measure. Every choice here is deliberate:

* ``chronological_split`` replaces ``random_split``. A random shuffle over
  consecutive timesteps puts 100% of "test" samples within two timesteps of a
  training sample; that measures interpolation, not generalisation.
* ``fit_normalizer_on_train`` is called on the *training slice only*. The old
  pipeline fitted the normaliser on the full trajectory before splitting, so
  its statistics carried validation and test information into training.
* ``differenced_accelerations`` derives targets from the simulated velocities
  instead of from the closed-form Newtonian formula, so the task is "reproduce
  what the integrator did" rather than "regress a formula already known in
  closed form".
* ``energy_drift_stats`` reports ``max_t |dE/E_0|`` over the rollout instead of
  a single-endpoint ratio, which can look small by accident of the final state.

Nothing in this module imports torch, so it stays usable for pure
data-protocol work.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .dataset import (
    Normalizer,
    compute_gravitational_accelerations,
    differenced_accelerations,
)

# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Split:
    """Index arrays into the sample list, plus the provenance of the split.

    ``embargo`` records how many samples were discarded between blocks.
    Reporting it matters: a split that silently drops data to look clean is
    not free.
    """

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    kind: str
    embargo: int = 0

    def __post_init__(self) -> None:
        for name in ("train", "val", "test"):
            arr = np.asarray(getattr(self, name))
            if arr.ndim != 1:
                raise ValueError(f"{name} indices must be 1-D")
            if len(arr) and arr.min() < 0:
                raise ValueError(f"{name} indices must be non-negative")
        overlap = (
            set(self.train.tolist()) & set(self.val.tolist())
            | set(self.train.tolist()) & set(self.test.tolist())
            | set(self.val.tolist()) & set(self.test.tolist())
        )
        if overlap:
            raise ValueError(f"split blocks overlap on {len(overlap)} indices")

    @property
    def sizes(self) -> dict[str, int]:
        return {k: len(getattr(self, k)) for k in ("train", "val", "test")}

    def to_dict(self) -> dict:
        def ends(a: np.ndarray) -> list[int]:
            return [int(a[0]), int(a[-1])] if len(a) else []

        return {
            "kind": self.kind,
            "embargo": self.embargo,
            "sizes": self.sizes,
            "train_first_last": ends(self.train),
            "val_first_last": ends(self.val),
            "test_first_last": ends(self.test),
        }


def chronological_split(
    n_samples: int,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    embargo: int = 10,
) -> Split:
    """Contiguous train/val/test blocks in time order, with an embargo.

    The test block is the tail of the trajectory, so the reported error is
    genuine extrapolation forward in time. ``embargo`` samples are dropped on
    each side of every boundary so that no test input can be the immediate
    temporal neighbour of a training input.
    """
    if n_samples < 30:
        raise ValueError("need at least 30 samples to split chronologically")
    if not 0 < train_frac < 1 or not 0 <= val_frac < 1:
        raise ValueError("fractions must be in (0, 1)")
    if train_frac + val_frac >= 1:
        raise ValueError("train_frac + val_frac must leave room for a test block")
    if embargo < 0:
        raise ValueError("embargo must be non-negative")

    n_train = int(n_samples * train_frac)
    n_val = int(n_samples * val_frac)

    train = np.arange(0, n_train)
    val_start = n_train + embargo
    val = np.arange(val_start, val_start + n_val)
    test_start = val_start + n_val + embargo
    test = np.arange(test_start, n_samples)

    if len(val) == 0 or len(test) == 0:
        raise ValueError(
            f"embargo {embargo} leaves an empty block "
            f"(n={n_samples}, train={n_train}, val={n_val})"
        )
    return Split(train=train, val=val, test=test, kind="chronological", embargo=embargo)


def random_split_indices(
    n_samples: int,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = 42,
) -> Split:
    """The pre-Phase-1 split, kept only so its leakage can be quantified.

    Do not use this for reporting a result. ``split_leakage`` measures how far
    each test sample sits from its nearest training sample; for this dataset
    the answer is 1-2 timesteps.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_train = int(n_samples * train_frac)
    n_val = int(n_samples * val_frac)
    return Split(
        train=np.sort(perm[:n_train]),
        val=np.sort(perm[n_train : n_train + n_val]),
        test=np.sort(perm[n_train + n_val :]),
        kind="random",
        embargo=0,
    )


def system_split(
    system_ids: np.ndarray,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = 42,
) -> Split:
    """Hold out entire systems rather than timesteps.

    This is the only split under which "generalisation" means anything for a
    multi-system dataset: with a by-timestep split a model can fit one system
    and still score well on the others' neighbouring states.
    """
    system_ids = np.asarray(system_ids)
    if system_ids.ndim != 1:
        raise ValueError("system_ids must be 1-D, one id per sample")
    unique = np.unique(system_ids)
    if len(unique) < 3:
        raise ValueError("need at least 3 distinct systems to split by system")

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_train = max(1, int(len(unique) * train_frac))
    n_val = max(1, int(len(unique) * val_frac))
    train_sys = set(shuffled[:n_train].tolist())
    val_sys = set(shuffled[n_train : n_train + n_val].tolist())
    test_sys = set(shuffled[n_train + n_val :].tolist())

    idx = np.arange(len(system_ids))
    return Split(
        train=idx[np.isin(system_ids, list(train_sys))],
        val=idx[np.isin(system_ids, list(val_sys))],
        test=idx[np.isin(system_ids, list(test_sys))],
        kind="by-system",
        embargo=0,
    )


def split_leakage(split: Split, times: np.ndarray) -> dict:
    """For each test sample, the temporal distance to its nearest train sample.

    A temporal split gives one large gap; a random split over consecutive
    timesteps gives 1-2 steps for every sample. This is the number that decides
    whether a reported "test" score means anything.
    """
    times = np.asarray(times, dtype=float)
    if not len(split.test) or not len(split.train):
        return {"n_test": int(len(split.test)), "note": "empty test or train block"}
    train_times = np.sort(times[split.train])
    test_times = times[split.test]
    pos = np.searchsorted(train_times, test_times)
    left = np.clip(pos - 1, 0, len(train_times) - 1)
    right = np.clip(pos, 0, len(train_times) - 1)
    d = np.minimum(
        np.abs(test_times - train_times[left]), np.abs(test_times - train_times[right])
    )
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    steps = d / dt if dt else d
    return {
        "n_test": int(len(split.test)),
        "min_gap_steps": float(steps.min()),
        "median_gap_steps": float(np.median(steps)),
        "max_gap_steps": float(steps.max()),
        "frac_test_within_2_steps": float(np.mean(steps <= 2.0)),
    }


# --------------------------------------------------------------------------
# Label source
# --------------------------------------------------------------------------


def accelerations_for(trajectory, source: str = "analytic") -> np.ndarray:
    """Return (T, N, 3) targets for the requested label source.

    ``analytic``    -- closed-form G m r / r^3 (the pre-Phase-1 default)
    ``differenced`` -- central difference of the recorded velocities
    ``integrator``  -- the REBOUND-computed accelerations stored with the data
                       (falls back to ``differenced`` for files that predate
                       acceleration recording)
    """
    if source == "analytic":
        return compute_gravitational_accelerations(
            trajectory["positions"], trajectory["masses"], G=trajectory["G"]
        )
    if source == "differenced":
        return differenced_accelerations(trajectory["velocities"], trajectory["times"])
    if source == "integrator":
        if "accelerations" in trajectory:
            return np.asarray(trajectory["accelerations"], dtype=float)
        return differenced_accelerations(trajectory["velocities"], trajectory["times"])
    raise ValueError(
        f"unknown label source {source!r}; use 'analytic', 'differenced' or 'integrator'"
    )


def label_disagreement(trajectory) -> dict:
    """How far apart are the candidate label definitions?

    If the analytic and differenced labels agree to machine precision the
    choice barely matters. If they differ materially, every result trained on
    the analytic label was measuring something the dynamics never did.
    """
    analytic = accelerations_for(trajectory, "analytic")
    differenced = accelerations_for(trajectory, "differenced")
    out = {
        "max_abs_analytic_vs_differenced": float(np.max(np.abs(analytic - differenced))),
        "rms_analytic_vs_differenced": float(np.sqrt(np.mean((analytic - differenced) ** 2))),
        "rms_analytic": float(np.sqrt(np.mean(analytic**2))),
    }
    out["relative_rms_disagreement"] = out["rms_analytic_vs_differenced"] / (
        out["rms_analytic"] or 1.0
    )
    if "accelerations" in trajectory:
        integrator = accelerations_for(trajectory, "integrator")
        out["max_abs_analytic_vs_integrator"] = float(np.max(np.abs(analytic - integrator)))
        out["max_abs_differenced_vs_integrator"] = float(
            np.max(np.abs(differenced - integrator))
        )
        out["rms_analytic_vs_integrator"] = float(
            np.sqrt(np.mean((analytic - integrator) ** 2))
        )
        out["rms_integrator"] = float(np.sqrt(np.mean(integrator**2)))
    return out


# --------------------------------------------------------------------------
# Normalisation scope
# --------------------------------------------------------------------------


def fit_normalizer_on_train(
    trajectory, split: Split, source: str = "analytic"
) -> Normalizer:
    """Fit on the training slice only.

    Slicing the state arrays before fitting is what keeps validation and test
    statistics out of the normaliser. Fit once, save next to the checkpoint,
    and load -- never refit on the evaluation data.
    """
    accelerations = accelerations_for(trajectory, source)
    tr = split.train
    return Normalizer.fit(
        masses=trajectory["masses"],
        positions=trajectory["positions"][tr],
        velocities=trajectory["velocities"][tr],
        accelerations=accelerations[tr],
    )


# --------------------------------------------------------------------------
# Energy metric
# --------------------------------------------------------------------------


def energy_drift_stats(energies: np.ndarray) -> dict:
    """Relative energy error over a rollout.

    Returns the full curve plus both summaries. ``max_abs_pct`` (max over time
    of |dE/E_0|) is the number to report: the final-endpoint ratio can be small
    simply because the trajectory happens to return near its starting energy.
    """
    energies = np.asarray(energies, dtype=float)
    if energies.ndim != 1 or len(energies) < 2:
        raise ValueError("energies must be a 1-D array with at least two entries")
    if energies[0] == 0:
        raise ValueError("initial energy is zero -- relative drift is undefined")
    rel = (energies - energies[0]) / abs(energies[0])
    return {
        "curve_pct": (100.0 * rel).tolist(),
        "final_pct": float(100.0 * rel[-1]),
        "max_abs_pct": float(100.0 * np.max(np.abs(rel))),
        "max_abs_at_step": int(np.argmax(np.abs(rel))),
    }


# --------------------------------------------------------------------------
# Checkpoint provenance
# --------------------------------------------------------------------------


def sha256_of(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def checkpoint_metadata(
    checkpoint: str | Path,
    normalizer: str | Path,
    seed: int,
    config: dict,
) -> dict:
    """Provenance recorded beside every checkpoint.

    Without this a checkpoint cannot be tied to the code, seed or feature
    scaling that produced it -- which is exactly how the committed baseline
    ended up being evaluated with the GNN's normaliser.
    """
    return {
        "git_sha": git_sha(),
        "seed": seed,
        "config": config,
        "checkpoint_sha256": sha256_of(checkpoint),
        "normalizer_sha256": sha256_of(normalizer),
    }


def write_metadata(path: str | Path, metadata: dict) -> None:
    Path(path).write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def split_to_dict(split: Split) -> dict:
    return asdict(split) | {"sizes": split.sizes}
