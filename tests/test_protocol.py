"""Tests for the Phase 1 protocol: splits, normaliser scope, labels, energy.

Each function here exists because getting it wrong silently invalidated a
published number once already. The tests pin the properties that make the
protocol honest: blocks do not overlap, the normaliser only sees training data,
and drift is summarised by its worst point rather than its last.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from nbody_surrogate.dataset import Normalizer
from nbody_surrogate.protocol import (
    Split,
    accelerations_for,
    checkpoint_metadata,
    chronological_split,
    energy_drift_stats,
    fit_normalizer_on_train,
    label_disagreement,
    random_split_indices,
    sha256_of,
    split_leakage,
    split_to_dict,
    system_split,
    write_metadata,
)


def test_chronological_split_blocks_are_contiguous_and_ordered():
    split = chronological_split(200, train_frac=0.7, val_frac=0.15, embargo=10)

    assert np.array_equal(split.train, np.arange(0, 140))
    # an embargo of 10 samples is dropped on each side of *every* boundary:
    # 140-149 before val, and 180-189 before test
    assert split.val[0] == 150
    assert split.test[0] == 190
    assert split.test[-1] == 199


def test_chronological_split_has_no_overlap():
    split = chronological_split(200, embargo=5)

    assert not set(split.train.tolist()) & set(split.val.tolist())
    assert not set(split.train.tolist()) & set(split.test.tolist())
    assert not set(split.val.tolist()) & set(split.test.tolist())


def test_chronological_split_records_the_embargo():
    split = chronological_split(200, embargo=7)
    assert split.embargo == 7
    assert split.kind == "chronological"


def test_chronological_split_rejects_too_few_samples():
    with pytest.raises(ValueError, match="at least 30"):
        chronological_split(29)


def test_chronological_split_rejects_impossible_fractions():
    with pytest.raises(ValueError, match="leave room"):
        chronological_split(200, train_frac=0.9, val_frac=0.2)


def test_chronological_split_rejects_negative_embargo():
    with pytest.raises(ValueError, match="non-negative"):
        chronological_split(200, embargo=-1)


def test_split_rejects_overlapping_blocks():
    with pytest.raises(ValueError, match="overlap"):
        Split(
            train=np.array([0, 1, 2]),
            val=np.array([2, 3]),
            test=np.array([4, 5]),
            kind="bad",
        )


def test_split_rejects_non_1d_indices():
    with pytest.raises(ValueError, match="1-D"):
        Split(
            train=np.array([[0, 1]]),
            val=np.array([2]),
            test=np.array([3]),
            kind="bad",
        )


def test_random_split_is_reproducible():
    first = random_split_indices(100, seed=42)
    second = random_split_indices(100, seed=42)
    different = random_split_indices(100, seed=43)

    assert np.array_equal(first.train, second.train)
    assert not np.array_equal(first.train, different.train)


def test_system_split_holds_out_whole_systems():
    system_ids = np.repeat(np.arange(5), 10)  # 5 systems x 10 timesteps

    split = system_split(system_ids, seed=0)

    train_systems = set(system_ids[split.train].tolist())
    val_systems = set(system_ids[split.val].tolist())
    test_systems = set(system_ids[split.test].tolist())

    assert not train_systems & val_systems
    assert not train_systems & test_systems
    assert not val_systems & test_systems
    assert len(train_systems | val_systems | test_systems) == 5


def test_system_split_needs_three_systems():
    with pytest.raises(ValueError, match="at least 3"):
        system_split(np.array([0, 0, 1, 1]))


def test_split_leakage_separates_temporal_from_random_split():
    times = np.arange(200) * 0.01

    temporal = split_leakage(chronological_split(200, embargo=10), times)
    random = split_leakage(random_split_indices(200, seed=42), times)

    # a chronological split leaves a large gap; a random one does not
    assert temporal["min_gap_steps"] > 10
    assert temporal["frac_test_within_2_steps"] == 0.0
    assert random["median_gap_steps"] <= 2
    assert random["frac_test_within_2_steps"] > 0.5


def test_split_leakage_reports_empty_blocks():
    empty = Split(
        train=np.arange(10),
        val=np.arange(10, 12),
        test=np.arange(0),
        kind="empty",
    )

    out = split_leakage(empty, np.arange(12) * 0.01)

    assert out["n_test"] == 0
    assert "note" in out


def test_fit_normalizer_uses_only_the_training_slice(trajectory):
    split = chronological_split(len(trajectory["times"]) - 1, embargo=5)

    on_train = fit_normalizer_on_train(trajectory, split, source="analytic")
    accelerations = accelerations_for(trajectory, "analytic")
    manual = Normalizer.fit(
        masses=trajectory["masses"],
        positions=trajectory["positions"][split.train],
        velocities=trajectory["velocities"][split.train],
        accelerations=accelerations[split.train],
    )
    on_everything = Normalizer.fit(
        masses=trajectory["masses"],
        positions=trajectory["positions"],
        velocities=trajectory["velocities"],
        accelerations=accelerations,
    )

    np.testing.assert_allclose(on_train.pos_mean, manual.pos_mean)
    np.testing.assert_allclose(on_train.pos_std, manual.pos_std)
    # fitting on the full trajectory would have leaked test statistics in
    assert not np.allclose(on_train.pos_std, on_everything.pos_std)


def test_energy_drift_reports_the_worst_point():
    # final energy is 0.9 of the start, but the worst point is 0.5
    energies = np.array([1.0, 1.0, 0.5, 0.9])

    stats = energy_drift_stats(energies)

    assert stats["final_pct"] == pytest.approx(-10.0)
    assert stats["max_abs_pct"] == pytest.approx(50.0)
    assert stats["max_abs_at_step"] == 2
    assert len(stats["curve_pct"]) == 4


def test_energy_drift_rejects_short_arrays():
    with pytest.raises(ValueError, match="at least two"):
        energy_drift_stats(np.array([1.0]))


def test_energy_drift_rejects_zero_initial_energy():
    with pytest.raises(ValueError, match="zero"):
        energy_drift_stats(np.array([0.0, 1.0]))


def test_accelerations_for_unknown_source(trajectory):
    with pytest.raises(ValueError, match="unknown label source"):
        accelerations_for(trajectory, "nope")


def test_label_disagreement_compares_both_definitions(trajectory):
    out = label_disagreement(trajectory)

    assert out["relative_rms_disagreement"] >= 0.0
    assert out["rms_analytic"] > 0.0
    # the two definitions describe the same dynamics to within a percent
    assert out["relative_rms_disagreement"] < 0.01


def test_label_disagreement_reports_integrator_when_present(trajectory):
    with_accelerations = dict(
        trajectory, accelerations=accelerations_for(trajectory, "analytic")
    )

    out = label_disagreement(with_accelerations)

    assert "max_abs_analytic_vs_integrator" in out
    assert out["max_abs_analytic_vs_integrator"] == pytest.approx(0.0, abs=1e-12)


def test_sha256_matches_hashlib(tmp_path):
    import hashlib

    path = tmp_path / "blob.bin"
    path.write_bytes(b"n-body")

    assert sha256_of(path) == hashlib.sha256(b"n-body").hexdigest()


def test_checkpoint_metadata_records_both_hashes(tmp_path):
    checkpoint = tmp_path / "model.pt"
    normalizer = tmp_path / "normalizer.npz"
    checkpoint.write_bytes(b"weights")
    normalizer.write_bytes(b"stats")

    meta = checkpoint_metadata(checkpoint, normalizer, seed=3, config={"epochs": 2})

    assert meta["seed"] == 3
    assert meta["checkpoint_sha256"] == sha256_of(checkpoint)
    assert meta["normalizer_sha256"] == sha256_of(normalizer)
    assert meta["config"] == {"epochs": 2}
    assert "git_sha" in meta


def test_write_metadata_round_trip(tmp_path):
    path = tmp_path / "meta.json"

    write_metadata(path, {"seed": 0, "config": {"a": 1}})

    assert json.loads(path.read_text()) == {"seed": 0, "config": {"a": 1}}


def test_split_to_dict_includes_sizes():
    split = chronological_split(200, embargo=3)

    payload = split_to_dict(split)

    assert payload["sizes"] == {"train": 140, "val": 30, "test": 24}
    assert payload["embargo"] == 3
    np.testing.assert_array_equal(payload["test"], split.test)


def test_split_readable_summary_reports_the_endpoints():
    split = chronological_split(200, embargo=3)

    summary = split.to_dict()

    assert summary["test_first_last"] == [176, 199]
    assert summary["train_first_last"] == [0, 139]
    assert summary["kind"] == "chronological"
