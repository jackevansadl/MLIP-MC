"""Physical sampling checks: rejected attempts must retain their state weight."""

import json
import struct

import numpy as np
import pytest

from mlip_mc.src.gcmc_statistics import production_history, production_summary


def write_run(root, events, n_equil=3, n_prod=7, final_count=0):
    restart = root / "restart"
    restart.mkdir(exist_ok=True)
    (restart / "restart_1.0000bar.json").write_text(json.dumps({
        "n_equil": n_equil, "n_prod_completed": n_prod, "Z_ads": final_count,
    }))
    if events:
        with (root / "log_1.0000bar.bin").open("wb") as handle:
            for step, count, energy in events:
                handle.write(struct.pack("iiddi", step, count, energy, energy, 3 * count))


def test_rejected_steps_equilibration_and_tail(tmp_path):
    write_run(tmp_path, [(2, 2, -4), (5, 1, -1), (8, 0, 0)])
    counts, energies = production_history(tmp_path, 1, 3)
    np.testing.assert_array_equal(counts, [2, 1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(energies, [-4, -1, -1, -1, 0, 0, 0])
    result = production_summary(tmp_path, 1, 3)
    assert result["uptake"] == pytest.approx(5 / 7)
    assert result["energy"] == -1  # Zero-energy empty states also count.
    assert result["production_attempts"] == 7


def test_no_accepted_production_moves_keeps_equilibrated_state(tmp_path):
    write_run(tmp_path, [(2, 2, -4)], final_count=2)
    counts, energies = production_history(tmp_path, 1, 3)
    np.testing.assert_array_equal(counts, np.full(7, 2))
    np.testing.assert_array_equal(energies, np.full(7, -4))


def test_empty_pore_without_any_accepted_move(tmp_path):
    write_run(tmp_path, [])
    result = production_summary(tmp_path, 1, 3)
    assert result["uptake"] == result["energy"] == result["uptake_std"] == 0


def test_partial_production_does_not_fill_unattempted_steps(tmp_path):
    write_run(tmp_path, [(3, 2, -4)], n_prod=2, final_count=2)
    assert production_summary(tmp_path, 1, 3)["production_attempts"] == 2


def test_fresh_run_after_abandoned_segment(tmp_path):
    write_run(tmp_path, [(2, 8, -8), (8, 9, -9), (2, 2, -4), (5, 0, 0)])
    np.testing.assert_array_equal(production_history(tmp_path, 1, 3)[0], [2, 0, 0, 0, 0, 0, 0])


def test_no_production_never_falls_back_to_equilibration(tmp_path):
    write_run(tmp_path, [(2, 2, -4)], n_prod=0, final_count=2)
    with pytest.raises(ValueError, match="No completed"):
        production_summary(tmp_path, 1, 3)


def test_inconsistent_metadata_is_rejected(tmp_path):
    write_run(tmp_path, [])
    with pytest.raises(ValueError, match="cutoff"):
        production_summary(tmp_path, 1, 2)
