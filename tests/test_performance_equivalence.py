"""Tier A/B performance changes must not alter simulation results.

Each test pins a specific optimisation against the behaviour it replaced:
the fast overlap check against the original loop, the slim Widom log against
the format it supersedes, and periodic checkpointing against per-step writes.
"""

import json
import struct

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.data import vdw_radii
from ase.units import bar

from mlip_mc.src.gcmc import MLP_GCMC, VDW_OFFSET
from mlip_mc.src.utilities import (
    BufferedEventLog,
    OverlapChecker,
    random_position,
    read_widom_binary_log,
    vdw_overlap,
    widom_sidecar_path,
)
from mlip_mc.src.widom import MLP_Widom


class PairwiseCalculator:
    """Deterministic stand-in for an MLIP with the invariances a real one has.

    Real backends are unavailable in CI, but the Monte Carlo bookkeeping under
    test does not depend on the functional form, only on the potential being a
    pure function of the configuration. It must, however, be invariant under
    translation and rotation: the engine evaluates its isolated-adsorbate
    reference at a random position, so a position-dependent stand-in would make
    that reference differ between runs for reasons no real potential shares.
    """

    cutoff = 6.0
    # Chosen so the reference chain accepts ~25% of moves and reaches a
    # non-zero loading, exercising insertion, deletion, translation, rotation
    # and the geometric pre-screen.
    epsilon = 0.02

    def __init__(self):
        self.results = {}
        self.n_calls = 0

    def get_property(self, name, atoms=None, allow_calculation=True):
        return self.get_potential_energy(atoms)

    def calculate(self, atoms=None, *args, **kwargs):
        self.get_potential_energy(atoms)

    def get_potential_energy(self, atoms=None, force_consistent=False):
        self.n_calls += 1
        positions = atoms.get_positions()

        cell = np.asarray(atoms.get_cell(), dtype=float)
        inv_cell = np.linalg.inv(cell)

        delta = positions[:, None, :] - positions[None, :, :]
        fractional = delta @ inv_cell
        fractional -= np.round(fractional)
        distances = np.linalg.norm(fractional @ cell, axis=2)

        iu = np.triu_indices(len(positions), k=1)
        r = distances[iu]
        inside = r < self.cutoff
        # Smooth, attractive, and exactly zero at and beyond the cutoff.
        value = -self.epsilon * float(np.sum(
            (1.0 - (r[inside] / self.cutoff) ** 2) ** 2
        ))
        self.results = {"energy": value}
        return value


# Retain the historical name used elsewhere in this module.
ConstantCalculator = PairwiseCalculator


def build_framework(n=12, size=10.0, seed=3):
    rng = np.random.default_rng(seed)
    positions = rng.random((n, 3)) * size
    return Atoms(numbers=[6] * n, positions=positions, cell=np.eye(3) * size, pbc=True)


@pytest.fixture
def framework():
    return build_framework()


@pytest.fixture
def guest():
    co2 = molecule("CO2")
    co2.set_cell(np.eye(3) * 10.0)
    co2.set_pbc(True)
    return co2


@pytest.fixture
def radii():
    return vdw_radii - VDW_OFFSET


# --------------------------------------------------------------------------
# A3: fast overlap check
# --------------------------------------------------------------------------

def test_overlap_checker_matches_reference(framework, guest, radii):
    """OverlapChecker must agree with vdw_overlap on every configuration."""
    checker = OverlapChecker(framework, radii)
    n_frame, n_ads = len(framework), len(guest)
    np.random.seed(0)

    mismatches = []
    saw_overlap = saw_clear = False
    for _ in range(300):
        atoms = framework + guest.copy()
        positions = atoms.get_positions()
        positions[-n_ads:] = random_position(positions[-n_ads:], atoms.get_cell())
        atoms.set_positions(positions)
        expected = vdw_overlap(atoms, radii, n_frame, n_ads, 0)
        actual = checker(atoms, radii, n_frame, n_ads, 0)
        if expected != actual:
            mismatches.append(positions[-n_ads:].tolist())
        saw_overlap |= expected
        saw_clear |= not expected

    assert not mismatches, f"{len(mismatches)} disagreement(s) with vdw_overlap"
    # Guard against a vacuously passing test.
    assert saw_overlap and saw_clear, "test data exercised only one branch"


def test_overlap_checker_falls_back_in_degenerate_cell(guest):
    """A cell narrower than the contact distance must use the reference path."""
    tiny = Atoms("H", positions=[[0.5, 0.5, 0.5]], cell=[1, 1, 1], pbc=True)
    huge = vdw_radii.copy()
    huge[1] = 10.0
    checker = OverlapChecker(tiny, huge, guest)
    assert checker.single_shell_is_sufficient is False

    atoms = tiny + guest.copy()
    assert checker(atoms, huge, 1, len(guest), 0) == \
        vdw_overlap(atoms, huge, 1, len(guest), 0)

    # A real framework must take the fast path, or the optimisation is inert.
    real = build_framework()
    assert OverlapChecker(real, vdw_radii - VDW_OFFSET, guest).single_shell_is_sufficient


def test_overlap_checker_matches_reference_multiple_guests(framework, guest, radii):
    """Agreement must hold for adsorbate-adsorbate pairs too, not just framework."""
    checker = OverlapChecker(framework, radii)
    n_frame, n_ads = len(framework), len(guest)
    np.random.seed(7)

    atoms = framework.copy()
    for _ in range(6):
        g = guest.copy()
        g.set_positions(random_position(g.get_positions(), np.array(framework.get_cell())))
        atoms += g

    for select in range(6):
        for _ in range(40):
            trial = atoms.copy()
            positions = trial.get_positions()
            lo = n_frame + n_ads * select
            positions[lo:lo + n_ads] += 0.4 * (np.random.rand(3) - 0.5)
            trial.set_positions(positions)
            assert checker(trial, radii, n_frame, n_ads, select) == \
                vdw_overlap(trial, radii, n_frame, n_ads, select)


# --------------------------------------------------------------------------
# A5: buffered event log
# --------------------------------------------------------------------------

def test_buffered_event_log_writes_all_records(tmp_path):
    path = tmp_path / "events.bin"
    payloads = [struct.pack("=ii", i, i * i) for i in range(1000)]
    log = BufferedEventLog(path, flush_interval=64)
    for payload in payloads:
        log.write(payload)
    log.close()
    assert path.read_bytes() == b"".join(payloads)


def test_buffered_event_log_flush_is_durable_midrun(tmp_path):
    """A flush must make prior records readable without closing the handle."""
    path = tmp_path / "events.bin"
    log = BufferedEventLog(path, flush_interval=10_000)
    for i in range(5):
        log.write(struct.pack("=i", i))
    log.flush()
    assert len(path.read_bytes()) == 5 * 4
    log.close()


# --------------------------------------------------------------------------
# A2/A4: Widom framework sidecar and slim log
# --------------------------------------------------------------------------

def run_widom(tmp_path, framework, guest, radii, n_trials, restart_interval, seed=11):
    np.random.seed(seed)
    widom = MLP_Widom(
        model=ConstantCalculator(), atoms_frame=framework, atoms_ads=guest,
        T=273.0, device="cpu", vdw_radii=vdw_radii, output_dir=str(tmp_path),
        restart_interval=restart_interval,
    )
    widom.run(n_trials)
    return json.loads((tmp_path / "widom_results.json").read_text())


def test_widom_log_roundtrip_reconstructs_structures(tmp_path, framework, guest, radii):
    """The slim log plus sidecar must rebuild full framework+guest structures."""
    results = run_widom(tmp_path, framework, guest, radii, 150, 50)
    records = read_widom_binary_log(str(tmp_path / "log_widom.bin"))

    assert len(records) == results["valid_insertions"] > 0
    energies = [r["adsorption_energy"] for r in records]
    assert np.allclose(energies, results["raw_adsorption_energies"])

    for record in records:
        atoms = record["atoms"]
        assert len(atoms) == len(framework) + len(guest)
        # Framework atoms are restored from the sidecar, unchanged.
        assert np.allclose(atoms.get_positions()[:len(framework)], framework.get_positions())
        assert np.allclose(atoms.get_cell(), framework.get_cell())
        assert list(atoms.get_atomic_numbers()[-len(guest):]) == list(guest.get_atomic_numbers())


def test_widom_framework_written_once_not_per_trial(tmp_path, framework, guest, radii):
    """The framework must not be re-serialised on every trial."""
    n_trials = 400
    run_widom(tmp_path, framework, guest, radii, n_trials, 100)

    sidecar = widom_sidecar_path(tmp_path / "log_widom.bin")
    assert sidecar.exists()
    # One structure in the sidecar, not one per trial.
    assert sidecar.read_text().count("Lattice=") == 1

    restart_xyz = tmp_path / "restart" / "restart_widom.xyz"
    assert restart_xyz.read_text().count("Lattice=") == 1

    # Log size must scale with the guest only, not the framework.
    log_bytes = (tmp_path / "log_widom.bin").stat().st_size
    records = read_widom_binary_log(str(tmp_path / "log_widom.bin"))
    bytes_per_record = (log_bytes - 16) / max(len(records), 1)
    assert bytes_per_record == 24 + 24 * len(guest)


def test_widom_log_roundtrip_monatomic_guest(tmp_path, framework, radii):
    """A single-atom adsorbate round-trips: extxyz stores one value as a scalar."""
    argon = Atoms(numbers=[18], positions=[[0.0, 0.0, 0.0]],
                  cell=np.eye(3) * 10.0, pbc=True)
    results = run_widom(tmp_path, framework, argon, radii, 200, 100)
    records = read_widom_binary_log(str(tmp_path / "log_widom.bin"))

    assert len(records) == results["valid_insertions"] > 0
    for record in records:
        atoms = record["atoms"]
        assert len(atoms) == len(framework) + 1
        assert atoms.get_atomic_numbers()[-1] == 18


def test_widom_results_independent_of_restart_interval(tmp_path, framework, guest, radii):
    """Checkpoint frequency must not change the computed energies."""
    frequent = run_widom(tmp_path / "a", framework, guest, radii, 250, 1)
    sparse = run_widom(tmp_path / "b", framework, guest, radii, 250, 100)

    for key in ("attempts", "valid_insertions", "vdw_overlaps"):
        assert frequent[key] == sparse[key]
    assert np.allclose(frequent["raw_adsorption_energies"], sparse["raw_adsorption_energies"])
    assert frequent["widom_adsorption_energy"] == pytest.approx(sparse["widom_adsorption_energy"])


def test_widom_restart_discards_uncheckpointed_records(tmp_path, framework, guest, radii):
    """Records written after the last checkpoint must not be double-counted."""
    run_widom(tmp_path, framework, guest, radii, 200, 100)
    log = tmp_path / "log_widom.bin"
    before = len(read_widom_binary_log(str(log)))

    records = read_widom_binary_log(str(log))
    assert before > 0 and max(r["trial"] for r in records) > 100

    # Simulate an interrupted job: rewind the counter, leaving the log ahead.
    # Note Widom does not checkpoint the random-number state, so a resumed run
    # draws different insertions; only internal consistency is guaranteed.
    restart_json = tmp_path / "restart" / "restart_widom.json"
    state = json.loads(restart_json.read_text())
    state["trials_completed"] = 100
    kept = [r for r in records if r["trial"] <= 100]
    state["stats"] = {"attempts": 100, "valid_insertions": len(kept),
                      "vdw_overlaps": 100 - len(kept)}
    restart_json.write_text(json.dumps(state))

    np.random.seed(11)
    widom = MLP_Widom(
        model=ConstantCalculator(), atoms_frame=framework, atoms_ads=guest,
        T=273.0, device="cpu", vdw_radii=vdw_radii, output_dir=str(tmp_path),
        restart_interval=100,
    )
    widom.run(200)

    resumed = read_widom_binary_log(str(log))
    trials = [r["trial"] for r in resumed]
    # The discarded tail must not survive alongside its replacement.
    assert len(trials) == len(set(trials)), "duplicate trial numbers in log"
    assert max(trials) <= 200, "log holds records beyond the requested total"
    results = json.loads((tmp_path / "widom_results.json").read_text())
    assert results["valid_insertions"] == len(resumed)
    assert results["attempts"] == 200
    assert results["valid_insertions"] + results["vdw_overlaps"] == 200


def test_widom_restart_rejects_short_log(tmp_path, framework, guest, radii):
    """A log shorter than its counter claims must fail loudly, not silently."""
    run_widom(tmp_path, framework, guest, radii, 200, 100)
    restart_json = tmp_path / "restart" / "restart_widom.json"
    state = json.loads(restart_json.read_text())
    state["stats"]["valid_insertions"] += 5      # claim records that do not exist
    restart_json.write_text(json.dumps(state))

    with pytest.raises(ValueError, match="incomplete"):
        MLP_Widom(
            model=ConstantCalculator(), atoms_frame=framework, atoms_ads=guest,
            T=273.0, device="cpu", vdw_radii=vdw_radii, output_dir=str(tmp_path),
            restart_interval=100,
        ).run(300)


def test_widom_legacy_log_still_readable(tmp_path):
    """Format-1 logs written by earlier versions must still parse."""
    path = tmp_path / "log_widom.bin"
    numbers = [6, 8, 8]
    positions = np.arange(9, dtype=float).reshape(3, 3)
    cell = np.eye(3) * 11.0
    with open(path, "wb") as handle:
        handle.write(struct.pack("iddi", 5, -0.25, -12.5, 3))
        handle.write(struct.pack("3i", *numbers))
        handle.write(struct.pack("9d", *positions.flatten()))
        handle.write(struct.pack("9d", *cell.flatten()))

    records = read_widom_binary_log(str(path))
    assert len(records) == 1
    assert records[0]["trial"] == 5
    assert records[0]["adsorption_energy"] == pytest.approx(-0.25)
    assert np.allclose(records[0]["atoms"].get_positions(), positions)


# --------------------------------------------------------------------------
# A1: GCMC restart interval
# --------------------------------------------------------------------------

def run_gcmc(tmp_path, framework, guest, n_equil, n_prod, restart_interval, seed=5):
    np.random.seed(seed)
    engine = MLP_GCMC(
        model=ConstantCalculator(), atoms_frame=framework, atoms_ads=guest,
        T=273.0, P=1.0 * bar, fugacity=1.0 * bar, device="cpu",
        vdw_radii=vdw_radii, output_dir=str(tmp_path),
        n_equilibration_steps=n_equil, n_production_steps=n_prod,
        checkpoint_interval=10_000, restart_interval=restart_interval,
    )
    engine.run(n_equil + n_prod)
    return json.loads((tmp_path / "results_1.0000bar.json").read_text())


def test_gcmc_results_independent_of_restart_interval(tmp_path, framework, guest):
    """A1 changes only how often state is persisted, never the Markov chain."""
    frequent = run_gcmc(tmp_path / "a", framework, guest, 100, 400, 1)
    sparse = run_gcmc(tmp_path / "b", framework, guest, 100, 400, 250)

    assert frequent["uptake"] == sparse["uptake"]
    assert np.allclose(frequent["interaction_energy"], sparse["interaction_energy"])
    assert np.allclose(frequent["total_energy"], sparse["total_energy"])
    assert len(frequent["uptake"]) > 0, "chain accepted no moves; test is vacuous"


def test_gcmc_restart_reproduces_uninterrupted_run(tmp_path, framework, guest):
    """Resuming from a periodic checkpoint must match a single continuous run."""
    whole = run_gcmc(tmp_path / "whole", framework, guest, 100, 400, 100)

    # Run the first half, then resume to the same total.
    split = tmp_path / "split"
    run_gcmc(split, framework, guest, 100, 100, 100)
    np.random.seed(999)  # a resumed job restores its own stream from the restart file
    engine = MLP_GCMC(
        model=ConstantCalculator(), atoms_frame=framework, atoms_ads=guest,
        T=273.0, P=1.0 * bar, fugacity=1.0 * bar, device="cpu",
        vdw_radii=vdw_radii, output_dir=str(split),
        n_equilibration_steps=100, n_production_steps=400,
        checkpoint_interval=10_000, restart_interval=100,
    )
    engine.run(500)
    resumed = json.loads((split / "results_1.0000bar.json").read_text())

    assert resumed["uptake"] == whole["uptake"]
    assert np.allclose(resumed["interaction_energy"], whole["interaction_energy"])


def test_gcmc_overlap_prescreen_still_rejects(tmp_path, guest):
    """A dense framework must still reject insertions geometrically."""
    dense = build_framework(n=60, size=7.0, seed=1)
    np.random.seed(2)
    engine = MLP_GCMC(
        model=ConstantCalculator(), atoms_frame=dense, atoms_ads=guest,
        T=273.0, P=1.0 * bar, fugacity=1.0 * bar, device="cpu",
        vdw_radii=vdw_radii, output_dir=str(tmp_path),
        n_equilibration_steps=50, n_production_steps=150,
        checkpoint_interval=10_000, restart_interval=100,
    )
    engine.run(200)
    assert engine.insertion_rejected_due_to_vdw > 0


# --------------------------------------------------------------------------
# B1: energy-only wrapper
# --------------------------------------------------------------------------

def test_energy_only_wrapper_passes_energy_through():
    """The wrapper must return the same energy and forward other attributes."""
    from mlip_mc.main import _EnergyOnlyCalculator

    inner = PairwiseCalculator()
    atoms = build_framework()
    expected = inner.get_potential_energy(atoms)

    wrapped = _EnergyOnlyCalculator(PairwiseCalculator())
    assert wrapped.get_potential_energy(atoms) == expected
    assert wrapped.cutoff == PairwiseCalculator.cutoff      # forwarded attribute
    assert wrapped.results["energy"] == expected


def test_energy_only_wrapper_falls_back_for_conservative_model():
    """A model needing autograd must keep working, with a warning, not crash."""
    from mlip_mc.main import _EnergyOnlyCalculator

    class NeedsGrad(PairwiseCalculator):
        """Stands in for a conservative model whose energy path needs autograd."""

        def get_potential_energy(self, atoms=None, force_consistent=False):
            import torch
            if not torch.is_grad_enabled():
                raise RuntimeError("element 0 of tensors does not require grad")
            return super().get_potential_energy(atoms)

    atoms = build_framework()
    expected = PairwiseCalculator().get_potential_energy(atoms)
    wrapped = _EnergyOnlyCalculator(NeedsGrad())

    with pytest.warns(RuntimeWarning, match="energy-only inference is unavailable"):
        assert wrapped.get_potential_energy(atoms) == expected
    # Subsequent calls must not re-warn or re-fail.
    assert wrapped.get_potential_energy(atoms) == expected
    assert wrapped._no_grad_works is False


def test_mace_energy_only_forces_the_flag_and_fills_forces():
    """MACE's calculator always reads out['forces'], so the patch must supply it."""
    import torch

    from mlip_mc.main import _mace_energy_only

    calls = []

    class FakeMaceModel:
        """Mimics the MACE contract: compute_force toggles whether forces exist."""

        def forward(self, data, training=False, compute_force=True,
                    compute_stress=False, compute_virials=False, **kwargs):
            calls.append(compute_force)
            energy = torch.tensor([1.25])
            forces = torch.zeros_like(data["positions"]) if compute_force else None
            return {"energy": energy, "forces": forces, "stress": None}

    class FakeCalc:
        def __init__(self):
            self.models = [FakeMaceModel()]

    calc = _mace_energy_only(FakeCalc())
    data = {"positions": torch.zeros((4, 3))}
    out = calc.models[0].forward(data, compute_stress=True, compute_virials=True)

    assert calls == [False], "compute_force was not forced off"
    # MACECalculator unconditionally calls out['forces'].detach().
    assert out["forces"] is not None and out["forces"].shape == (4, 3)
    assert torch.isnan(out["forces"]).all(), "placeholder forces must be NaN, not zeros"
    assert out["energy"].item() == 1.25

    # Patching twice must not nest wrappers.
    _mace_energy_only(calc)
    calc.models[0].forward(data)
    assert calls == [False, False]


# --------------------------------------------------------------------------
# --profile is instrumented in the GCMC engine only. It must say so rather
# than being accepted and silently ignored in Widom mode.
# --------------------------------------------------------------------------


def _run_cli(monkeypatch, capsys, argv):
    """Invoke the CLI with the engines stubbed out, returning the call kwargs."""
    from mlip_mc import cli

    captured = {}

    def fake_gcmc(**kwargs):
        captured["gcmc"] = kwargs

    def fake_widom(**kwargs):
        captured["widom"] = kwargs

    monkeypatch.setattr(cli, "run_gcmc", fake_gcmc)
    monkeypatch.setattr(cli, "run_widom", fake_widom)
    monkeypatch.setattr("sys.argv", ["mlip-mc"] + argv)
    cli.main()
    return captured, capsys.readouterr().err


_COMMON = [
    "--adsorbent", "framework.xyz",
    "--adsorbate-molecule", "CO2",
    "--temperature", "273.0",
    "--model", "model.pt",
]


def test_profile_warns_in_widom_mode(monkeypatch, capsys):
    captured, err = _run_cli(
        monkeypatch, capsys, ["--mode", "widom", "--profile"] + _COMMON
    )

    assert "widom" in captured, "Widom run was not dispatched"
    assert "--profile" in err and "GCMC" in err, (
        f"no warning that --profile is GCMC-only; stderr was: {err!r}"
    )
    # The flag must not be handed to the Widom engine, which cannot honour it.
    assert "profile" not in captured["widom"]


def test_profile_reaches_the_gcmc_engine(monkeypatch, capsys):
    captured, err = _run_cli(
        monkeypatch, capsys, ["--mode", "gcmc", "--pressures", "1.0", "--profile"] + _COMMON
    )

    assert captured["gcmc"]["profile"] is True
    assert "--profile" not in err, f"unexpected warning in GCMC mode: {err!r}"
