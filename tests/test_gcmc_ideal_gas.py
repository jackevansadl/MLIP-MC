"""Compare the actual MC sampler to an analytically soluble grand ensemble."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.units import kB, bar

from mlip_mc.src.gcmc import MLP_GCMC
from mlip_mc.src.gcmc_statistics import production_history


class AdditiveEnergy(Calculator):
    implemented_properties = ["energy"]

    def __init__(self, guest_energy, **kwargs):
        super().__init__(**kwargs)
        self.guest_energy = guest_energy

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results["energy"] = float(
            -2.0 * np.count_nonzero(atoms.numbers == 2)
            + self.guest_energy * np.count_nonzero(atoms.numbers == 10)
        )


@pytest.mark.parametrize("reference,guest_energy", [("total", 0.4), ("interaction", 0.04)])
def test_poisson_occupancy_and_energy_zero_point(tmp_path, monkeypatch, reference, guest_energy):
    """Total-energy offsets cancel; physical interaction penalties do not."""
    temperature, activity, volume = 300.0, 1.3, 8000.0
    framework = Atoms("He", positions=[[0, 0, 0]], cell=[20, 20, 20], pbc=True)
    guest = Atoms("Ne", positions=[[0, 0, 0]])
    engine = MLP_GCMC(
        AdditiveEnergy(guest_energy), framework, guest, temperature, bar,
        activity * kB * temperature / volume, "cpu", np.zeros(119),
        output_dir=str(tmp_path), n_equilibration_steps=1000, n_production_steps=19000,
        checkpoint_interval=1, energy_reference=reference,
    )
    samples = []
    monkeypatch.setattr(engine, "_save_restart", lambda *args: None)
    monkeypatch.setattr(engine, "_log_step_binary", lambda *args: None)
    monkeypatch.setattr(engine, "_save_results_json", lambda *args: None)
    monkeypatch.setattr(engine, "_save_history_checkpoint", lambda atoms, step, count, *args: samples.append(count))
    state = np.random.get_state()
    try:
        np.random.seed(3107)
        engine.run(20000)
    finally:
        np.random.set_state(state)
    samples = np.asarray(samples[1000:])
    expected = activity if reference == "total" else activity * np.exp(-guest_energy / (kB * temperature))
    assert samples.mean() == pytest.approx(expected, abs=0.12)
    assert samples.var() == pytest.approx(expected, abs=0.18)


@pytest.mark.parametrize("restart_interval", [1, 50])
def test_restart_reproduces_uninterrupted_attempted_history(tmp_path, restart_interval):
    """Saving and resuming must preserve random choices and rejection weights."""
    def make_engine(directory, production):
        return MLP_GCMC(
            AdditiveEnergy(0.03),
            Atoms("He", positions=[[0, 0, 0]], cell=[20, 20, 20], pbc=True),
            Atoms("Ne", positions=[[0, 0, 0]]), 300.0, bar,
            1.3 * kB * 300 / 8000, "cpu", np.zeros(119),
            output_dir=str(directory), n_equilibration_steps=10,
            n_production_steps=production, checkpoint_interval=100,
            energy_reference="interaction", restart_interval=restart_interval,
        )
    state = np.random.get_state()
    try:
        np.random.seed(839)
        make_engine(tmp_path / "full", 190).run(200)
        np.random.seed(839)
        make_engine(tmp_path / "split", 90).run(100)
        np.random.seed(1)  # A restarted process need not have the original seed.
        make_engine(tmp_path / "split", 190).run(200)
    finally:
        np.random.set_state(state)
    full = production_history(tmp_path / "full", 1, 10)
    split = production_history(tmp_path / "split", 1, 10)
    for a, b in zip(full, split):
        np.testing.assert_array_equal(a, b)


def test_restart_rejects_changed_energy_convention(tmp_path):
    framework = Atoms("He", positions=[[0, 0, 0]], cell=[20, 20, 20], pbc=True)
    engine = MLP_GCMC(
        AdditiveEnergy(0.03), framework, Atoms("Ne"), 300.0, bar, bar,
        "cpu", np.zeros(119), output_dir=str(tmp_path),
        n_equilibration_steps=10, n_production_steps=100,
        energy_reference="interaction",
    )
    engine._save_restart(framework, 0)
    engine.energy_reference = "total"
    with pytest.raises(RuntimeError, match="different energy reference"):
        engine._load_restart_info()


def test_interrupted_run_discards_events_after_checkpoint(tmp_path, monkeypatch):
    """A killed job can leave valid transitions beyond its recoverable state."""
    def make_engine(directory):
        return MLP_GCMC(
            AdditiveEnergy(0.03),
            Atoms("He", positions=[[0, 0, 0]], cell=[20, 20, 20], pbc=True),
            Atoms("Ne"), 300.0, bar, 1.3 * kB * 300 / 8000,
            "cpu", np.zeros(119), output_dir=str(directory),
            n_equilibration_steps=10, n_production_steps=290,
            checkpoint_interval=150, restart_interval=100,
            energy_reference="interaction",
        )

    def interrupt(*args):
        raise RuntimeError("simulated interruption at step 150")

    state = np.random.get_state()
    try:
        np.random.seed(839)
        make_engine(tmp_path / "full").run(300)
        np.random.seed(839)
        interrupted = make_engine(tmp_path / "split")
        monkeypatch.setattr(interrupted, "_save_history_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            interrupted.run(300)
        np.random.seed(1)
        make_engine(tmp_path / "split").run(300)
    finally:
        np.random.set_state(state)
    for full, resumed in zip(
        production_history(tmp_path / "full", 1, 10),
        production_history(tmp_path / "split", 1, 10),
    ):
        np.testing.assert_array_equal(full, resumed)
