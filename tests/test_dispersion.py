"""The D3 correction must add exactly the dispersion energy, and nothing else.

``torch-dftd`` is not a test dependency, so the D3 half is replaced by a stub
with a known value. What is under test is the composition -- that energies add,
that the correction is reported separately, that options are validated, and that
the flag reaches the calculator -- not Grimme's parameters.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.calculators.calculator import Calculator, all_changes

from mlip_mc.src.dispersion import (
    DEFAULT_D3_OPTIONS,
    DispersionCorrectedCalculator,
    attach_dispersion,
)


class ConstantCalculator(Calculator):
    """Returns a fixed energy and fixed forces, and counts its calls."""

    implemented_properties = ['energy', 'free_energy', 'forces']

    def __init__(self, energy, force_value=0.0, **kwargs):
        super().__init__(**kwargs)
        self.energy = energy
        self.force_value = force_value
        self.n_calls = 0

    def calculate(self, atoms=None, properties=('energy',),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.n_calls += 1
        self.results['energy'] = self.energy
        self.results['free_energy'] = self.energy
        self.results['forces'] = np.full((len(self.atoms), 3), self.force_value)


@pytest.fixture
def system():
    atoms = molecule('CO2')
    atoms.set_cell([12.0, 12.0, 12.0])
    atoms.pbc = True
    atoms.center()
    return atoms


def test_energies_add(system):
    base = ConstantCalculator(-10.0)
    d3 = ConstantCalculator(-0.75)
    system.calc = DispersionCorrectedCalculator(base, d3)

    assert system.get_potential_energy() == pytest.approx(-10.75)


def test_dispersion_contribution_is_reported(system):
    """The D3 share of an energy is what you need to quote in a paper."""
    calc = DispersionCorrectedCalculator(
        ConstantCalculator(-10.0), ConstantCalculator(-0.75)
    )
    system.calc = calc
    system.get_potential_energy()

    assert calc.results['dispersion_energy'] == pytest.approx(-0.75)


def test_forces_add_only_when_requested(system):
    base = ConstantCalculator(-10.0, force_value=1.0)
    d3 = ConstantCalculator(-0.75, force_value=0.25)
    system.calc = DispersionCorrectedCalculator(base, d3)

    # Monte Carlo asks for energy only; forces must not be computed.
    system.get_potential_energy()
    assert 'forces' not in system.calc.results

    forces = system.get_forces()
    assert np.allclose(forces, 1.25)


def test_nan_forces_propagate(system):
    """Under --energy-only the MLIP half yields NaN forces, by design.

    The sum must stay NaN rather than degrading to a plausible-looking number,
    so that any consumer expecting real forces fails visibly.
    """
    base = ConstantCalculator(-10.0, force_value=float('nan'))
    d3 = ConstantCalculator(-0.75, force_value=0.25)
    system.calc = DispersionCorrectedCalculator(base, d3)

    assert np.isnan(system.get_forces()).all()


def test_correction_is_translation_invariant(system):
    """A guest's adsorption energy must not depend on where the cell origin is."""
    calc = DispersionCorrectedCalculator(
        ConstantCalculator(-10.0), ConstantCalculator(-0.75)
    )
    system.calc = calc
    reference = system.get_potential_energy()

    moved = system.copy()
    moved.positions += np.array([3.3, -1.7, 0.9])
    moved.calc = calc
    assert moved.get_potential_energy() == pytest.approx(reference)


def test_both_halves_see_the_same_geometry(system):
    """Each half must be evaluated on the current positions, not a stale copy."""
    base = ConstantCalculator(-10.0)
    d3 = ConstantCalculator(-0.75)
    system.calc = DispersionCorrectedCalculator(base, d3)
    system.get_potential_energy()

    system.positions[0] += 0.5
    system.get_potential_energy()

    assert base.n_calls == 2
    assert d3.n_calls == 2
    assert np.allclose(base.atoms.positions, d3.atoms.positions)


def test_unknown_option_is_rejected():
    with pytest.raises(ValueError, match='unknown dispersion option'):
        attach_dispersion(ConstantCalculator(0.0), options={'xc_functional': 'pbe'})


def test_defaults_match_the_mace_convention():
    """Switching between this and mace_mp(dispersion=True) must not change physics."""
    assert DEFAULT_D3_OPTIONS['damping'] == 'bj'
    assert DEFAULT_D3_OPTIONS['xc'] == 'pbe'
    assert DEFAULT_D3_OPTIONS['abc'] is False
    # mace_mp uses 40 Bohr; Bohr = 0.529177 A.
    assert DEFAULT_D3_OPTIONS['cutoff'] == pytest.approx(21.167, abs=1e-3)


def test_load_model_leaves_the_calculator_alone_when_disabled(monkeypatch):
    """dispersion=False must not even import torch-dftd."""
    from mlip_mc import main

    sentinel = ConstantCalculator(-1.0)
    monkeypatch.setattr(main, '_build_calculator', lambda *a, **k: sentinel)

    def explode(*args, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError('dispersion was attached despite being disabled')

    monkeypatch.setattr('mlip_mc.src.dispersion.attach_dispersion', explode)

    assert main._load_model('model.pt', device='cpu') is sentinel


@pytest.mark.parametrize('flag,expected_options', [
    (True, None),
    ({'xc': 'rpbe'}, {'xc': 'rpbe'}),
])
def test_load_model_attaches_dispersion_when_enabled(monkeypatch, flag,
                                                     expected_options):
    from mlip_mc import main

    base = ConstantCalculator(-1.0)
    monkeypatch.setattr(main, '_build_calculator', lambda *a, **k: base)

    seen = {}

    def fake_attach(calculator, device, dtype, options):
        seen.update(calculator=calculator, device=device, dtype=dtype,
                    options=options)
        return 'wrapped'

    monkeypatch.setattr('mlip_mc.src.dispersion.attach_dispersion', fake_attach)

    result = main._load_model('model.pt', device='cuda', dtype='float32',
                              dispersion=flag)

    assert result == 'wrapped'
    assert seen['calculator'] is base
    # The correction must run on the same device and precision as the model.
    assert seen['device'] == 'cuda'
    assert seen['dtype'] == 'float32'
    assert seen['options'] == expected_options


def test_non_standard_device_falls_back_to_cpu(monkeypatch):
    """A device string like 'cuda:1' is not something torch-dftd accepts here."""
    from mlip_mc import main

    monkeypatch.setattr(main, '_build_calculator',
                        lambda *a, **k: ConstantCalculator(-1.0))
    seen = {}
    monkeypatch.setattr('mlip_mc.src.dispersion.attach_dispersion',
                        lambda calculator, device, dtype, options:
                            seen.setdefault('device', device))

    main._load_model('model.pt', device='cuda:1', dispersion=True)
    assert seen['device'] == 'cpu'
