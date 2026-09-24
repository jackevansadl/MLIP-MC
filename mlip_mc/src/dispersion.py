"""Grimme D3 dispersion for MLIPs trained on undispersed reference data.

Most universal MLIPs are fitted to plain PBE or PBE+U energies (MPtrj, OMat24,
Alexandria), which contain no London dispersion. Physisorption of small
molecules in porous frameworks is dominated by dispersion, so such a model is
missing the largest attractive term in the problem. Adding an explicit D3
correction recovers most of it without retraining.

Three cautions before switching this on.

**Match the correction to the functional the model was trained on**, not to the
functional of whatever reference data you compare against. For the MACE-MP
family (MPtrj, PBE/PBE+U) that is ``xc='pbe'`` with Becke-Johnson damping.

**Do not add D3 to a model whose training data already contains it.** ODAC23 is
PBE-D3; MACE-OFF is wB97M-D3(BJ); any model fine-tuned on a dispersion-corrected
functional already has the term. Adding D3 on top double-counts and over-binds.

**A model can be over-attractive for reasons other than a missing dispersion
term.** If adding D3 makes agreement worse rather than better, that is
information about the model rather than a fault here. Validate against a few
Henry coefficients before committing to a full isotherm.

Requires ``torch-dftd``::

    pip install torch-dftd
"""

from typing import Any, Dict, Optional

from ase.calculators.calculator import Calculator, all_changes
from ase.units import Bohr

__all__ = [
    'DEFAULT_D3_OPTIONS',
    'DispersionCorrectedCalculator',
    'attach_dispersion',
    'make_d3_calculator',
]


#: Defaults chosen to match ``mace.calculators.mace_mp(dispersion=True)``, so
#: that switching between the two does not silently change the physics.
DEFAULT_D3_OPTIONS: Dict[str, Any] = {
    'xc': 'pbe',            # functional the *model* was trained on
    'damping': 'bj',        # Becke-Johnson; 'zero' for the original D3(0)
    'cutoff': 40.0 * Bohr,  # ~21.2 A pair cutoff
    'cn_cutoff': None,      # None -> torch-dftd default (40 Bohr)
    'abc': False,           # three-body term; off, as in D3(BJ) as usually applied
}


def make_d3_calculator(
    device: str = 'cpu',
    dtype: str = 'float64',
    xc: str = 'pbe',
    damping: str = 'bj',
    cutoff: Optional[float] = None,
    cn_cutoff: Optional[float] = None,
    abc: bool = False,
):
    """Build a standalone D3 calculator.

    Parameters
    ----------
    device : str
        ``'cuda'`` or ``'cpu'``. Keep this the same as the MLIP's device, or the
        two halves of every energy are computed on different hardware.
    dtype : str
        ``'float32'`` or ``'float64'``. Should match the MLIP's precision.
    xc : str
        Functional whose D3 parameters to use. This is the functional the *model
        was trained on*.
    damping : str
        ``'bj'`` (Becke-Johnson) or ``'zero'``.
    cutoff : float, optional
        Pair cutoff in angstrom. Defaults to 40 Bohr (~21.2 A). A periodic cell
        smaller than the cutoff needs many image cells, so this is the main knob
        if the correction turns out to cost more than the model call.
    cn_cutoff : float, optional
        Coordination-number cutoff in angstrom; ``None`` uses torch-dftd's
        default of 40 Bohr.
    abc : bool
        Include the three-body term. Off by default.

    Returns
    -------
    TorchDFTD3Calculator
    """
    try:
        import torch
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "D3 dispersion requires the 'torch-dftd' package "
            f"(pip install torch-dftd). Import failed with: {error}"
        ) from error

    torch_dtype = {'float32': torch.float32, 'float64': torch.float64}.get(dtype)
    if torch_dtype is None:
        raise ValueError(f"dtype must be 'float32' or 'float64', got {dtype!r}")

    kwargs = {
        'device': device,
        'dtype': torch_dtype,
        'xc': xc,
        'damping': damping,
        'abc': abc,
        'cutoff': DEFAULT_D3_OPTIONS['cutoff'] if cutoff is None else cutoff,
    }
    if cn_cutoff is not None:
        kwargs['cnthr'] = cn_cutoff
    return TorchDFTD3Calculator(**kwargs)


class DispersionCorrectedCalculator(Calculator):
    """Sum of an MLIP and a D3 dispersion correction.

    Both terms are evaluated on the whole system. For a Monte Carlo *interaction*
    energy the framework-framework dispersion is subtracted off again along with
    the rest of the empty-framework energy, so it does not bias the result -- it
    is simply recomputed every call, which is why the cutoff is worth tuning.

    Note that D3's C6 coefficients depend on coordination numbers, so inserting
    a guest perturbs the framework's own dispersion energy slightly. The
    cancellation is therefore very close but not exact, which is correct
    behaviour: the total is what is consistently evaluated.

    ``results['dispersion_energy']`` records the D3 contribution to the last
    call, which is useful for reporting how much of an adsorption energy the
    correction supplies.
    """

    implemented_properties = ['energy', 'free_energy', 'forces', 'dispersion_energy']

    def __init__(self, base_calculator, dispersion_calculator, **kwargs):
        super().__init__(**kwargs)
        self.base_calculator = base_calculator
        self.dispersion_calculator = dispersion_calculator

    def calculate(self, atoms=None, properties=('energy',),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)

        energy = self.base_calculator.get_potential_energy(self.atoms)
        energy_d3 = self.dispersion_calculator.get_potential_energy(self.atoms)

        self.results['energy'] = energy + energy_d3
        self.results['free_energy'] = self.results['energy']
        self.results['dispersion_energy'] = energy_d3

        if 'forces' in properties:
            # Under --energy-only the MLIP half returns NaN forces by design, so
            # the sum is NaN rather than a plausible-looking wrong number.
            self.results['forces'] = (
                self.base_calculator.get_forces(self.atoms)
                + self.dispersion_calculator.get_forces(self.atoms)
            )


def attach_dispersion(
    calculator,
    device: str = 'cpu',
    dtype: str = 'float64',
    options: Optional[Dict[str, Any]] = None,
):
    """Return ``calculator`` with a D3 correction added.

    Parameters
    ----------
    calculator
        Any ASE-style calculator; the correction is model-agnostic.
    device, dtype : str
        Passed to the D3 calculator so both halves run on the same hardware at
        the same precision.
    options : dict, optional
        Overrides for :data:`DEFAULT_D3_OPTIONS`.

    Returns
    -------
    DispersionCorrectedCalculator
    """
    settings = dict(DEFAULT_D3_OPTIONS)
    if options:
        unknown = set(options) - set(DEFAULT_D3_OPTIONS)
        if unknown:
            raise ValueError(
                f"unknown dispersion option(s): {sorted(unknown)}; "
                f"valid options are {sorted(DEFAULT_D3_OPTIONS)}"
            )
        settings.update(options)

    d3 = make_d3_calculator(device=device, dtype=dtype, **settings)
    return DispersionCorrectedCalculator(calculator, d3)
