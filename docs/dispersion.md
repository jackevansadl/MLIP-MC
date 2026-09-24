# D3 dispersion for models trained without it

## Why

Most universal MLIPs are fitted to plain PBE or PBE+U reference energies — MPtrj
(MACE-MP, SevenNet-0), OMat24, Alexandria — and those functionals contain no
London dispersion. Physisorption of a small molecule in a porous framework is
*dominated* by dispersion, so such a model is not slightly wrong about
adsorption: it is missing the largest attractive term in the problem.

This is a functional mismatch, not a failure of learning. The model reproduces
the energies it was shown; those energies simply lack a term. It follows that
the fix need not be retraining — the missing term is a cheap analytic function
of the geometry, and it can be added back at inference time.

In our benchmark, adding D3(BJ) to MACE-MP-0a moved the mean absolute error on
adsorption energies from **9.91 to 1.65 kJ/mol** — from far above the thermal
scale that Monte Carlo observables amplify (k_B T = 2.27 kJ/mol at 273 K) to
below it.

## Use

```bash
pip install torch-dftd
```

```bash
mlip_mc --mode widom --dispersion \
    --adsorbent framework.xyz --adsorbate-molecule CO2 \
    --temperature 273 --n-trials 10000 --model mace-mp-0a.model
```

From Python, `dispersion=True` takes the defaults and a dict overrides them:

```python
from mlip_mc import run_widom

run_widom(
    adsorbent_path="framework.xyz",
    adsorbate_molecule="CO2",
    temperature=273.0,
    model_path="mace-mp-0a.model",
    dispersion=True,                        # D3(BJ), PBE parameters
    # dispersion={"xc": "pbe", "cutoff": 15.0},   # or override
)
```

Or attach it to any calculator directly:

```python
from mace.calculators import mace_mp
from mlip_mc.src.dispersion import attach_dispersion

calc = attach_dispersion(
    mace_mp(model="mace-mp-0a.model", default_dtype="float64", device="cuda"),
    device="cuda", dtype="float64",
)
```

`mace_mp(dispersion=True)` does much the same thing, and the defaults here match
it deliberately so that switching between the two does not change the physics.
The reason to prefer `attach_dispersion` inside MLIP-MC is that it composes with
`--energy-only`: `mace_mp(dispersion=True)` returns an ASE `SumCalculator`, which
hides the `.models` attribute that the energy-only patch needs.

## Three ways to get this wrong

**Matching D3 to the wrong functional.** The `xc` parameter selects the
functional the *model was trained on*, not the one your reference data used. For
MACE-MP, `xc='pbe'`. If your benchmark is RPBE-D3(BJ) and your model is
PBE-trained, the right move is still `xc='pbe'`; the RPBE-vs-PBE difference is a
separate, smaller mismatch that D3 cannot absorb.

**Double-counting.** Some training sets already include dispersion — ODAC23 is
PBE-D3, MACE-OFF is ωB97M-D3(BJ), and any model fine-tuned on a
dispersion-corrected functional inherits the term. Adding D3 on top of these
over-binds.

**Assuming every under-binding model is missing dispersion.** In our benchmark
the same test that vindicated MACE-MP-0a showed MACE-MP-0b3 and MACE-MPA-0
already *over*-attracting. Adding D3 to those made agreement worse. If the
correction hurts, that is a measurement of the model, not a bug. Check a handful
of Henry coefficients before committing to an isotherm.

## Cost

The correction is analytic and cheap per pair, but it is evaluated over the whole
cell on every Monte Carlo step, and the default 40 Bohr (~21.2 Å) cutoff means a
small unit cell needs many periodic images. Two consequences:

* Framework–framework dispersion is recomputed every step even though the
  framework is rigid. It cancels out of an interaction energy, so it does not
  bias the result — it is pure cost. (The cancellation is very close but not
  exact: D3's C6 coefficients depend on coordination numbers, so an inserted
  guest perturbs the framework's own dispersion slightly.)
* `--dispersion-cutoff` is the knob if D3 ends up costing more than the model
  call. Check with `--profile`, and validate any reduction against the default
  on one Henry coefficient before using it.

**This is not benchmarked here.** Unlike everything in
[performance.md](performance.md), the runtime cost of `--dispersion` has not been
measured on hardware — the verification runs used NequIP, and `torch-dftd` was
not installed. Measure it before budgeting a production campaign.

## What this does not fix

D3 supplies a missing *host–guest* attraction. It does not address:

* **Guest–guest error at loading**, which our decomposition showed is a separate
  additive term.
* **The receptive-field wall** — every model still sees 96–100% of the unit cell
  per move, so no locality-based speedup follows from adding D3.
* Functional error beyond dispersion (PBE vs RPBE, self-interaction, charge
  transfer in strongly binding sites such as open-metal Mg-MOF-74).
