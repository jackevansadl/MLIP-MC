# MLIP-MC

ASE framework for Monte Carlo simulations with universal Machine-Learned Interatomic Potentials (MLIP).

## Overview

MLIP-MC is a Python package for performing Monte Carlo simulations of gas adsorption in porous materials using machine-learned interatomic potentials. The package integrates with the ASE (Atomic Simulation Environment) framework and supports MLIP models from **FAIRChem**, **MACE-Torch**, **Orbital**, **NequIP**, and **SevenNet** backends.

## Installation

### Backend Selection

MLIP-MC supports five MLIP backends. You must install the backend(s) you use:

- **FAIRChem**: For FAIRChem models such as UMA and eSEN, run with the ODAC task
- **MACE-Torch**: For MACE models (e.g., MACE-MP-0a, MACE-MP-0b3, MACE-MPA-0)
- **Orbital**: For ORB-v3 models, trained on OMat24 (`orb-v3-conservative-inf-omat`) or OMol25 (`orb-v3-conservative-omol`); see `--orb-variant`
- **NequIP**: For compiled NequIP models such as NequIP-OAM-L
- **SevenNet**: For SevenNet checkpoints such as SevenNet-0

### Install from PyPI (Recommended)

Install MLIP-MC with your preferred backend directly from PyPI:

**With FAIRChem backend:**
```bash
pip install "mlip-mc[fairchem]"
```

**With MACE-Torch backend:**
```bash
pip install "mlip-mc[mace-torch]"
```

**With Orbital backend:**
```bash
pip install "mlip-mc[orb-models]"
```

**With NequIP or SevenNet backend:**
```bash
pip install "mlip-mc[nequip]"     # or "mlip-mc[sevennet]"
```

**With both, at the versions pinned for NequIP-OAM-L and SevenNet-0:**
```bash
pip install "mlip-mc[foundation-models]"
```

> **ROCm users:** Install the ROCm version of PyTorch first before installing MLIP-MC:
> ```bash
> pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/rocm6.4
> ```

### Install from Source

Clone the repository and install locally:

```bash
git clone https://github.com/jackevansadl/MLIP-MC.git
cd MLIP-MC
pip install ".[fairchem]"   # or ".[mace-torch]", ".[orb-models]", ".[nequip]", ".[sevennet]"
```

**Development mode (includes test tooling):**
```bash
pip install -e ".[BACKEND_OF_YOUR_CHOICE,dev]"
```

## Usage

### Command-Line Interface

#### GCMC Isotherm Simulation

```bash
# Multiple pressure points (auto-distributed across GPUs)
mlip_mc \\
    --mode gcmc \\
    --adsorbent framework.xyz \\
    --adsorbate-molecule CO2 \\
    --temperature 298.0 \\
    --pressures 0.1,0.5,1.0,2.0,5.0,10.0,20.0 \\
    --n-equil 10000 \\
    --n-prod 20000 \\
    --model models/model.pt \\
    --output-dir results \\
    --checkpoint-interval 10000 \\
    --write-trajectory \\
    --trajectory-interval 100
```

#### Widom Insertion

```bash
# Basic Widom insertion calculation
mlip_mc \\
    --mode widom \\
    --adsorbent framework.xyz \\
    --adsorbate-molecule CO2 \\
    --temperature 298.0 \\
    --n-trials 10000 \\
    --model models/model.pt \\
    --output-dir widom_results
```

**Command-Line Arguments:**
- `--mode`: Simulation mode: `gcmc` (Grand Canonical Monte Carlo) or `widom` (Widom insertion) (default: `gcmc`)
- `--adsorbent`: Path to adsorbent structure file (.xyz, .cif, etc.) **(required)**
- `--adsorbate-path`: Path to adsorbate structure file (optional). The chemical formula will be automatically extracted to match with the fugacity table.
- `--adsorbate-molecule`: Molecule name (e.g., CO2, CH4) if not using file. This name will be used to match with the fugacity table.
- `--temperature`: Temperature in Kelvin **(required)**
- `--pressures`: Comma-separated pressures in bar, or single number **(required for GCMC mode)**
- `--n-equil`: Number of equilibration steps for GCMC (default: 10000)
- `--n-prod`: Number of production steps for GCMC (default: 20000)
- `--n-trials`: Number of Widom insertion trials (default: 10000)
- `--checkpoint-interval`: Interval for saving history checkpoints in GCMC (default: 10000)
- `--model`: Path to MLIP model file **(required)**. Can be a local path or a Hugging Face URI (e.g., `hf://your-org/your-repo` or `hf://your-org/your-repo:model.pt`). When using the `hf://` scheme, files are automatically downloaded and cached. The file must match the backend: FAIRChem `.pt`, MACE `.model`, ORB `.ckpt`, compiled NequIP `.nequip.pt2` or `.nequip.pth`, or SevenNet `.pth`. For ORB, a path that does not exist selects the pretrained checkpoint, which orb-models downloads.
- `--backend`: Explicit backend (`fairchem`, `mace-torch`, `orb-models`, `nequip`, or `sevennet`). The default `auto` recognizes NequIP, SevenNet and ORB-v3 filenames, then falls back to installed-backend detection.
- `--orb-variant`: ORB-v3 model, `omat` (`orb-v3-conservative-inf-omat`) or `omol` (`orb-v3-conservative-omol`). The OMol model is conditioned on total charge and spin multiplicity and is run at 0 and 1, a neutral closed-shell system. Default: `omol` if the checkpoint name contains "omol", otherwise `omat`.
- `--output-dir`: Output directory (default: results)
- `--write-trajectory`: Specifies to write out simulation trajectory every `--trajectory-interval` steps (default: False)
- `--trajectory-interval`: Interval for saving structures into trajectory file (default: 100)
- `--hf-token`: Hugging Face access token for downloading private models or bypassing interactive login (optional)
- `--gpu-id`: GPU device ID to use (for Widom mode, default: 0, use -1 for CPU)
- `overwrite_checkpoints`: Specifies to overwrite checkpoint files every `--checkpoint-interval` steps (default: False)

**Physics options** (see [docs/dispersion.md](docs/dispersion.md)):
- `--dispersion`: Add a Grimme D3 correction. Most universal MLIPs are trained on undispersed PBE data (MPtrj, OMat24) and so omit the term that dominates physisorption; adding it back moved MACE-MP-0a's adsorption-energy MAE from 9.91 to 1.65 kJ/mol in our benchmark. **Changes results**, and must not be used with a model whose training data already includes dispersion (ODAC23, MACE-OFF). Requires `pip install "mlip-mc[dispersion]"`. Tune with `--dispersion-xc` (the functional the *model* was trained on), `--dispersion-damping` and `--dispersion-cutoff`.

**Performance options** (all measured on Setonix MI250X; see [docs/performance.md](docs/performance.md)):
- `--energy-only`: Skip force evaluation. Monte Carlo never uses forces, and the force pass adds a backward pass to every model call. Measured 1.19–1.55x faster end to end on GPU with bit-identical uptake. Support varies by backend.
- `--neighbor-backend`: Neighbour-list implementation, `ase` or `matscipy`, where the backend allows a choice (NequIP). `matscipy` measured 2.4–7.3x faster with bit-identical uptake — the largest single win available here.
- `--dtype`: Precision for backends exposing it (MACE): `float32` or `float64` (default: `float64`). Not benchmarked here (the measured runs used NequIP, which does not expose it); float32 rounding is ~0.5% of thermal energy, but it changes numerical output, so opting in is deliberate.
- `--restart-interval`: Steps (GCMC) or trials (Widom) between restart checkpoints. Defaults to 10000 and 1000 respectively. Earlier versions wrote on every accepted move (every trial, in Widom), measured at 6.2 ms per write on Lustre plus gigabytes per run. Pass `1` to restore that behaviour.
- `--profile`: GCMC mode only. Print a per-component timing breakdown (model call, overlap pre-screen, logging, restart writes) rather than only an aggregate rate. Ignored with a warning in Widom mode.

**Model caching:** When using the `hf://` scheme, downloads are cached under `~/.cache/mlip-mc/<repo>/<filename>` (or a custom directory set via the `MLIP_MC_CACHE` environment variable). Subsequent runs reuse the cached file even when launched from different working directories.

### Universal models tested with MLIP-MC

These eleven universal models were benchmarked for CO2 adsorption with MLIP-MC:

| Model | `--backend` | Checkpoint | Notes |
|---|---|---|---|
| MACE-MP-0a | `mace-torch` | `2024-01-07-mace-128-L2_epoch-199.model` | |
| MACE-MP-0b3 | `mace-torch` | `mace-mp-0b3-medium.model` | |
| MACE-MPA-0 | `mace-torch` | `mace-mpa-0-medium.model` | |
| ORB-v3 (OMat) | `orb-models` | `orb-v3-conservative-inf-omat-20250404.ckpt` | `--orb-variant omat` |
| ORB-v3 (OMol) | `orb-models` | `orb-v3-conservative-omol-20250820.ckpt` | `--orb-variant omol` |
| UMA-S-1.1 (ODAC) | `fairchem` | `uma-s-1p1.pt` | ODAC task |
| UMA-S-1.2 (ODAC) | `fairchem` | `uma-s-1p2.pt` | ODAC task |
| eSEN-S (ODAC25) | `fairchem` | `esen_sm_odac25_full.pt` | ODAC task |
| eSEN-S (ODAC25-filt.) | `fairchem` | `esen_sm_odac25_filtered.pt` | ODAC task |
| NequIP-OAM-L | `nequip` | `NequIP-OAM-L-0.1`, compiled for the target device | see below |
| SevenNet-0 | `sevennet` | `SevenNet-0_11Jul2024.pth` | see below |

The FAIRChem models use the ODAC task, and MLIP-MC passes them no charge or
spin, so fairchem applies the task's defaults (charge 0, spin 0). Setting a
spin multiplicity of 1 instead, as OMol-trained models require, changes the
energies of the ODAC models substantially. The benchmark used
fairchem-core 2.23.0, mace-torch 0.3.16, orb-models 0.5.5, nequip 0.18.0 and
sevenn 0.13.0. For example, a Widom calculation with ORB-v3 (OMol):

```bash
mlip_mc --mode widom --adsorbent framework.cif --adsorbate-molecule CO2 \
    --temperature 273 --n-trials 100000 \
    --model orb-v3-conservative-omol-20250820.ckpt --orb-variant omol
```

### Preparing NequIP-OAM-L and SevenNet-0

Download the pinned artifacts and compile NequIP-OAM-L on the target simulation
hardware:

```bash
pip install -e ".[foundation-models,dev]"
python scripts/prepare_foundation_models.py --device cuda
```

The exact model provenance, checksums, and MLIP-MC arguments are recorded in
[`models/foundation/README.md`](models/foundation/README.md).

**Note:** The adsorbate name for EOS (fugacity) calculation is automatically determined:
- If `--adsorbate-molecule` is provided, that name is used to match with the fugacity table
- If `--adsorbate-path` is provided, the chemical formula is extracted from the structure file using ASE
- If the name/formula doesn't match any entry in the fugacity table, the simulation falls back to ideal gas approximation

### Python Interface

You can also use the package programmatically for more control and integration into your workflows:

#### GCMC Isotherm

```python
from mlip_mc import run_gcmc

# Run GCMC simulation
results = run_gcmc(
    adsorbent_path="framework.xyz",
    adsorbate_molecule="CO2",
    temperature=298.0,
    pressure_points=[0.1, 1.0, 5.0],
    n_equilibration_steps=10000,
    n_production_steps=20000,
    model_path="models/model.pt",  # or use hf://your-org/your-repo
    output_dir="results",
    write_trajectory=True,
    trajectory_interval=100,
    checkpoint_interval=10000
)

# Access results
print(f"Pressures: {results['pressures']}")
print(f"Uptakes: {results['uptakes']}")
print(f"Temperature: {results['temperature']} K")
```

#### Widom Insertion

```python
from mlip_mc import run_widom

# Run Widom insertion calculation
results = run_widom(
    adsorbent_path="framework.xyz",
    adsorbate_molecule="CO2",
    temperature=298.0,
    n_trials=10000,
    model_path="models/model.pt",  # or use hf://your-org/your-repo
    output_dir="widom_results"
)
```

## Output Files

Simulations generate output files in the specified output directory (default: `results/`):

- **GCMC Isotherm (using `run_gcmc()`)**:
  - `isotherm_data.json`: Complete isotherm data (pressures, uptakes, energies, etc.)
  - `log_{pressure}bar.bin`: Binary log file containing all iteration data with trajectory (step, uptake, interaction_energy, total_energy)
  - `traj_{pressure}bar.xyz`: Simulation trajectory
  - `restart/restart_{pressure}bar.xyz` and `.json`: Restart information (updated every step for crash recovery)
  - `checkpoints_{pressure}bar/checkpoint_{step}/`: History checkpoints saved at intervals specified by `--save-interval`
    - `traj.xyz`: Snapshot trajectory
    - `results.json`: Snapshot results (n_iter, uptake, interaction_energy, total_energy)
  
- **GCMC (direct class usage)**: 
  - `log_{pressure}bar.bin`: Binary log file with all iteration data
  - `restart/restart_{pressure}bar.xyz` and `.json`: Restart information
  - `checkpoints_{pressure}bar/checkpoint_{step}/`: History checkpoints
  - `traj_{pressure}bar.xyz`: simulation trajectory
  
- **Widom Insertion**:
  - `widom_results.json`: Adsorption energies and calculated properties (Henry's constant, weighted average energy, etc.)
  - `log_widom.bin`: Binary log file containing all valid insertions with trajectory data (trial number, adsorption energy, total energy, atomic structure) - one record per valid insertion
  - `widom_trajectory.xyz`: Last valid insertion structure saved at the end of simulation
  - `restart/restart_widom.xyz` and `.json`: Restart information (updated every step for crash recovery)

### Isotherm Data Format

The `isotherm_data.json` file contains:
```json
{
    "temperature": 298.0,
    "pressures": [0.1, 0.5, 1.0, ...],
    "uptakes": [0.5, 1.2, 2.1, ...],
    "uptake_stds": [0.1, 0.2, 0.3, ...],
    "adsorption_energies": [-0.15, -0.18, -0.20, ...],
    "unit_cell_volume_A3": 1234.5,
    "unit_cell_volume_cm3": 1.234e-21,
    "adsorbent_file": "tests/zif8.xyz",
    "n_equilibration_steps": 10000,
    "n_production_steps": 20000
}
```

## Supported Compounds

The Peng-Robinson EOS supports the following compounds (via `PREOS.from_name()`):

`H2 (hydrogen)`    `He (helium)`        `NH3 (ammonia)`      `H2O (water)`  
`CH4 (methane)`    `N2 (nitrogen)`      `O2 (oxygen)`        `Ar (argon)`  
`CO (carbon monoxide)` `CO2 (carbon dioxide)` `C2H2 (acetylene)`  `C2H6 (ethane)`  
`C3H8 (propane)`   `C4H10 (butane)`     `C6H6 (benzene)`     `C6H14 (n-hexane)`

## Citation

If you use this code in your research, please cite:

```bibtex
@software{mlip_mc,
  title = {MLIP-MC: Monte Carlo Simulations with Machine-Learned Interatomic Potentials},
  author = {Edwards, Connor W. and Yang, Fengxu and Stracke, Konstantin and Evans, Jack D.},
  year = {2025},
  license = {MIT}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

Much of the code in this repository is based on or derived from the work published at:
- **Zenodo**: [10.5281/zenodo.7904959](https://doi.org/10.5281/zenodo.7904959)

Additional acknowledgments:
- Built on the ASE framework
- Supports MLIP models from FAIRChem, MACE-Torch, Orbital, NequIP and SevenNet
