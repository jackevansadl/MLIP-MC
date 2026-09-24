"""Recover GCMC ensemble samples from accepted-transition event logs.

A rejection repeats the previous state. Event counts alone therefore cannot
be used as Monte Carlo sample counts. Restart metadata supplies the attempted
end step, including the rejected tail after the final accepted transition.
"""

import json
from pathlib import Path

import numpy as np


EVENT_DTYPE = np.dtype({
    "names": ["step", "uptake", "interaction_energy", "total_energy", "n_atoms"],
    "formats": ["=i4", "=i4", "=f8", "=f8", "=i4"],
    "offsets": [0, 4, 8, 16, 24],
    "itemsize": 28,
})


def production_history(output_dir, pressure_bar, n_equilibration_steps):
    """Return attempted-step molecule counts and interaction energies in eV.

    Handles historical files with a fresh run appended after an abandoned
    run by retaining the final increasing step sequence. A missing event log
    is valid for an empty framework with no accepted moves. Metadata without
    an explicit completed production count is insufficient for reconstruction.
    """
    root = Path(output_dir)
    stem = f"{pressure_bar:.4f}bar"
    metadata = json.loads((root / "restart" / f"restart_{stem}.json").read_text())
    if metadata.get("n_equil") != n_equilibration_steps:
        raise ValueError("Requested equilibration cutoff does not match restart metadata")
    n_prod = metadata.get("n_prod_completed")
    if n_prod is None or n_prod <= 0:
        raise ValueError("No completed GCMC production attempts")
    stop = n_equilibration_steps + n_prod
    path = root / f"log_{stem}.bin"
    if path.exists():
        if path.stat().st_size % EVENT_DTYPE.itemsize:
            raise ValueError(f"Incomplete binary event record: {path}")
        events = np.fromfile(path, dtype=EVENT_DTYPE)
    else:
        events = np.empty(0, dtype=EVENT_DTYPE)
    resets = np.flatnonzero(np.diff(events["step"]) <= 0)
    if resets.size:
        events = events[resets[-1] + 1:]
    events = events[events["step"] <= stop]
    if not len(events) and metadata.get("Z_ads", 0) != 0:
        raise ValueError("Nonempty restart has no recoverable event history")

    # Add the known initial empty state; searchsorted also carries forward
    # the state established during equilibration and the final rejected tail.
    steps = np.concatenate(([0], events["step"]))
    counts = np.concatenate(([0], events["uptake"]))
    energies = np.concatenate(([metadata.get("initial_interaction_energy_eV", 0.0)], events["interaction_energy"]))
    attempts = np.arange(n_equilibration_steps + 1, stop + 1)
    indices = np.searchsorted(steps, attempts, side="right") - 1
    return counts[indices], energies[indices]


def production_summary(output_dir, pressure_bar, n_equilibration_steps):
    """Mean and population standard deviation over attempted production steps."""
    counts, energies = production_history(output_dir, pressure_bar, n_equilibration_steps)
    return {
        "pressure": float(pressure_bar),
        "uptake": float(counts.mean()),
        "uptake_std": float(counts.std()),
        "energy": float(energies.mean()),
        "production_attempts": int(counts.size),
        "sampling_basis": "attempted_production_steps",
    }
