import os
import json
import struct
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

from ase import Atoms
from ase.io import read, write
from ase import units as ase_units
from .utilities import (
    BufferedEventLog,
    OverlapChecker,
    WIDOM_LOG_HEADER,
    WIDOM_LOG_MAGIC,
    random_position,
    vdw_overlap,
    widom_record_dtype,
    widom_sidecar_path,
)


class MLP_Widom:
    """
    Widom insertion method for calculating Henry's constants and adsorption energies.
    
    This class performs Widom insertion trials to estimate the excess chemical
    potential and related thermodynamic properties.
    """
    def __init__(self, model, atoms_frame, atoms_ads, T, device, vdw_radii, output_dir='results',
                 restart_interval=1000):
        self.model = model
        if restart_interval < 1:
            raise ValueError("restart_interval must be positive")
        # The framework never moves, so the old default of rewriting restart
        # state on every trial re-serialised identical data 100,000 times.
        self.restart_interval = restart_interval
        self.atoms_frame = atoms_frame
        self.n_frame = len(self.atoms_frame)
        self.atoms_ads = atoms_ads
        self.n_ads = len(self.atoms_ads)
        self.cell = np.array(self.atoms_frame.get_cell())
        self.V = np.linalg.det(self.cell)  # Volume in A^3
        self.T = T 
        self.device = device
        self.boltzmann = ase_units.kB
        self.beta = 1 / (self.boltzmann * T)
        
        self.vdw = vdw_radii - 0.35
        self.output_dir = output_dir

        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # Binary log file for storing adsorption energies
        self.log_file_path = Path(self.output_dir) / "log_widom.bin"
        self._log = BufferedEventLog(self.log_file_path)
        self._record_dtype = widom_record_dtype(self.n_ads)
        # Rigid framework: build the overlap acceleration structure once.
        self._overlap = OverlapChecker(self.atoms_frame, self.vdw, self.atoms_ads)

        self.stats = {
            'attempts': 0,
            'valid_insertions': 0,  # No VDW overlap
            'vdw_overlaps': 0
        }
        
        # Restart tracking
        self._restart_trials_completed = 0
        self._n_trials_target = None  # Target number of trials (set in run())

    def _print_statistics(self, e_adsorptions):
        """Prints the Widom statistics and calculated properties."""
        print("\n--- Widom Statistics ---")
        print(f"Total Attempts: {self.stats['attempts']}")
        print(f"Valid Insertions (No Overlap): {self.stats['valid_insertions']}")
        print(f"VDW Overlaps: {self.stats['vdw_overlaps']}")
        
        if len(e_adsorptions) > 0:
            # Boltzmann factor: exp(-beta * delta_E)
            boltzmann_factors = np.exp(
                np.clip(-self.beta * np.array(e_adsorptions), -700.0, 700.0)
            )
            # Geometric-overlap rejections represent infinite interaction
            # energy and therefore contribute zero Boltzmann weight. They must
            # remain in the attempted-insertion denominator.
            attempts = max(self.stats['attempts'], len(e_adsorptions))
            avg_bf = np.sum(boltzmann_factors) / attempts
            
            # Henry's constant (simplified proportional representation)
            # K_H = beta * < exp(-beta * U) >
            henry_constant = self.beta * avg_bf
            
            # Weighted average energy (using Boltzmann factors as weights)
            # <U> = < U * exp(-beta * U) > / < exp(-beta * U) >
            weighted_E = (np.sum(np.array(e_adsorptions) * boltzmann_factors) /
                          np.sum(boltzmann_factors))
            
            print(f"Average Boltzmann Factor: {avg_bf:.5e}")
            print(f"Calculated Henry's Constant (approx): {henry_constant:.5e}")
            print(f"Widom insertion heat of adsorption: {weighted_E:.5f} eV")
            print(f"Arithmetic Avg Adsorption Energy: {np.mean(e_adsorptions):.5f} eV")
        else:
            print("No valid insertions found.")
        print("--------------------------\n")

    def _get_restart_paths(self) -> Tuple[str, str]:
        """Get restart file paths."""
        restart_dir = os.path.join(self.output_dir, 'restart')
        restart_xyz = os.path.join(restart_dir, 'restart_widom.xyz')
        restart_json = os.path.join(restart_dir, 'restart_widom.json')
        return restart_xyz, restart_json

    def _write_framework_sidecar(self) -> None:
        """Write the rigid framework once, for rebuilding logged structures."""
        sidecar = widom_sidecar_path(self.log_file_path)
        if sidecar.exists():
            return
        frame = Atoms(
            numbers=self.atoms_frame.numbers,
            positions=self.atoms_frame.get_positions(),
            cell=self.atoms_frame.get_cell(),
            pbc=True,
        )
        frame.info['guest_numbers'] = ' '.join(str(int(z)) for z in self.atoms_ads.numbers)
        write(str(sidecar), frame, format='extxyz')

    def _open_log(self) -> None:
        """Write the format-2 header if the log is new."""
        self._write_framework_sidecar()
        if not self.log_file_path.exists() or self.log_file_path.stat().st_size == 0:
            with open(self.log_file_path, 'wb') as handle:
                handle.write(WIDOM_LOG_HEADER.pack(WIDOM_LOG_MAGIC, 2, self.n_ads))

    def _log_energy_binary(self, trial: int, adsorption_energy: float, total_energy: float, atoms_trial: Atoms) -> None:
        """Append one insertion record to the binary log.

        Only the inserted molecule's coordinates are stored. The framework is
        rigid and identical in every record, so it lives in a sidecar file
        written once; see ``read_widom_binary_log`` for reconstruction.
        """
        record = np.zeros(1, dtype=self._record_dtype)
        record['trial'] = trial
        record['adsorption_energy'] = adsorption_energy
        record['total_energy'] = total_energy
        record['positions'] = atoms_trial.get_positions()[-self.n_ads:]
        self._log.write(record.tobytes())

    def _read_energies_from_log(self) -> list:
        """Read all adsorption energies from the binary log file.

        Handles both the current format-2 layout and the original layout that
        embedded a full structure in every record.
        """
        if not os.path.exists(self.log_file_path):
            return []

        with open(self.log_file_path, "rb") as handle:
            head = handle.read(WIDOM_LOG_HEADER.size)
            if head[:len(WIDOM_LOG_MAGIC)] == WIDOM_LOG_MAGIC:
                _, version, n_ads = WIDOM_LOG_HEADER.unpack(head)
                if version != 2:
                    raise ValueError(f"Unsupported Widom log version {version}")
                dtype = widom_record_dtype(n_ads)
                payload = handle.read()
                if len(payload) % dtype.itemsize:
                    payload = payload[: len(payload) - (len(payload) % dtype.itemsize)]
                return np.frombuffer(payload, dtype=dtype)["adsorption_energy"].tolist()

        energies = []
        try:
            with open(self.log_file_path, "rb") as f:
                while True:
                    header_bytes = f.read(struct.calcsize("iddi"))
                    if len(header_bytes) < struct.calcsize("iddi"):
                        break
                    trial, adsorption_energy, total_energy, n_atoms = struct.unpack("iddi", header_bytes)
                    energies.append(adsorption_energy)
                    skip_bytes = n_atoms * 4 + n_atoms * 3 * 8 + 9 * 8
                    if len(f.read(skip_bytes)) < skip_bytes:
                        break
        except Exception as exc:
            raise ValueError(f"Error reading Widom log {self.log_file_path}: {exc}")
        return energies

    def _truncate_log_to(self, last_trial: int) -> None:
        """Discard format-2 log records from trials after ``last_trial``.

        Restart metadata is written every ``restart_interval`` trials, so an
        interrupted job can leave records the saved counter does not cover.
        """
        if not os.path.exists(self.log_file_path):
            return
        with open(self.log_file_path, "rb") as handle:
            head = handle.read(WIDOM_LOG_HEADER.size)
            if head[:len(WIDOM_LOG_MAGIC)] != WIDOM_LOG_MAGIC:
                return  # legacy logs were written in lockstep with the counter
            _, _, n_ads = WIDOM_LOG_HEADER.unpack(head)
            payload = handle.read()
        dtype = widom_record_dtype(n_ads)
        if len(payload) % dtype.itemsize:
            payload = payload[: len(payload) - (len(payload) % dtype.itemsize)]
        records = np.frombuffer(payload, dtype=dtype)
        keep = records[records["trial"] <= last_trial]
        if len(keep) == len(records):
            return
        print(f"--- Discarding {len(records) - len(keep)} uncheckpointed Widom record(s) ---")
        with open(self.log_file_path, "wb") as handle:
            handle.write(WIDOM_LOG_HEADER.pack(WIDOM_LOG_MAGIC, 2, n_ads))
            handle.write(keep.tobytes())

    def _save_restart(self, trials_completed: int) -> None:
        """Save restart info to restart directory (overwrites previous restart info).
        This is called every step for crash recovery.
        Note: Adsorption energies are stored in binary log, not in restart JSON.
        
        Parameters
        ----------
        trials_completed : int
            Number of trials completed
        """
        # Create restart directory
        restart_dir = Path(self.output_dir) / 'restart'
        restart_dir.mkdir(parents=True, exist_ok=True)

        # The framework snapshot is informational and never changes during a
        # Widom run, so write it once instead of on every trial.
        restart_xyz, restart_json = self._get_restart_paths()
        if not os.path.exists(restart_xyz):
            atoms_clean = Atoms(
                numbers=self.atoms_frame.numbers,
                positions=self.atoms_frame.positions,
                cell=self.atoms_frame.cell,
                pbc=self.atoms_frame.pbc
            )
            atoms_clean.calc = None
            write(restart_xyz, atoms_clean)

        # Logged records must be on disk before the counter that claims them.
        self._log.flush()

        restart_data = {
            'temperature': self.T,
            'trials_completed': trials_completed,
            'n_trials': self._n_trials_target,
            'stats': self.stats.copy(),
            'n_frame': self.n_frame,
            'n_ads': self.n_ads
        }
        
        with open(restart_json, 'w') as f:
            json.dump(restart_data, f, indent=4)

    def _load_restart_info(self) -> Optional[list]:
        """Load the state from restart directory (automatic restart).
        Adsorption energies are loaded from the binary log file.
        
        Returns
        -------
        list or None
            List of previous adsorption energies if restart found, None otherwise
        """
        try:
            restart_dir = Path(self.output_dir) / 'restart'
            
            if not restart_dir.exists():
                print("--- No restart directory found. Starting new Widom simulation. ---")
                return None
            
            restart_xyz, restart_json = self._get_restart_paths()
            
            if os.path.exists(restart_json):
                with open(restart_json, 'r') as f:
                    restart_data = json.load(f)
                
                # Restore state
                self._restart_trials_completed = restart_data.get('trials_completed', 0)
                self.stats = restart_data.get('stats', self.stats)
                
                # Restore target number of trials if available (for display purposes)
                # Note: The new N passed to run() will override this
                saved_n_trials = restart_data.get('n_trials')
                
                # Checkpoints are periodic, so the log may hold records from
                # trials after the last saved counter. Drop them so the resumed
                # run does not double-count uncheckpointed insertions.
                self._truncate_log_to(self._restart_trials_completed)

                # Load energies from binary log
                e_adsorptions = self._read_energies_from_log()

                # The counter and the log are written separately, so an unclean
                # node failure can leave the log short. Continuing would silently
                # under-count valid insertions in the Henry coefficient, so
                # refuse rather than produce a quietly wrong average.
                expected = self.stats.get('valid_insertions', len(e_adsorptions))
                if len(e_adsorptions) < expected:
                    raise ValueError(
                        f"Widom log holds {len(e_adsorptions)} record(s) but restart "
                        f"metadata claims {expected} valid insertion(s); the log is "
                        f"incomplete. Delete {restart_json} to restart this point."
                    )

                print(f"--- Restarting Widom simulation from restart info ---")
                print(f"    Trials completed: {self._restart_trials_completed}")
                if saved_n_trials is not None:
                    print(f"    Previous target: {saved_n_trials} trials")
                print(f"    Valid insertions: {self.stats['valid_insertions']}")
                print(f"    Energies loaded from log: {len(e_adsorptions)}")
                print(f"    Continuing with remaining trials...")
                
                return e_adsorptions
            
            print("--- No valid restart files found in restart directory. Starting new simulation. ---")
            return None
        except ValueError:
            # A detected inconsistency between the log and its restart counter
            # must not be papered over by silently discarding completed trials.
            raise
        except Exception as e:
            print(f"--- Error loading restart files: {e}. Starting new simulation. ---")
            import traceback
            traceback.print_exc()
            return None

    def _save_results_json(self, e_adsorptions):
        """Saves Widom results to a JSON file."""
        
        # Calculate derived properties if possible
        results_data = {
            'temperature': self.T,
            'attempts': self.stats['attempts'],
            'valid_insertions': self.stats['valid_insertions'],
            'vdw_overlaps': self.stats['vdw_overlaps'],
            'raw_adsorption_energies': e_adsorptions
        }
        
        if len(e_adsorptions) > 0:
            boltzmann_factors = np.exp(
                np.clip(-self.beta * np.array(e_adsorptions), -700.0, 700.0)
            )
            attempts = max(self.stats['attempts'], len(e_adsorptions))
            avg_bf = np.sum(boltzmann_factors) / attempts
            weighted_E = np.sum(np.array(e_adsorptions) * boltzmann_factors) / np.sum(boltzmann_factors)
            
            results_data['average_boltzmann_factor'] = avg_bf
            results_data['widom_adsorption_energy'] = weighted_E
            results_data['arithmetic_adsorption_energy'] = np.mean(e_adsorptions)

        filename = os.path.join(self.output_dir, "widom_results.json")
        with open(filename, 'w') as f:
            json.dump(results_data, f, indent=4)

    def run(self, N):
        """
        Runs N Widom insertion trials.
        
        If restart files exist, this will continue from where the previous run left off,
        merging the previous results with new trials.
        
        Parameters
        ----------
        N : int
            Total number of trials to run. If restarting, only the remaining trials
            will be executed.
        """
        # Store target number of trials for restart file
        self._n_trials_target = N
        
        # Try to load restart info
        e_adsorptions = self._load_restart_info()
        
        if e_adsorptions is None:
            # No restart found, start fresh
            e_adsorptions = []
            self._restart_trials_completed = 0
            self.stats = {
                'attempts': 0,
                'valid_insertions': 0,
                'vdw_overlaps': 0
            }
            # Clear binary log for new run (only if starting fresh)
            if os.path.exists(self.log_file_path):
                os.remove(self.log_file_path)
            sidecar = widom_sidecar_path(self.log_file_path)
            if sidecar.exists():
                sidecar.unlink()
        # If restarting, binary log already exists and will be appended to
        self._open_log()

        # Calculate remaining trials to run
        remaining_trials = N - self._restart_trials_completed
        
        if remaining_trials <= 0:
            print(f"--- All {N} trials already completed. No additional trials needed. ---")
            # Still save final results
            self._save_results_json(e_adsorptions)
            self._print_statistics(e_adsorptions)
            return
        
        # 1. Calculate Baseline Energies (only if starting fresh or if not cached)
        # Framework Energy
        atoms_f = self.atoms_frame.copy()
        atoms_f.calc = self.model
        framework_E = atoms_f.get_potential_energy()
        
        # Isolated Adsorbate Energy (in box)
        atoms_ads_cell = self.atoms_ads.copy()
        atoms_ads_cell.calc = self.model
        atoms_ads_cell.set_cell(self.cell, scale_atoms=False)
        atoms_ads_cell.set_pbc(True)
        # Center to avoid edge effects during isolated calculation
        atoms_ads_cell.center() 
        adsorbate_E = atoms_ads_cell.get_potential_energy()

        if self._restart_trials_completed == 0:
            print(f"Baseline Energies -- Framework: {framework_E:.4f} eV, Adsorbate: {adsorbate_E:.4f} eV")
            print(f"--- Starting Widom simulation for ({N} attempts) ---")
        else:
            print(f"--- Continuing Widom simulation: {remaining_trials} remaining trials (total target: {N}) ---")

        # Track last valid insertion structure
        last_valid_atoms = None

        # Run the remaining trials
        for iteration in range(remaining_trials):
            self.stats['attempts'] += 1

            # Create trial system
            atoms_trial = self.atoms_frame + self.atoms_ads.copy()

            # Randomize Position & Rotation
            pos = atoms_trial.get_positions()
            # Select only the adsorbate atoms (last n_ads atoms)
            pos[-self.n_ads:] = random_position(pos[-self.n_ads:], atoms_trial.get_cell())
            atoms_trial.set_positions(pos)

            # Check VDW Overlap against the prebuilt rigid-framework structure.
            # Widom only ever has one adsorbate, so its index is 0.
            if self._overlap(atoms_trial, self.vdw, self.n_frame, self.n_ads, 0):
                self.stats['vdw_overlaps'] += 1
                # Overlap = Infinite energy = 0 probability.
                # Skip expensive ML calculation for overlapping configurations
            else:
                self.stats['valid_insertions'] += 1
                
                # ML Calculation
                atoms_trial.calc = self.model
                e_trial = atoms_trial.get_potential_energy()

                # Calculate Interaction Energy (Delta E)
                # E_int = E_total - E_framework - E_adsorbate
                interaction_E = e_trial - framework_E - adsorbate_E
                e_adsorptions.append(interaction_E)
                
                # Log to binary file (only for valid insertions)
                current_trial = self._restart_trials_completed + iteration + 1
                self._log_energy_binary(current_trial, interaction_E, e_trial, atoms_trial)
                
                # Track last valid insertion
                last_valid_atoms = atoms_trial.copy()
            
            # Update total trials completed
            current_trials = self._restart_trials_completed + iteration + 1

            # Checkpoint periodically. Restarting replays from the last saved
            # counter, so a crash costs at most restart_interval trials.
            if current_trials % self.restart_interval == 0:
                self._save_restart(current_trials)

        # Final save
        total_trials_completed = self._restart_trials_completed + remaining_trials
        self._log.close()
        self._save_restart(total_trials_completed)

        # Save last trajectory if we have one
        if last_valid_atoms is not None:
            traj_file = os.path.join(self.output_dir, 'widom_trajectory.xyz')
            atoms_clean = Atoms(
                numbers=last_valid_atoms.numbers,
                positions=last_valid_atoms.positions,
                cell=last_valid_atoms.cell,
                pbc=last_valid_atoms.pbc
            )
            atoms_clean.calc = None
            write(traj_file, atoms_clean)
        
        # Save Results
        self._save_results_json(e_adsorptions)
        self._print_statistics(e_adsorptions)
