#!/usr/bin/env python3
"""
Command-line interface for MLIP-MC.

This module provides the CLI entry point for running GCMC isotherm simulations
and Widom insertion calculations.
"""

import sys
import argparse
import multiprocessing as mp
import traceback
from typing import Union, List
from .main import BACKEND_CHOICES, ORB_VARIANTS, run_gcmc, run_widom


def parse_pressures(pressure_str: str) -> Union[float, List[float]]:
    """
    Parse pressure string into float or list of floats.
    
    Parameters
    ----------
    pressure_str : str
        Comma-separated list of pressures or a single number
        
    Returns
    -------
    Union[float, List[float]]
        Single pressure value or list of pressure values
        
    Raises
    ------
    ValueError
        If the pressure string cannot be parsed
    """
    parts = [p.strip() for p in pressure_str.split(',')]
    
    if len(parts) == 1:
        return float(parts[0])
    
    return [float(p) for p in parts]


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='MLIP-MC: Monte Carlo Simulations with Machine-Learned Interatomic Potentials',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # GCMC: Multiple pressure points
  mlip_mc \\
      --mode gcmc \\
      --adsorbent framework.xyz \\
      --adsorbate-molecule CO2 \\
      --temperature 298.0 \\
      --pressures 0.1,0.5,1.0,2.0,5.0 \\
      --n-equil 10000 \\
      --n-prod 20000 \\
      --output-dir my_results

  # GCMC: Single pressure point
  mlip_mc \\
      --mode gcmc \\
      --adsorbent framework.xyz \\
      --adsorbate-molecule CO2 \\
      --temperature 298.0 \\
      --pressures 1.0 \\
      --n-equil 5000 \\
      --n-prod 15000

  # Widom insertion
  mlip_mc \\
      --mode widom \\
      --adsorbent framework.xyz \\
      --adsorbate-molecule CO2 \\
      --temperature 298.0 \\
      --n-trials 10000 \\
      --output-dir widom_results
        """
    )
    
    parser.add_argument('--mode', type=str, default='gcmc', choices=['gcmc', 'widom'],
                        help='Simulation mode: gcmc (Grand Canonical Monte Carlo) or widom (Widom insertion) (default: gcmc)')
    parser.add_argument('--adsorbent', type=str, required=True,
                        help='Path to adsorbent structure file (.xyz, .cif, etc.)')
    parser.add_argument('--adsorbate-path', type=str, default=None,
                        help='Path to adsorbate structure file (.xyz, .cif, etc.)')
    parser.add_argument('--adsorbate-molecule', type=str, default=None,
                        help='Name of adsorbate molecule (e.g., CO2, CH4) if not using file')
    parser.add_argument('--temperature', type=float, required=True,
                        help='Temperature in Kelvin (required)')
    parser.add_argument('--pressures', type=str, default=None,
                        help='Comma-separated list of pressures in bar, or single number (required for GCMC mode)')
    parser.add_argument('--n-equil', type=int, default=10000,
                        help='Number of equilibration steps for GCMC (default: 10000)')
    parser.add_argument('--n-prod', type=int, default=20000,
                        help='Number of production steps for GCMC (default: 20000)')
    parser.add_argument('--n-trials', type=int, default=10000,
                        help='Number of Widom insertion trials (default: 10000)')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to MLIP model file (required). Can be a local path or Hugging Face URI (e.g., hf://your-org/your-repo).')
    parser.add_argument('--backend', choices=BACKEND_CHOICES, default='auto',
                        help='MLIP backend (default: infer from model path, then auto-detect)')
    parser.add_argument('--orb-variant', choices=ORB_VARIANTS, default=None,
                        help='ORB-v3 model: omat (orb-v3-conservative-inf-omat) or omol '
                             '(orb-v3-conservative-omol, run at total charge 0 and spin '
                             'multiplicity 1). Default: omol if the checkpoint name '
                             'contains "omol", otherwise omat.')
    parser.add_argument('--hf-token', type=str, default=None,
                        help='Hugging Face authentication token (optional, uses cached token if available)')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory for results (default: results)')
    parser.add_argument('--gpu-id', type=int, default=0,
                        help='GPU device ID to use (for Widom mode, default: 0, use -1 for CPU)')
    parser.add_argument('--checkpoint-interval', type=int, default=10000,
                        help='Interval for saving checkpoints (default: 10000)')
    parser.add_argument('--write-trajectory', action='store_true',
                        help='Write trajectory files')
    parser.add_argument('--trajectory-interval', type=int, default=100,
                        help='Interval for writing structures (default: 100)')
    parser.add_argument('--dispersion', action='store_true',
                        help='Add a Grimme D3 correction on top of the model. '
                             'Most universal MLIPs are trained on undispersed '
                             'PBE data (MPtrj, OMat24), which omits the term that '
                             'dominates physisorption. This CHANGES RESULTS. Do '
                             'not use it with a model whose training data already '
                             'includes dispersion (ODAC23, MACE-OFF). Requires '
                             'torch-dftd.')
    parser.add_argument('--dispersion-xc', type=str, default='pbe',
                        help='Functional whose D3 parameters to use -- the one the '
                             'MODEL was trained on, not the one you compare '
                             "against (default: pbe).")
    parser.add_argument('--dispersion-damping', type=str, default='bj',
                        choices=['bj', 'zero'],
                        help='D3 damping function (default: bj).')
    parser.add_argument('--dispersion-cutoff', type=float, default=None,
                        help='D3 pair cutoff in angstrom (default: 40 Bohr, '
                             '~21.2 A). Lower it if D3 costs more than the model.')
    parser.add_argument('--profile', action='store_true',
                        help='GCMC mode only: print a per-component timing breakdown '
                             '(model call, overlap pre-screen, logging, restart writes) '
                             'instead of only s/step.')
    parser.add_argument('--restart-interval', type=int, default=None,
                        help='Trials/steps between restart checkpoints. Writing every '
                             'accepted move (the old behaviour) costs ~1.5 ms/step and '
                             'gigabytes of JSON. Default: 10000 for GCMC, 1000 for Widom.')
    parser.add_argument('--energy-only', action='store_true',
                        help='Skip force evaluation. Monte Carlo never uses forces; this is '
                             'typically 2-4x faster and leaves results unchanged.')
    parser.add_argument('--neighbor-backend', choices=['ase', 'matscipy'], default=None,
                        help='Neighbour-list implementation where the backend supports it '
                             '(NequIP). matscipy is 2-3x faster than the ASE default.')
    parser.add_argument('--dtype', choices=['float32', 'float64'], default='float64',
                        help='Precision for backends exposing it (MACE). float32 is ~2x '
                             'faster with rounding far below thermal energy, but changes '
                             'numerical output, so float64 remains the default.')
    parser.add_argument('--overwrite-checkpoints', action='store_true',
                        help='Write trajectory files')
    return parser.parse_args()


def main() -> None:
    """Main entry point for the CLI."""
    try:
        mp.set_start_method('spawn')
    except RuntimeError:
        pass
    
    args = parse_arguments()
    
    # Validate arguments
    if not args.adsorbate_path and not args.adsorbate_molecule:
        print("ERROR: Either --adsorbate-path or --adsorbate-molecule must be provided", 
              file=sys.stderr)
        sys.exit(1)
    
    # Handle GPU ID for Widom mode
    gpu_id = args.gpu_id if args.gpu_id >= 0 else 'cpu'

    # False when off, so the engines skip the wrapper entirely.
    dispersion = False
    if args.dispersion:
        dispersion = {'xc': args.dispersion_xc,
                      'damping': args.dispersion_damping}
        if args.dispersion_cutoff is not None:
            dispersion['cutoff'] = args.dispersion_cutoff
        print(f"NOTE: D3 dispersion enabled (xc={args.dispersion_xc}, "
              f"damping={args.dispersion_damping}). This changes energies; "
              f"do not use it with a model already trained on dispersion-"
              f"corrected data.", file=sys.stderr)
    
    # Run simulation based on mode
    try:
        if args.mode == 'widom':
            # Widom insertion mode
            if args.pressures is not None:
                print("WARNING: --pressures is ignored in Widom mode", file=sys.stderr)
            if args.profile:
                print("WARNING: --profile is implemented for GCMC mode only and is "
                      "ignored in Widom mode", file=sys.stderr)
            
            run_widom(
                adsorbent_path=args.adsorbent,
                adsorbate_path=args.adsorbate_path,
                adsorbate_molecule=args.adsorbate_molecule,
                temperature=args.temperature,
                n_trials=args.n_trials,
                model_path=args.model,
                output_dir=args.output_dir,
                hf_token=args.hf_token,
                gpu_id=gpu_id,
                backend=args.backend,
                restart_interval=(args.restart_interval
                                  if args.restart_interval is not None else 1000),
                energy_only=args.energy_only,
                neighbor_backend=args.neighbor_backend,
                dtype=args.dtype,
                dispersion=dispersion,
                orb_variant=args.orb_variant,
            )
        else:
            # GCMC mode
            if args.pressures is None:
                print("ERROR: --pressures is required for GCMC mode", file=sys.stderr)
                sys.exit(1)
            
            # Parse pressure points
            try:
                pressure_points = parse_pressures(args.pressures)
            except ValueError as e:
                print(f"ERROR: Invalid pressure format: {args.pressures}", file=sys.stderr)
                print("Please provide comma-separated numbers or a single number", file=sys.stderr)
                sys.exit(1)
            
            run_gcmc(
                adsorbent_path=args.adsorbent,
                adsorbate_path=args.adsorbate_path,
                adsorbate_molecule=args.adsorbate_molecule,
                temperature=args.temperature,
                pressure_points=pressure_points,
                n_equilibration_steps=args.n_equil,
                n_production_steps=args.n_prod,
                model_path=args.model,
                output_dir=args.output_dir,
                hf_token=args.hf_token,
                checkpoint_interval=args.checkpoint_interval,
                write_trajectory=args.write_trajectory,
                trajectory_interval=args.trajectory_interval,
                overwrite_checkpoints=args.overwrite_checkpoints,
                backend=args.backend,
                restart_interval=(args.restart_interval
                                  if args.restart_interval is not None else 10000),
                energy_only=args.energy_only,
                neighbor_backend=args.neighbor_backend,
                dtype=args.dtype,
                profile=args.profile,
                dispersion=dispersion,
                orb_variant=args.orb_variant,
            )
    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
