#!/usr/bin/env python3
"""Run the pinned NequIP-OAM-L or SevenNet-0 revision benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlip_mc import run_gcmc, run_widom


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAPER_ROOT = Path(
    "/Users/fyang/Library/CloudStorage/Box-Box/ASE_hybrid_MCMD/phoenix/paper"
)
DEFAULT_PRESSURES = (
    0.02,
    0.005,
    0.001,
    0.0002,
    0.05,
    0.1,
    0.2,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    20.0,
    50.0,
)
MOFS = ("ZIF-8", "ZIF-4", "Mg-MOF-74")


def parse_pressures(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("widom", "gcmc"), required=True)
    parser.add_argument(
        "--foundation-model",
        choices=("nequip-oam-l", "sevennet-0"),
        required=True,
    )
    parser.add_argument("--mof", choices=(*MOFS, "all"), required=True)
    parser.add_argument("--paper-root", type=Path, default=DEFAULT_PAPER_ROOT)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=PROJECT_ROOT / "models" / "foundation",
    )
    parser.add_argument(
        "--model-file",
        type=Path,
        help="Override the default pinned model path",
    )
    parser.add_argument(
        "--nequip-device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Select the matching compiled NequIP artifact (default: cuda)",
    )
    parser.add_argument("--gpu-id", type=int, default=0, help="GPU for Widom; -1 for CPU")
    parser.add_argument("--n-trials", type=int, default=100_000)
    parser.add_argument("--n-equil", type=int, default=100_000)
    parser.add_argument("--n-prod", type=int, default=1_000_000)
    parser.add_argument(
        "--pressures",
        type=parse_pressures,
        default=list(DEFAULT_PRESSURES),
        help="Comma-separated GCMC pressures in bar",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "revision_foundation_results",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def select_model(args: argparse.Namespace) -> tuple[str, Path, str]:
    if args.foundation_model == "sevennet-0":
        backend = "sevennet"
        default_path = args.model_root / "SevenNet-0_11Jul2024.pth"
        label = "SevenNet-0_11Jul2024"
    else:
        backend = "nequip"
        suffix = "pt2" if args.nequip_device == "cuda" else "pth"
        default_path = (
            args.model_root
            / f"NequIP-OAM-L-0.1.{args.nequip_device}.nequip.{suffix}"
        )
        label = "NequIP-OAM-L_0.1"
    model_path = (args.model_file or default_path).expanduser().resolve()
    return backend, model_path, label


def main() -> None:
    args = parse_args()
    backend, model_path, model_label = select_model(args)
    paper_root = args.paper_root.expanduser().resolve()
    input_root = paper_root / args.mode
    adsorbate = input_root / "co2.xyz"
    selected_mofs = MOFS if args.mof == "all" else (args.mof,)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Run scripts/prepare_foundation_models.py on the target host first."
        )
    if not adsorbate.exists():
        raise FileNotFoundError(f"Archived CO2 input not found: {adsorbate}")

    for mof in selected_mofs:
        framework = input_root / "frameworks" / f"{mof}.cif"
        if not framework.exists():
            raise FileNotFoundError(f"Archived framework not found: {framework}")

        temperature = 273.0  # Verified archived runtime setting for all three MOFs.
        output_dir = (
            args.output_root.expanduser().resolve()
            / args.mode
            / mof
            / model_label
            / "results"
        )
        config = {
            "mode": args.mode,
            "foundation_model": args.foundation_model,
            "model_backend": backend,
            "model_path": str(model_path),
            "framework": str(framework),
            "adsorbate": str(adsorbate),
            "temperature_K": temperature,
            "output_dir": str(output_dir),
        }
        if args.mode == "widom":
            config.update({"n_trials": args.n_trials, "gpu_id": args.gpu_id})
        else:
            config.update(
                {
                    "pressures_bar": args.pressures,
                    "n_equilibration_steps": args.n_equil,
                    "n_production_steps": args.n_prod,
                }
            )

        print(json.dumps(config, indent=2))
        if args.dry_run:
            continue

        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "run_config.json").open("w") as handle:
            json.dump(config, handle, indent=2)

        if args.mode == "widom":
            run_widom(
                adsorbent_path=str(framework),
                adsorbate_path=str(adsorbate),
                temperature=temperature,
                n_trials=args.n_trials,
                model_path=str(model_path),
                backend=backend,
                gpu_id=args.gpu_id if args.gpu_id >= 0 else "cpu",
                output_dir=str(output_dir),
            )
        else:
            run_gcmc(
                adsorbent_path=str(framework),
                adsorbate_path=str(adsorbate),
                temperature=temperature,
                pressure_points=args.pressures,
                n_equilibration_steps=args.n_equil,
                n_production_steps=args.n_prod,
                model_path=str(model_path),
                backend=backend,
                output_dir=str(output_dir),
                checkpoint_interval=10_000,
                write_trajectory=True,
                trajectory_interval=100,
                overwrite_checkpoints=True,
            )


if __name__ == "__main__":
    main()
