#!/usr/bin/env python3
"""Download, verify, and optionally compile the NequIP-OAM-L and SevenNet-0 models."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "foundation"

ARTIFACTS = {
    "NequIP-OAM-L-0.1.nequip.zip": {
        "url": (
            "https://zenodo.org/api/records/18775904/files/"
            "NequIP-OAM-L-0.1.nequip.zip/content"
        ),
        "sha256": "5d01a4fab228abb3cdb6ace0033f93993729956bca6a42234a2a8816825b9a0f",
    },
    "SevenNet-0_11Jul2024.pth": {
        "url": (
            "https://raw.githubusercontent.com/MDIL-SNU/SevenNet/v0.13.0/"
            "sevenn/pretrained_potentials/SevenNet_0__11Jul2024/"
            "checkpoint_sevennet_0.pth"
        ),
        "sha256": "7052cb42b7b3be42b40b97fa0d21077a48c54b5548948fc4dcf346629f813c36",
    },
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_and_verify(model_dir: Path) -> dict[str, Path]:
    """Download missing artifacts and verify all pinned checksums."""
    model_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}

    for filename, metadata in ARTIFACTS.items():
        target = model_dir / filename
        expected = metadata["sha256"]

        if target.exists() and sha256(target) == expected:
            print(f"[verified] {target}")
            resolved[filename] = target
            continue

        if target.exists():
            raise RuntimeError(
                f"Checksum mismatch for existing file: {target}\n"
                "Move it aside and rerun; it will not be overwritten automatically."
            )

        partial = target.with_suffix(target.suffix + ".part")
        if partial.exists():
            partial.unlink()

        print(f"[download] {metadata['url']}")
        try:
            with urllib.request.urlopen(metadata["url"]) as response:
                with partial.open("wb") as output:
                    shutil.copyfileobj(response, output)
            actual = sha256(partial)
            if actual != expected:
                raise RuntimeError(
                    f"Checksum mismatch for {filename}: expected {expected}, got {actual}"
                )
            partial.replace(target)
        finally:
            if partial.exists():
                partial.unlink()

        print(f"[verified] {target}")
        resolved[filename] = target

    return resolved


def compile_nequip(
    package_path: Path,
    model_dir: Path,
    device: str,
    mode: str,
    force: bool,
) -> Path:
    """Compile the packaged NequIP model for ASE on the target hardware."""
    compiler = shutil.which("nequip-compile")
    if compiler is None:
        environment_compiler = Path(sys.executable).with_name("nequip-compile")
        if environment_compiler.exists():
            compiler = str(environment_compiler)
    if compiler is None:
        raise RuntimeError(
            "nequip-compile is unavailable. Install the project with\n"
            "  pip install -e '.[foundation-models]'"
        )

    extension = "pt2" if mode == "aotinductor" else "pth"
    output_path = model_dir / f"NequIP-OAM-L-0.1.{device}.nequip.{extension}"
    if output_path.exists() and not force:
        print(f"[existing] {output_path}")
        return output_path

    command = [
        compiler,
        str(package_path.resolve()),
        str(output_path.resolve()),
        "--mode",
        mode,
        "--device",
        device,
        "--target",
        "ase",
    ]
    print("[compile] " + " ".join(command))
    subprocess.run(command, check=True)
    if not output_path.exists():
        raise RuntimeError(f"nequip-compile completed without creating {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Artifact directory (default: {DEFAULT_MODEL_DIR})",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Device on the target simulation host (default: cuda)",
    )
    parser.add_argument(
        "--mode",
        choices=("aotinductor", "torchscript"),
        default="aotinductor",
        help="NequIP compilation mode (default: aotinductor)",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Verify/download artifacts without compiling NequIP",
    )
    parser.add_argument(
        "--force-compile",
        action="store_true",
        help="Recompile even if the expected compiled file exists",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_dir = args.model_dir.expanduser().resolve()
    artifacts = download_and_verify(model_dir)

    print(f"SevenNet model: {artifacts['SevenNet-0_11Jul2024.pth']}")
    if args.download_only:
        print("NequIP package downloaded; compile it on the target simulation host.")
        return 0

    compiled = compile_nequip(
        artifacts["NequIP-OAM-L-0.1.nequip.zip"],
        model_dir,
        args.device,
        args.mode,
        args.force_compile,
    )
    print(f"NequIP ASE model: {compiled}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
