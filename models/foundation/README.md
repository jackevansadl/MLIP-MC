# Foundation models for the revision benchmark

The binary artifacts in this directory are intentionally ignored by Git. Run
the preparation script to reproduce them and verify their checksums:

```bash
python scripts/prepare_foundation_models.py --download-only
```

## Pinned artifacts

| Model | Local filename | Upstream artifact | SHA-256 |
|---|---|---|---|
| NequIP-OAM-L 0.1 | `NequIP-OAM-L-0.1.nequip.zip` | Zenodo DOI [10.5281/zenodo.18775904](https://doi.org/10.5281/zenodo.18775904) | `5d01a4fab228abb3cdb6ace0033f93993729956bca6a42234a2a8816825b9a0f` |
| SevenNet-0 (11Jul2024) | `SevenNet-0_11Jul2024.pth` | SevenNet tag `v0.13.0` | `7052cb42b7b3be42b40b97fa0d21077a48c54b5548948fc4dcf346629f813c36` |

The NequIP file is a portable package, not an inference calculator. Compile it
on the same hardware and in the same Python environment used for the run:

```bash
python scripts/prepare_foundation_models.py --device cuda
```

This creates `NequIP-OAM-L-0.1.cuda.nequip.pt2`. For a local CPU smoke test,
use `--device cpu`; do not use that CPU artifact for a CUDA production run.

## MLIP-MC model arguments

NequIP-OAM-L:

```text
--backend nequip \
--model models/foundation/NequIP-OAM-L-0.1.cuda.nequip.pt2
```

SevenNet-0:

```text
--backend sevennet \
--model models/foundation/SevenNet-0_11Jul2024.pth
```

MLIP-MC evaluates the empty framework and one isolated adsorbate with the same
calculator and subtracts those references from every system energy. Therefore,
backend-specific absolute atomic energy offsets cancel from the Widom and GCMC
interaction energies.

## Full revision runs

The benchmark launcher preserves the archived protocol: 100,000 Widom trials
at 273 K for all frameworks; GCMC with 100,000 equilibration plus 1,000,000
production attempts at 273 K for all three frameworks (verified archived runtime
setting, including Mg-MOF-74). The Setonix task manifest and capped launcher
are in `analysis/foundation_benchmark` in the revision workspace.

```bash
python scripts/run_foundation_benchmark.py \
  --mode widom --foundation-model nequip-oam-l --mof all

python scripts/run_foundation_benchmark.py \
  --mode gcmc --foundation-model sevennet-0 --mof all
```

Use `--dry-run` to inspect every resolved path and parameter without launching
calculations. On a cluster where the archive lives elsewhere, pass
`--paper-root /path/to/paper`.
