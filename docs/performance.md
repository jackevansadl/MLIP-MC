# Performance notes

This documents the cost structure of an MLIP-MC run and the options that reduce
it. Every option here is model-agnostic: it applies to MACE, NequIP, SevenNet,
ORB and fairchem alike.

## Measured end to end: GCMC

Setonix, one AMD MI250X GCD, Goeminne finetuned NequIP models, GCMC at 1 bar,
1000 equilibration + 4000 production steps, identical seed in every run.

Each column is cumulative on the one before it.

| framework | baseline | Tier A | + `--energy-only` | + `matscipy` |
|---|---|---|---|---|
| Mg-MOF-74 | 328.9 s | 318.8 s | 268.5 s | **36.6 s (9.0x)** |
| ZIF-4 | 147.9 s | 138.9 s | 89.6 s | **36.9 s (4.0x)** |
| ZIF-8 | 172.4 s | 164.5 s | 109.0 s | **39.8 s (4.3x)** |

Mean uptake was **bit-identical across all four variants** in every framework:
every accept/reject decision over 4000 attempted steps matched. Mean interaction
energy agreed to 1e-8 eV, which is this GPU's own run-to-run noise rather than a
behaviour change — see "GPU reproducibility" below. On CPU the same comparison
agreed exactly, to every digit.

The single largest win is the neighbour-list backend, not anything in Tier A.

**What this table does not measure.** The validation harness passes
`restart_interval` from its `--checkpoint-interval`, which was 1000 here, so
*both* columns were already checkpointing periodically and the baseline never
paid the per-accepted-move restart cost that the shipped CLI default of 1 used
to impose. That is why the Tier A column moves so little: its largest component
(A1) is invisible under this harness. A1 is measured separately in the profile
table below, at `--restart-interval 1`, where it costs 2011 us per attempted
step. Read the Tier A column as "the Tier A changes other than the restart
default, and they cost nothing", not as "Tier A is worth 3-6%".

## Measured end to end: Widom insertion

Widom is where the host-side work is not amortised, because most trials are
rejected on geometry and never reach the model. Same hardware, same Goeminne
models, 10,000 trials, seed 20260921, each variant at its own default restart
interval (baseline writes restart state every trial, the new code every 1000).

| framework | valid insertions | baseline | new | speedup |
|---|---|---|---|---|
| Mg-MOF-74 | 34.0% | 33.91 ms/trial | 26.02 ms/trial | **1.30x** |
| ZIF-8 | 22.1% | 18.25 ms/trial | 9.53 ms/trial | **1.92x** |
| ZIF-4 | 4.5% | 10.53 ms/trial | 2.87 ms/trial | **3.68x** |

The speedup tracks the rejection rate, which is the mechanism working as
intended: the fewer trials that reach the model, the larger the share of the run
that is bookkeeping. ZIF-4 rejects 95.5% of insertions and gains 3.7x.

### Widom equivalence

Every trial took the same decision in both variants — identical attempt counts,
identical valid-insertion counts (3404, 446, 2208), identical overlap counts.
The reported observables:

| framework | rel. change in <exp(-BdE)> | change in Q_st |
|---|---|---|
| Mg-MOF-74 | +1.8e-07 | +9e-10 eV |
| ZIF-4 | -2.1e-06 | +5e-08 eV |
| ZIF-8 | -1.2e-06 | +3e-08 eV |

The Boltzmann-factor average is the quantity Henry coefficients are proportional
to, and it is the one that amplifies energy error exponentially. It moved by
parts per million. For scale, k_B T = 0.0235 eV at 273 K, and the largest Q_st
shift here is 5e-08 eV, about 2e-06 of k_B T.

### I/O

The baseline wrote restart state on every trial (`widom.py`, in the trial loop)
and a full copy of the framework into every log record. Per 10,000-trial run:

| framework | restart writes | restart written | log file | total written |
|---|---|---|---|---|
| Mg-MOF-74 | 10000 -> 11 | 34.0 MB -> 0.04 MB | 5.77 MB -> 0.33 MB | 39.8 MB -> 0.38 MB (105x) |
| ZIF-4 | 10000 -> 11 | 150.0 MB -> 0.17 MB | 3.48 MB -> 0.04 MB | 153.5 MB -> 0.22 MB (688x) |
| ZIF-8 | 10000 -> 11 | 152.0 MB -> 0.17 MB | 17.47 MB -> 0.21 MB | 169.5 MB -> 0.39 MB (430x) |

Log records shrank 17.7x (Mg-MOF-74), 81.2x (ZIF-4) and 82.4x (ZIF-8), plus a
single ~15 kB framework sidecar per run. At the paper's 100,000-trial protocol
the baseline writes 0.4–1.7 GB per framework per run; the new code writes 2–4 MB.
Note that the restart *directory* is the same size in both — it is overwritten in
place. What changed is how many times it is written, which is what costs on a
parallel filesystem.

## A caution on reading the breakdown

The `model` component below wraps `atoms.get_potential_energy()`, which includes
neighbour-list construction, graph assembly and host-to-device transfer as well
as the network itself. It is therefore *not* a measure of network cost. That the
`matscipy` backend alone accounts for most of the 9x above shows how much of
that "model" time was neighbour-list work.

## Where the time goes

An attempted Monte Carlo step costs

```
model call  +  overlap pre-screen  +  trial construction  +  logging/restart I/O
```

Aggregate "seconds per step" numbers hide which of these dominates, and the
answer changes a lot with the model and the framework:

* For a slow model (fairchem ODAC25, ~143 ms/step on an A100) the model call is
  everything else by orders of magnitude.
* For a fast model (MACE-MP-0a, ~8 ms/step) the host-side work is a few percent
  — until you apply the model-side options below, after which it is a quarter.
* For **Widom insertion the host side can dominate outright**, because 66–96% of
  trials are rejected geometrically and never reach the model at all (measured:
  66.0% in Mg-MOF-74, 77.9% in ZIF-8, 95.5% in ZIF-4). In ZIF-4 the work removed
  by the changes below was 73% of the baseline run.

Use `--profile` to get the breakdown for your own system rather than guessing:

```bash
mlip-mc --mode gcmc --profile ...
```

`--profile` is instrumented in the GCMC engine only. Passing it in Widom mode
prints a warning and is otherwise ignored; the Widom figures below were measured
by timing whole runs rather than by per-component instrumentation.

It prints per-component call counts, mean microseconds per call, and
microseconds per attempted step. Measured for ZIF-8 on one MI250X GCD, 2500
attempted steps, without `matscipy`:

| component | us/step | share | mean us/call | calls |
|---|---|---|---|---|
| model (incl. neighbour list) | 34000 | 97.1% | 47888 | 1775 |
| overlap pre-screen | 82 | 0.2% | 114 | 1794 |
| event log | 3.7 | 0.0% | 11 | 808 |
| restart, `--restart-interval 1` | **2011** | **5.4%** | **6221** | 808 |
| restart, `--restart-interval 10000` | ~0 | 0.0% | — | 0 |

Two things follow. The model call dominates for these models, so the overlap
optimisation — 11–45x faster in isolation — is worth only ~0.2% here; it matters
once the model call comes down, and it matters in Widom, where most trials never
reach the model. And `_save_restart` costs **6.2 ms per call on Lustre** against
1.46 ms measured on a local SSD, so the per-accepted-move default was 4x worse
on the parallel filesystem than local testing would suggest.

## Options

### `--energy-only`

Monte Carlo never uses forces. Most calculators compute them anyway, via a
second (backward) pass that roughly doubles the cost of a call. This flag skips
it.

Measured with `--profile` on one MI250X GCD, Goeminne NequIP models, ASE
neighbour list, as time inside the calculator call:

| framework | with forces | energy-only | speedup |
|---|---|---|---|
| Mg-MOF-74 | 62.6 ms/step | 51.6 ms/step | 1.21x |
| ZIF-8 | 34.0 ms/step | 22.9 ms/step | 1.49x |

Whole-run GCMC, same runs as the table at the top of this file:

| framework | with forces | energy-only | speedup |
|---|---|---|---|
| Mg-MOF-74 | 318.8 s | 268.5 s | 1.19x |
| ZIF-4 | 138.9 s | 89.6 s | 1.55x |
| ZIF-8 | 164.5 s | 109.0 s | 1.51x |

Note this is well short of the 2x that skipping a backward pass suggests, and
short of what the same flag gives once `matscipy` is in use. The reason is in
the caution above: a large part of the "model" call is neighbour-list and graph
construction, which the flag does not touch. Expect more from it on a model
whose network genuinely dominates, and less on a small one.

Uptake was bit-identical to the with-forces run in every framework, and mean
interaction energy agreed to 1e-8 eV — the same magnitude as this GPU's
run-to-run noise (see "GPU reproducibility" below).

Support is per backend:

* **NequIP** — verified, both for timing and for identical GCMC output.
* **MACE** — `MACECalculator` passes `compute_force` to the model on every call
  and then unconditionally reads `out["forces"]`, so the flag cannot be set from
  outside. Each model's `forward` is wrapped to force it off and to substitute a
  **NaN-filled** forces tensor. Monte Carlo never reads forces; NaN is chosen so
  that any other consumer of such a calculator fails visibly rather than
  trusting silent zeros. Do not reuse an `--energy-only` MACE calculator for
  anything that needs forces.
* **ORB, fairchem, SevenNet** — wrapped to run under `torch.no_grad()`. A
  conservative model derives forces from the energy gradient, so its own
  `calculate` may require autograd; the first such failure is caught, warned
  about once, and the wrapper then passes through with forces enabled. You get a
  warning rather than a crash, but also no speedup — confirm with `--profile`.

### `--neighbor-backend matscipy`

Where a backend lets you choose its neighbour-list implementation (NequIP, via
`NEQUIP_NL`), `matscipy` is substantially faster than the ASE default:

Measured as whole-run GCMC, applied on top of `--energy-only`, same runs as the
table at the top of this file:

| framework | ASE | matscipy | speedup |
|---|---|---|---|
| Mg-MOF-74 | 268.5 s | 36.6 s | **7.34x** |
| ZIF-8 | 109.0 s | 39.8 s | **2.74x** |
| ZIF-4 | 89.6 s | 36.9 s | **2.43x** |

This is the largest single win measured anywhere in this document, and it is a
one-word change. Uptake was bit-identical and energies agreed to 1e-8 eV.

### `--dtype float32`

For backends that expose precision (MACE), float32 is generally substantially
faster on GPU. **This one is not measured here** — the verification runs all used
NequIP, which does not expose the choice — so treat it as a lead to benchmark
rather than a number to quote. What is calculable is the rounding: the worst-case
unit in the last place on a total energy of ~1900 eV is 1.1e-4 eV, i.e. 0.5% of
k_B T.

**The default remains float64**, because switching changes numerical output and
that should be a deliberate choice, not a silent one. Validate one isotherm both
ways before adopting it for production.

### `--restart-interval`

How often restart state is written. The old behaviour was to write on *every
accepted move*, which serialised a ~15.7 kB JSON (including the full
random-number state) plus an XYZ file each time — 2 GB of JSON and 132,000 file
writes per pressure point.

The per-call cost is filesystem-dependent, and the difference is large: **6.2 ms
per call measured on Setonix's Lustre scratch against 1.46 ms on a local SSD**.
At the old default that was 2011 us per attempted GCMC step, 5.4% of a 37 ms
step for these NequIP models and proportionally more for a faster model. Benchmark
this on the filesystem you actually run on; a local-disk measurement understates
it by about 4x.

Defaults are now 10,000 steps (GCMC) and 1,000 trials (Widom). A crash costs at
most that many steps of progress. Restart remains correct: on resume, log
records from after the last saved counter are discarded before continuing, so
uncheckpointed events are never double-counted.

Set `--restart-interval 1` to restore the old per-move behaviour.

## Changes that need no flag

These apply unconditionally and do not alter results.

**Overlap pre-screen.** The geometric overlap test previously looped over every
atom in Python and called ASE's minimum-image distance routine once per
adsorbate atom. The framework is rigid, so `OverlapChecker` replicates it into
the 27 nearest periodic images once and queries a KD-tree, vectorising the
adsorbate-adsorbate part. Measured 11–45x faster with bit-identical results,
pinned by `tests/test_performance_equivalence.py`.

A single shell of images only covers contacts shorter than the cell's narrowest
perpendicular width. That holds with wide margin for every real framework
(checked for ZIF-8, ZIF-4 and Mg-MOF-74), but the constructor tests it and
transparently delegates to `vdw_overlap` when it does not, so a degenerate cell
gives a correct answer rather than a fast wrong one.

**Widom framework handling.** The framework never moves during a Widom run, yet
the old code re-serialised it on every trial: a full XYZ in the restart file and
full coordinates in every binary log record, ~99% of each 7.9 kB record being the
unchanged framework. It is now written once to a sidecar file, and log records
carry only the inserted molecule — 96 bytes instead of 7912. Measured log
reduction 17.7–82.4x and total bytes written down 105–688x; see the Widom I/O
table above.

**Buffered event logs.** Both log writers previously reopened the file for every
event. A single handle now stays open and flushes in blocks, always before the
restart metadata that claims those records.

**Fewer redundant copies.** Accepted moves adopted the trial structure via an
extra full `Atoms.copy()`; the trial object is already freshly constructed, so
it is adopted directly (with its calculator detached).

## GPU reproducibility

Comparisons above report GPU energy differences of order 1e-8 eV, so it is worth
knowing what that number means. It is not attributable to any change here: the
**unmodified code does not reproduce itself** on this hardware.

Control run: baseline code, ZIF-4 at 1 bar, 1000 equilibration + 4000 production
steps, seed 20260915, twice on the same MI250X GCD.

```
uptake   A = 7.1785000000   B = 7.1785000000   difference 0
energy   A = -1.898965504795 B = -1.898965502471 difference 2.3e-09 eV
```

Uptake is exact because every Metropolis comparison is decided by a margin far
larger than 1e-9 eV; the energy is not, because floating-point reduction order on
the device is not fixed between runs. So 1e-8 eV is the noise floor for a
GPU-to-GPU comparison of *anything*, and the correct equivalence test on GPU is
the accept/reject sequence and the uptake, both of which matched everywhere.

For a bit-exact regression test, run on CPU, where the comparisons above agreed
to every digit.

## Pre-existing behaviour worth knowing

Two properties of restart were found while testing the above. Neither is caused
by these changes, and neither is fixed here.

**A resumed GCMC run is not bit-identical to an uninterrupted one.** Restart
positions round-trip through an XYZ file at finite precision, and the
isolated-adsorbate reference energy is evaluated at a *random* position in the
cell each time the engine starts (`gcmc.py`, `run`). For a translation-invariant
potential the latter is harmless; it is worth making deterministic regardless.

**Widom restart does not checkpoint the random-number state**, so a resumed
Widom run draws different insertions from the ones the interrupted run would
have. Widom trials are independent, so the estimator stays valid, but a resumed
run is not reproducible from its seed. GCMC does save the state.

## Log format compatibility

Widom logs now begin with the marker `MLIPMCW2` and store only guest
coordinates, alongside a `log_widom_framework.extxyz` sidecar.
`read_widom_binary_log` detects the marker and reconstructs full structures;
files written by earlier versions are still read by the original code path.
GCMC event logs are unchanged.

## Not done

**Caching the framework's graph across calls.** The framework–framework
neighbour list never changes, but every call rebuilds the whole graph and
re-transfers the full system to the device. Exploiting this requires reaching
inside each backend's data pipeline, which is per-backend work with a real risk
of silently wrong energies, and `--neighbor-backend matscipy` already captures
much of the available neighbour-list win safely. Profile first: if the
neighbour-list component in `--profile` output is still large after switching
backends, it is worth doing.

**Batching trial moves.** Widom insertions are independent and could be
evaluated in batches of hundreds, which on a GPU should be worth far more than
anything above; GCMC could batch across independent chains or pressure points.
Neither is implemented. Note also that `run_gcmc` currently runs one pressure
point per GPU, which leaves a device largely idle for small frameworks.
