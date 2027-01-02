# Working notes for Claude in TreeGeneralizedHarmonic.jl

Read `CODE.md` first — it is the design document and states *why* things
are the way they are.

**Contents**

- [The files, and where new content goes](#the-files-and-where-new-content-goes)
- [What this package is](#what-this-package-is)
- [Commands](#commands)
- [Things that will bite](#things-that-will-bite)
- [Conventions](#conventions)
- [Repository facts](#repository-facts)

## The files, and where new content goes

- **`README.md`** — for users: what the package does, installation, a
  short example, the status, and a pointer to `CODE.md`. No design
  rationale beyond a short paragraph.
- **`CLAUDE.md`** (this file) — for agents, loaded into every session, so
  as short as it can be while complete: what to read first and this map, a
  few lines on what the package is, the commands, the conventions and
  sharp edges (each a short rule pointing at the `CODE.md` section that
  explains why), and the repository facts. This file is only about mechanics.
  No status narrative, file inventory, release history or detailed
  measurements; a rough duration that helps plan a run is fine.
- **`CODE.md`** — the current design and the reasons for it: purpose and
  requirements, the method, the code and its structure, the interfaces and
  their contracts, the tests, current measurements that support a current
  decision, known limitations, and open questions and rough ideas for the
  future. Present tense, without dates or step numbers on decisions; only
  what is not settled is marked, **(open)** or **(proposed)**. The test
  against `HISTORY.md`: would someone changing the code today need this?
  Then it belongs in `CODE.md`, rationale included.
- **`PLAN.md`** — the concrete plan: steps or milestones, each with what it
  delivers and how one knows it is done. A finished step is one line saying
  it is done and where its results went; the step numbers stay, since other
  documents cite them.
- **`HISTORY.md`** — how the package got where it is: who decided what and
  when, alternatives that were tried or rejected and why, measurements of
  code that no longer exists or that later measurements replaced, upstream
  bugs that have since been fixed, and the release history; by topic,
  following `CODE.md`'s sections, with dates. Where a reason lives there,
  `CODE.md` links to it.
- **`SINGULARITY_HANDLING.md`** — topical, the runs behind the black hole's interior — step 5's
  layer, steps 8a–8′, the single holes on the octant; the
  settings they recommend for a single hole are `CODE.md`'s "[Single black
  holes: recommended settings](CODE.md#single-black-holes-recommended-settings)".
- **`notes/`** — `notes/` holds the inherited documents, read-only:
  `GeneralizedHarmonicSecondOrder2` ("GHSO2") is unpublished, so the
  documents this package rests on are copied verbatim
  into `notes/` — read `notes/methods-ghso2.md` for the physics and the
  numbers this package compares itself against, and cite `notes/`, not
  the sibling checkout.

## What this package is

The third downstream application of
[TreeAMR.jl](https://github.com/eschnett/TreeAMR.jl), and the first step
toward a production code: the vacuum Einstein equations in the
generalized harmonic formulation, second order in space and first order
in time, on TreeAMR's octree of uniform blocks. TreeAMR is the mesh and contains no physics;
[TreeWave](https://github.com/eschnett/TreeWave.jl) is the scalar wave
equation and [TreeHydro](../TreeHydro) is Newtonian hydrodynamics; this
package is general relativity. The formulation and the pointwise
algebra come from `GeneralizedHarmonicSecondOrder2` ("GHSO2"). The rest is `CODE.md`'s opening, [Goals](CODE.md#goals) and [Lineage:
what is inherited and what
changes](CODE.md#lineage-what-is-inherited-and-what-changes).

Three rules follow from `CODE.md` and govern every change here:

- **No mesh machinery.** If a change is about trees, ghost cells,
  interpolation or reductions, it belongs upstream in TreeAMR. See `CODE.md`'s [Scope and
  non-goals](CODE.md#scope-and-non-goals) and [Upstream
  prerequisites](CODE.md#upstream-prerequisites).
- **The interior is pointwise and generic, and there is no excision.**
  Do not add an excision mask or a one-sided stencil:
  excision is `CODE.md`'s fallback, priced there and decided by step
  8g's host-side test, not built. See `CODE.md`'s [The
  interior](CODE.md#the-interior-a-pointwise-damping-layer) and
  [Possible extensions](CODE.md#possible-extensions).
- **Inherit GHSO2's algebra, do not re-derive it.** `pointwise.jl` is a
  port of `notes/pointwise-ghso2.jl`; a change to the equations there is
  a change to a validated result and needs the corresponding test
  against `SpacetimeMetrics` automatic differentiation to say so. See `CODE.md`'s
  [Lineage](CODE.md#lineage-what-is-inherited-and-what-changes) and [The
  equations](CODE.md#the-equations).

## Commands

The suite has the three tiers of TreeAMR's
[`TESTING.md`](https://github.com/eschnett/TreeAMR.jl/blob/main/TESTING.md),
chosen by **`TREEGH_TEST_TIER`** (`quick`, the default, `gate`, `full`); its
files, their tiers and their seconds are `test/test_groups.jl`, and the runner
is TreeAMR's shared `TreeTests` (`CODE.md`, "The suite's tiers, and where
each runs"). The local run, before a pull request is opened — the quick tier
on a budget of three cores (`TREE_TEST_CORES`), in three processes and then
the two files that start subprocesses, about five minutes:

```bash
JULIA_NUM_PRECOMPILE_TASKS=3 julia --project=. -e 'using Pkg; Pkg.test()'
```

The same from `test/`'s own environment, which is how one file runs alone
after the helpers (`test/helpers/`), and how a tier or a split is chosen:
`--plain` is one process without the files that spawn, `--subprocesses` those
files alone, `--shard=k/n` the `k`-th of `n` shares of the plain files, and
`TREE_TEST_VERBOSE=1` prints every testset's time:

```bash
julia --project=test test/runtests.jl constraints_tests
```

```bash
TREEGH_TEST_TIER=gate julia --project=test test/runtests.jl
```

The clean-checkout check, which is what the `[sources]` pins exist for: a
tree with no `Manifest.toml` resolves the five pinned packages from
GitHub and TreeAMR, TreeMultiPatch and HDF5 (with its binary library) from
the General registry, and passes. It is a real check —
every source is public, so it works anonymously, which is what CI does:

```bash
d=$(mktemp -d) && git archive HEAD | tar -x -C "$d" && \
  julia --project="$d" -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

It runs from a git worktree as happily as from the checkout, which is how
the per-step agents work; the `[sources]` pins mean every worktree
resolves the same branches.

**The gate** is the gate tier on one 192-core Alliance node, three runs side
by side (`jobs/gate.toml`: bounds-checked at one thread, four threads, and
the MPI test under the site's MPI), on a pull request's head commit before it
is merged. `ci/gate.sh` is TreeAMR's script: `submit` snapshots the commit and
submits, `collect --post <sha>` sets the commit's status `gate`. Submitting is
a cluster test job; posting is public — ask Erik each time, as for a push.
There is no `jobs/gate-gpu.toml`, since the suite has no device test:

```bash
ci/gate.sh submit --site trillium --gpu-site symmetry
```

```bash
ci/gate.sh collect --site trillium --gpu-site symmetry --post <sha>
```

**The full run** is `jobs/full.toml`, the full tier bounds-checked and at four
threads on one node (Symmetry or Trillium), before a milestone's pull request
is merged or a release that breaks the API (its header has the commands).

**SimLaunch job specs** are in `jobs/`: the gate and the full run, the MPI
port on four H200s, step H4's pair and others. `simlaunch` (installed from
`~/src/jl/SimLaunch`, whose `CONVERTING.md` and `SPEC.md` are the reference)
copies a snapshot of the project to a site, prepares its environments there,
writes the batch script and its SimWatch files, and submits. Give every study
a note, `--dry-run` a spec before submitting it, and read `simlaunch list`
when the results are in.

`jobs/mpi-*.toml` name `mpi = "hpcx"` as their scripts did, which a SimLaunch
environment cannot yet point `OpenMPI_jll` at (`jobs/mpi-gpu.toml`'s header).
`jobs/h4-pair.toml` takes its rows one node at a time with `--run`, and its
start, the `t = 0` checkpoint from XCTS data, is copied into the run's `ck/`
by hand (its header). Problems with SimLaunch are reported as files in
`~/.local/share/simlaunch/reports/` (`CONVERTING.md`, "Reporting a problem").

**The subprocesses** count against the core budget, and the two files that
start them are `spawns = true` in `test/test_groups.jl`: the suite runs them in
a process of their own, beside the groups where the budget is at least twice
`SPAWNING_CORES` and after them where it is not (on three cores, after).
`threading_tests.jl` starts the thread workload at a second thread count (two
to four, by the budget). `mpi_tests.jl` starts the MPI workload under
`MPI.mpiexec()`: in the quick tier at two ranks, the gauge wave and the noise
at one and two ranks; in the gate tier at three, every case but the pair at
every rank count, and the pair too in the full tier. In the gate it runs once,
in `jobs/gate.toml`'s `mpi` run; the other two runs pass `TREEGH_TEST_MPI=0`.
It is skipped where the budget is under three cores, and `TREEGH_TEST_MPI=1`
or `0` decides it by hand (`0` where the memory cannot hold three ranks
beside the suite). The workload from an environment that has
MPI and the package writes `OUTDIR/n0.txt` … `n3.txt`, the serial run and the
three rank counts; a second argument `quick` or `gate` runs that tier's cases
(with `quick`, `n0.txt` … `n2.txt` at two ranks):

```bash
mpiexec -n 3 julia --threads=1 --project=<env> test/mpi_workload.jl OUTDIR gate
```

Where a step goes over MPI, rank by rank — the scatter, the fill and each of
its stages' local groups, packs and unpacks, the kernel, a right-hand side, an
RK4 step, and each rank's load (`CODE.md`, "Running
distributed"). On the CPU from the MPI environment, on H200s through
`bench/symmetry_mpi_breakdown.sh`:

```bash
mpiexec -n 2 julia --threads=1 --project=<env> bench/mpi_breakdown.jl mpi=true L=16 N=16 radii=8,4,2 reps=2
```

The thread workload runs on its own, which is how a digest mismatch is
bisected — `test/threading_tests.jl` starts exactly this in a subprocess:

```bash
julia --project=. -t 4 test/thread_workload.jl
```

The black-hole runs that are too long for the suite — the default margin
`m = 8` at `q = 4`, the `t = 50 M` run of all three interior variants,
the two harmonic charts, and the indicator's calibration and
its adaptive run — are a **script**, run by hand, with its numbers
recorded under "Measured results" — the indicator's and
the horizon's in `CODE.md`, the interior's in `SINGULARITY_HANDLING.md`. It takes
an optional list of sections (`order`, `long`, `charts`, `indicator`,
`horizon`, `bounds`; and `leakage`, `calibration` and `tracked`, which are
not in the default list). An option `key=value` whose key is a section's name selects
that section's subset and so names the section — `bounds=damped6` runs
the one row and nothing by default:

```bash
julia --project=. --threads=4 test/hole_runs.jl
julia --project=. --threads=4 test/hole_runs.jl indicator
julia --project=. --threads=4 test/hole_runs.jl horizon
julia --project=. --threads=4 test/hole_runs.jl bounds=cost,damped6,pasted8
```

The `horizon` section is Kerr's `A`, `M_irr`, `J` and
`M_ch` from sampled data in both charts and at `a = 9/10`, plus the
horizon rows of a `t = 10 M` run; its two spinning-hole meshes are about a
thousand blocks each, which is why they are here and not in the suite. It
takes about eight minutes at four threads.

The `leakage` section is eighty-eight `2 M` evolutions
on a 512-block mesh — a ripple inside the horizon against the same run
without it — and is **not** run by default: it is run as **one Symmetry
job**, `julia --project=. --threads=64 test/hole_runs.jl leakage` on a
64-core node, where it fans its groups out into sixteen subprocesses
(45m47 on one `amddebugq` node, inside that queue's hour with a quarter to
spare — a longer `t_end` or a third order would not fit). The
`symmetry-hpc` skill has the cluster mechanics, as for the suite below. A
subset of it runs locally through `key=value` options, one group after the
other:

```bash
julia --project=. --threads=4 test/hole_runs.jl leakage q=2 d=4 eps=0,1/2 lambda=2 t_end=1/4
```

Its predictions are a script of their own, a minute at one thread:

```bash
julia --project=. test/dispersion.jl
```

The `bounds` section has three rows, selectable as
`bounds=<row>,…` so that they split across batch jobs: `cost` (the stage
limiter against a right-hand side, seconds), and `damped6` and `pasted8` —
step 5's two failing runs, each three times (no projection, the proposed
gate, the widest gate), with radial bins of the state's validity and a
step-by-step replay of the fatal chunk. Those two took 14 and 26
minutes on one Symmetry node; `TREEGH_BOUNDS_TEND` shortens them for a
smoke test and `TREEGH_BOUNDS_AUTOPSY=1` forces the replay.

The `calibration` section is step 8c's experiments on
the step-5 fixture — the E3 sweep to `3/20 M`, the `n_L × ρ_max` scan with
an inexact target, the `ε_KO(r)` profile, the E1 and E2 targets, E0's hard
step on 8a's uniform mesh, the controls, and the survivors to `50 M` — in
groups, `calibration=<group>+<group>` (`+` or `,`): `sweep`, `scan`,
`profile`, `targets`, `controls`, `e0`, `e0p`, `exact`, and `long1` …
`long8` for the lists of `50 M` runs written into the script. With sixteen
or more threads it fans its runs out to subprocess workers (four threads a
screen, eight a `50 M` run, sixteen an E0 pair), whose logs carry one row
per chunk; each group was one `amddebugq` job — a screen group about 20
minutes, a `50 M` group of eight about 30 (`symmetry-run.sh …
"hole:calibration=long3"`). A single run, shortened, is how it is
validated locally:

```bash
julia --project=. --threads=4 test/hole_runs.jl calibration runs=e3-n8-r4-c t_end=1/2
```

The `tracked` section is not in the default list either:
the suite's tracked hole against step 5's sphere with the same layer, to
`5 M` by default or to `tracked=<t_end>`, four minutes at four threads:

```bash
julia --project=. --threads=4 test/hole_runs.jl tracked
julia --project=. --threads=4 test/hole_runs.jl tracked=1/2
```

The `generic` section is the measurement matrix and is
not in the default list: groups `ks0` (Kerr-Schild `a = 0` to `50 M`, seven
rows), `ks9` (Kerr-Schild `a = 9/10` to `20 M` on 1632 blocks), `harm`
(harmonic `a = 0`, and `a = 7/10` at `5/128`), `h7` (G5's chart at `5/256`,
a node on its own), `boost` (a boosted hole crossing a fixed fine region,
the rates, the coasting track) and `probe` (harmonic `a = 9/10`, host-side,
three minutes at four threads). A row alone is `generic=<label>`;
`t_end=<t>` shortens every row, `budget=<s>` stops them at a deadline and
records how far they got, and `tag=<name>` names the workers' directory.
With sixteen or more threads each row is a subprocess worker with one BLAS
thread (seven OpenBLAS pools spinning put a node at twice its cores). The
long groups ran on `amdq` (`ks0` about two hours, `ks9` about 2.3) and the
rest in `amddebugq` hours with `budget=3300`. They ran through a
scratch copy of `.claude/orchestration/symmetry-run.sh` with three changes
the orchestration's own script does not have: `PART` and `TLIM` for the
partition and the limit, `~` for a space in a job
(`'hole:generic=boost~budget=3300~tag=boost2'`), and **no precompile on the
login node** — its Cascade Lake image made two jobs starting together on
EPYC nodes race to rebuild the package and fail ("Unable to find compatible
target in cached code image"):

```bash
julia --project=. --threads=4 test/hole_runs.jl generic=ks0-fitted t_end=1/2
julia --project=. --threads=4 test/hole_runs.jl generic=probe
```

**Inconsistent:** the paragraph above says the orchestration's own
`.claude/orchestration/symmetry-run.sh` lacks `PART` and `TLIM`, `~` for a
space and the skipped precompile on the login node; `PLAN.md`, "Step 8 —
A hole that moves (G5)", "Symmetry mechanics", says that script now takes
them.

The `fitted` section is not in the default list either:
three rows, `fitted=fixture` (the suite's tracked hole to `1 M` under four
choices of initial data against `:damped`, two minutes at four threads),
`fitted=boosted` (a moving seed on 848 blocks, `:fitted` and `:damped`,
ninety seconds) and `fitted=harmonic` (harmonic Kerr at `a = 9/10` on 2472
blocks at `h = 5/256` — the initial data, one right-hand side, and the run,
which ends in its first chunk; three minutes and about 3 GB):

```bash
julia --project=. --threads=4 test/hole_runs.jl fitted=fixture,boosted,harmonic
```

The `moving` section is G5's runs and is not in the default
list: groups `g5` (G5's chart crossing a box of `5 M` from `x = 2` to
`x = −1.9` in `13 M`, adaptive, and the same hole at rest — two workers on
one `amdq` node, about seven hours), `g5u` (the crossing in a box of
`5/2 M` against a uniform mesh at `5/256`, 256³ points, about 90 GB and five
hours), `conv` (the frozen hierarchy, `N = 8, 12, 16`, on G5's chart and on
the boosted `a = 0` hole with the analytic sphere; the `N = 16` G5 row is
about four hours at 36 threads), `ctl` (the boosted `a = 0` hole across the
box: `:fitted`, `:damped` at `20/M`, `:frozen`, and the adaptive-against-
uniform pair at `5/128`) and the screens `g5v` … `g5z` (the moving layer's
parameters to `M/2`, one `amddebugq` hour each). `moving=mesh` runs only the
initial-data cycle of every adaptive row and prints its mesh (three minutes
at four threads); `moving=<label>` one row; `t_end`, `budget`, `tag` and
`threads` as in `generic`. Each worker prints one line per chunk: the masked
error, the error outside a fixed sphere enclosing the horizon (what the
convergence rows compare, since the masked region moves with the offset
surface), the shell's `C_a`, the layer's error off the truth by depth and by
side (trailing or leading), the finder's numbers and the horizon's extent
along the boost against the contraction. Stagger job starts, and do not
rsync the worktree while a job's workers are starting:

```bash
julia --project=. --threads=4 test/hole_runs.jl moving=mesh
julia --project=. --threads=4 test/hole_runs.jl moving=ctl-a0-fitted t_end=1/2
```

The `moving` section also has the groups `l0` (the trailing-side levers on the boosted
`a = 0` hole in the `5/2 M` box to `M/2`, ten rows of about four minutes at
four threads here — run them three at a time), `l7` (the same on G5's chart,
one `amddebugq` hour) and `g5t` (G5's crossing with `trail_ramp = 9/10`,
eleven hours alone on an `amdq` node). **Give every long Symmetry study a
remote directory of its own** (`symmetry-run.sh <worktree> <unique name>`):
the package image of a project path is one cache slot, and rsyncing changed
sources into a directory whose jobs are running, then precompiling, rewrites
the `.so` they have mapped (`SINGULARITY_HANDLING.md`, "The moving hole
(step 8)").

**A long row is a chain of jobs**: `checkpoint=<dir>`
makes every `generic` or `moving` row checkpoint each chunk to
`<dir>/<label>.it….h5` and continue from the newest file there, and
`walltime=<s>` stops it with a checkpoint before that many seconds of its
`evolve!` (leave the job's startup and compilation as margin below the
queue's limit). The same command resubmitted continues the row; a row that
is finished refuses to restart ("nothing left to run"). Give each study its
own `<dir>`, as its own remote directory:

```bash
julia --project=. --threads=4 test/hole_runs.jl moving=l0-trail-9 t_end=1/2 checkpoint=out/ck walltime=3000
```

The step benchmark is `bench/stepping.jl`, driven by
environment variables its header lists; on Symmetry it ran pinned
(`JULIA_EXCLUSIVE=1`, `srun --cpu-bind=none`, the fastest of the four
placements) in a scratch copy with `OrdinaryDiffEqLowOrderRK` and
`SciMLBase` added for its comparison rows, and on an H200 in a copy with
`CUDA` added — never in the package's own environment:

```bash
BENCH_MODE=step BENCH_CASE=wave,hole julia --project=. -t 4 bench/stepping.jl
```

The GPU right-hand-side prototypes are `bench/rhs_lab.jl`:
`key=value` options, one mode per round of `CODE.md`'s "The right-hand side on an
H200", listed in its header. Like `bench/stepping.jl` on a device, it runs from a
copy with `CUDA` added — on Symmetry `rhs-gpu-lab`, one H200 a job in `h200debugq`.
`bench/rhs_lab_source.jl` is the lean source it measures. `bench/rhs_lab_cpu.jl`
checks and times that source on the CPU in the package's own environment, and
`bench/sass_stats.jl` counts the instructions of a SASS dump it writes:

```bash
julia --project=. bench/rhs_lab.jl mode=round9 N=32 roots=8
```

```bash
julia --project=. bench/rhs_lab_cpu.jl
```

The ball's right-hand side, block kind by block kind, is `bench/ball_rhs_lab.jl`
(`CODE.md`, "The ball's right-hand side on an H100"), with a variant of the kernel for
each cause in `bench/ball_rhs_variants.jl`. On a device it runs from a copy with `CUDA`
added, on a GPU of its own; the first line is the CPU's check, three minutes, most of it
compilation:

```bash
julia --project=. -t 4 bench/ball_rhs_lab.jl N=8 roots=8,4,2 margin=2 n_L=3
```

```bash
julia --project=. bench/ball_rhs_lab.jl backend=cuda N=24 extra=bench/ball_rhs_variants.jl
```

The CPU right-hand-side lab is `bench/rhs_cpu_lab.jl`, the
measurements of `CODE.md`'s "The right-hand side on a CPU": where `gh_rhs!` goes,
the kernel at each SIMD width (`simd_width`), checked against the scalar one, the
stencils without their zero weights (`LAB_ZW=1`), the native code, the head's pieces
and a profile of the ghost fill — modes and variables in its header; `LAB_CASE=hole`
for the hole fixture. It runs in the package's own environment, pinned on Symmetry as
`bench/stepping.jl` is; `BENCH_SIMD=1` gives `bench/stepping.jl` the scalar kernel:

```bash
LAB_MODE=breakdown,simd julia --project=. -t 4 bench/rhs_cpu_lab.jl
```

**On Symmetry** (step 9 writes the batch job for
real): the suite and the long studies run there as one SLURM job each on a
64-core EPYC node, which is what makes them parallel — a node *core* is
about **twice as slow** as the development machine's, so the cluster buys
throughput and not wall clock (`CODE.md`, "Measured results"). One quirk that
will bite a batch script: **do not export `JULIA_EXCLUSIVE=1` for the
one-thread suite.** A one-thread parent then pins itself to a single CPU,
and `test/threading_tests.jl`'s four-thread subprocess inherits the
affinity mask and aborts with `Too many threads requested for
JULIA_EXCLUSIVE option` — the environment, not the code. Two more: **the full tier does not fit `amddebugq`'s or `h200debugq`'s hour**
on these nodes (`CODE.md`, "The suite's tiers, and where each runs"), which is why `jobs/full.toml` asks for two;
and **`mpi_tests.jl` inside a SLURM job needs `HYDRA_LAUNCHER=fork`**
(with `MPIR_CVAR_CH4_SHM_POSIX_RELEASE_GATHER_ENABLE=0`): MPICH's `mpiexec`
otherwise starts its ranks with `srun`, which waits for a step the suite
already holds ("Requested nodes are busy") until the workload's 3600 s
timeout. The `symmetry-hpc`
skill has the rest of the cluster's mechanics.

**SimWatch in a batch job**: `bench/simwatch.sh` is a verbatim
copy of SimWatch 1.3.0's `writers/simwatch.sh` (`simwatch_queued` after
`sbatch`, `simwatch_mark DIR failed "…"` on a non-zero exit; neither changed
since SimWatch 1.0.0). A new sbatch script sources the copy inside its own
rsynced directory, `. "$R/bench/simwatch.sh"` with `R` that directory — not
`spin-a06/out/simwatch.sh` or `ks-study2/out/simwatch.sh`, the older copies
the running studies' scripts name and source again at their exit, which stay
as they are.

Step B6's runs are `test/extraction_runs.jl`, one run per call (options in its header):
the Teukolsky wave on the ball's octant with worldtubes at two radii, then
GravitationalWaveExtraction's waveform at scri⁺ from each, against the analytic strain. `N = 8` is four
minutes at four threads, `N = 16` seventeen; the second line prints several runs' table with the orders. The
whole ball's rows and the finer one are `jobs/b6-extraction.toml`:

```bash
julia --project=test --threads=4 test/extraction_runs.jl N=8 out=out/b6/n8
julia --project=test test/extraction_runs.jl study=out/b6/n8,out/b6/n12,out/b6/n16
```

Step B5's runs on the cube and the shells are `test/ball_runs.jl`, one run
per call (options in its header: `case=teukolsky|noise`, the ball's `Lc`, `Rm`,
`R1`, `roots` and `grading=Rg,β`, `N`, `frozen`, `t_end`, `chunk`, `out=`), with
CSV and SimWatch; `bench/symmetry_graded_ball.sh` runs it graded and ungraded at
three resolutions on one Symmetry node. A unit of time at `N = 8` is about two minutes here, most of it the
interpolated ghost fill, so the acceptance rows are `jobs/b5-ball.toml` on one
Symmetry node:

```bash
julia --project=. --threads=4 test/ball_runs.jl case=teukolsky N=8 t_end=1 out=out/b5
```

Both `test/ball_runs.jl` and `test/ball_pair_runs.jl` (a pair on the ball, whole
or reduced) take `backend=cuda` from an environment with CUDA added, and the
pair script `mpi=true` too; `jobs/ball-gpu.toml` runs them on Symmetry's H200s
against the node's CPU.

Regridding and checkpoints on the ball are `test/ball_regrid_runs.jl`
(`case=wave|hole`, options in its header): one adaptive run, then the same run
as a chain of one-chunk restarts, which must be it bit for bit (non-zero exit
otherwise). The hole rows are `jobs/ball-regrid.toml` on one Symmetry node:

```bash
julia --project=. --threads=4 test/ball_regrid_runs.jl case=hole N=8 t_end=1/2
```

A tracked hole in the cube is `test/ball_tracked_runs.jl` (`variant=fitted|damped`,
or `sphere` for the tracked `:damped` layer's untracked control; `chain=1` adds
the restart chain; options in its header). Margin 6 is the least the finder's
footprint allows, so a unit hole needs `N ≥ 12` there (`CODE.md`, "A hole in
the cube"); a row is 10–25 minutes on a Symmetry node, so the rows are
`jobs/ball-tracked.toml`, and `test/ball_tracked_compare.jl` compares two rows'
saved states:

```bash
julia --project=. --threads=16 test/ball_tracked_runs.jl variant=fitted N=12 margin=6 depth=8 t_end=1/2 chunk=1/8
```

The same script runs the gauge sources on the ball: `chart=ks` is Kerr-Schild
at `M = 1/2` (horizon at `r = 1`, as the harmonic hole's) with its source,
`source=algebraic|sampled`, and `gauge=dh` rolls the damped harmonic gauge on
(`sigma_g`, `t0`, `sigma_r`) from that source or from zero on the harmonic hole.
It prints every row as it goes, with the fastest speed. The rows are
`jobs/ball-gauge.toml`, whose `brick-*` rows are `test/octant_runs.jl`'s
controls on a brick at the same `h` — where `gauge=dh` on `case=harmonic` also
rolls on from zero. A roll-on grows the fastest speed, so it runs in chunks of
`M/16` (`CODE.md`, "A gauge source on the ball"). The grown horizon must stay
well inside the cube's face, or the ball departs from the brick: `Lc`, `Rm`,
`R1` and `roots` set the ball (default `2, 4, 6` and `8,1,1`), and the roll-on
at `σ_g = 10` to `10 M` on the cube out to `3` is four and a half hours on a
Nibi node at 32 threads:

```bash
julia --project=. --threads=32 test/ball_tracked_runs.jl chart=harmonic gauge=dh sigma_g=10 variant=fitted Lc=3 Rm=6 R1=8 roots=12,1,1 N=12 margin=6 depth=8 t_end=10 chunk=1/16
```

The star-damping study is `test/star_runs.jl`. Each call is one Plummer star
with its matter held fixed, run to `500 M` at a given `γ0 M` and `γ2`; the
options are listed in its header. A run continues from `out/ck.jls` and refuses
to start again once it is done. `test/star_study.jl` prints the tables; it needs
no package. On Symmetry, `bench/symmetry_star_damping.sh` runs the lists in
`bench/star_damping/` several to a node (about 1.5 h a run at `R/M = 10`). That
is `CODE.md`, "Gauge and constraint damping":

```bash
julia --project=. --threads=4 test/star_runs.jl M=1/10 gamma0M=1 t_end=20 out=out/star
julia test/star_study.jl dir=.claude/data/star-damping
```

The octant runs are `test/octant_runs.jl`, one run per
call, `key=value` options listed in its header — the case (`case=minkowski`,
`ks` or `harmonic`, `interior=damped|fitted`, margins, `fit_cont`;
`octant=reflecting|rotating` and the spin `a=`, which needs `rotating`), the mesh (`L`, `N`,
`roots`, `radii`), the run (`t_end`, `cfl`, `chunk`), noise, `backend=cuda`,
`out=<dir>` (CSV, `records.csv`, `simwatch.toml` — with
sparklines of the constraints, the error and the horizon, and thumbnails in
`out/plots/` drawn by `test/simwatch_plots.jl`, plain Julia:
SVG on a transparent background with `currentColor` axes, which SimWatch 1.3.0
shows as it is or flips for a dark terminal by its user's `image_theme`; `group=` names the SimWatch group) and
`checkpoint=<dir>`.
On Symmetry they ran one H200 each from a copy with `CUDA` added to its
`Project.toml` (`ks-octant`, `ks-study2`); `cfl = 1/2` is as accurate as
`1/4` there and half the cost:

```bash
julia --project=. --threads=4 test/octant_runs.jl case=ks interior=fitted L=8 N=16 roots=2 radii=4,2 t_end=1 chunk=1/2 cfl=1/2 amplitude=0 out=out/smoke
julia test/octant_study.jl out/study t_from=8 series=dA64,dA96,dA128:16,24,32
julia --project=. --threads=4 test/octant_runs.jl case=ks octant=rotating a=1/2 L=8 N=16 roots=1 radii=4,2,1 r_0=3/4 r_1=5/4 t_end=1/2 chunk=1/4 out=out/spin
```

`case=harmonic` is Kerr in harmonic coordinates at rest on an octant, with
no gauge source (step H1). Its defaults are the harmonic chart's radii, half
Kerr-Schild's: the layer `r_0 = 2/5`, `r_1 = 3/4` and the shells
`1, 5/4, 2, 4, 7`. Step H1's
rows ran on `L = 64`, cubes `32, 16, 8, 4`, one H200 each (`harm-h1`); the
line below is its `:fitted` row at `1/48`, two minutes a `M`:

```bash
julia --project=. --threads=4 test/octant_runs.jl case=harmonic L=8 N=32 roots=1 radii=4,4,2 t_end=1 chunk=1/4 cfl=1/2 amplitude=0 out=out/harm
julia --project=. test/octant_runs.jl backend=cuda case=harmonic L=64 roots=2 radii=32,16,8,4 N=96 interior=fitted fit_cont=2 lmax_fit=8 margin=16 n_L=20 t_end=24 chunk=1 cfl=1/2 amplitude=0 group=h1 out=out/hf48 checkpoint=out/hf48/ck checkpoint_every=4 walltime=40000
```

The harmonic hole moves too, on the quadrant (`octant=quadrant v= x0=
path=`), with no source (step H2), and **`mesh=follow`** gives a moving hole
the indicator's mesh regridded every chunk, with the floor on the tracked
horizon out to `floor_margin` (no `path`). Step H2's rows ran in `harm-h2`;
the first line is a local smoke run of the following mesh, the second the
`:fitted` row at `1/48` on two H200s of one node over MPI (from the HPC-X
environment `bench/symmetry_mpi_gpu_env.sh` builds, through `MPI.mpiexec()`
with `--bind-to none -n 2`; about `160 s/M`), and the third prints
`SINGULARITY_HANDLING.md`'s "A moving harmonic hole" from
`.claude/data/harm-h2` and step H1's `.claude/data/harm-h1`, with no package:

```bash
julia --project=. --threads=4 test/octant_runs.jl case=harmonic octant=quadrant v=1/5 x0=-1 L=8 N=24 roots=1 radii=4,3,2 margin=4 mesh=follow floor_margin=1 t_end=1/2 chunk=1/4 cfl=1/2 amplitude=0 out=out/hquad
mpiexec --bind-to none -n 2 julia --threads=8 --project=<hpcx-env> test/octant_runs.jl backend=cuda mpi=true deviceaware=false case=harmonic octant=quadrant L=64 roots=4 radii=32,16,8,4 N=48 interior=fitted fit_cont=2 lmax_fit=8 margin=16 n_L=20 v=1/5 x0=-4 mesh=follow floor_margin=3 t_end=40 chunk=1 cfl=1/2 amplitude=0 group=h2 out=out/qf48f checkpoint=out/qf48f/ck checkpoint_every=4 walltime=40000
julia test/harmonic_moving_study.jl
```

The spinning harmonic hole (step H3) is `case=harmonic a=` on the rotating
octant at rest, on the rotating quadrant along its spin and on the bitant
across it, cubes `32, 16, 8, 4, 2` about the hole. Step H3's rows ran in
`harm-h3`; the first line is the `:damped` row across the spin at `1/96`
(four H200s over MPI, about `530 s/M`), and the second prints
`SINGULARITY_HANDLING.md`'s "A spinning harmonic hole" from
`.claude/data/harm-h3`, with no package:

```bash
mpiexec --bind-to none -n 4 julia --threads=8 --project=<hpcx-env> test/octant_runs.jl backend=cuda mpi=true deviceaware=false case=harmonic L=64 radii=32,16,8,4,2 octant=bitant roots=2 x0=-2 path=4 a=1/2 N=96 r_0=3/5 r_1=3/4 margin=4 v=1/5 t_end=20 chunk=1 cfl=1/2 amplitude=0 group=h3 out=out/b5d96 checkpoint=out/b5d96/ck checkpoint_every=4 walltime=40000
julia test/harmonic_spin_study.jl
```

**On Frontier** (OLCF, MI250X): only device runs make sense there — a job
gets a whole node, eight GCDs — and Erik carries SimLaunch's bundles over its
relay with Globus and runs `relay submit` on a login node, so `prepare` and
`submit` only write bundles into `~/frontier-relay/to-frontier/`. Every script
that takes `backend=` takes `amdgpu` (`bench/script_backend.jl`;
`BENCH_BACKEND=amdgpu` for `bench/stepping.jl`). `jobs/frontier-gpu.toml` is
the device rows on one GCD each, side by side; `jobs/frontier-mpi.toml` the
octant hole and the ball pair over Cray MPICH, compared with the serial run by
its last octant run; `jobs/frontier-mpi-bench.toml` the step's cost
over ranks and `jobs/frontier-mpi-breakdown.toml` where it goes; `jobs/frontier-infra.toml` and
`jobs/frontier-infra-alone.toml` the kernel's workgroup and block size, a
node's other GCDs busy or idle, and a step's host threads;
`jobs/frontier-holes.toml` the kernel's workgroup on the hole cases
(`bench/rhs_amdgpu_probe.jl`, `case=`). A workgroup measured on the wave says nothing
of a hole, and one measured before a change of the kernel nothing of the kernel after it. Run a script on the CPU before bundling it: a job waits for days. `[after]` does
not run through the relay. The specs pin
`julia = "1.13"`, which needs juliaup's `1.13` channel on Frontier (`juliaup add
1.13`): `release` alone is refused even while it is 1.13. Check a spec
with `--dry-run`, and give `--queue batch` when more than one job is queued
(the `debug` QOS takes one job a user):

```bash
simlaunch submit <study> jobs/frontier-gpu.toml --site frontier --dry-run
```

**On LUMI** (the `lumi-hpc` skill has the cluster): Frontier's GPU nodes, reached
with ssh, so SimLaunch prepares and submits there directly. CPU jobs are refused
while the project's CPU hours are spent. `jobs/lumi-gpu.toml`,
`jobs/lumi-mpi.toml`, `jobs/lumi-mpi-bench.toml` and
`jobs/lumi-mpi-breakdown.toml` are the Frontier specs of the same names, in `dev-g`,
which takes one job at a time: submit the next when the last has ended. The three
MPI specs need TreeAMR's branch `eschnett-claude/static-workgroup` until a release
has it (`jobs/lumi-mpi.toml`'s header). `jobs/lumi-holes-ab.toml` compares the hole
kernels of two versions of the package (`--variant`), `jobs/lumi-workgroup.toml` and
`jobs/lumi-split-hole.toml` time AMD's defaults. Ten minutes to three quarters of
an hour each (`CODE.md`, "The right-hand side on an MI250X" and "Running distributed"):

```bash
simlaunch submit <study> jobs/lumi-gpu.toml --site lumi --dry-run
```

**On Nibi** (the `nibi-hpc` skill has the cluster): step H3's `v = 3/10` pair
ran on eight H100s of one node from an environment with Symmetry's HPC-X
environment's `Project.toml` and `Manifest.toml` and
`MPIPreferences.use_system_binary(; extra_paths = [<openmpi>/lib])` against the
system's Open MPI 5.0.10, with `OpenMPI_jll`'s library paths pointed there as
on Symmetry. Use the Alliance's Julia, not juliaup's, which cannot load that
library, and launch with `srun`:

```bash
module load StdEnv/2026 julia/1.13.0
srun --mpi=pmix --cpu-bind=none $EBROOTJULIA/bin/julia --project=<ompi-env> --threads=12 test/octant_runs.jl backend=cuda mpi=true deviceaware=false …
```

The same script runs a hole moving along `x` on the quadrant
(`octant=quadrant v= x0= path=`; `variant=` and `trail_ramp=` for a tracked
layer, `rho=` for the rate), and `test/boosted_study.jl` reads a directory of
such runs (`dir=`, default `.claude/data/boosted-ks`, one subdirectory per
batch) and prints the Markdown tables of `SINGULARITY_HANDLING.md`'s "The
boosted Kerr-Schild hole at binary speed" — moving against resting, the
orders, trailing against leading, the horizon, the layer residual. The first
line is a local smoke run; the second is the production `:damped` row at
`1/32` (on Symmetry, from a copy with `CUDA` added, one H200, about
`2.7 h`):

```bash
julia --project=. --threads=4 test/octant_runs.jl case=ks octant=quadrant v=1/5 x0=-1 L=8 N=16 roots=1 radii=4,3,2 r_0=5/8 r_1=23/16 t_end=1 chunk=1/2 cfl=1/2 amplitude=0 out=out/quad
julia --project=. test/octant_runs.jl backend=cuda case=ks octant=quadrant L=64 roots=4 radii=32,16,8,4 N=32 t_end=40 chunk=1/2 cfl=1/2 amplitude=0 r_0=5/8 r_1=23/16 v=1/5 x0=-4 path=8 out=out/bk32 checkpoint=out/bk32/ck walltime=40000
julia --project=. test/boosted_study.jl times=1,4,8,16,24,32,40
```

The production row is the default `4/M` (the moving layer's
target rate; `rho=8` is not needed), and `baseline=<dir>` compares each
moving row of `dir` with the same kind's row in another data directory — how
the rate was measured against the runs without it (`.claude/data/boosted-ks-rate`
holds the new batch `ks3/` and links to the resting controls in `rest/`):

```bash
julia --project=. test/boosted_study.jl dir=.claude/data/boosted-ks-rate baseline=.claude/data/boosted-ks rate=4,8
```

`octant=rotating_quadrant` (with `a=`) moves a spinning hole
along its spin, `z`, on the root brick `(r, r, 2r)` and a capsule along `z`;
`x0` and `path` are along `z` there. The production `:damped` row at `1/32`
(job 580105 in `boosted-ks-4`, about `2.8 h` on one H200), and `prefix=s`,
which reads the spinning family's rows (`sk<N>`, `sk<N>s`, `sf<N>`, `sf<N>s`;
`a=` sets the expected horizon, default `1/2`) and prints
`SINGULARITY_HANDLING.md`'s "A spinning hole along its axis" from
`.claude/data/boosted-ks/ks4` (the shell `r1.93185` is the equatorial horizon
radius `√(r₊² + a²)`):

```bash
julia --project=. test/octant_runs.jl backend=cuda case=ks octant=rotating_quadrant a=1/2 L=64 roots=4 radii=32,16,8,4 N=32 t_end=40 chunk=1/2 cfl=1/2 amplitude=0 r_0=3/4 r_1=23/16 v=1/5 x0=-4 path=8 out=out/sk32 checkpoint=out/sk32/ck walltime=40000
julia --project=. test/boosted_study.jl prefix=s shells=r1.93185,r3,r5 times=1,4,8,16,24,32,40
```

A production run takes **`chunk=1 split=0`**: the analysis
row every `M` and no trailing/leading split, which is `2.5×` cheaper than
`chunk=1/2` with the split (`CODE.md`, "The analysis cadence on an H200";
`finder=0` turns the finder off, which saves under a second a find). The
aligned campaign's rows are one such command each. The line below is its
`a = 9/10`, `v = 1/2`, `1/96` row (job 580900 in `boosted-ks-7`, `3.5 h` on
one H200). `test/aligned_study.jl` reads the campaign's data
(`dir=`, default `.claude/data/aligned`, one subdirectory per batch; a batch
named `*obsolete*` is skipped unless `batches=` names it; `runs=`, `times=`)
and prints `SINGULARITY_HANDLING.md`'s "Aligned spin and velocity": the runs,
moving against resting, the orders, the horizon, the layer residual, the cost
and the verdict matrix. It needs no package, so it runs without `--project`:

```bash
julia --project=. test/octant_runs.jl backend=cuda case=ks octant=rotating_quadrant a=9/10 v=1/2 x0=-2 path=10 L=64 roots=4 radii=32,16,8,4,3,2 N=24 t_end=20 chunk=1 split=0 cfl=1/2 amplitude=0 r_0=19/20 r_1=9/8 group=aligned out=out/a9v5h96 checkpoint=out/a9v5h96/ck checkpoint_every=4 walltime=40000
julia test/aligned_study.jl
```

`gauge=dh` rolls the damped harmonic gauge on from
the hole's own source (`sigma_g=10 t0=0 sigma_r=32 A_L1=1 A_L2=0 A_S=1 e=2`
are the defaults). The
first line is a local smoke run, the second step B1's moving `1/32` row with
its shells about the tracked horizon (`b1dm32t`, jobs 582624, 582634 and 582663
in `step-B1-gauge`, one H200), the third the kernel's cost per point with each
source (`backend=cuda` on an H200, from a copy with `CUDA` added):

```bash
julia --project=. --threads=6 test/octant_runs.jl case=ks octant=quadrant L=16 N=16 roots=1 radii=8,6,4,3 r_0=5/8 r_1=23/16 t_end=4 chunk=1/2 cfl=1/2 amplitude=0 x0=-1 path=4/5 v=1/5 gauge=dh sigma_g=1 out=out/s16dm
julia --project=. test/octant_runs.jl backend=cuda case=ks octant=quadrant L=64 roots=4 radii=32,16,8,4 N=32 t_end=40 chunk=1 split=1 cfl=1/2 amplitude=0 interior=fitted margin=16 n_L=20 fit_cont=2 lmax_fit=8 v=1/5 x0=-4 path=8 gauge=dh sigma_g=10 sigma_r=32 shell_center=track group=step-B1 out=out/b1dm32t checkpoint=out/b1dm32t/ck checkpoint_every=4 walltime=40000
julia --project=. -t 1 bench/gauge_source_cost.jl N=16 roots=4
```

`interior=tracked` is the tracked analytic target
(`r_0=`, `r_1=` as for `damped`), with `prediction=quadratic|line`,
`find_interval=` (the cap, in `M`) and the sensitivity study's perturbations
along the motion axis: `target_mass=` (the target's mass factor), `target_dv=`
(added to its velocity), `target_dx=` (added to its center, in finest cells)
and `seed_dv=` (added to the seed track's velocity); `shell_center=track` reads
the track's center there. `records.csv` adds the track's prediction, cadence,
center and velocity. The first line is a local smoke run, the second the
production tracked row at `1/24` (`b2t24`, job 582988 in `step-B2-tracked`, one
H200, `25 min`); the campaign's tables were printed by `test/tracked_study.jl`,
which stays on pull request #18 with the campaign's data:

```bash
julia --project=. --threads=3 test/octant_runs.jl case=ks octant=quadrant L=16 N=16 roots=1 radii=8,6,4,3 r_0=5/8 r_1=23/16 t_end=4 chunk=1/2 cfl=1/2 amplitude=0 x0=-1 path=4/5 v=1/5 interior=tracked out=out/s16t
julia --project=. test/octant_runs.jl backend=cuda case=ks octant=quadrant L=64 roots=4 radii=32,16,8,4 N=24 t_end=40 chunk=1 split=0 cfl=1/2 amplitude=0 r_0=5/8 r_1=23/16 v=1/5 x0=-4 path=8 interior=tracked group=step-B2 out=out/b2t24 checkpoint=out/b2t24/ck checkpoint_every=4 walltime=40000
```

`test/binary_runs.jl` runs a pair of holes
(`head_on_holes`, `binary_case`, `holes_forest`), one run per call, `key=value`
options in its header: the separation and the box, each hole's layer for a hole of
mass one (scaled by `M_A`), `target=superposed|own`, `feed=tracks|seed`,
`momentum=superposition|gauge`, `companion=`, `adm=`, `backend=cuda`, `mpi=true`,
`checkpoint=` and `walltime=`. Its CSV has the constraints over the evolved
region and in bands about the nearer hole's track, each hole's track and horizon,
the separations (tracks, found origins, Newtonian free fall) and the cost. The
first line is a local smoke run (`q = 2`, `h = 1/16`, six minutes at four
threads), the second step B3's head-on row (`b3sg48`, job 583289 in
`step-B3-holes`, `27 min` on one H200, from a copy with `CUDA` added):

```bash
julia --project=. --threads=4 test/binary_runs.jl d=8 L=8 N=8 roots=4 radii=2,3/2,5/4 q=2 r_0=3/5 r_1=7/5 margin=4 t_end=1 chunk=1/10 finder_N=12 spin=0 adm=0 feed=seed momentum=gauge out=out/pair
julia --project=. test/binary_runs.jl backend=cuda d=8 L=32 roots=8 radii=16,8,4,2 N=24 t_end=2 chunk=1/4 cfl=1/2 feed=seed momentum=gauge out=out/b3sg48 checkpoint=out/b3sg48/ck walltime=12000
```

Their tables were printed by `test/binary_study.jl`, which stays on pull request
#18 with the rows' data.

Step H4's harmonic pair is the same script with `chart=harmonic`: no gauge
source, or the damped harmonic gauge rolled on from zero at `t0=` or when the
tracks are `d_g=` apart (`sigma_g=`, `sigma_r=`), and the lapse rows between the
holes. A unit harmonic hole needs `h = 1/16` at `q = 2`, so the smoke run is
1296 blocks, about four minutes at four threads, most of it set-up:

```bash
julia --project=. --threads=4 test/binary_runs.jl chart=harmonic d=8 L=8 N=8 roots=2 radii=4,3,2,6/5 q=2 masses=1,1 r_0=7/20 r_1=37/50 margin=4 t_end=1/10 chunk=1/20 finder_N=12 spin=0 adm=0 d_g=7.99999 sigma_g=1 out=out/hpair
julia --project=. --threads=4 test/binary_runs.jl chart=harmonic interior=fitted d=8 L=8 N=8 roots=2 radii=4,3,2,6/5 q=2 masses=1,1 margin=4 t_end=1/10 chunk=1/20 finder_N=12 spin=0 adm=0 out=out/hfpair
```

Step H4's rows ran on Trillium from step S1's `p = 10` solution, through
`~/claude/xcts-s1/src/h4evo.sh`: one node, `12 h`, two rows at `1/48` or
one at `1/96`. Each row writes its `t = 0` checkpoint with `t_end=0 xcts=…`
first. That write took about `2500 s` at `1/96`, and `walltime=` does not
count it.

`ball=Lc,Rm,R1 ball_roots=n,m,m′` runs the same script on the 13-patch ball
instead of the box: the balls of `radii` in the cube, which must keep its two
outer rings of root blocks unrefined (`evolve!` refuses otherwise), and
the sphere frozen at the case's `t = 0` data. `xcts=` starts it as on the box,
from an environment with HexInitialData (the XCTS solver) stacked on the
package's. The smoke run below is
the harmonic pair's on a ball (two minutes at four threads, most of it set-up);
step S2's rows on the ball `(32, 64, 96)` of roots `(8, 4, 2)`, whose cube is
S2's brick block for block, are `bench/symmetry_ball_s2.sh` (the start on an
AMD node, the run on H200s: about an hour at `1/48` on one, `4.8 h` at `1/96`
on four) or `bench/trillium_ball_s2.sh`. A device on the full ball needs
TreeAMR 0.3.11. `xcts_blend=r0,r1` blends the XCTS data into the case's
superposition short of the boundary, so that the frozen boundary holds the
start's own data (`64,88` on that ball; `CODE.md`, "Solved data for the pair"),
and `bench/symmetry_s2_bands.sh` writes a start's `t = 0` row in fine `bands=`:

```bash
julia --project=. --threads=4 test/binary_runs.jl chart=harmonic interior=fitted d=8 ball=24,44,48 ball_roots=6,2,1 N=8 radii=4,3,2,6/5 q=2 masses=1,1 margin=4 t_end=1/10 chunk=1/20 finder_N=12 spin=0 adm=0 seed=rest out=out/bpair
JULIA_LOAD_PATH="@:<env with HexInitialData>:@stdlib" julia --project=. --threads=4 test/binary_runs.jl … ball=… xcts=<file> t_end=0 checkpoint=<dir>
```

Step H5's orbit is the same script with `orbit=1` on the graded ball reduced by the
half turn (`ball_symmetry=half_bitant`). `bench/symmetry_h5_orbit.sh` writes the
start on an AMD node (`XCTS_FILE=` names the solution, `35 min` at `1/96`) and runs
it on H200s; `bench/fir_h5_orbit.sh` and `bench/trillium_h5_orbit.sh` run a copied
start on four H100s, and `bench/trillium_h5_nodes.sh` on several such nodes, which
`1/128` needs (two; `N = 32 margin = 21 n_L = 27`). A run is a chain of jobs
(`--dependency=afterany`, exit code 3 at `WALLTIME`), about two days to `663 M`; on
Symmetry ask for two GPUs, not four (`HISTORY.md`, "The first orbit"). Solve the
data at the speed whose `J_ADM` is the orbit's, not at the orbit's speed (`CODE.md`,
"The orbit, measured"). The second line prints that section's tables from
`.claude/data/h5-orbit`, with no package:

```bash
sbatch --partition=h200q,h200preq --gres=gpu:h200:2 --cpus-per-task=16 --mem=300G --time=24:00:00 --export=ALL,T_END=663,WALLTIME=82000 bench/symmetry_h5_orbit.sh run s96v 24 16 20 2
julia test/orbit_study.jl
```

A roll-on row grows its horizons. It takes `chunk=1/4` and finds every
`M/8` at `1/48` or `M/16` at `1/96`; with `chunk=1` and finds every `M/4`
the jump guard or the CFL detector stops it within `10 M`. The line below
is the `σ_g = 10` row at `1/96`, about `27 min/M` on 192 threads:

```bash
julia -t 192 --project=<env> test/binary_runs.jl chart=harmonic interior=fitted seed=rest L=32 roots=8 radii=8,4,2,1,3/4 q=4 cfl=1/2 fit_cont=2 lmax_fit=8 mesh=follow floor_margin=1/4 finder_N=16 spin=1 adm=1 group=h4 d=8 N=24 margin=16 n_L=20 t0=0 sigma_g=10 chunk=1/4 checkpoint_every=8 t_end=60 find_interval=1/16 walltime=41000 checkpoint=out/h4/ck out=out/h4
```

Step B7's common horizon is `common=1` on the same script (`d_c=4`,
`common_N=25`): an attempt at every row whose tracks are `d_c` apart, a
`common:` line in the log and the CSV's `common_*` columns. It is not in the
recipe, so a restart of an H4 row may add it. `handover=1` then hands the pair
over to one fitted remnant after formation (fitted harmonic holes only;
`jobs/handover-48.toml` runs H4's `1/48` rows through it): from that row on the
record has one hole, `separation` is `nothing`, and the CSV's hole-2 columns
are `NaN`. No pair cheap enough for a laptop forms a common horizon — superposed
harmonic holes closer than `d = 8` lose their own finds to their layers — so
`common_horizon_tests.jl` drives the handover with a stand-in common surface
(`common_find=`, like `find=`). The smoke run below is the
harmonic pair's with an attempt at every row, four minutes at four threads;
`bench/common_horizon_probe.jl` (the analytic Brill–Lindquist pair, a minute)
and `common_probe=<t>` (`bench/common_find_probe.jl`, four attempts beside
every find, printed only; `jobs/common-probe*.toml`) are the probes it was
designed from:

```bash
julia --project=. --threads=4 test/binary_runs.jl chart=harmonic interior=fitted d=8 L=8 N=8 roots=2 radii=4,3,2,6/5 q=2 masses=1,1 margin=4 t_end=1/10 chunk=1/20 finder_N=12 spin=0 adm=0 common=1 d_c=10 common_N=16 out=out/hcommon
julia --project=. bench/common_horizon_probe.jl threshold
```

`char_probe=1` adds the outgoing light front through surfaces below every
accepted common surface and the remnant's (`bench/characteristics_probe.jl`,
`out/chars.csv`); `handover_from=<t>` and `remnant_depth=<k>` are the
handover's diagnostics (`jobs/handover-48-diag.toml`, `jobs/char-probe-48.toml`).

Later: the CLI (`julia --project bin/gh.jl --case=boosted_kerr …`) and
the viewers (`julia --project=bin bin/visualize.jl`) arrive in step 9,
and device tests behind
`TREEGH_TEST_BACKEND` (`cuda` on Symmetry's H200 is the requirement,
`metal` on the development machine is desirable) in an environment of
your own that has the device package, in step 9. Neither this package
nor TreeAMR depends on a device package. The `symmetry-hpc` skill has
the cluster mechanics (modules, SLURM, NUMA, precompilation).

## Things that will bite

Carried over from TreeAMR, TreeWave and TreeHydro where they apply, plus
what is specific to a GR code. Each is in `CODE.md` with its reason.

- **Five dependencies are pinned to GitHub `main`, and TreeAMR comes
  from the registry**. `SpacetimeMetrics`, `ApparentHorizonFinder`,
  `KorzynskiSpin`, `IMEXRungeKutta` and `GravitationalWaveExtraction` are
  what `Project.toml`'s `[sources]` entries resolve, and TreeAMR
  and TreeMultiPatch are General's releases — so `~/src/jl/…` is *not*
  what the tests see; an unpushed change there is invisible here, a pushed
  change to TreeAMR's `main` is invisible too until it is *released*, and
  the local SpacetimeMetrics checkout has been behind `main` before. Read
  what Pkg installed under `~/.julia/packages/` when in doubt about an API.
  Say so rather than editing a checkout and assuming the tests see it. A
  local `Manifest.toml` resolved while TreeAMR was pinned needs
  `Pkg.update("TreeAMR")` (a plain `resolve` refuses the old version);
  `test/prerequisite_tests.jl` is what notices when a moving branch or a
  release drops a name.
  Do not vendor
  a package and do not add a local-path source.
  See `CODE.md`, "File layout".
- **Most `[sources]` pins are necessary, not chosen.** A
  pin goes only when its package is in General at the bound asked for:
  `IMEXRungeKutta` and `GravitationalWaveExtraction` are not registered at all, and
  `ApparentHorizonFinder` **2.1** is not released (General carries
  `2.0.0`, and `[compat]` here asks for `2.1`).
  See `CODE.md`, "File layout".

- **The CPU is a device (TreeAMR 0.4, KernelAbstractions 0.10).** Every
  function TreeAMR calls inside a kernel — `map_blocks!` kernels, the
  coordinate functions, the hooks, the folds' maps — is compiled by PoCL as
  device code on the CPU too: no `Threads.threadid()`, no captured `Type`,
  `Symbol` or array, no reduction over a range, no allocation, no C call, and
  a kernel's `sin` or `exp` rounds as PoCL's library does, not as the host's.
  The right-hand side's SIMD lanes work under PoCL only because
  `lane_pointer` unwraps a device array, a `POCL.Const` and a segment, and
  `__init__` registers SPIRVIntrinsics' vector builtins
  (`register_lane_builtins!`), which its SIMD extension leaves unknown to the
  validator. PoCL keeps its kernels in `~/.cache/pocl`, and where the home is
  read-only in a job (Trillium) it finds no device at all: SimLaunch's jobs
  set `POCL_CACHE_DIR` to one cache on the site's scratch; a job of your own
  must set one too. PoCL's cache key leaves out
  `POCL_VECTORIZER_FORCE_VECTOR_WIDTH`: a run that sets it names its own cache.
  See `CODE.md`, "Precision, threads, devices".
- **`using HDF5` is there for TreeAMR's checkpoint extension**, which
  implements `save_checkpoint` and `load_checkpoint`. Do not remove it as
  unused, and do not call HDF5 from `src/`.
  See `CODE.md`, "Checkpoint and restart".
- **`notes/` is read-only.** The copies carry their provenance; when
  `CODE.md` departs from them, `CODE.md` says so. Do not "fix" a copy.
  See `CODE.md`, "Lineage: what is inherited and what changes".
- **Two derivative index conventions.** `SpacetimeMetrics.dmetric`
  returns `dg[a, b, c] = ∂_c g_ab` (derivative axis *last*); GHSO2's
  pointwise algebra uses `dg[a, b, c] = ∂_a g_bc` (derivative axis
  *first*). Convert in one place, `initialdata.jl`, and test the
  conversion; a wrong convention produces a solution that looks right
  in Minkowski and wrong everywhere else.
  See `CODE.md`, "Initial data and backgrounds".
- **The packed component order is** `(tt, tx, ty, tz, xx, xy, xz, yy,
  yz, zz)`, column-major lower triangle, GHSO2's. `h` is variables
  `1:10`, `Π` is `11:20`. Nothing indexes a component by a literal
  outside `pointwise.jl`'s pack/unpack helpers.
  See `CODE.md`, "The equations".
- **Off by `G`.** Owned point `i` is stored at `i + G[d]`;
  `coordinates(fs, b, idx)` takes **stored** indices; a kernel launched
  by `map_blocks!` (default range) gets the owned index and adds `G`.
  Every stencil reaches `±(q/2 + 1)` and `G = q/2 + 1` is exactly that.
  Getting this wrong produces plots that look almost right. The
  right-hand-side kernel does the addition **once**, into a linear index,
  and the stencils step by a stride per axis — one place to get it wrong instead of
  1600.
  See `CODE.md`, "Field sets and layout"; `CODE.md`, "One right-hand-side evaluation".
- **`N = 8` does not exist at every order.** TreeAMR's invariant is
  `N ≥ 2G` in 0.3 (`N ≥ 2G + 2` along a stagger before), so `q = 4, 6, 8`
  need `N ≥ 6, 8, 10`; the tests keep the sizes they had.
  See `CODE.md`, "Field sets and layout".
- **A block holds its closed box** (TreeAMR 0.3): a sum or a count takes
  `primaries = true`; a position comes from `point_position`
  (`nodeposition`). See `CODE.md`, "Field sets and layout".
- **Every state is unified, and every writer keeps it so.** `rhs!` unifies
  `du`; anything else that writes a state — initial data, a limiter that
  fired, a regrid's transfer, a restart, a new writer — calls `unify_state!`
  after it wrote, and a prescribed wall's `du` is the hook's rate.
  `state_unified` is exact, `evolve!` checks it every row, and
  `test/unified_tests.jl` after every step: a new writer that forgets fails
  there. See `CODE.md`, "Every state is unified".
- **A closure in a kernel must not capture a name assigned twice in that
  body**. Give each branch its own names.
  See `CODE.md`, "Precision, threads, devices".
- **KernelAbstractions refuses a `return` in a kernel** — anywhere in the
  body, closures included, which is what `ntuple(Val(10)) do v … end` is.
  End the block with the value instead. The error names the kernel and
  arrives at precompilation, so it is cheap; it is here because the
  package's own convention asks for an explicit `return` everywhere else.
  See `CODE.md`, "File layout" (`src/evolution.jl`).
- **The time integrator is IMEXRungeKutta's `RK4()`, by block owner, and
  every run goes through `gh_integrator`/`gh_solve`** (`src/stepping.jl`). `evolve!` passes `alias_u0 =
  true`: the integrator steps the run's own state vector in place, so an
  observer that keeps `u` keeps a vector that changes (none does). A regrid that moves the mesh
  sets `integ_prev = nothing`: its state vector is a new one, usually of
  another length, whose scratch IMEXRungeKutta would refuse by name (it
  checks the length, the array type and the partition). Its
  `RK4` clashes with OrdinaryDiffEq's by name: the package `import`s it
  `as IRK`.
  See `CODE.md`, "Time integration".
- **A script's verbs are `public`, not exported, and `rhs!` reads what
  `prepare!` left.** `prepare!`, `rhs!`, `stage_limit!`, `step_limit!`,
  `initial_state!`, `evolved_sets`, `flags`, `regrid_pairs` and `rebuild`
  share TreeGRRMHD's names: qualify them. Anything that scatters between
  `prepare!` and `rhs!` (`max_speed`, a monitor, `flags`, `constraint_norms`,
  `gh_dt`, `initial_state!`) makes `rhs!` evaluate another state, and
  nothing checks. A segment must be a contiguous view, since the CPU lanes
  store through a pointer. `evolve!`'s regrid is GH-7's verbs: a change to
  it is a change to them. See `CODE.md`, "The verbs (GH-4)" and "The regrid
  and the constraints of a segment (GH-7)".
- **The RHS never mutates `u`, and the state has exactly three writers**. Both limiters
  are **integrator keywords**, passed by `gh_integrator` (`src/stepping.jl`)
  and nowhere else. **Under IMEXRungeKutta the two are
  one limiter on every state vector**: `gh_limiter!`, the
  projection and then the paste, is passed as both the stage limiter and the step limiter. Do not split them again, and do not add a fourth
  writer.
  See `CODE.md`, "The range projection"; `CODE.md`, "Time integration".
- **A limiter writes back only where it fired, and a run on which nothing
  fires is bit for bit the run without it.** `test/bounds_tests.jl`'s control asserts `isequal(u, u′)` for
  the fixture with and without bounds; it is the claim every experiment
  that compares the two rests on. A change that makes it a tolerance has
  broken the projection, whatever else it fixed.
  See `CODE.md`, "The range projection".
- **A `NaN` in the core is a hit, not the end of the run**. Read the validity rows (`min_α_shell`,
  `max_Π_shell`) and the shell error, not `bounds_hits`, for a failure at
  `r_1`.
  See `CODE.md`, "The range projection"; `CODE.md`, "Analysis quantities".
- **`ρ_max = 1/dt` is a grid rate, and a wrong target cannot survive it**: the
  calibrated layer is `4/M` with a ramp of at
  least 8 cells (`ρ_ramp = 1`, `r_0 = r_1 − n_L h`).
  See `CODE.md`, "The layer for an inexact target".
- **A layer target is evaluated wherever the layer is**, `r_0 ≤ r < r_1`,
  and at the core's sphere for `:pasted` — so its own singular set has to
  be inside `r_0` exactly as the background's does, and nothing checks it. The `residual` row is the
  layer's distance from the *background*, not from the target, and is
  large by construction for a wrong one.
  See `CODE.md`, "The layer for an inexact target".
- **A `HoleCenter` is sometimes the *tracked* trajectory**. Before comparing a radius with an analytic value, say which
  center it is about.
  See `CODE.md`, "The tracked geometry"; `CODE.md`, "Analysis quantities".
- **The fit is made in `(log α, β^i, γ_ij, Π_ab)`, never in `g_ab`**. The Lorentzian metrics are not convex in `g_ab`, and a least-squares fit is a weighted mean.
  `γ` is held as its offset `γ_ij − δ_ij` in slots 5–10, the contravariant
  shift in 2–4. Convert only through `fit_variables`/`state_from_fit`.
  See `CODE.md`, "The fitted target".
- **The fit's state sampler reads the layer, on purpose**: `state_sampler` passes `mask = AllPoints()`
  — the horizon finder's guard is exactly what it switches off. It is safe
  because `n_L ≥ 4G` holds `ρ ≤ 0.10 ρ_max` there; a thinner ramp
  would make it read a relaxed state. Ghosts must be filled first, as for
  every interpolation.
  See `CODE.md`, "The fitted target".
- **The shift has no constant term by default, and a moving hole needs
  one**. `build_fit(…; shift_constant = true)` fits it.
  See `CODE.md`, "The fitted target".

  **Inconsistent:** this rule says the shift has no constant term by default; `CODE.md`, "The fitted target" (piece 2), says `shift_constant = true` is the default and `false` the switch.

- **A fit to curvature (`cont = 2`) is not a metric on harmonic Kerr at
  `a = 9/10`** at `h = 5/256`, `m = 4`. The sweep
  catches it (`build_fit` throws with the numbers).
  See `CODE.md`, "The fitted target".
- **The fit's evaluator costs `2.2 µs` a point at `L = 8`**. That is why the
  right-hand side reads a **cache** and never calls it.
  See `CODE.md`, "The fitted target".
- **The cache is refilled when the center moves**. Change the
  geometry of a `:fitted` problem and you must refill (`refill_target`).
  See `CODE.md`, "The fitted target".
- **`:fitted` initial data are `C¹` at `r_1`, and it shows**. `fit_initial_depth = n_L h` (the switch at the core surface) removes
  it wherever the analytic solution is regular on the layer. Do not read a
  `:fitted` run's early error as the target's.
  See `CODE.md`, "The fitted target".
- **On harmonic Kerr at `a = 9/10` the fit is not good enough**.
  See `CODE.md`, "The fitted target" (piece 12); `SINGULARITY_HANDLING.md`, "The interior's questions".
- **A moving layer exports what it holds through its trailing side**. Read the `moving` rows' trailing-side
  layer error before suspecting the target.
  See `CODE.md`, "The fitted target" (piece 13).
- **Behind a moving layer, narrow the ramp** (`trail_ramp = 9/10`).
  Pass it for
  every moving `:fitted` run. The horizon's `J` of a moving spinning hole
  drifts with or without it — read it before trusting a long crossing.
  See `CODE.md`, "The fitted target".
- **`horizon_min_radius` of a boosted hole is a bound, not the radius**: the rest frame's smallest radius times `√(1 − v²)`,
  exact only when that radius lies along the boost. A moving seed takes
  its surface's least radius instead, or the first find of a boosted
  spinning hole is refused as a jump.
  See `CODE.md`, "The tracked geometry" (piece 5).

  **Inconsistent:** `CODE.md`, "The bitant: a hole moving across its spin" ("The least horizon radius across the spin"), and `HISTORY.md`'s "The bitant" (the status of 2026-10-24) say that `horizon_min_radius` of a boosted hole is now the shortest semi-axis of the contracted ellipsoid (`horizon_ellipsoid`), exact across the spin too, and the old bound only where it was exact.

- **A tracked floor starts at the core surface**.
  See `CODE.md`, "Refinement and regridding".
- **A tracked run's first find starts from the seed's shape**, not
  a sphere of the mean radius.
  See `CODE.md`, "The fitted target" (piece 10).
- **The depth replaces the radius**. `in_layer(int, t, x)`
  takes a position and a time, the
  kernel's predicates are asked of `interior_point(int, t, x)`, and a band
  about the layer is `layer_mask`/`shell_mask`, never a `ShellMask` built
  from `r_0` and `r_1` — a `FittedInterior` has neither field. A tracked case
  holds a `FittedSpec`, not a layer: `GHProblem`, `state_callback`,
  `level_bounds` and the `Π` post-pass refuse it and ask for `interior =
  fitted_interior(…)`, which `evolve!` builds every chunk.
  See `CODE.md`, "The tracked geometry".
- **The shape is a series at every layer point**. The
  real harmonics' slots are `ash_mode_index`'s, `m < 0` the sine, `ỹ^s =
  −√2 Im Y_lm`; the fit must use the same convention, and
  `real_from_complex` is the only conversion.
  See `CODE.md`, "The tracked geometry".
- **A tracked geometry's `h` is its layer's, and its margin is stated in
  it.** `fitted_interior` reads the coarsest spacing of the blocks the layer
  lives in.
  See `CODE.md`, "The tracked geometry".
- **On an AMD GPU the right-hand side is the kernels of `src/split.jl`, not
  `gh_rhs_kernel!`** (`CODE.md`, "The right-hand side split into kernels"). A new term of
  `F` goes into both: `gh_rhs_head`/`gh_rhs_pi` and the split's coefficients, source or Π
  component; a new branch of the interior goes into `gh_rhs_point!` alone, which both use.
  `test/split_tests.jl` compares them on the CPU. The split's first launches do evaluate
  `F` in the core, and its last overwrites every core point without reading it.
- **`F` is never evaluated where `w = 0`.** The frozen core holds
  finite, stale data by design — the analytic solution is singular
  inside it — and `F` of that data may be `NaN`; `0 · NaN = NaN`. The
  kernel branches on the core predicate before it touches a stencil.
  See `CODE.md`, "The interior: a pointwise damping layer".
- **The interior is masked in every norm and in the indicator.**
  Constraint, error and speed kernels and the Löhner indicator write
  zero for `r < r_1`. If a number looks wrong near the hole, check the
  mask before the physics. **Write the masked slot through a branch, not
  as `keep * value`**: the masked region may hold a `NaN`, and
  `0 · NaN = NaN` — the same trap as the frozen core's, met in the
  monitors.
  See `CODE.md`, "The interior: a pointwise damping layer"; `CODE.md`, "Analysis quantities".
- **Every path that puts the analytic solution on the grid goes through
  the core rule**, `core_position` — the initial data, the error
  reference, the `:pasted` limiter, the Dirichlet hook *and the
  gauge-source sample*.
  See `CODE.md`, "The interior: a pointwise damping layer".
- **The mask plumbing.** A kernel takes a `mask`, asks
  `is_evolved(mask, x)`, writes zero where it says no and a `1`/`0`
  indicator into `DIAG_MASK`; `masked_norms` divides by the **evolved**
  volume, not the domain's, so masking a region out does not make the
  number smaller by diluting it with zeros. `AllPoints` is the trivial
  mask, `InteriorMask` is `r ≥ r_1` at that call's `t`, and `ShellMask`
  is a band — which is how the three interior variants are compared over
  "the `G` points outside `r_1`" and how the gauge drift is read at the
  horizon.
  See `CODE.md`, "Analysis quantities".
- **A reduction that crosses blocks is TreeAMR's `mesh_fold` or
  `mesh_mapreduce`, never a host fold of ours**. Several numbers, or one number over a region smaller
  than a block, are **one fold** with a field each, never several
  reductions or a monitor re-run with a mask to select points.
  See `CODE.md`, "Analysis quantities".
- **A checkpoint is written after the analysis row and before the regrid**. Keep the regrid one code path. Save
  `(U, u)`, never `U` alone. **Anything added to the loop's carried state goes
  into the run state too** (`driver.jl`'s `state = (; …)` and the restore
  branch), or restarts silently stop being the run;
  `test/checkpoint_tests.jl`'s chains are what notice.
  See `CODE.md`, "Checkpoint and restart".
- **The `diag` slots are a contiguous-range interface.** `DIAG_CGH` (four) and `DIAG_MOM` (three) are the *first* of
  a run and are indexed as `DIAG_CGH + a - 1`. Adding a slot in the middle
  of either run is how that breaks.
  See `CODE.md`, "Field sets and layout".
- **A vertex-centered field set stores the shared upper plane, and no
  kernel writes it.** So a test that reads `fs.work[:, :, :, v, :]` sees a plane of zeros
  that means nothing; use `interiorview(fs, b, v)`.
  See `CODE.md`, "Field sets and layout".
- **The ADM monitor costs 18 s to compile**, and about 4 s for every
  further specialisation of `(G, q, has gauge source, T)`. Before
  putting it in a new test row or a new loop, count the specialisations.
  See `CODE.md`, "Analysis quantities".
- **A coarse-fine face is expensive in time as well as in order.** A study on a refined mesh costs roughly four times what the
  same study costs uniform.
  See `CODE.md`, "The interface-order rule, and what it costs a second-order system".
- **A spherical frozen core cannot hide Kerr's singularity in the
  harmonic chart at `a = 0.9`**.
  See `CODE.md`, "The spinning harmonic chart"; `SINGULARITY_HANDLING.md`, "The interior's questions".
- **The three interior radii are asserted at every regrid**: `r_1`
  inside the horizon by `m` spacings of the blocks containing it
  (`m = 8` by default, never below `G + 1`); `r_1 − r_0` at least
  `2(G + 1)` such spacings; the refinement's level floor covering the
  horizon. If one fires, raise the floor, shrink the layer or widen the
  floor's shell — do not remove the assertion.
  See `CODE.md`, "The interior: a pointwise damping layer".

- **The refinement is an error indicator with three geometric
  corrections, and all four matter.** Ghosts must be filled before flagging.
  Convergence claims are made on a hierarchy frozen at `t = 0`, not on
  the adapting mesh (`CODE.md`, "Refinement and regridding").
- **The reference amplitude is one number for all ten components, and
  that is not an approximation** (`CODE.md`, "Refinement and regridding").
- **The travelling margin is dilated inside `refine_flags`, and
  `regrid!` is then given `buffer = 0`** (`CODE.md`, "Refinement and regridding"). Dilate, *then* clamp.
- **The floor and the ceiling together are a statement about the box.** See `CODE.md`, "Refinement and regridding".
- **2:1 balance overrides the ceiling, and that is TreeAMR's invariant.**
  If the boundary blocks are not at
  the coarsest level, count the levels before suspecting the ceiling (`CODE.md`, "Refinement and regridding").
- **`ρ_max` is `4/M` by default, read from the hole, and bounded by RK4's
  stability** (`CODE.md`, "The profiles and the rate"). A run that blows up in
  the layer after raising `ρ_max` has found the integrator, not the
  physics. **At `4/M` the layer is held to `τ/ρ_max`, not `τ · dt`**: the `:damped` residual saturates only after about `2/ρ_max = M/2`,
  so a claim about the residual's saturation needs a run that long — which
  is why `driver_tests.jl`'s variants read it at `1/2 M` and the shell at
  `1/10 M`.
- **The horizon finder reads only the evolved region, and it says so by
  throwing.** See `CODE.md`, "Analysis quantities". Do not swap in TreeAMR's `Ellipsoid`, which rounds
  differently from `is_evolved` and measured no cheaper. If a find fails,
  read `r_1 + (q+2)h/2` against the horizon's smallest coordinate radius
  before suspecting the finder.
- **An extraction sizes the step** (`evolve!(; extract)`): a chunk is a whole number of
  samples and its steps a multiple of them, so its cadence is in a checkpoint's recipe.
  The provider's derivative index is last, `∂g[a, b, i]`, GravitationalWaveExtraction's order and not
  this package's. See `CODE.md`, "The waveform".
- **Ghosts must be filled before anything is interpolated**, with that
  call's hook. `find_gh_horizon` scatters and fills; `gh_adm_provider`,
  `gh_metric_provider` and
  `gh_interpolate` do not (`CODE.md`, "Analysis quantities").
- **The Korzyński spin is what a find costs**, not the interpolation (`CODE.md`, "Measured results", "What a find costs"). Lower the
  cadence or pass `spin = false` before lowering `N_ah`.
- **The analysis quantities are part of the deliverable**: masked
  constraint norms, the interior residual, horizon location, area,
  `M_irr`, `J`, `M_ch`, the refinement centroid, mesh statistics, at
  every chunk boundary, appended to the run's time series. A run that
  finishes without them is not a result, and a test that asserts only
  "it ran" is not a test (`CODE.md`, "Analysis quantities").
- **`Float64` on the H200 is the requirement; `Float32` is a
  nice-to-have.** Record a `Float32` failure, do not fix it at
  `Float64`'s expense. The type-generic discipline stays anyway: a
  decimal literal in a `T` expression is a leak — `T(1//2)`, not `0.5`;
  `oftype(x, 2)` inside closures (`CODE.md`, "Precision, threads, devices").
- **The RHS kernel is written in streaming order, and stays that way** (`CODE.md`, "One right-hand-side evaluation").

  Never build an `SVector` of all derivatives: that is about 140 `Float64`
  values, over a GPU thread's 255 registers, and it spills. Spills show as `STL`/`LDL`
  in the SASS (`bench/sass_stats.jl`).
- **On a device a closure is a call** (`CODE.md`, "The right-hand side on an H200").
  - **How to write kernel-path code instead:** `Base.Cartesian.@ntuple`/`@nexprs`
    with literal counts, small tuples spelled out, and a generated body returning
    `Expr(:block, Expr(:meta, :inline), …)`.
- **Over MPI the host analysis is rank 0's, and the other ranks serve it** (`CODE.md`, "Running distributed"). Inside `on_root(…; serve = (p, u))` — the find, the
  track's update, the fits — rank 0 announces each collective step by a
  broadcast request and the other ranks take it with no points of their own.
  The only two steps are `fill_state!` and `interpolate_state`. **A new
  collective inside the analysis must go through one of them, or a new
  request kind in `serve_requests`**: a `fill_ghosts!`, a `mesh_mapreduce`
  or an `interpolate` called directly there runs on rank 0 alone and hangs
  the job. And never assign a captured variable inside the analysis: what
  it returns is adopted on every rank after it, which is how the track, the
  geometry and the fits stay the same bits everywhere.
- **A block index is this rank's, a leaf index is the forest's** (TreeAMR's
  M7; `CODE.md`, "Running distributed"). `nblocks(fs)`, `blockkey(fs, b)`, `block_origins`, `block_mapreduce`
  and `firing_boxes` are per local block; `forest.leaves`, `nleaves` and
  `locate_point` are global. `forest.leaves[b]` with a local `b` is right on
  one rank and wrong on every other. A flag vector `buffered_flags` takes is the whole forest's.
- **Multi-GPU runs go through HPC-X with `--bind-to none`, not MPICH_jll** (`CODE.md`, "Running distributed"). `bench/symmetry_mpi_gpu_env.sh`
  builds the HPC-X environment (with `OpenMPI_jll` pointed at its libraries)
  and the `bench/symmetry_mpi_*.sh` jobs pass the flag.
- **A decision from a rank's own clock, file system or blocks must be agreed**
  (`agree_any`, `agree_refusal`), and a number combined on the host from
  per-block values must be reduced over the ranks (`rank_reduce`) or read from
  the forest's leaves, which every rank holds whole, or the
  ranks part ways at the next collective and the job hangs. What the
  checkpoint's `data` holds must be the same on every rank, or TreeAMR
  refuses the save (`CODE.md`, "Running distributed").
- **On the ball a problem's `origins` are logical** (step B5). TreeAMR's
  coordinates stay logical on a forest of patches: a shell's position is
  `TreeAMR.chart_map(layout, ξ, p)`, and the cube's physical
  corners and spacings are `p.ball.corigins` and `p.ball.cspacings`. TreeAMR
  0.3 runs any brick kernel on a ball without complaint, at logical positions
  and without the chain rule: a monitor that is not built for the ball refuses
  it (`refuse_on_ball`). See `CODE.md`, "The cube and the shells".
- **The ball refuses a run its outer sphere can reach** (`check_ball_reach`):
  size the sphere at `R ≥ t_end + |c_A(t_end)| + 2M_A`, or pass
  `causal_boundary = false` only to measure the sphere. See `CODE.md`, "A hole in
  the cube".
- **A reduced ball's mirrors and turns are not in `forest.reflecting` or
  `forest.rotating`** (TreeAMR's M21): they are the patches' own faces and
  turned glue entries. Ask `state_parity`, `state_rotation` and
  `state_halfturn` (or `TreeAMR.hasreflecting`, `TreeAMR.patch_turn`), never
  the forest's fields, and compare a reduced ball with a full ball whose tie
  rule its symmetry keeps (`:turn` under a quarter turn). See `CODE.md`, "The
  symmetric domains".
- **Hooks depend on time.** `dirichlet(case, t)` is built at each call.
  It goes to `fill_ghosts!` inside the RHS, to `regrid!`, and to
  `adapt_to_initial_data!`, each with that call's `t`. See `CODE.md`, "Outer boundary: Dirichlet from the background, at the current time".
- **A moving non-harmonic background with a sampled source is refused.** See `CODE.md`, "Gauge and constraint damping". The refusal's message says this; do
  not weaken it.
- **`boost(m, v)` moves the hole at `−v`** (`CODE.md`, "The tracked geometry").
  `hole_velocity(background)` is the one place the sign is written. Do not pass `velocity = v` for a boost
  by `v` — leave it unset. **Never test a metric *on* its singular point** (`CODE.md`, "The tracked geometry").
- **A moving `:damped` core relaxes in ADM variables, never linearly in `g`** (`CODE.md`, "The layer for an inexact target", "The frozen core").
- **A tracked `:damped` core is still frozen** (`CODE.md`, "The layer for an inexact target"). Screen a moving depth for less than `r_core/v`, or with `:fitted`.
- **A relaxation toward a moving target needs the target's rate** (`CODE.md`, "Why touch the interior, and why relax"). Anything
  else that relaxes toward something that moves — a new variant, a new
  target — needs the same term in every region it relaxes in, the core
  included. The rate is a centered difference (`δ = ε^{1/3} r_0`), so a moving
  hole's quadrant and box agree to `ε^{2/3}`, not to roundoff:
  `boosted_tests.jl` says so, and so must any new mirror test of a moving
  hole.
- **Check `r_1` against the contracted horizon** (`CODE.md`, "Single black holes: recommended settings"). Choose the
  radii for the contracted horizon before submitting a run.
- **The quadrant needs a hole on the `x` axis, moving along it, with
  `a = 0`** (`CODE.md`, "The quadrant: a hole moving along `x`"). As with the octant,
  a refined quadrant is not the refined box's restriction; compare the two on
  uniform meshes only.
- **The rotating quadrant needs a hole on the `z` axis, moving along it and
  spinning about it** (`CODE.md`, "The rotating quadrant: a hole moving along its spin axis").
- **A moving hole's symmetric domain is the box only to the target rate's
  amplified roundoff** (`CODE.md`, "The rotating quadrant: a hole moving along its spin axis"). Bound any new symmetry test of a moving hole the same way, and do
  not read a growing difference there as a seam bug before checking the box's
  own asymmetry.
- **The ring rule limits `:fitted` to `h ≤ 1/32` at `a = 1/2`** (`CODE.md`, "Single black holes: recommended settings").
- **`hz_J` is a component on the rotating quadrant and a magnitude elsewhere** (`CODE.md`, "The rotating quadrant: a hole moving along its spin axis"). Say which one a comparison reads.
- **`1/48` on the moving hole's capsule does not fit one H200** (`CODE.md`, "Single black holes: recommended settings"), and in the harmonic chart a mesh that follows the hole does not either: it grows past
  one H200 at its regrids (`CODE.md`, "Time integration"). Run it on several GPUs (`mpi=true`).
- **On a GPU the analysis row, not the evolution, is the expensive part** (`CODE.md`, "The analysis cadence on an H200"). Use `chunk=1
  split=0` for production, and the split only to diagnose a moving layer's
  sides. Before adding a monitor to the
  row, price it in ADM-monitor evaluations.
- **At `a = 9/10` the layer depends on the speed** (`CODE.md`, "Single black holes: recommended settings"). A run that changes speed,
  or a resting control for a `v = 1/2` row, has no layer that is known to
  work; compare the moving `9/8` rows with the resting `5/4` ones outside
  the horizon, where the two resting layers agree to three digits by `20 M`.
- **A half turn cannot hold a hole whose spin and velocity are not parallel** (`CODE.md`, "The bitant: a hole moving across its spin"). The half turn is for a pair of holes, each the other's
  image.
- **`Val`s once per chunk.** `G`, `q`, "has gauge source", "has
  dissipation", the interior *variant* (`:none`,
  `:damped`, `:pasted`, `:frozen`, which is "has interior" and *which* in
  one parameter) and the SIMD width `W` are `Val`
  parameters built in `GHProblem`'s constructor.
  Building them per evaluation recompiles or dispatches dynamically on
  every RK stage. See `CODE.md`, "One right-hand-side evaluation". The
  seventh, `HASMATTER`, is the exception that proves it: `gh_rhs!` builds
  it per call from the matter adapter's *type* (`has_matter`), which is
  static. Never from a value. See `CODE.md`, "What this package takes (GH-3)".
- **On the CPU the kernel's algebra runs on SIMD lanes, so it must stay generic
  in its number type** (`CODE.md`, "The right-hand side on a CPU"). Everything `gh_rhs_head` and
  `gh_rhs_pi` reach — `metric_quantities`, the lean source, `metric_divergences`,
  the gauge sources, the damping and dissipation profiles' *results* — is evaluated
  with `T = Vec{W,T}`, which is not a `Number`. So: **no branch on a computed value**
  (`if x > 0`, `?:` — a lane condition has a value per lane; use `_select`, and
  `_anynonzero` for "is it zero"); **no scalar times a static array** (`a * M`;
  use `_scale`, which is also closure-free for a device); **no literal converted to
  `T`** (`SMatrix{4,4,T}(-1, 0, …)`; use `one(T)`, `zero(T)`, `T(x)`). A violation
  is a `MethodError` or a `TypeError` at the first CPU evaluation, which
  `test/simd_tests.jl` makes on every branch.
- **KernelAbstractions refuses a `return` statement anywhere in a kernel
  body**, closures included. See `CODE.md`, "File layout", `src/evolution.jl`.
- **A `@generated` method must not convert to the caller's type.** See `CODE.md`, "Measured results", "A `@generated` method may not convert to the caller's type". Emit the exact integers and let the call site divide.
- **The stencil weights are for unit spacing, and the dissipation's
  factor of `h` is a single one.** See `CODE.md`, "Finite-difference stencils" and "Kreiss–Oliger dissipation". A run that blows up faster the larger `ε_KO`
  is has that sign backwards, and `test/stencils_tests.jl` asserts it as
  an exact rational eigenvalue.
- **The recipe near a hole is `ε_KO ≈ 0.5`, `γ0 ≈ 1/M`.** GHSO2
  measured both as requirements with the horizon in the domain
  (`notes/methods-ghso2.md`); a run that blows up at the sonic surface
  with `ε_KO = 0` is not a bug in the stencils (`CODE.md`, "Lineage: what is inherited and what changes").
- **The interface-order rule.** This system takes second derivatives,
  so prolongation order `p = q + 2` (order 6 at `q = 4`), or the global
  rate drops by one. Never give `ops` a default that hides it — the one
  default there is, `GHProblem(forest, case)`'s, is `gh_operators(q)`, the
  rule itself; TreeAMR
  refuses `G` below `p/2 − 1` and this package's `G = q/2 + 1` clears it (`CODE.md`, "The interface-order rule, and what it costs a second-order system").
- **Don't name a keyword `maxlevel`.** It shadows TreeAMR's exported
  `maxlevel(forest)` inside the function body. Use `maxlevel_cap`.
- **A callback must capture no `Type` and no host array.** Backgrounds,
  the interior profiles, the damping profile, the indicator's thresholds
  and floors become kernel arguments; they are `isbits` structs and
  tuples. The center is a function of `t`, never a mutated field (`CODE.md`, "Precision, threads, devices").
- **Two spellings of one expression are not bit-identical — and neither
  are two call sites of one function.** See `CODE.md`, "Measured results". Compare any of
  these to roundoff against the scale that produced the number, never with
  `isequal`. The bit-identity that *is* an invariant is the same compiled
  code, at the same call site, at a different thread count, which is what
  `test/threading_tests.jl` will assert.
- **Never thread anything a TreeAMR callback can reach**, and never
  accumulate into shared state in a loop of your own: bit-identity
  across thread counts is the invariant, and `test/threading_tests.jl`
  is the only thing that will report a violation (`CODE.md`, "Precision, threads, devices").
- **A parallel loop of this package's own is TreeAMR's
  `threaded_foreach`/`threaded_chunks`, never `Threads.@threads` or
  `@spawn`, and a kernel is a `map_blocks!`** (`CODE.md`, "Precision, threads, devices"). The two
  helpers are unexported, so `prerequisite_tests.jl` names the one this
  package calls (`threadchunks`, for the integrator's partition), beside the `Region` extension points the footprint guard
  reaches (`inside`, `stencil_hits`, `stencil_position`).
- **`Base` is not generic even though the mesh is.** MultiFloats defines
  no `rem`, no conversion to `Integer`, no `Float64(::Float32x2)`. Use
  `wrap` / `ceilint` / `floorint` / `tofloat64` from `precision.jl` (`CODE.md`, "Precision, threads, devices").
- **Measured numbers go into `CODE.md`** when they support a current
  decision, beside the prediction they
  confirm or correct, so a regression shows up as a changed number and
  not as a test that merely still passes — those of the black hole's
  interior into `SINGULARITY_HANDLING.md`, and a recommendation that changes into
  `CODE.md`'s table.
  Numbers that later measurements replaced, and numbers of code that no
  longer exists, go into `HISTORY.md`.
- **Do not merge two inlined copies of a source through an early return**
  (`CODE.md`, "What step B1 built and measured"). Julia 1.13.2 on aarch64 compiled the tracked source —
  `if steady; return closed_form(u₀); end; …; return closed_form(u(t)) + rate`
  — inlined into a function that also took ForwardDiff Jacobians, into code
  whose `∂_x H` was off by `10⁻³` of the source: at `-O2` and `-O3`, not at
  `-O1`, not out of line, not on 1.14.0-alpha1, unchanged by
  `--check-bounds=yes`. Evaluate the closed form once and branch on its
  inputs, and choose between whole sources on the host
  (`effective_source(src, t)`, which is how the roll-on's two ends reach the
  kernels). The symptom is an error of the size of a term in one row of
  `∂_a H_b` that comes and goes with unrelated code around the call;
  `test/gauge_source_tests.jl`'s closed-form testset calls the sources in that
  shape.
- **A gauge source is checked at `t = 0`, and must be exact there**
  (`CODE.md`, "What step B1 built and measured"). `GHCase` evaluates `effective_source(src, 0)` against the
  background's `−Γ_a`, so a `RolledGaugeSource` from the hole's own source with
  `t_0 ≥ 0` passes and a bare `DampedHarmonicSource` on a hole is refused, as is
  a composite with an acceleration (its `∂_t H` is not the background's). A
  test that needs such a source in a kernel builds a case without the check
  (`bench/gauge_source_cost.jl`'s `carrying`) or evaluates it pointwise.
- **The damped harmonic gauge is harmonic far away, and the Dirichlet data are
  Kerr-Schild** (`CODE.md`, "What step B1 built and measured"). `μ ∝ L²` with `L ≈ 2M/r`, so after the roll-on the
  faces' data violate `C_a` by Kerr-Schild's `2M/r²` (`5·10⁻⁴` at `64 M`),
  whatever `σ_r` is. Read the shells about the hole, not the global `C_a`, of a
  `gauge=dh` run, and see `CODE.md`, "What step B1 built and measured".
- **Under a gauge that moves the hole, measure about the hole** (`CODE.md`, "What step B1 built and measured").
  `test/octant_runs.jl`'s shells and split are about the analytic `c(t)` by
  default; under the damped harmonic gauge the moving hole fell `0.49 M` behind
  it, and a shell about `c(t)` read the horizon's inside (`ℋ` `5×` too large).
  Pass `shell_center=track` (a `:fitted` hole), and remember that the gauge also
  grows the horizon's coordinate radius (`2.00` → `2.06`), so `[2, 2.25)`
  straddles it.
- **The lanes' `log` and `exp` are LLVM's, the scalar ones Julia's**
  (`CODE.md`, "What step B1 built and measured"). The damped harmonic gauge's kernel on lanes is the scalar one to `19 ε`
  of the terms, not the `1–2 ε` of the other sources.
- **Two kinds of track, and only one predicts along a quadratic** (`CODE.md`, "What step B2 built and measured").
  `HorizonTrack.quadratic` is a `TrackedSpec`'s; a `FittedSpec`'s track is step
  8d's line, and every `:fitted` run is bit for bit what it was because its
  position is still `center_at(track_center(tr), t)`. Read a track's center
  through `track_position(tr, t)` or `track_center(tr, t)`, never through
  `c_find + v_est (t − t_find)` written out: on a quadratic track that is the
  new prediction alone, without the blend that keeps the center `C¹` at a find.
- **A binary's seed must know its acceleration** (`CODE.md`, "What step B2 built and measured"). The center-jump
  check refuses a find more than `G h/2` off the prediction, and a seed with a
  position and a velocity only predicts a `d = 3` orbit `2.4 G h/4` off at its
  first find a chunk later — refused. Pass `seed_track(…; acceleration)` from
  the orbit, or a short `max_interval` until four finds exist.
- **The tracked target's row runs on the sphere at the chunk's end**
  (`CODE.md`, "What step B2 built and measured"), built from the track before the row's find, and the checkpoint's
  `track_chunk` holds that track for it; a fitted run's holds the chunk's
  start. A change to when the row's sphere is built has to change both, or a
  restart is no longer the run (`checkpoint_tests.jl`'s tracked chain notices).
- **Negate a velocity as `zero(v) − v`, not `−v`, where bits matter**
  (`CODE.md`, "What step B2 built and measured"). `−v` turns a zero component into `−0.0`, which `boost` carries into the
  signs of its matrix's zero entries; the tracked target built from the seed is
  the case's background bit for bit only with `0 − v`, as the case's own
  `(−v, 0, 0)` is.
- **The plain superposition of two Kerr-Schild holes is not a 3+1 metric
  inside the horizons** (`CODE.md`, "What step B3 built and measured"). On the side of each hole that faces
  its companion the two shifts `2H l_i` cancel and `α² = −g_tt + β_i β^i < 0`: for
  an equal pair of total mass one at `d = 8` out to `0.52 M` from the hole's
  center, through the core sphere and half the layer. `binary_case` turns each
  hole's companions off within `4 M_B` of it (`companion = 4`, the default); with
  `companion = 0` the initial data's `sqrt` throws a `DomainError`. Check `α²` on
  the core sphere before trusting another superposition.
- **A hole's horizon is not centred on the hole in superposed data** (`CODE.md`, "What step B3 built and measured").
  The companion displaces it toward itself (`0.022 M` at `d = 8`), and a track
  that reads the found origin as the hole's center moves its target off the
  data's hole, or turns the offset into a velocity through the blend
  (`σ′ δ/Δt`). `evolve!` measures each hole's offset on the initial data
  (`reseed_holes!`) and corrects every find by it; the record's `holes[A]` has
  `origin` (the find's) and `track_center` (the hole's). Compare separations of
  the tracks, not of the found origins.
- **A harmonic pair's data and targets carry `Π` from `C_a = 0`**, in the
  superposition's type (`SuperposedMetric{…,C}`, `CODE.md`, "What step H4 has
  built"). A target built from that superposition by hand must keep its `C`, or
  the layers relax toward data that violate the gauge constraint.
- **Fitted holes' cache is filled hole by hole, each inside its own sphere**
  (`fill_target!` on a `HoleInteriors`), and refilled after every piece's
  geometry; a change to when a piece's geometry is built has to refill after it.
  Step 8f's and 8′'s levers are refused for several holes (`CODE.md`, "What step
  H4 has built").
- **The finder reports a stall as a success at `atol = 0`**, which every
  individual find passes, and it cannot tell a missing horizon from a slow
  one. A common find passes a positive tolerance and checks that its surface
  encloses both holes' surfaces (`common_horizon_row`); anything else that
  looks for a surface that may not exist must do the same. See `CODE.md`, "The
  common horizon and the handover".
- **A roll-on from zero is no source until `t_0`, by `nothing`**: `effective_source`
  hands the launch `nothing`, and every kernel path that evaluates a source must
  take `nothing` as the harmonic kind's zeros (`gauge_source`, `_source_value`,
  `check_gauge_source`). `t_0 = Inf` leaves the start to `rollon_separation`.
- **A case of one hole is not run through the path of several** (`CODE.md`, "What step B3 built and measured").
  `holes = (spec,)` is the single-hole case, bit for bit — its analytic source,
  its record — and the vector of tracks, the per-hole rows and the track-fed
  source start at `K = 2` (`case.interior isa HolesSpec`). A test of the K-hole
  path needs two holes.
- **`hole_mass(case.background)` throws on a superposition** (by design, `PLAN.md`'s units edge; `CODE.md`, "What step B3 built and measured"). Read each hole's `HoleSpec.mass`; the default
  rate of several holes is `4/M_A` of the lightest (`_case_mass`).
- **The composite kernel is the nearer hole's kernel bit for bit, and must
  stay so** (`CODE.md`, "What step B3 built and measured"): `acting_interior` returns one hole's whole interior by
  `ifelse`, and every branch of `gh_rhs_point!` then runs on it (`ia`). A
  composition that mixes two holes' numbers at a point — `min`, `max` of
  profiles — would break `holes_tests.jl`'s point-by-point claim and the
  single-hole arithmetic every hole was validated with; before merger the
  layers are disjoint and nothing needs mixing.
- **The composite source fed by the tracks runs away on a pair** (`CODE.md`, "What step B3 built and measured"). The source carries each hole at its track's velocity, the coordinates
  follow, and the track follows a horizon centroid that the data's junk moves: on
  the head-on pair every `source_feed = :tracks` row ended within `1 M` on the
  track's own refusals (`1/48` and `1/24`, either momentum), the predictions
  growing to `0.4–0.9` cells first. `source_feed = :seed` (the holes' Newtonian
  quadratics) holds it.
  It is the default `:tracks` because it is what Erik decided; a run that must
  reach its end passes `:seed`.
  The raw feed's harm is its lead — the track's quadratic carries the last finds'
  acceleration into the source — which amplified the junk's swing until a
  prediction failed the center-jump check; do not feed a source the track's
  acceleration.
- **A pre-empted `h200preq` job can end `FAILED`, not requeued** (`CODE.md`,
  "Checkpoint and restart"). Two rows (jobs 583003, 583004) got `SIGTERM` after `8–9 min`,
  their `srun` exited `143`, and the jobs ended `FAILED 15:0` with nothing
  requeued. Step B1's batch scripts resubmit themselves on `143` for this
  reason; a script without that branch has to be resubmitted by hand, and the
  row then continues from its last checkpoint. Read `sacct` for a job that
  vanished from `squeue` before its `40 M`.
- **A refined octant is not the refined full box** (`CODE.md`, "Reflecting faces: symmetry planes"). Compare an octant with its box on uniform meshes
  only (`test/reflection_tests.jl` does).
- **An octant's corner is in the core, and its stale data is not of definite
  parity** (`CODE.md`, "Reflecting faces: symmetry planes"). Never project or perturb the core; `add_noise!(; exclude)` skips it.
- **A Symmetry node failure requeues a job from scratch** (`CODE.md`, "Checkpoint and restart"): Slurm
  restarts it with no checkpoint unless the run has one, over its own log and
  appending to its CSV. Give every run longer than an hour `checkpoint=` and a
  `walltime=`. And inside a `while read` loop `ssh` eats the loop's stdin —
  use `ssh -n`. **A requeue can hit a run that has finished**. After an outage, read the CSV's last `t`
  before trusting a "failed" status. Correct the status by hand
  (`status = "finished"` and a `message` saying what happened), and keep the
  peak memory and wall time elsewhere, since the log is gone.

- **A test that evolves a hole is `@tier :gate`** (`CODE.md`, "The suite's
  tiers, and where each runs"). The quick tier keeps every claim at its
  cheapest instance and drops the rest, so a new testset that runs `evolve!`
  or `gh_solve` on a hole for more than a few seconds gets `@tier :gate
  @testset "…"`, and a loop over instances `@tier_each <tier expression>`, the
  cheapest instance `:quick` (TreeAMR's `TESTING.md`). A whole file goes to a
  tier in `test/test_groups.jl`. Unmarked is `quick`.
- **Every test file runs on its own after the helpers.** A definition that a
  second test file uses lives in `test/helpers/` (listed in
  `test/test_groups.jl`'s `TEST_HELPERS`), never in a test file, and a test
  file includes no other test file; `julia --project=test test/runtests.jl
  <file>` is the check (`CODE.md`, "The test files").

- **Run the quick tier locally before opening a pull request, and the gate
  before it is merged**: GitHub runs the quick tier on Linux only, so the
  local run is the only macOS run there is, and the gate is the
  bounds-checked gate tier (`CODE.md`, "The suite's tiers, and where each
  runs").
- **Before adding a test row anywhere, price it**: a new `q` or a new
  element type is a new kernel; a new background is a new dual pass; a
  resolution added to an interface sweep is `N⁴` of ghost filling. Before
  adding a test that differentiates a background, look at what
  `pointwise_backgrounds.jl` already computes in one pass (`CODE.md`,
  "What the suite costs, and where", and "Measured results", G3).

## Conventions

Match TreeAMR's, since the four packages are read together:

- 4-space indent, wrap at about 80–90 columns.
- `return` on the last line of any non-trivial function.
- `ntuple(d -> f(d), Val(3))` rather than comprehensions in
  kernel-adjacent code; states are `SVector{10}`, tensors `SMatrix{4,4}`.
- Unicode in mathematical contexts (`α`, `β`, `γ`, `Π`, `∂ₜ`, `Σ`).
- Keyword-heavy driver signatures with no default for anything the caller
  must think about; `T` as a leading positional argument defaulting to
  `Float64`, `backend` a keyword defaulting to `CPU()`.
- `ArgumentError`s say *why*, not just what.
- Docstrings are prose-first: what it is, then why, pointing at `CODE.md`.
- **Testset names are claims**, each opening with a comment naming the
  failure mode it guards.
- Spec-first: when the implementation shows `CODE.md` was wrong or
  incomplete, fix `CODE.md` to describe the current state,
  and record in `HISTORY.md` what changed, when and why — rather than
  diverging silently.
- `README.md`, `CLAUDE.md`, `CODE.md`, `PLAN.md` and `HISTORY.md` each
  open with a **table of contents** of links — the `##` and `###`
  headings for `CODE.md`, `PLAN.md` and `HISTORY.md`, the `##` headings
  only for `README.md` and `CLAUDE.md` — kept current. A heading added
  or renamed goes into it, linked by GitHub's anchor: lowercase, backticks and
  punctuation dropped (an en dash too), spaces to hyphens.

## Repository facts

- **The remote is `git@github.com:eschnett/TreeGeneralizedHarmonic.jl.git`**,
  and the rule from the siblings applies: work on a branch, and do not
  push, open a pull request, or merge to `main` without being asked. Each
  step lands on `main` only after review.
- `TODO.md`, when it appears, is Erik's personal to-do list. **Do not
  modify it.** It is gitignored.
- `CODE.md`, `HISTORY.md`, `SINGULARITY_HANDLING.md`, `PLAN.md`, `README.md`, `notes/`, `src/`,
  `test/`, `.github/` and this file are committed. `Manifest.toml` files,
  `bin/output/` and `docs/build/` are gitignored — no `Manifest.toml` is
  tracked, which is what makes the clean-checkout check above mean
  something.
- Sibling checkouts: `~/src/jl/TreeAMR` (the mesh; read its `CLAUDE.md`
  and `CODE.md` for the API and its sharp edges), `~/src/jl/TreeWave`
  and `~/src/jl/TreeHydro` (the other applications; copy the *patterns*
  of `precision.jl`, `device.jl`, `refinement.jl`, `bin/backend.jl`, the
  viewers and the thread workload — do not depend on them),
  `~/src/jl/SpacetimeMetrics` (the backgrounds),
  `~/src/jl/ApparentHorizonFinder` and `KorzynskiSpin` (the horizon
  diagnostics). `~/src/jl/GeneralizedHarmonicSecondOrder2`
  is the *origin* of `notes/`; the text to cite is in `notes/`.

- **Julia 1.13 is the floor and the only version CI runs**; the 1.11
  cells are not owed back (`CODE.md`, "File layout").
- **There is no `Manifest.toml`** (deliberately, and permanently: it is
  what makes the clean-checkout check mean something), and no `bin/`.
- **Never combine coverage with forced bounds checks on Linux** until a 1.13
  release is shown to carry the fix: the scheduled run's coverage cell checks
  bounds only where the code asks (`CODE.md`, "CI's cells and coverage").
