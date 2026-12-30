#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --open-mode=append
#SBATCH --output=/mnt/beegfs/eschnetter/claude/h5orbit/%x-%j.out
# Step H5's orbiting pair on Symmetry (added 2026-12-16): the `d = 10` pair from
# XCTS's `p = 10` solution with momenta, on the 13-patch ball reduced by the half
# turn about `z` and the mirror in `z`, its sphere at `700` beyond three orbits'
# reach, the outer shells graded. Two jobs per row, as `bench/symmetry_ball_s2.sh`:
# the start on an AMD CPU node, where XCTS evaluates the solution (`start`), and the
# run from it on H200s (`run`): one GPU, or `RANKS` of them over MPICH_jll forked
# on the node (host staging).
#
#     sbatch [Slurm options] bench/symmetry_h5_orbit.sh start|run ROW N MARGIN N_L [RANKS]
#
# `T_END` (default `20`) is the run's end, `EXTRA` adds options to both.
# `WALLTIME` (default `40000`) is a run job's seconds of `evolve!`.
#
# The ball `(32, 64, 700)` of roots `(8, 4, 16)` is step S2's cube and inner shells,
# its outer shells uniform at a root of `10.3` out to `Rg = 200` (`M/2` at
# `N = 24`, `M` at `N = 12`) and growing by `e` a root beyond, the last root
# `308` wide. The data are blended into the superposition from `450` to `600`,
# where the outer spacing is `5–13` at `N = 24`.
#
# The code and its environments are under `$BASE` (made by hand: the branch with its
# `Manifest.toml`; `xctsenv`, XCTS from `../ball-xcts/src/XCTS-main` stacked on the
# branch's; `gpuenv`, the branch with CUDA and MPI). Each architecture compiles into
# a depot of its own stacked on `~/.julia`. The row's output is `$OUT/ROW`, with
# `simwatch.toml`; a `run` that stops at its wall time exits 3 and continues when
# resubmitted.
set -u
MODE=$1 ROW=$2 N=$3 MARGIN=$4 NL=$5 RANKS=${6:-1}
BASE=/home/eschnetter/claude/h5orbit
SRC=$BASE/TreeGeneralizedHarmonic
OUT=/mnt/beegfs/eschnetter/claude/h5orbit
XCTS_FILE=${XCTS_FILE:-$OUT/d10v/sol.h5}   # the solution a start reads (d10v0.1735: the momenta raised to J ≈ 0.97)
d=$OUT/$ROW
mkdir -p "$d/ck"
export PATH="$HOME/.juliaup/bin:$PATH" OPENBLAS_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
. "$SRC/bench/simwatch.sh"
cd "$SRC"
echo "$MODE $ROW start $(date) node=$(hostname) restart=${SLURM_RESTART_COUNT:-0}"
ARGS="chart=harmonic interior=fitted orbit=1 d=10 ball=32,64,700 ball_roots=8,4,16 ball_grading=200,1 ball_symmetry=half_bitant xcts_blend=450,600 radii=8,4,2,1,3/4 q=4 cfl=1/2 fit_cont=2 lmax_fit=8 mesh=follow floor_margin=1/4 chunk=1 finder_N=16 spin=1 adm=1 group=h5 checkpoint_every=2 N=$N margin=$MARGIN n_L=$NL checkpoint=$d/ck out=$d name=h5-$ROW ${EXTRA:-}"
case $MODE in
start)
    export JULIA_DEPOT_PATH="$BASE/depot-amd:$HOME/.julia"
    export JULIA_CPU_TARGET="generic;znver2,clone_all;znver4,clone_all"
    if ls "$d/ck"/*.h5 >/dev/null 2>&1; then
        echo "$ROW has its start"; exit 0
    fi
    JULIA_LOAD_PATH="@:$BASE/xctsenv:@stdlib" julia +1.13 -t "${SLURM_CPUS_PER_TASK:-64}" \
        --project="$SRC" test/binary_runs.jl $ARGS t_end=0 xcts="$XCTS_FILE" >> "$d/log" 2>&1
    rc=$?
    [ $rc -eq 0 ] || simwatch_mark "$d" failed "the start failed (exit $rc) on $(hostname)"
    ;;
run)
    export JULIA_DEPOT_PATH="$BASE/depot-h200:$HOME/.julia"
    # As `bench/fir_h5_orbit.sh` (added 2026-12-23): a chained job leaves a finished run
    # alone, and without a checkpoint the script would start from the superposed data.
    if [ -f "$d/binary.csv" ] && awk -F, -v te="${T_END:-20}" \
            'END { split(te, f, "/"); t = (2 in f) ? f[1] / f[2] : f[1]; exit !($1 + 1e-9 >= t) }' \
            "$d/binary.csv"; then
        echo "run $ROW is at t_end = ${T_END:-20}; nothing to do"; exit 0
    fi
    if ! ls "$d/ck"/*.h5 >/dev/null 2>&1; then
        echo "run $ROW has no checkpoint in $d/ck"
        simwatch_mark "$d" failed "no checkpoint in $d/ck"; exit 4
    fi
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    if [ "$RANKS" -eq 1 ]; then
        julia +1.13 -t 8 --project="$BASE/gpuenv" test/binary_runs.jl $ARGS backend=cuda \
            t_end=${T_END:-20} find_interval=1/4 walltime=${WALLTIME:-40000} >> "$d/log" 2>&1
    else
        export HYDRA_LAUNCHER=fork MPIR_CVAR_CH4_SHM_POSIX_RELEASE_GATHER_ENABLE=0 OMP_NUM_THREADS=1
        julia +1.13 --startup-file=no --project="$BASE/gpuenv" "$BASE/mpiexec.jl" -n "$RANKS" \
            julia +1.13 -t 8 --project="$BASE/gpuenv" test/binary_runs.jl $ARGS backend=cuda \
            mpi=true deviceaware=false t_end=${T_END:-20} find_interval=1/4 walltime=${WALLTIME:-40000} \
            >> "$d/log" 2>&1
    fi
    rc=$?
    [ $rc -eq 0 ] || [ $rc -eq 3 ] || simwatch_mark "$d" failed "exit code $rc on $(hostname)"
    ;;
*)
    echo "mode is start or run, got $MODE"; exit 2 ;;
esac
echo "$MODE $ROW exit $rc $(date)"
exit $rc
