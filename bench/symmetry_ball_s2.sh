#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --open-mode=append
#SBATCH --output=/mnt/beegfs/eschnetter/claude/ball-s2/%x-%j.out
# Step S2's pair on the 13-patch ball on Symmetry (added 2026-12-11): the rows of
# `bench/trillium_ball_s2.sh`, the same options, in two jobs per row — the start
# on an AMD CPU node, where XCTS evaluates the solution (`start`), and the run from
# it on H200s (`run`): one GPU, or `RANKS` of them over MPICH_jll forked on the node
# (host staging), as `jobs/ball-gpu.toml`'s `pair-gpu-n2`.
#
#     sbatch [Slurm options] bench/symmetry_ball_s2.sh start|run ROW N MARGIN N_L [RANKS]
#
# `EXTRA` (exported to the job) adds options to both, as `EXTRA="xcts_blend=64,88"`
# for a start blended into the superposition short of the sphere (added 2026-12-13).
#
# The code and its environments are under `$BASE` (made by hand: the branch with its
# `Manifest.toml`; `xctsenv`, XCTS, HexCGSEM and HexMeshes developed from copies in
# `src/`, stacked on the branch's; `gpuenv`, the branch with CUDA and MPI, copied from
# SimLaunch's `ball-gpu` study). Each architecture compiles into a depot of its own
# stacked on `~/.julia` (`CLAUDE.md`, the `symmetry-hpc` skill). The row's output is
# `$OUT/ROW`, with `simwatch.toml`; a `run` that stops at its wall time exits 3 and
# continues when resubmitted.
set -u
MODE=$1 ROW=$2 N=$3 MARGIN=$4 NL=$5 RANKS=${6:-1}
BASE=/home/eschnetter/claude/ball-xcts
SRC=$BASE/TreeGeneralizedHarmonic
OUT=/mnt/beegfs/eschnetter/claude/ball-s2
XCTS_FILE=$OUT/d10p10.jls
d=$OUT/$ROW
mkdir -p "$d/ck"
export PATH="$HOME/.juliaup/bin:$PATH" OPENBLAS_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
. "$SRC/bench/simwatch.sh"
cd "$SRC"
echo "$MODE $ROW start $(date) node=$(hostname) restart=${SLURM_RESTART_COUNT:-0}"
ARGS="chart=harmonic interior=fitted seed=rest ball=32,64,96 ball_roots=8,4,2 radii=8,4,2,1,3/4 q=4 cfl=1/2 fit_cont=2 lmax_fit=8 mesh=follow floor_margin=1/4 chunk=1 finder_N=16 spin=1 adm=1 group=ball-s2 checkpoint_every=2 d=10 N=$N margin=$MARGIN n_L=$NL checkpoint=$d/ck out=$d name=ball-sym-$ROW ${EXTRA:-}"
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
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    if [ "$RANKS" -eq 1 ]; then
        julia +1.13 -t 8 --project="$BASE/gpuenv" test/binary_runs.jl $ARGS backend=cuda \
            t_end=20 find_interval=1/4 walltime=40000 >> "$d/log" 2>&1
    else
        export HYDRA_LAUNCHER=fork MPIR_CVAR_CH4_SHM_POSIX_RELEASE_GATHER_ENABLE=0 OMP_NUM_THREADS=1
        julia +1.13 --startup-file=no --project="$BASE/gpuenv" "$BASE/mpiexec.jl" -n "$RANKS" \
            julia +1.13 -t 8 --project="$BASE/gpuenv" test/binary_runs.jl $ARGS backend=cuda \
            mpi=true deviceaware=false t_end=20 find_interval=1/4 walltime=40000 >> "$d/log" 2>&1
    fi
    rc=$?
    [ $rc -eq 0 ] || [ $rc -eq 3 ] || simwatch_mark "$d" failed "exit code $rc on $(hostname)"
    ;;
*)
    echo "mode is start or run, got $MODE"; exit 2 ;;
esac
echo "$MODE $ROW exit $rc $(date)"
exit $rc
