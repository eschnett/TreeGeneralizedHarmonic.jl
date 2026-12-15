#!/bin/bash
#SBATCH --partition=amdq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=64
#SBATCH --time=6:00:00
#SBATCH --output=/mnt/beegfs/eschnetter/claude/graded-ball/%x-%j.out
# The outer shells' graded radius (TreeMultiPatch 0.1.4; added 2026-12-13): the
# Teukolsky wave through the knee of a graded ball and of the same ball ungraded,
# at three resolutions side by side on one node (`test/ball_runs.jl`), so that
# the error's convergence across the knee can be read in its radial bins.
#
#     sbatch --job-name=<label> bench/symmetry_graded_ball.sh "<ball options>"
set -u
BALL=$1
BASE=/home/eschnetter/claude/ball-xcts
SRC=$BASE/TreeGeneralizedHarmonic
OUT=/mnt/beegfs/eschnetter/claude/graded-ball/$SLURM_JOB_NAME
mkdir -p "$OUT"
export PATH="$HOME/.juliaup/bin:$PATH" OPENBLAS_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
export JULIA_DEPOT_PATH="$BASE/depot-amd:$HOME/.julia"
export JULIA_CPU_TARGET="generic;znver2,clone_all;znver4,clone_all"
cd "$SRC"
echo "start $(date) node=$(hostname) ball: $BALL"
pids=()
for nt in "8 8" "12 16" "16 40"; do
    set -- $nt
    julia +1.13 -t "$2" --project="$SRC" test/ball_runs.jl case=teukolsky $BALL N=$1 \
        t_end=10 chunk=1/2 out="$OUT/N$1" group=graded-ball name="$SLURM_JOB_NAME-N$1" \
        > "$OUT/N$1.log" 2>&1 &
    pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
echo "exit $rc $(date)"
exit $rc
