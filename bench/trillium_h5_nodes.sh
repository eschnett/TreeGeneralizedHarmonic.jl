#!/bin/bash
#SBATCH --account=def-eschnett
#SBATCH --partition=compute_full_node
#SBATCH --nodes=2
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --time=23:30:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/eschnett/claude/h5-128/%x-%j.out
# Step H5's orbiting pair on several Trillium nodes of four H100s each, a rank a GPU
# (added 2026-12-30), for the `1/128` row, which one node cannot hold. Submitted from
# `trig-login01`:
#
#     sbatch [Slurm options] bench/trillium_h5_nodes.sh ROW N MARGIN N_L T_END WALLTIME
#
# As `bench/fir_h5_orbit.sh`: a chain of jobs, each continuing from the newest
# checkpoint in `$OUT/ROW/ck`, exit code 3 at `WALLTIME`. The ranks are Slurm's over
# the site's Open MPI through mpi_abi_wrapper, which MPICH_jll cannot replace between
# nodes (no InfiniBand), so Julia is the copy patched to load the site's libraries, and
# `StdEnv/2023` must be loaded (without it Open MPI picks PSM3 and hangs). The messages
# are staged on the host. `/home` is read-only here and there is no internet: the depot
# on scratch is built on `trig-login01` with the same Julia.
set -u
ROW=$1 N=$2 MARGIN=$3 NL=$4 T_END=$5 WALLTIME=$6
BASE=/home/eschnett/claude/h5-128
SRC=$BASE/TreeGeneralizedHarmonic
OUT=/scratch/eschnett/claude/h5-128
d=$OUT/$ROW
mkdir -p "$d/ck"
set +u; module load StdEnv/2023; set -u
export PATH=/home/eschnett/claude/julia-1.13.4-trillium/bin:$PATH
export JULIA_DEPOT_PATH=/scratch/eschnett/claude/h5orbit/depot JULIA_PKG_OFFLINE=true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
. "$SRC/bench/simwatch.sh"
cd "$SRC"
echo "run $ROW start $(date) nodes=$SLURM_JOB_NODELIST ranks=$SLURM_NTASKS"
if [ -f "$d/binary.csv" ] && awk -F, -v te="$T_END" \
        'END { split(te, f, "/"); t = (2 in f) ? f[1] / f[2] : f[1]; exit !($1 + 1e-9 >= t) }' \
        "$d/binary.csv"; then
    echo "run $ROW is at t_end = $T_END; nothing to do"; exit 0
fi
if ! ls "$d/ck"/*.h5 >/dev/null 2>&1; then
    echo "run $ROW has no checkpoint in $d/ck: copy the start there first"
    simwatch_mark "$d" failed "no checkpoint in $d/ck"; exit 4
fi
ARGS="chart=harmonic interior=fitted orbit=1 d=10 ball=32,64,700 ball_roots=8,4,16 ball_grading=200,1 ball_symmetry=half_bitant xcts_blend=450,600 radii=8,4,2,1,3/4 q=4 cfl=1/2 fit_cont=2 lmax_fit=8 mesh=follow floor_margin=1/4 chunk=1 finder_N=16 spin=1 adm=1 group=h5 checkpoint_every=2 N=$N margin=$MARGIN n_L=$NL checkpoint=$d/ck out=$d name=h5-$ROW"
srun --mpi=pmix --cpu-bind=cores --gpu-bind=none bash -c '
    export CUDA_CACHE_PATH=${SLURM_TMPDIR:-/tmp}/nv-$SLURM_LOCALID; mkdir -p "$CUDA_CACHE_PATH"
    exec julia --startup-file=no -t 8 --project='"$BASE/gpuenv"' test/binary_runs.jl "$@"' _ \
    $ARGS backend=cuda mpi=true deviceaware=false t_end="$T_END" find_interval=1/4 \
    walltime="$WALLTIME" >> "$d/log" 2>&1
rc=$?
[ $rc -eq 0 ] || [ $rc -eq 3 ] || simwatch_mark "$d" failed "exit code $rc on $(hostname)"
echo "run $ROW exit $rc $(date)"
exit $rc
