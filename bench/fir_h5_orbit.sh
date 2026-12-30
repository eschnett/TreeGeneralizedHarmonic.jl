#!/bin/bash
#SBATCH --account=def-eschnett
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=800G
#SBATCH --time=3:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/eschnett/claude/h5orbit/%x-%j.out
# Step H5's orbiting pair on Fir (added 2026-12-17): `bench/symmetry_h5_orbit.sh`'s
# `run` on one node of four H100s, as a race against Symmetry's queue. The start
# (`t = 0` checkpoint) is written on Symmetry and copied into `$OUT/ROW/ck`; the
# tree and `gpuenv` are Symmetry's copies (TreeAMR 0.3.12, CUDA 6.4.2, MPICH_jll
# forked on the node), the depot on scratch and standalone (the home quota is small, and a
# `Pkg.gc` over `~/.julia` removed packages that only this manifest used).
#
#     sbatch [Slurm options] bench/fir_h5_orbit.sh ROW N MARGIN N_L [RANKS]
#
# Three orbits (`T_END=663`, 3 × 221 M) are a chain of 12-hour jobs with
# `WALLTIME=40000`, about 155 M each at 257 s/M on four H100s:
#
#     sbatch --time=12:00:00 --export=ALL,T_END=663,WALLTIME=40000 \
#         --dependency=afterany:<previous> bench/fir_h5_orbit.sh s96 24 16 20 4
#
# On Rorqual (added 2026-12-21) the paths are the same; its nodes have 64 cores and
# 500 GB, its juliaup channel is `release`, and compute nodes have no internet:
#
#     sbatch --cpus-per-task=64 --mem=400G --time=12:00:00 \
#         --export=ALL,JL=release,T_END=663,WALLTIME=40000 bench/fir_h5_orbit.sh ...
#
# `T_END` (default `3`) is the run's end and `WALLTIME` (default `8400`) the seconds
# of `evolve!` before it checkpoints and exits 3; `EXTRA` adds options.
set -u
ROW=$1 N=$2 MARGIN=$3 NL=$4 RANKS=${5:-4}
BASE=/home/eschnett/claude/h5orbit
SRC=$BASE/TreeGeneralizedHarmonic
OUT=/scratch/eschnett/claude/h5orbit
d=$OUT/$ROW
mkdir -p "$d/ck"
export PATH="$HOME/.juliaup/bin:$PATH" OPENBLAS_NUM_THREADS=1
export JULIA_DEPOT_PATH="$OUT/depot"
JL=${JL:-1.13}   # the juliaup channel (Rorqual has `release`)
. "$SRC/bench/simwatch.sh"
cd "$SRC"
echo "run $ROW start $(date) node=$(hostname) restart=${SLURM_RESTART_COUNT:-0}"
# A chain of jobs (`--dependency=afterany`) may hold more jobs than the run needs:
# one that finds the CSV's last row at `T_END` leaves the finished run alone.
if [ -f "$d/binary.csv" ] && awk -F, -v te="${T_END:-3}" \
        'END { split(te, f, "/"); t = (2 in f) ? f[1] / f[2] : f[1]; exit !($1 + 1e-9 >= t) }' \
        "$d/binary.csv"; then
    echo "run $ROW is at t_end = ${T_END:-3}; nothing to do"; exit 0
fi
# Without a checkpoint the run script would start afresh from the superposed data.
if ! ls "$d/ck"/*.h5 >/dev/null 2>&1; then
    echo "run $ROW has no checkpoint in $d/ck: copy the start there first"
    simwatch_mark "$d" failed "no checkpoint in $d/ck"; exit 4
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ARGS="chart=harmonic interior=fitted orbit=1 d=10 ball=32,64,700 ball_roots=8,4,16 ball_grading=200,1 ball_symmetry=half_bitant xcts_blend=450,600 radii=8,4,2,1,3/4 q=4 cfl=1/2 fit_cont=2 lmax_fit=8 mesh=follow floor_margin=1/4 chunk=1 finder_N=16 spin=1 adm=1 group=h5 checkpoint_every=2 N=$N margin=$MARGIN n_L=$NL checkpoint=$d/ck out=$d name=h5-$ROW ${EXTRA:-}"
t0=$(date +%s)
julia +$JL -t 8 --project="$BASE/gpuenv" -e 'using CUDA, MPI, TreeGeneralizedHarmonic; CUDA.versioninfo()' >> "$d/log" 2>&1
echo "precompiled in $(( $(date +%s) - t0 )) s"
export HYDRA_LAUNCHER=fork MPIR_CVAR_CH4_SHM_POSIX_RELEASE_GATHER_ENABLE=0 OMP_NUM_THREADS=1
julia +$JL --startup-file=no --project="$BASE/gpuenv" "$BASE/mpiexec.jl" -n "$RANKS" \
    julia +$JL -t 8 --project="$BASE/gpuenv" test/binary_runs.jl $ARGS backend=cuda \
    mpi=true deviceaware=false t_end=${T_END:-3} find_interval=1/4 walltime=${WALLTIME:-8400} \
    >> "$d/log" 2>&1
rc=$?
[ $rc -eq 0 ] || [ $rc -eq 3 ] || simwatch_mark "$d" failed "exit code $rc on $(hostname)"
echo "run $ROW exit $rc $(date)"
exit $rc
