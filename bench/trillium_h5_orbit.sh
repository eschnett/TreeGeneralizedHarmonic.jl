#!/bin/bash
#SBATCH --account=def-eschnett
#SBATCH --partition=compute_full_node
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --time=24:00:00
#SBATCH --open-mode=append
#SBATCH --output=/scratch/eschnett/claude/h5orbit/%x-%j.out
# Step H5's orbiting pair on a Trillium node of four H100s (added 2026-12-22):
# `bench/fir_h5_orbit.sh` with this cluster's settings, submitted from `trig-login01`:
#
#     sbatch [Slurm options] bench/trillium_h5_orbit.sh ROW N MARGIN N_L T_END WALLTIME
#
# Trillium's `sbatch` passes no environment on (`--export=NONE`), so the end and the
# seconds of `evolve!` are arguments; a 24-hour job takes `WALLTIME=82000`, about 315 M.
# `/home` is read-only in a job, so the driver's compute cache goes to `$SLURM_TMPDIR`,
# and there is no internet: the depot on scratch is built on `trig-login01`, whose CPU
# and GPUs are the nodes'.
export T_END=$5 WALLTIME=$6 JULIA_PKG_OFFLINE=true
export CUDA_CACHE_PATH=${SLURM_TMPDIR:-/tmp}/nv
mkdir -p "$CUDA_CACHE_PATH"
exec bash /home/eschnett/claude/h5orbit/TreeGeneralizedHarmonic/bench/fir_h5_orbit.sh \
    "$1" "$2" "$3" "$4" 4
