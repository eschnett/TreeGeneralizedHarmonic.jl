#!/bin/bash
#SBATCH --partition=amdq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=64
#SBATCH --time=3:00:00
#SBATCH --output=/mnt/beegfs/eschnetter/claude/s2-bands/%x-%j.out
# Where step S2's constraints beyond `4 M` grow with resolution (added 2026-12-12):
# the `t = 0` row of S2's start, on the brick or on the ball, in fine bands about
# each hole out past the brick's faces (`32`) to the ball's sphere (`96`). The
# start is `bench/symmetry_ball_s2.sh`'s, with XCTS stacked on the package's
# environment; the checkpoint goes to a scratch directory of its own.
#
#     sbatch --job-name=<row> bench/symmetry_s2_bands.sh brick|ball N MARGIN N_L [EXTRA…]
set -u
DOMAIN=$1 N=$2 MARGIN=$3 NL=$4
shift 4
BASE=/home/eschnetter/claude/ball-xcts
SRC=$BASE/TreeGeneralizedHarmonic
OUT=/mnt/beegfs/eschnetter/claude/s2-bands
XCTS_FILE=/mnt/beegfs/eschnetter/claude/ball-s2/d10p10.jls
d=$OUT/$SLURM_JOB_NAME
mkdir -p "$d/ck"
export PATH="$HOME/.juliaup/bin:$PATH" OPENBLAS_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
export JULIA_DEPOT_PATH="$BASE/depot-amd:$HOME/.julia"
export JULIA_CPU_TARGET="generic;znver2,clone_all;znver4,clone_all"
cd "$SRC"
case $DOMAIN in
brick) GEOM="L=32 roots=8" ;;
ball) GEOM="ball=32,64,96 ball_roots=8,4,2" ;;
*) echo "domain is brick or ball, got $DOMAIN"; exit 2 ;;
esac
BANDS=0.5,1,2,4,8,12,16,20,24,28,32,48,64,80,92,Inf
echo "$DOMAIN N=$N start $(date) node=$(hostname)"
JULIA_LOAD_PATH="@:$BASE/xctsenv:@stdlib" julia +1.13 -t 64 --project="$SRC" \
    test/binary_runs.jl chart=harmonic interior=fitted seed=rest $GEOM \
    radii=8,4,2,1,3/4 q=4 cfl=1/2 fit_cont=2 lmax_fit=8 mesh=follow floor_margin=1/4 \
    chunk=1 finder_N=16 spin=1 adm=1 d=10 N=$N margin=$MARGIN n_L=$NL bands=$BANDS \
    t_end=0 xcts="$XCTS_FILE" checkpoint=$d/ck out=$d name=bands-$SLURM_JOB_NAME \
    group=s2-bands "$@" > "$d/log" 2>&1
rc=$?
rm -rf "$d/ck"
echo "$DOMAIN N=$N exit $rc $(date)"
exit $rc
