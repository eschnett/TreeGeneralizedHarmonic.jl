#!/bin/bash
#SBATCH --account=def-eschnett
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/eschnett/claude/xcts-s1/%x-%j.out
# Step S2's pair on the 13-patch ball (added 2026-12-10; `PLAN.md`, step H5's
# prerequisites, "the pair's data on the ball"): the `d = 10` pair from S1's `p = 10`
# XCTS solution, run as step S2's brick rows were (`~/claude/xcts-s1/src/s2evo.sh` on
# Trillium) with the box `[−32, 32]³` replaced by the cube of the ball
# `(Lc, Rm, R1) = (32, 64, 96)`: the same mesh in the cube, block for block, and the
# outer sphere at `96`, frozen at the superposition's `t = 0` data, which no signal
# from it carries to within `76` of the center by `20 M`.
#
# Each line of `$OUT/list.txt` is `label N margin n_L xcts-file d`. A row with no
# checkpoint yet writes its start first, `t_end = 0 xcts=<file>`, in the environment
# `$XENV` stacked on the package's (XCTS, HexCGSEM and HexMeshes, whose sources are
# local paths; `bench/xcts_metric.jl`); then it continues from the newest checkpoint
# without XCTS. A row that stops at `walltime` exits 3, and the same job resubmitted
# continues it. `$OUT/threads`, `$OUT/tend` and `$OUT/find` as in `s2evo.sh`.
#
# Submit it so that SimWatch shows each row while it waits (`bench/simwatch.sh`):
#
#     . bench/simwatch.sh
#     j=$(sbatch --export=NONE --parsable --job-name=ballh48 bench/trillium_ball_s2.sh)
#     simwatch_queued /scratch/eschnett/claude/xcts-s1/ballh48/p10 ball-ballh48-p10 "$j"
set -u
BASE=/home/eschnett/claude/xcts-s1/ball
SRC=$BASE/TreeGeneralizedHarmonic
XENV=$BASE/xctsenv
OUT=/scratch/eschnett/claude/xcts-s1/$SLURM_JOB_NAME
THREADS=$(cat "$OUT/threads" 2>/dev/null || echo 96)
TEND=$(cat "$OUT/tend" 2>/dev/null || echo 20)
FIND=$(cat "$OUT/find" 2>/dev/null || echo 1/4)
export PATH="$HOME/.juliaup/bin:$PATH" OPENBLAS_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
cd "$SRC"
. "$SRC/bench/simwatch.sh"
echo "start $(date) node=$(hostname) restart=${SLURM_RESTART_COUNT:-0} $(julia --version)"
ARGS="chart=harmonic interior=fitted seed=rest ball=32,64,96 ball_roots=8,4,2 radii=8,4,2,1,3/4 q=4 cfl=1/2 fit_cont=2 lmax_fit=8 mesh=follow floor_margin=1/4 chunk=1 finder_N=16 spin=1 adm=1 group=ball-s2 checkpoint_every=2"
pids=()
while read -r label N margin nL src dsep; do
    [ -z "$label" ] && continue
    d="$OUT/$label"; mkdir -p "$d/ck"
    run="julia -t $THREADS --project=$SRC test/binary_runs.jl $ARGS d=${dsep:-10} N=$N margin=$margin n_L=$nL checkpoint=$d/ck out=$d name=ball-$SLURM_JOB_NAME-$label"
    (   if ! ls "$d/ck"/*.h5 >/dev/null 2>&1; then
            JULIA_LOAD_PATH="@:$XENV:@stdlib" $run t_end=0 xcts=$src >> "$d/log" 2>&1 ||
                { echo "$label start failed $(date)"
                  simwatch_mark "$d" failed "the start from $src failed on $(hostname)"
                  exit 1; }
        fi
        $run t_end=$TEND find_interval=$FIND walltime=38000 >> "$d/log" 2>&1
        rc=$?
        # 3 is the wall-time stop, which the run reports itself.
        [ $rc -eq 0 ] || [ $rc -eq 3 ] ||
            simwatch_mark "$d" failed "exit code $rc on $(hostname)"
        echo "$label exit $rc $(date)" ) &
    pids+=($!)
    sleep 5
done < "$OUT/list.txt"
wait "${pids[@]}"
echo "end $(date)"
