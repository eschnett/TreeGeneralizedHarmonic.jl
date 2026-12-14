# Regridding and checkpoints on the ball (holes in the cube, added 2026-12-01):
# one adaptive `evolve!` on TreeMultiPatch's thirteen-patch ball, its record row
# by row, and then the same run as a chain of jobs of one chunk each, restarted
# from its checkpoints, compared with it bit for bit (`CODE.md`, "A hole in the
# cube"). Too long for the suite at a size where the cube refines around a hole,
# so it is a script, run on Symmetry through `jobs/ball-regrid.toml`.
#
#     julia --project=. --threads=4 test/ball_regrid_runs.jl case=hole t_end=1/2
#
# Options, `key=value`:
#
# - `case=wave|hole`: `wave` is the Teukolsky wave of amplitude `A` (default
#   `1/100`) and width `width` (default `1/4`) on the ball `(1, 2, 4)` of roots
#   `(8, 1, 1)`, whose cube's middle `4³` roots may refine at `N = 8` (the outer
#   two rings are on a glued face or read by the glue; TreeAMR's `kept_blocks`); `hole` is harmonic
#   Kerr of mass `1` at rest with the `:damped` sphere `r_0 = 1/4`, `r_1 = 3/4`,
#   margin `4`, on the ball `(2, 4, 6)` of roots `(8, 1, 1)`, `h = 1/16` in the cube
#   at `N = 8`, whose middle `4³` roots may refine there (`6³` at `N = 16`);
# - `N` (default 8), `t_end` (default `1/2`), `chunk` (default `1/4`);
# - `cap` (`maxlevel_cap`, default 1), `refine_tol` (default `2/5`),
#   `coarsen_tol` (default `refine_tol/4`);
# - `chain=0` skips the chain.
#
# It exits non-zero when the chain is not the uninterrupted run.

using TreeGeneralizedHarmonic, TreeAMR, Printf
const TGH = TreeGeneralizedHarmonic
const TMP = TGH.TreeMultiPatch

rat(s) = (p = split(s, "/"); length(p) == 1 ? parse(Rational{Int}, s) :
                               parse(Int, p[1]) // parse(Int, p[2]))
const OPTS = Dict(split(a, "="; limit=2) |> x -> (x[1] => x[2]) for a in ARGS)
opt(k, d) = get(OPTS, k, d)

T = Float64
which = opt("case", "hole")
N = parse(Int, opt("N", "8"))
t_end = T(rat(opt("t_end", "1/2")))
chunk = T(rat(opt("chunk", "1/4")))
cap = parse(Int, opt("cap", "1"))
rtol = T(rat(opt("refine_tol", "2/5")))
ctol = haskey(OPTS, "coarsen_tol") ? T(rat(OPTS["coarsen_tol"])) : rtol / 4
dochain = opt("chain", "1") != "0"

ref = Refinement(T; refine_tol=rtol, coarsen_tol=ctol, maxlevel_cap=cap,
                 floor_margin=T(1 // 4), ceiling_cells=1)
case, layout = if which == "wave"
    layout = TMP.ThirteenPatchBall{T}(1, 2, 4, (8, 1, 1))
    bg = TeukolskyWave(T; amplitude=T(rat(opt("A", "1/100"))),
                       width=T(rat(opt("width", "1/4"))))
    (TGH.with_refinement(ball_case(T, bg; layout=layout, ε_KO=T(1 // 2), γ0=one(T),
                                   γ2=zero(T)), ref), layout)
elseif which == "hole"
    layout = TMP.ThirteenPatchBall(2, 4, 6, (8, 1, 1))
    c = harmonic_kerr_case(T; halfwidth=6, r_0=T(1 // 4), r_1=T(3 // 4), chunk=chunk,
                           margin=4)
    (TGH.with_refinement(c, ref), layout)
else
    error("case=$which: the cases are wave and hole")
end
ops = Operators(prolongation=6, restriction=6, glue=6)
forest = TMP.layout_forest(T, layout; N=N)
common = (layout=layout, q=4, ops=ops, chunk=chunk, adapt=true, regrid=true,
          t_end=t_end)

println("case=$which N=$N t_end=$t_end chunk=$chunk cap=$cap refine_tol=$rtol " *
        "coarsen_tol=$ctol threads=$(Threads.nthreads())")
t0 = time()
run = evolve!(T, case; forest=deepcopy(forest), common...)
@printf("adaptive: %.1f s, %d steps, %d regrids, %d blocks\n", time() - t0, run.nsteps,
        run.nregrids, run.nblocks)
for r in run.records
    @printf("  t %.4f  blocks %4d  levels %s  h %.5f  dt %.5f  τ_max %.3f  C_a %.3e/%.3e  err %.3e/%.3e  residual %.3e  drift %.3e\n",
            r.t, r.nblocks, string(r.levels), r.h, r.dt, r.τ_max, r.gauge_l2,
            r.gauge_linf, r.err_l2, r.err_linf, r.residual, r.drift)
end
cubelevels = [level(k) for k in run.forest.leaves if patch(run.forest, k) == 1]
println("the cube's blocks by level: ",
        [count(==(l), cubelevels) for l in 0:maximum(cubelevels)])
flush(stdout)

ok = true
if dochain
    t1 = time()
    pre = joinpath(mktempdir(), "run")
    ck = (checkpoint_path_prefix=pre, max_walltime_seconds=1e-9,
          checkpoint_sync_to_disk=false)
    out = evolve!(T, case; forest=deepcopy(forest), common..., ck...)
    jobs = 1
    while !out.finished
        global out = evolve!(T, case; common..., restart_file=latest_checkpoint(pre),
                             ck...)
        global jobs += 1
    end
    same = (u=isequal(out.u, run.u), mesh=out.forest.leaves == run.forest.leaves,
            records=isequal(out.records, run.records),
            counts=(out.nsteps, out.nregrids) == (run.nsteps, run.nregrids))
    @printf("chain of %d jobs, %.1f s: %s\n", jobs, time() - t1, same)
    # A restart without the layout is not the run, and is refused.
    refused = try
        evolve!(T, case; q=4, ops=ops, chunk=chunk, adapt=true, regrid=true,
                t_end=t_end + chunk, restart_file=latest_checkpoint(pre))
        false
    catch e
        e isa ArgumentError || rethrow()
        println("without the layout: ", sprint(showerror, e)[1:min(end, 300)])
        true
    end
    global ok = all(values(same)) && refused
end
@printf("done %.1f s: %s\n", time() - t0, ok ? "the chain is the run" : "FAILED")
exit(ok ? 0 : 1)
