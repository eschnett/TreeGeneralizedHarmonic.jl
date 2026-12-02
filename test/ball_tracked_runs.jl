# A tracked hole in the ball's cube (added 2026-12-02): one `evolve!` of harmonic
# Kerr at rest with a tracked interior on TreeMultiPatch's thirteen-patch ball —
# the finds, the track and, for `:fitted`, the fits interpolating the state
# through the atlas (`CODE.md`, "A hole in the cube") — and its record row by
# row. Run on Symmetry through `jobs/ball-tracked.toml`.
#
#     julia --project=. --threads=4 test/ball_tracked_runs.jl variant=fitted N=8 t_end=1/8
#
# Options, `key=value`:
#
# - `variant=fitted|damped` (the `FittedSpec`'s variant; default `fitted`),
#   `margin` (default 4), `n_L` (default 8), `fit_cont` (default 1), `depth` (the
#   `:fitted` initial data's `fit_initial_depth`, in cells; default 0);
#   `variant=sphere` is the untracked `:damped` sphere with the same radii and
#   ramp, the tracked `:damped` row's control: `r_1 = 1 − margin h`,
#   `r_0 = r_1 − n_L h`, `ρ_ramp = 1` (`FittedSpec`'s; the sphere's default is
#   `1/2`);
# - the ball `(2, 4, 6)` of roots `(8, 1, 1)`, `N` (default 8: `h = 1/16` in the
#   cube), `t_end` (default `1/8`), `chunk` (default `1/8`), the horizon's `hN`
#   (default 12) and `every` (default 1);
# - `save=<file>` serializes the final state and the record;
# - `chain=1` then runs the same case as a chain of one-chunk jobs restarted from
#   its checkpoints, which must be the run bit for bit — the track, the fits and
#   the finder's seed cross every restart — and exits non-zero otherwise;
# - `adapt=1` refines the cube about the hole (`cap`, `refine_tol` as in
#   `test/ball_regrid_runs.jl`) and regrids every chunk.

using TreeGeneralizedHarmonic, TreeAMR, Printf, Serialization
const TGH = TreeGeneralizedHarmonic
const TMP = TGH.TreeMultiPatch

rat(s) = (p = split(s, "/"); length(p) == 1 ? parse(Rational{Int}, s) :
                               parse(Int, p[1]) // parse(Int, p[2]))
const OPTS = Dict(split(a, "="; limit=2) |> x -> (x[1] => x[2]) for a in ARGS)
opt(k, d) = get(OPTS, k, d)

T = Float64
variant = Symbol(opt("variant", "fitted"))
N = parse(Int, opt("N", "8"))
t_end = T(rat(opt("t_end", "1/8")))
chunk = T(rat(opt("chunk", "1/8")))
adapt = opt("adapt", "0") == "1"
margin = parse(Int, opt("margin", "4"))
n_L = parse(Int, opt("n_L", "8"))
h = T(4) / (8 * N)                        # the cube's spacing: 2 Lc over 8 roots
depth = parse(Int, opt("depth", "0")) * h
spec = variant === :sphere ? nothing :
       FittedSpec(T; variant=variant, margin=margin, n_L=n_L,
                  fit_cont=parse(Int, opt("fit_cont", "1")))
hz = Horizon(T; every=parse(Int, opt("every", "1")), N=parse(Int, opt("hN", "12")),
             spin=false)
ref = adapt ? Refinement(T; refine_tol=T(rat(opt("refine_tol", "1/8"))),
                         coarsen_tol=T(rat(opt("refine_tol", "1/8"))) / 4,
                         maxlevel_cap=parse(Int, opt("cap", "1")),
                         floor_margin=T(1 // 4), ceiling_cells=1) : nothing
# The sphere's radii as the tracked geometry states them, `r_1 = 1 − m h` and a
# ramp of `n_L h` below it; `r_0` is lowered by ulps until the check's
# `r_1 − r_0 ≥ 2(G + 1) h` holds in floating point, as the tracked thickness
# `n_L h` does by construction.
r_1s = 1 - margin * h
r_0s = r_1s - n_L * h
while r_1s - r_0s < n_L * h
    global r_0s = prevfloat(r_0s)
end
case = variant === :sphere ?
       harmonic_kerr_case(T; halfwidth=6, r_0=r_0s, r_1=r_1s, ρ_ramp=one(T),
                          margin=margin, chunk=chunk, horizon=hz, refinement=ref) :
       harmonic_kerr_case(T; halfwidth=6, interior=spec, chunk=chunk, horizon=hz,
                          refinement=ref)
layout = TMP.ThirteenPatchBall(2, 4, 6, (8, 1, 1))
ops = Operators(prolongation=6, restriction=6, glue=6)
forest = TMP.layout_forest(T, layout; N=N)

println("variant=$variant N=$N t_end=$t_end chunk=$chunk adapt=$adapt " *
        "margin=$margin n_L=$n_L depth=$depth threads=$(Threads.nthreads())")
flush(stdout)
f(x) = x === nothing ? "—" : x isa AbstractFloat ? @sprintf("%.4e", x) : string(x)
t0 = time()
common = (layout=layout, q=4, ops=ops, chunk=chunk, t_end=t_end, adapt=adapt,
          regrid=adapt, fit_initial_depth=variant === :fitted ? depth : 0)
ok = try
    run = evolve!(T, case; forest=deepcopy(forest), common...)
    @printf("%.1f s, %d steps, %d regrids, %d blocks\n", time() - t0, run.nsteps,
            run.nregrids, run.nblocks)
    for r in run.records
        println("  t ", @sprintf("%.4f", r.t), "  blocks ", r.nblocks, "  h ", f(r.h),
                "  err ", f(r.err_l2), "/", f(r.err_linf),
                "  C_a ", f(r.gauge_l2), "/", f(r.gauge_linf),
                "  residual ", f(r.residual),
                "  hz ", f(get(r, :horizon_success, nothing)),
                "  r_mean ", f(get(r, :r_mean, nothing)),
                "  M_irr ", f(get(r, :M_irr, nothing)),
                "  fit ", f(get(r, :fit_valid, nothing)),
                "  track ", f(get(r, :track_center, nothing)),
                "  offset ", f(get(r, :track_offset, nothing)),
                "  layer_h ", f(get(r, :layer_h, nothing)),
                "  efolds ", f(get(r, :margin_efolds, nothing)))
    end
    # `save=<file>` keeps the final state and the record, so that two rows (the
    # tracked `:damped` layer and its sphere) can be compared point by point.
    haskey(OPTS, "save") && serialize(OPTS["save"], (; u=run.u, records=run.records))
    same = true
    if opt("chain", "0") == "1"
        t1 = time()
        pre = joinpath(mktempdir(), "run")
        ck = (checkpoint_path_prefix=pre, max_walltime_seconds=1e-9,
              checkpoint_sync_to_disk=false)
        out = evolve!(T, case; forest=deepcopy(forest), common..., ck...)
        jobs = 1
        while !out.finished
            out = evolve!(T, case; common..., restart_file=latest_checkpoint(pre),
                          ck...)
            jobs += 1
        end
        cmp = (u=isequal(out.u, run.u), mesh=out.forest.leaves == run.forest.leaves,
               records=isequal(out.records, run.records),
               counts=(out.nsteps, out.nregrids) == (run.nsteps, run.nregrids))
        @printf("chain of %d jobs, %.1f s: %s\n", jobs, time() - t1, cmp)
        same = all(values(cmp))
    end
    same
    true
catch e
    println("FAILED after ", @sprintf("%.1f", time() - t0), " s: ",
            sprint(showerror, e)[1:min(end, 2000)])
    for (i, fr) in enumerate(stacktrace(catch_backtrace()))
        i > 25 && break
        println("  ", fr)
    end
    false
end
flush(stdout)
exit(ok ? 0 : 1)
