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
#   `margin` (default 4), `n_L` (default 8), `fit_cont` (default 1);
# - the ball `(2, 4, 6)` of roots `(8, 1, 1)`, `N` (default 8: `h = 1/16` in the
#   cube), `t_end` (default `1/8`), `chunk` (default `1/8`), the horizon's `hN`
#   (default 12) and `every` (default 1);
# - `adapt=1` refines the cube about the hole (`cap`, `refine_tol` as in
#   `test/ball_regrid_runs.jl`) and regrids every chunk.

using TreeGeneralizedHarmonic, TreeAMR, Printf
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
spec = FittedSpec(T; variant=variant, margin=parse(Int, opt("margin", "4")),
                  n_L=parse(Int, opt("n_L", "8")),
                  fit_cont=parse(Int, opt("fit_cont", "1")))
hz = Horizon(T; every=parse(Int, opt("every", "1")), N=parse(Int, opt("hN", "12")),
             spin=false)
ref = adapt ? Refinement(T; refine_tol=T(rat(opt("refine_tol", "1/8"))),
                         coarsen_tol=T(rat(opt("refine_tol", "1/8"))) / 4,
                         maxlevel_cap=parse(Int, opt("cap", "1")),
                         floor_margin=T(1 // 4), ceiling_cells=1) : nothing
case = harmonic_kerr_case(T; halfwidth=6, interior=spec, chunk=chunk, horizon=hz,
                          refinement=ref)
layout = TMP.ThirteenPatchBall(2, 4, 6, (8, 1, 1))
ops = Operators(prolongation=6, restriction=6, glue=6)
forest = TMP.layout_forest(T, layout; N=N)

println("variant=$variant N=$N t_end=$t_end chunk=$chunk adapt=$adapt " *
        "margin=$(spec.margin) n_L=$(spec.n_L) threads=$(Threads.nthreads())")
flush(stdout)
f(x) = x === nothing ? "—" : x isa AbstractFloat ? @sprintf("%.4e", x) : string(x)
t0 = time()
ok = try
    run = evolve!(T, case; forest=forest, layout=layout, q=4, ops=ops, chunk=chunk,
                  t_end=t_end, adapt=adapt, regrid=adapt)
    @printf("%.1f s, %d steps, %d regrids, %d blocks\n", time() - t0, run.nsteps,
            run.nregrids, run.nblocks)
    for r in run.records
        println("  t ", @sprintf("%.4f", r.t), "  blocks ", r.nblocks, "  h ", f(r.h),
                "  err ", f(r.err_l2), "/", f(r.err_linf),
                "  C_a ", f(r.gauge_l2), "/", f(r.gauge_linf),
                "  residual ", f(r.residual),
                "  hz ", f(get(r, :horizon_success, nothing)),
                "  r_mean ", f(get(r, :horizon_r_mean, nothing)),
                "  M_irr ", f(get(r, :horizon_M_irr, nothing)),
                "  fit ", f(get(r, :fit_valid, nothing)),
                "  track ", f(get(r, :track_center, nothing)),
                "  offset ", f(get(r, :track_offset, nothing)),
                "  layer_h ", f(get(r, :layer_h, nothing)),
                "  efolds ", f(get(r, :margin_efolds, nothing)))
    end
    println("record keys: ", join(keys(run.records[end]), " "))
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
