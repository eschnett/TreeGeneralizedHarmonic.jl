# A tracked hole in the ball's cube (added 2026-12-02): one `evolve!` of a hole at
# rest, harmonic Kerr or Kerr-Schild with its gauge source, with a tracked interior on TreeMultiPatch's thirteen-patch ball —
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
# - the ball `(Lc, Rm, R1)` of `roots`, `(2, 4, 6)` and `8,1,1` by default
#   (`TreeMultiPatch.ThirteenPatchBall`'s; the outer boundary at `R1`; added
#   2026-12-03 to move the cube's face away from a hole whose horizon grows), `N`
#   (default 8: `h = 1/16` in the default cube), `t_end` (default `1/8`), `chunk` (default `1/8`), the horizon's `hN`
#   (default 12) and `every` (default 1);
# - `save=<file>` serializes the final state and the record;
# - `chain=1` then runs the same case as a chain of one-chunk jobs restarted from
#   its checkpoints, which must be the run bit for bit — the track, the fits and
#   the finder's seed cross every restart — and exits non-zero otherwise;
# - `adapt=1` refines the cube about the hole (`cap`, `refine_tol` as in
#   `test/ball_regrid_runs.jl`) and regrids every chunk;
# - `chart=harmonic|ks` (added 2026-12-02, the gauge source on the ball): the
#   hole's chart, harmonic Kerr (no gauge source) by default, or Kerr-Schild with
#   its gauge source, `source=algebraic|sampled` (default `algebraic`); `M` is
#   the hole's mass, `1` for the harmonic hole and `1/2` for Kerr-Schild by
#   default, so that both horizons are at `r = 1` and the cube's geometry is the
#   same;
# - `gauge=dh` rolls the damped harmonic gauge on (`sigma_g`, default 1; `t0`,
#   default 0; `sigma_r`, default 32), from the Kerr-Schild hole's algebraic
#   source or from zero on the harmonic hole, as `test/octant_runs.jl` and
#   `test/binary_runs.jl` do on a brick;
# - `bins` (radial edges, default `1,3/2,2,5/2,3,4,5,6,7,8,10,12,16` up to `R1`)
#   and `every_bins` (default `1/4`): `C_a` in radial bins in the live rows.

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
roots = Tuple(parse.(Int, split(opt("roots", "8,1,1"), ",")))
Lc, Rm, R1 = rat(opt("Lc", "2")), rat(opt("Rm", "4")), rat(opt("R1", "6"))
h = T(2Lc) / (roots[1] * N)               # the cube's spacing: 2 Lc over its roots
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
# The sphere's radii (below) as the tracked geometry states them, `r_1 = r_h − m h`
# and a ramp of `n_L h` below it; `r_0` is lowered by ulps until the check's
# `r_1 − r_0 ≥ 2(G + 1) h` holds in floating point, as the tracked thickness
# `n_L h` does by construction.
chart = opt("chart", "harmonic")
chart in ("harmonic", "ks") || error("chart is harmonic or ks, got $chart")
ks = chart == "ks"
M = rat(opt("M", ks ? "1/2" : "1"))
source = opt("source", ks ? "algebraic" : "none")
ks ? source in ("algebraic", "sampled") :
     source == "none" || error("source = $source does not fit chart = $chart")
gauge = opt("gauge", "own")
gauge in ("own", "dh") || error("gauge is own or dh, got $gauge")
gauge == "dh" && source == "sampled" &&
    error("gauge=dh rolls on from the hole's algebraic source; source=sampled has none")
# The horizon's coordinate radius, `2M` in Kerr-Schild and `M` in the harmonic
# chart at `a = 0`; the sphere's radii below it as the tracked geometry states
# them.
r_h = ks ? 2M : M
r_1s = r_h - margin * h
r_0s = r_1s - n_L * h
while r_1s - r_0s < n_L * h
    global r_0s = prevfloat(r_0s)
end
hole_case_of(; kw...) = ks ? kerr_schild_case(T; M=M, kw...) :
                             harmonic_kerr_case(T; M=M, kw...)
build_case(gs) = variant === :sphere ?
    hole_case_of(; halfwidth=R1, r_0=r_0s, r_1=r_1s, ρ_ramp=one(T), margin=margin,
                 chunk=chunk, horizon=hz, refinement=ref, gauge_source=gs) :
    hole_case_of(; halfwidth=R1, interior=spec, chunk=chunk, horizon=hz, refinement=ref,
                 gauge_source=gs)
case = build_case(source == "algebraic" ? :algebraic : nothing)
if gauge == "dh"
    dh = DampedHarmonicSource(T; σ_r=T(rat(opt("sigma_r", "32"))))
    from = ks ? case.gauge : ZeroGaugeSource(T)
    global case = build_case(RolledGaugeSource(from, dh;
                                               σ_g=T(rat(opt("sigma_g", "1"))),
                                               t_0=T(rat(opt("t0", "0")))))
end
layout = TMP.ThirteenPatchBall(Lc, Rm, R1, roots)
ops = Operators(prolongation=6, restriction=6, glue=6)
forest = TMP.layout_forest(T, layout; N=N)

println("chart=$chart M=$M source=$source gauge=$gauge " *
        "ball=($Lc, $Rm, $R1) roots=$roots variant=$variant N=$N t_end=$t_end chunk=$chunk adapt=$adapt " *
        "margin=$margin n_L=$n_L depth=$depth threads=$(Threads.nthreads())")
flush(stdout)
f(x) = x === nothing ? "—" : x isa AbstractFloat ? @sprintf("%.4e", x) : string(x)
t0 = time()
# `causal=0` (added 2026-12-08) runs past the time the outer sphere's front reaches
# the hole, which `evolve!` otherwise refuses (`check_ball_reach`): the rows that
# measure the sphere (`jobs/ball-gauge.toml`) pass it.
common = (layout=layout, q=4, ops=ops, chunk=chunk, t_end=t_end, adapt=adapt,
          regrid=adapt, fit_initial_depth=variant === :fitted ? depth : 0,
          causal_boundary=opt("causal", "1") == "1")
# Every row is printed as the run reaches it, `live`, so that a run that fails
# still shows how it got there, and the whole table again at the end.
printrow(r; tag="") =
        println("  ", tag, "t ", @sprintf("%.4f", r.t), "  blocks ", r.nblocks, "  h ", f(r.h),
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
# with the fastest signal at the row (`λ`), which a roll-on of the gauge raises.
# And, every `every_bins` of `M` (added 2026-12-07), the gauge constraint `C_a` in
# radial bins about the origin, `bins=` their edges: whether a front comes in from
# the outer sphere. One pass of the constraint kernel with the interior's mask, as
# the record's, and one fold over `diag` that bins each evolved point by its
# physical radius — on a shell through the atlas, its patch the block's `tag`
# (`test/octant_runs.jl`'s `row_fold` is the brick's version). Each bin prints the
# largest component's point-weighted L2 and L∞.
bin_edges = [T(rat(x)) for x in split(opt("bins", "1,3/2,2,5/2,3,4,5,6,7,8,10,12,16"), ",")]
bin_edges = filter(x -> x ≤ R1, bin_edges)
last(bin_edges) < R1 && push!(bin_edges, T(R1))
every_bins = T(rat(opt("every_bins", "1/4")))
const NB = length(bin_edges) - 1
const NV_BIN = TGH.DIAG_MASK - TGH.DIAG_CGH + 1     # C_a (1:4), …, the mask last
cbin(::Type{S}) where {S} = (n=TreeAMR.Sum(zero(S)), s2=ntuple(_ -> TreeAMR.Sum(zero(S)), Val(4)),
                             mx=ntuple(_ -> TreeAMR.Max(zero(S)), Val(4)))
@inline cbin(u) = (n=TreeAMR.Sum(u[NV_BIN]), s2=ntuple(a -> TreeAMR.Sum(u[a] * u[a]), Val(4)),
                   mx=ntuple(a -> TreeAMR.Max(abs(u[a])), Val(4)))
struct BinFold{L,E}
    layout::L
    edges::E
end
@inline function (f::BinFold)(acc, q)
    x = TreeAMR.chart_map(f.layout, q.x, q.tag)
    r = sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3])
    k = sum(ntuple(i -> (f.edges[i] ≤ r) & (r < f.edges[i + 1]) ? i : 0, Val(NB)); init=0)
    return TreeAMR.addto(acc, k, cbin(q.u))
end
function radial_bins(p, u, t)
    TGH.gh_constraint!(p, u, t)
    fo = p.U.forest
    init = ntuple(_ -> cbin(T), Val(NB))
    bins = mesh_fold(BinFold(p.ball.layout, Tuple(bin_edges)), TreeAMR.combine, init,
                     p.diag; vars=TGH.DIAG_CGH:TGH.DIAG_MASK,
                     tag=k -> Int(TreeAMR.patch(fo, k)), primaries=true)
    return map(bins) do b
        n = b.n.value
        l2 = n > 0 ? maximum(a -> sqrt(b.s2[a].value / n), 1:4) : zero(T)
        (l2=l2, linf=maximum(a -> b.mx[a].value, 1:4))
    end
end
next_bins = Ref(zero(T))
function live(p, t, u, r)
    printrow(r; tag="live ")
    println("       λ ", f(TreeGeneralizedHarmonic.max_speed(p, u, t)))
    if t ≥ next_bins[] - every_bins / 1000
        bs = radial_bins(p, u, t)
        println("       C_a by r: ", join((@sprintf("[%g,%g) %.3e/%.3e", bin_edges[i],
                                                     bin_edges[i + 1], bs[i].l2, bs[i].linf)
                                           for i in 1:NB), "  "))
        next_bins[] = t + every_bins
    end
    flush(stdout)
    return nothing
end
ok = try
    run = evolve!(T, case; forest=deepcopy(forest), common..., observer=live)
    @printf("%.1f s, %d steps, %d regrids, %d blocks\n", time() - t0, run.nsteps,
            run.nregrids, run.nblocks)
    foreach(printrow, run.records)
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
