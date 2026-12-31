# Step B6's runs: the Teukolsky wave evolved on the cube and the shells with worldtubes
# at two radii, the waveform at scri⁺ from each worldtube by GravitationalWaveExtraction's
# characteristic extraction, and both against the wave's analytic strain. One run per
# call. `CODE.md`, "The waveform".
#
#     julia --project=test --threads=4 test/extraction_runs.jl N=8 out=out/b6/n8
#     julia --project=test test/extraction_runs.jl study=out/b6/n8,out/b6/n12,out/b6/n16
#
# The second line prints the table of several finished runs, with the observed orders.
# Options, `key=value`:
#
# - the ball: `Lc` (5/2), `Rm` (6), `R1` (24), `roots` (`2,2,9`), `symmetry` (`octant`,
#   which the wave has; `none` is the whole ball at eight times the cost), `N` (8), `q` (4);
# - the wave: `a` (`1e-6`), `width` (2);
# - the extraction: `radii` (`10,14`), `lmax` (8), `cadence` (`1/8`);
# - the run: `t_end` (the last radius and four widths), `chunk` (1), `cfl` (`1/2`),
#   `eps_KO` (`1/2`), `gamma0` (1);
# - output: `out` (a directory, required), `group` (the SimWatch group);
# - restarts, SimLaunch's contract (its `SPEC.md`, "Restarts"): `checkpoint` (a
#   directory: a checkpoint every chunk, and the extraction's files beside them),
#   `restart_from` (an earlier job's checkpoint directory, read only), `walltime`
#   (seconds: a run that would pass it stops after a chunk and exits with code 3).
#
# **The outer sphere.** `evolve!` prescribes the exact wave there, which the evolved one
# meets with its truncation error, so something is reflected. The wave is zero to `10⁻⁶` of
# its peak beyond `4.5` widths of its centre, so its front meets the sphere at
# `R1 − 4.5 λ` and is back at the outer worldtube at `2 R1 − 4.5 λ − R`. The run ends at
# `R + 4 λ`, before that if `R1 ≥ R + 4.25 λ`: `22.5` for `R = 14`, `λ = 2`. The script
# refuses a ball that is smaller.
#
# It writes `records.csv` (a row a chunk), the extraction's files, a waveform file for each
# radius, `modes_R….csv` (the `(2, 0)` modes against the exact ones) and `result.toml`.

using Printf: @printf, @sprintf
using TOML: TOML
using TreeAMR
using TreeGeneralizedHarmonic
import GravitationalWaveExtraction as GWE
const TGH = TreeGeneralizedHarmonic
const TMP = TGH.TreeMultiPatch

const OPTS = Dict(split(a, "="; limit=2) for a in ARGS if occursin('=', a))
opt(k, d) = get(OPTS, k, d)
numval(v) = occursin('/', v) ? (let (a, b) = split(v, "/")
                                    parse(Int, a) // parse(Int, b)
                                end) : something(tryparse(Int, v), parse(Float64, v))
num(k, d) = haskey(OPTS, k) ? numval(OPTS[k]) : d
nums(k, d) = haskey(OPTS, k) ? Tuple(numval.(split(OPTS[k], ","))) : d

const T = Float64

# --- the wave at scri⁺ ----------------------------------------------------------------
#
# At large `r` only the outgoing half of the regular wave is left, `C → F⁗(t − r)/4r`, and
# with `f¹_θθ = 3 sin²θ = −f¹_φφ` (`src/teukolsky.jl`) `r (h₊ − i h×) = ¾ sin²θ F⁗(u)`,
# `u = t − r`; `₋₂Y₂₀ = √(15/32π) sin²θ`. `Ψ₄ = −∂_u²` of it. Every other mode is zero.
F(wave, u, n) = TGH.teukolsky_derivatives(wave, float(u), Val(7))[n + 1]
strain_20(wave, u) = 3 / 4 * sqrt(32π / 15) * F(wave, u, 4)
psi4_20(wave, u) = -3 / 4 * sqrt(32π / 15) * F(wave, u, 6)

mode_index(l, m) = l^2 + l + m + 1

# A time as an integer, to match the rows of two files.
tick(u) = round(Int, 8192u)

# The largest of what differs from the exact mode, over the exact mode's peak.
function compare(t, f, exact)
    e = exact.(t)
    peak = maximum(abs, e)
    d = f .- e
    return (; peak, error=maximum(abs, d) / peak,
            shifted=maximum(abs, d .- sum(d) / length(d)) / peak)
end

# The largest other mode with `l ≥ 2`, over the peak.
others(modes, lmax, peak) =
    maximum(maximum(abs, view(modes, mode_index(l, m), :))
            for l in 2:lmax for m in (-l):l if (l, m) != (2, 0)) / peak

function read_csv(path)
    rows = [parse.(Float64, split(l, ',')) for l in readlines(path)[2:end]]
    return permutedims(reduce(hcat, rows))
end

# --- the evolution ----------------------------------------------------------------------

function evolve_wave(out)
    N, q = Int(num("N", 8)), Int(num("q", 4))
    roots = Int.(nums("roots", (2, 2, 9)))
    Lc, Rm, R1 = T(num("Lc", 5 // 2)), T(num("Rm", 6)), T(num("R1", 24))
    sym = Symbol(opt("symmetry", "octant"))
    λ = T(num("width", 2))
    radii = nums("radii", (10, 14))
    t_end = T(num("t_end", maximum(radii) + 4λ))
    back = 2R1 - 9λ / 2 - maximum(radii)
    back ≥ t_end ||
        error("the outer sphere at R1 = $R1 sends the wave's front back to the worldtube " *
              "at R = $(maximum(radii)) at t = $back, before the run ends at $t_end")
    layout = TMP.ThirteenPatchBall(Lc, Rm, R1, roots;
                                   symmetry=sym === :none ? nothing : sym)
    wave = TeukolskyWave(T; amplitude=num("a", 1e-6), width=λ)
    case = ball_case(T, wave; layout=layout, ε_KO=T(num("eps_KO", 1 // 2)),
                     γ0=T(num("gamma0", 1)), γ2=zero(T))

    # Everything a later job needs is in one directory, `checkpoint`: an earlier job's is
    # copied there first.
    ckdir = opt("checkpoint", nothing)
    files = something(ckdir, out)
    mkpath(files)
    prefix = joinpath(files, "wave")
    from = opt("restart_from", nothing)
    if from !== nothing && latest_checkpoint(prefix) === nothing &&
       latest_checkpoint(joinpath(from, "wave")) !== nothing
        foreach(f -> cp(joinpath(from, f), joinpath(files, f); force=true), readdir(from))
    end
    start = ckdir === nothing ? nothing : latest_checkpoint(prefix)
    extract = Extraction(; radii=radii, directory=files, lmax=Int(num("lmax", 8)),
                         cadence=num("cadence", 1 // 8), psi4=true, adm=true)
    forest = start === nothing ? TMP.layout_forest(T, layout; N=N) : nothing

    sw = SimWatchWriter(get(ENV, "SIMLAUNCH_SIMWATCH_DIR", out);
                        name=basename(abspath(out)), code="TreeGeneralizedHarmonic",
                        group=opt("group", nothing),
                        summary=[(key="error.l2", label="err"),
                                 (key="extraction.rows", label="rows")])
    simwatch_update!(sw; force=true, status="starting", time_end=t_end,
                     message="building the ball and compiling",
                     extra=Dict("setup" => Dict("N" => N, "roots" => collect(roots),
                                                "R1" => R1, "options" => join(ARGS, " "))))
    csv = joinpath(files, "records.csv")
    start === nothing &&
        write(csv, "t,dt,steps,err_l2,err_linf,gauge_linf,extraction_rows\n")
    wall0 = time()
    function watch(p, t, u, row)
        open(csv, "a") do io
            @printf(io, "%.6g,%.6g,%d,%.6e,%.6e,%.6e,%d\n", row.t, row.dt, row.steps,
                    row.err_l2, row.err_linf, row.gauge_linf, row.extraction.rows)
        end
        @printf("t = %5.2f  err L2 %.3e  Linf %.3e  dt %.4g  samples %d  %.0f s\n", row.t,
                row.err_l2, row.err_linf, row.dt, row.extraction.rows, time() - wall0)
        flush(stdout)
        simwatch_update!(sw; time=row.t, time_end=t_end,
                         history=Dict("error.l2" => row.err_l2,
                                      "extraction.rows" => row.extraction.rows))
    end
    r = try
        evolve!(T, case; layout=layout, q=q,
                ops=Operators(prolongation=q + 2, restriction=q + 2, glue=q + 2),
                (start === nothing ? (; forest) : (; restart_file=start))...,
                t_end=t_end, chunk=T(num("chunk", 1)), cfl=T(num("cfl", 1 // 2)),
                extract=extract, observer=watch,
                (ckdir === nothing ? (;) :
                 (; checkpoint_path_prefix=prefix, checkpoint_every_chunks=1))...,
                (haskey(OPTS, "walltime") ? (; max_walltime_seconds=num("walltime", 0)) :
                 (;))...)
    catch err
        simwatch_finish!(sw; status="failed", message=sprint(showerror, err))
        rethrow()
    end
    wall = time() - wall0
    if !r.finished
        simwatch_update!(sw; force=true, status="stopped", time=r.t, time_end=t_end,
                         message="stopped at the walltime; continues from the checkpoint")
        exit(3)
    end
    simwatch_finish!(sw; time=t_end, time_end=t_end)

    # A right-hand side on the final state, the median of a few, and a sample's cost.
    du = similar(r.u)
    gh_rhs!(du, r.u, r.problem, t_end)
    rhs = sort([@elapsed(gh_rhs!(du, r.u, r.problem, t_end)) for _ in 1:9])[5]
    n = r.extraction.nsampled
    # The run's own samples include the first one's compilation; this one is warm.
    provider = gh_metric_provider(r.problem, t_end)
    second = gh_metric_provider(r.problem, t_end; order=2)
    s = first(extract.spheres)
    warm(f) = (f(); sort([@elapsed(f()) for _ in 1:9])[5])
    info = Dict("N" => N, "roots" => collect(roots), "Lc" => Lc, "Rm" => Rm, "R1" => R1,
                "symmetry" => string(sym), "amplitude" => wave.amplitude, "width" => λ,
                "radii" => collect(float.(radii)), "t_end" => t_end,
                "lmax" => TGH.sphere_lmax(extract),
                "cadence" => float(r.extraction.cadence), "blocks" => r.nblocks,
                "points" => length(r.u) ÷ 20, "steps" => r.nsteps,
                "threads" => Threads.nthreads(), "wall_s" => wall, "rhs_s" => rhs,
                "sample_run_s" => sum(r.extraction.seconds) / n,
                "fill_s" => warm(() -> TGH.fill_state!(r.problem, r.u, t_end)),
                "jet1_s" => warm(() -> GWE.sample(provider, s, t_end)),
                "jet2_s" => warm(() -> GWE.sample(second, s, t_end)),
                "modes_s" => (w = GWE.sample(provider, s, t_end);
                              warm(() -> GWE.worldtube_modes(w))),
                "worldtube_bytes_per_M" => filesize(r.extraction.paths[1][1]) / t_end,
                "err_l2" => r.records[end].err_l2)
    open(io -> TOML.print(io, info; sorted=true), joinpath(files, "evolved.toml"), "w")
    return nothing
end

# --- the waveforms ------------------------------------------------------------------------

function analyse(out, files)
    info = TOML.parsefile(joinpath(files, "evolved.toml"))
    wave = TeukolskyWave(T; amplitude=info["amplitude"], width=info["width"])
    result = Dict{String,Any}(info)
    finite = Dict{Float64,Any}()
    cce = Dict{Float64,Any}()
    for R in info["radii"]
        label = "R" * TGH.radius_label(R)
        target = joinpath(out, "waveform_$label.h5")
        foreach(p -> rm(p; force=true), (target, target * ".checkpoint"))
        seconds = @elapsed GWE.extract_waveform(joinpath(files, "worldtube_$label.h5"),
                                                target)
        w = GWE.read_waveform(target)
        # A waveform's rows wait for three cones after them.
        if length(w.t) < 8
            println("$label: the run ends at t = $(info["t_end"]), too early for a ",
                    "waveform to compare ($(length(w.t)) rows)")
            return nothing
        end
        # The waveform's time is the worldtube's on the first cone: `u = t − R`.
        h = compare(w.t .- R, w[:strain, 2, 0], u -> strain_20(wave, u))
        ψ = compare(w.t .- R, w[:psi4, 2, 0], u -> psi4_20(wave, u))
        table = read_csv(joinpath(files, "psi4_$label.csv"))
        # Columns: `t`, then `Re, Im` of `(2, −2), (2, −1), (2, 0), …`.
        finite[R] = Dict(tick(table[k, 1] - R) => complex(table[k, 6], table[k, 7])
                         for k in axes(table, 1))
        cce[R] = (u=w.t .- R, psi4=w[:psi4, 2, 0])
        result[label] = Dict("strain_error" => h.error, "strain_shifted" => h.shifted,
                             "strain_others" => others(w[:strain], w.lmax, h.peak),
                             "psi4_error" => ψ.error, "cce_s" => seconds,
                             "u_first" => first(w.t) - R, "u_last" => last(w.t) - R)
        open(joinpath(out, "modes_$label.csv"), "w") do io
            println(io, "u,strain,strain_exact,psi4,psi4_exact")
            for k in eachindex(w.t)
                u = w.t[k] - R
                @printf(io, "%.10g,%.10e,%.10e,%.10e,%.10e\n", u, real(w[:strain, 2, 0][k]),
                        strain_20(wave, u), real(w[:psi4, 2, 0][k]), psi4_20(wave, u))
            end
        end
    end
    # `R Ψ₄(R)` at equal `u = t − R` is `Ψ + c/R + O(1/R²)`: two radii remove `c`. Against
    # CCE's from the outer worldtube, and each radius alone.
    Ra, Rb = extrema(info["radii"])
    if Ra < Rb
        us, ψ = cce[Rb]
        keep = [k for k in eachindex(us)
                if haskey(finite[Ra], tick(us[k])) && haskey(finite[Rb], tick(us[k]))]
        peak = maximum(abs, ψ)
        at(R) = [finite[R][tick(us[k])] for k in keep]
        off(f) = maximum(abs, f - ψ[keep]) / peak
        limit = (Rb * at(Rb) - Ra * at(Ra)) / (Rb - Ra)
        result["psi4_finite"] = Dict("inner" => off(at(Ra)), "outer" => off(at(Rb)),
                                     "extrapolated" => off(limit),
                                     # What the extrapolation leaves of the exact wave's own
                                     # finite-radius `Ψ₄`, with no mesh in it.
                                     "exact_extrapolated" =>
                                         exact_extrapolation(wave, info, us[keep]))
    end
    open(io -> TOML.print(io, result; sorted=true), joinpath(out, "result.toml"), "w")
    print_study([result])
    return nothing
end

# The two radii's extrapolation of the exact metric's `R Ψ₄`, against the exact `Ψ₄` at
# scri⁺.
function exact_extrapolation(wave, info, us)
    Ra, Rb = extrema(info["radii"])
    modes = map((Ra, Rb)) do R
        s = GWE.ExtractionSphere((0, 0, 0), R, Int(info["lmax"]))
        [GWE.psi4_modes(GWE.sample(GWE.analytic_provider(wave, u + R; order=2), s, u + R);
                        lmax=2).modes[7] for u in us]
    end
    limit = (Rb * modes[2] - Ra * modes[1]) / (Rb - Ra)
    exact = psi4_20.(Ref(wave), us)
    return maximum(abs, limit - exact) / maximum(abs, exact)
end

# --- the table --------------------------------------------------------------------------

function print_study(results)
    results = sort(results; by=r -> r["N"])
    order(key, i) = i == 1 ? "    " :
                    @sprintf("%4.2f", log(key(results[i - 1]) / key(results[i])) /
                                      log(results[i]["N"] / results[i - 1]["N"]))
    println("\nerrors over the peak of the (2, 0) mode, and the order from the row above")
    for R in results[1]["radii"]
        l = "R" * TGH.radius_label(R)
        println("$l: N, strain, order, without a constant, order, other modes, Ψ₄, order")
        for (i, r) in enumerate(results)
            @printf("  %3d  %.3e %s  %.3e %s  %.1e  %.3e %s\n", r["N"],
                    r[l]["strain_error"],
                    order(x -> x[l]["strain_error"], i), r[l]["strain_shifted"],
                    order(x -> x[l]["strain_shifted"], i), r[l]["strain_others"],
                    r[l]["psi4_error"], order(x -> x[l]["psi4_error"], i))
        end
    end
    if haskey(results[1], "psi4_finite")
        println("R Ψ₄ at finite radius against CCE's: N, inner, outer, extrapolated; and ",
                "the exact wave's extrapolation against its own Ψ₄")
        for r in results
            f = r["psi4_finite"]
            @printf("  %3d  %.3e  %.3e  %.3e  %.3e\n", r["N"], f["inner"], f["outer"],
                    f["extrapolated"], f["exact_extrapolated"])
        end
    end
    println("cost: N, blocks, points, steps, threads, wall s, right-hand side ms, and in ",
            "right-hand sides the fill, a sphere's first kind, its second, its modes; the ",
            "worldtube file's kB per M")
    for r in results
        rhs = r["rhs_s"]
        @printf("  %3d %4d %8d %5d %2d %6.0f %7.2f  %.2f %.3f %.3f %.3f  %.0f\n", r["N"],
                r["blocks"], r["points"], r["steps"], r["threads"], r["wall_s"], 1e3rhs,
                r["fill_s"] / rhs, r["jet1_s"] / rhs, r["jet2_s"] / rhs, r["modes_s"] / rhs,
                r["worldtube_bytes_per_M"] / 1e3)
    end
    return nothing
end

function main()
    if haskey(OPTS, "study")
        dirs = split(OPTS["study"], ",")
        return print_study([TOML.parsefile(joinpath(d, "result.toml")) for d in dirs])
    end
    out = opt("out", nothing)
    out === nothing && error("out=<directory> is where the run writes")
    mkpath(out)
    files = something(opt("checkpoint", nothing), out)
    # A run whose evolution is done only makes its waveforms again.
    isfile(joinpath(files, "evolved.toml")) || evolve_wave(out)
    return analyse(out, files)
end

main()
