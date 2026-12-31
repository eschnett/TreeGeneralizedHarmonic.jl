# The gravitational-wave extraction inside a run (step B6): the provider
# GravitationalWaveExtraction samples a sphere with, and `evolve!(; extract)`, which writes the
# worldtube files (`src/extraction.jl`). `CODE.md`, "The waveform". What the spheres,
# the transforms, `Ψ₄` and the files are is GravitationalWaveExtraction's and tested there; what is
# claimed here is that this package hands it the right numbers at the right times.

using Test
using LinearAlgebra: norm
using StaticArrays: SMatrix, SVector
using TreeAMR
using TreeGeneralizedHarmonic
import SpacetimeMetrics
import GravitationalWaveExtraction as GWEx

const TGHx = TreeGeneralizedHarmonic
const TMPx = TGHx.TreeMultiPatch

# A metric whose type hides what it is, so that SpacetimeMetrics' second derivatives
# compile once for the file and not once a metric (GravitationalWaveExtraction's test helper).
struct OpaqueMetricX <: SpacetimeMetrics.AbstractMetric
    metric::Any
end
function SpacetimeMetrics.metric(o::OpaqueMetricX, p::AbstractVector)
    q = SVector{4}(p)
    return SpacetimeMetrics.metric(o.metric, q)::SMatrix{4,4,eltype(q),16}
end

@testset verbose = true "Gravitational-wave extraction" begin
    T = Float64
    q = 4
    ball_ops = Operators(prolongation=q + 2, restriction=q + 2, glue=q + 2)
    small_ball(; symmetry=nothing) =
        TMPx.ThirteenPatchBall(T(1), T(5 // 2), T(4), (2, 1, 1); symmetry=symmetry)
    wave = TeukolskyWave(T; amplitude=1e-6, width=2)
    analytic(m, t; order=1) = GWEx.analytic_provider(OpaqueMetricX(m), t; order=order)

    # The largest error of each field of the jets over the points.
    jet_errors(a, b) = [maximum(maximum(abs, getfield(x, k) - getfield(y, k))
                                for (x, y) in zip(a, b)) for k in fieldnames(eltype(a))]

    # A spinning harmonic hole of mass one moving at `1/5` along `z`, centred outside
    # every mesh here: an exact solution with a lapse, a shift and no symmetry of the
    # grid's, so that every term of `∂_t g` and `∂_i ∂_t g` is there (the wave has
    # `α = 1` and `β = 0`, on which half of them could be wrong unseen).
    moving_hole = TGHx.hole_on_line(T, 1, 1 // 2,
                                    TGHx.HoleCenter(T, (9, 4, -3), (0, 0, 1 // 5));
                                    harmonic=true)
    # A state filled with the metric `m` at `t`, ghosts and all.
    function filled_ball(m, layout, N, t)
        case = ball_case(T, m; layout=layout, ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
        p = ball_problem(T, case, layout; N=N, q=q)
        u = statevector(p.U)
        fill_exact!(p.U, case, T(t); layout=layout)
        gather!(u, p.U)
        TGHx.fill_state!(p, u, T(t))
        return p
    end
    function filled_brick(m, N, t)
        case = GHCase(T, m; box=ntuple(_ -> (T(-4), T(4)), 3),
                      periodic=(false, false, false), ε_KO=T(1 // 2), γ0=one(T),
                      γ2=zero(T))
        _, fs, p = gh_setup(T, case; N=N, roots=2, q=q)
        fill_exact!(fs, case, T(t))
        u = statevector(fs)
        gather!(u, fs)
        TGHx.fill_state!(p, u, T(t))
        return p
    end

    # Points on the three kinds of glue, at and beside the corners where three patches
    # meet, in every patch's interior, and those of a sphere through all six outer shells.
    a, m = 1.0, 5 / 2 / sqrt(3)
    points = vec([SVector{3,Float64}(x...) for x in
                  ((a, 0.3, 0.2), (0.3, -a, 0.2), (a, a, a), (a, a, 0.4), (a, a - 1e-3, a),
                   (m, m, m), (m, m, 0.3 * m), (-m, m, m + 1e-3), (2.0, 2.0, 0.1),
                   (0.0, 0.0, 0.0), (0.4, -0.7, 0.55), (1.2, 0.8, -1.1), (0.3, 0.2, -3.9))])
    append!(points, vec(GWEx.ExtractionSphere((0, 0, 0), 3.25, 6).points))

    # Guards the index order (this package's algebra has the derivative first,
    # GravitationalWaveExtraction's last), the chain rule through the shells' maps, the evolution
    # equation's `∂_t g` and its gradient, and an interpolation one order short: any of
    # them leaves an error that does not fall at these orders — values at `q + 2`, first
    # derivatives and `∂_t g` (through `∂_i g`) at `q + 1`, second ones at `q`.
    # The ball is the sharper instance and the quick tier's; the brick has no map.
    provider_tier(mesh) = mesh === :ball ? :quick : :gate
    @tier_each provider_tier(mesh) @testset "the provider's jet converges to the exact \
                                             one on a $mesh" for mesh in (:ball, :brick)
        fill = mesh === :ball ? (N, t) -> filled_ball(moving_hole, small_ball(), N, t) :
               (N, t) -> filled_brick(moving_hole, N, t)
        t = 1 / 3
        exact = analytic(moving_hole, t; order=2)(points)
        Ns = tier_runs(:gate) ? (8, 12, 16) : (8, 12)
        errs = map(Ns) do N
            p = fill(N, t)
            jets = gh_metric_provider(p, t; order=2)(points)
            @test eltype(jets) === GWEx.MetricJet2 && size(jets) == size(points)
            # The first kind is the second's first three fields.
            first_kind = gh_metric_provider(p, t)(points)
            @test eltype(first_kind) === GWEx.MetricJet1
            @test maximum(jet_errors(first_kind, jets)) ≤ 1e-14
            jet_errors(jets, exact)
        end
        # From the coarsest mesh to the finest: the largest error over a few points depends
        # on where in its cell each lies, and jitters by half an order between neighbours
        # (on the brick 5.8, 5.1, 5.9 and 6.0 from `N = 8` to `32` in the values).
        orders = log.(errs[1] ./ errs[end]) ./ log(Ns[end] / Ns[1])
        @test all(orders .> [q + 1.3, q + 0.3, q + 0.3, q - 0.7, q - 0.7])
        @test all(errs[end] .< [1e-6, 1e-5, 1e-5, 2e-4, 2e-4])
    end

    # Guards the parities of a reduced ball in the provider: a point below a mirror is
    # interpolated from its image, and `g_tz`, `∂_z` and `∂_t g_xz` each take a sign.
    @tier :gate @testset "a reduced ball's provider is the full ball's" begin
        full = gh_metric_provider(filled_ball(wave, small_ball(), 8, 3 // 10), 0.3; order=2)
        octant = gh_metric_provider(filled_ball(wave, small_ball(; symmetry=:octant), 8,
                                                3 // 10), 0.3; order=2)
        xs = GWEx.ExtractionSphere((0, 0, 0), 3.25, 6).points
        rounding = 1e-6 .* [1e-9, 1e-8, 1e-9, 1e-7, 1e-8]
        @test all(jet_errors(octant(xs), full(xs)) .≤ rounding)
    end

    # Guards the state read at a time or on ghosts that are not its own, and the second
    # kind's `Ψ₄`: with the solver's provider the mode has to converge to the one from the
    # metric itself, at the second derivatives' order `q`.
    @testset "Ψ₄'s modes from the state converge to the analytic provider's" begin
        t = 2.0
        s = GWEx.ExtractionSphere((0, 0, 0), 3.25, 8)
        modes(provider) = GWEx.psi4_modes(GWEx.sample(provider, s, t); lmax=4).modes
        exact = modes(analytic(wave, t; order=2))
        Ns = tier_runs(:gate) ? (8, 12, 16) : (8, 12)
        octant = small_ball(; symmetry=:octant)
        errs = map(Ns) do N
            p = filled_ball(wave, octant, N, t)
            norm(modes(gh_metric_provider(p, t; order=2)) - exact)
        end
        orders = [log(errs[i - 1] / errs[i]) / log(Ns[i] / Ns[i - 1]) for i in 2:length(Ns)]
        @test all(orders .> q - 0.7)
        # `(2, 0)` is the wave's only mode (`l² + l + m + 1 = 7`).
        @test abs(exact[7]) > 1e3 * norm(exact[[1:6; 8:25]])
        @test errs[end] < 1e-2 * abs(exact[7])
    end

    # --- the run ---------------------------------------------------------------------

    layout = small_ball(; symmetry=:octant)
    ballcase = ball_case(T, wave; layout=layout, ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
    extraction(dir; kw...) = Extraction(; radii=(5 // 2, 13 // 4), directory=dir, lmax=6,
                                        cadence=1 // 32, psi4=true, psi4_lmax=4, adm=true,
                                        kw...)
    # The wave on the ball's octant; `forest` is made where the run is not a restart.
    run_wave(; N=8, case=ballcase, t_end=1 // 8, chunk=1 // 16, kw...) =
        evolve!(T, case; q=q, ops=ball_ops, layout=layout, t_end=T(t_end), chunk=T(chunk),
                (haskey(kw, :restart_file) ? (;) :
                 (; forest=TMPx.layout_forest(T, layout; N=N)))..., kw...)
    # Everything a run's extraction wrote, exactly.
    function written(out)
        map(Iterators.flatten(out.extraction.paths)) do path
            endswith(path, ".csv") && return basename(path) => read(path, String)
            s = GWEx.read_worldtube(path)
            basename(path) => (s.sphere, s.t, s.modes)
        end
    end

    # Guards a chunk of a run without an extraction taking another step count, and an
    # extraction that changes the state it reads — its ghost fill overwrites the working
    # array the integrator's next stage scatters into. At one sample a chunk the steps are
    # those of the run without it, and so must be every bit of the state and the record.
    @testset "an extraction reads the run and does not change it" begin
        plain = run_wave()
        @test plain.extraction === nothing
        @test !any(r -> haskey(r, :extraction), plain.records)
        out = run_wave(; extract=extraction(mktempdir(); cadence=1 // 16))
        @test isequal(out.u, plain.u) && out.nsteps == plain.nsteps
        @test isequal([Base.structdiff(r, NamedTuple{(:extraction,)}) for r in out.records],
                      plain.records)
        @test [r.extraction.rows for r in out.records] == [1, 2, 3]
        # With more samples than the CFL steps divide into, the steps are shortened, never
        # lengthened, and every sample falls on one.
        @test TGHx.sampled_steps(1.0, 0.3, 1) == 4
        @test TGHx.sampled_steps(1.0, 0.3, 3) == 6 && TGHx.sampled_steps(1.0, 0.3, 8) == 8
    end

    # Guards the times of the rows, the hook's time at a sample between chunks and the
    # derivatives of a state after steps: the file must be the exact metric's to the
    # scheme's truncation, at `t = 0` and after it.
    @testset "a run's worldtube file converges to the analytic provider's" begin
        Ns = tier_runs(:gate) ? (8, 12, 16) : (8, 12)
        errs = map(Ns) do N
            out = run_wave(; N=N, extract=extraction(mktempdir(); psi4=false, adm=false))
            map(out.extraction.paths) do paths
                s = GWEx.read_worldtube(only(paths))
                @test s.t == 0:(1 / 32):(1 / 8)
                exact = [GWEx.worldtube_modes(GWEx.sample(analytic(wave, t), s.sphere, t))
                         for t in s.t]
                [norm(s[n].modes - exact[n].modes) for n in (1, length(s))]
            end
        end
        for i in 2:length(Ns), k in 1:2
            orders = log.(errs[i - 1][k] ./ errs[i][k]) ./ log(Ns[i] / Ns[i - 1])
            @test all(orders .> [q + 0.3, q - 0.5])
        end
        @test maximum(maximum, errs[end]) < 1e-6 * 1e-2
    end

    # Guards a constant of the metric lost on the way — the state is `g − η` — and noise
    # from the shells' chain rule on a constant: flat space is `η` with zero derivatives,
    # no `Ψ₄` and no energy.
    @testset "Minkowski's files are flat to rounding" begin
        flat = ball_case(T, SpacetimeMetrics.Minkowski(); layout=layout, ε_KO=T(1 // 2),
                         γ0=one(T), γ2=zero(T))
        out = run_wave(; case=flat, extract=extraction(mktempdir()))
        for paths in out.extraction.paths
            s = GWEx.read_worldtube(paths[1])
            exact = GWEx.worldtube_modes(GWEx.sample(analytic(SpacetimeMetrics.Minkowski(),
                                                              0.0), s.sphere, 0.0))
            @test all(n -> maximum(abs, s[n].modes - exact.modes) ≤ 1e-13, 1:length(s))
            for path in paths[2:end], row in readlines(path)[2:end]
                @test all(x -> abs(parse(Float64, x)) ≤ 1e-12, split(row, ',')[2:end])
            end
        end
    end

    # Guards a duplicate or a missing row at a restart, running integrals that start again
    # at zero, and rows left behind by a job that went on after its last checkpoint: the
    # files of a chain must be the uninterrupted run's to the bit.
    @testset "a stopped and continued run writes the uninterrupted run's files" begin
        whole = run_wave(; t_end=3 // 16, extract=extraction(mktempdir()))
        @test length(whole.extraction.radiated) == 2 && whole.extraction.rows == 7

        # One chunk a job, as `CODE.md`'s job-chain idiom; the files move to another
        # directory between two jobs, as SimLaunch's restart does.
        dir = mktempdir()
        pre = joinpath(dir, "run")
        keep = (checkpoint_path_prefix=pre, checkpoint_sync_to_disk=false)
        out = run_wave(; t_end=3 // 16, extract=extraction(dir), max_walltime_seconds=1e-9,
                       keep...)
        jobs = 1
        while !out.finished
            moved = mktempdir()
            foreach(p -> mv(p, joinpath(moved, basename(p))),
                    Iterators.flatten(out.extraction.paths))
            out = run_wave(; t_end=3 // 16, extract=extraction(moved),
                           max_walltime_seconds=1e-9, restart_file=latest_checkpoint(pre),
                           keep...)
            jobs += 1
        end
        @test jobs == 3
        @test isequal(written(out), written(whole))
        @test isequal(out.u, whole.u) && isequal(out.records, whole.records)

        # A job that ran past its last checkpoint and died in the middle of a row: the
        # continued run cuts the files back to the checkpoint and writes the rows again.
        dir = mktempdir()
        pre = joinpath(dir, "run")
        first_job = run_wave(; t_end=1 // 8, extract=extraction(dir),
                             checkpoint_path_prefix=pre, checkpoint_every_chunks=1,
                             num_checkpoints_keep=10, checkpoint_sync_to_disk=false)
        early = first(TGHx.checkpoint_files(pre))[2]
        open(io -> print(io, "0.1"), first_job.extraction.paths[1][2], "a")
        out = run_wave(; t_end=3 // 16, extract=extraction(dir), restart_file=early)
        @test isequal(written(out), written(whole))

        # And what would leave a gap or mix two runs is refused, by name.
        again(; kw...) = run_wave(; t_end=1 // 4, restart_file=early, kw...)
        @test_throws "is not there" again(; extract=extraction(mktempdir()))
        @test_throws "`extraction`" again(; extract=extraction(dir; cadence=1 // 16))
        @test_throws "`extraction`" again()
        path = out.extraction.paths[2][1]
        s = GWEx.read_worldtube(path)
        rm(path)
        GWEx.open_worldtube(f -> push!(f, s[1]), path, s.sphere)
        @test_throws "a gap" again(; extract=extraction(dir))
    end

    # Guards a job script's mistakes, which must cost a second and name themselves, and not
    # an initial-data cycle or a file the characteristic evolution cannot use.
    @testset "what an extraction cannot do is refused by name" begin
        dir = mktempdir()
        @test_throws "at least one radius" Extraction(; radii=(), directory=dir, lmax=6)
        @test_throws "not distinct" Extraction(; radii=(3, 3), directory=dir, lmax=6)
        @test_throws "positive" Extraction(; radii=(3,), directory=dir, lmax=6, cadence=0)
        @test_throws "tetrads" extraction(dir; tetrad=:kinnersley)
        @test_throws "psi4_lmax" extraction(dir; psi4_lmax=7)
        @test_throws "M/8" run_wave(; extract=extraction(dir; cadence=nothing))
        @test_throws "chunk = 0.0625" run_wave(; extract=extraction(dir; cadence=1 // 20))
        @test_throws "t_end" run_wave(; t_end=3 // 32,
                                      extract=extraction(dir; cadence=1 // 16))
        @test_throws "radial nodes" run_wave(; extract=extraction(dir; radii=(3.2,)))
        @test_throws "leaves the ball" run_wave(; extract=extraction(dir; radii=(5,)))
        @test_throws "does not exist" run_wave(; extract=extraction(joinpath(dir, "none")))
        @test_throws "extract is an Extraction" run_wave(; extract=dir)
        write(joinpath(dir, "worldtube_R0003.25.h5"), "")
        @test_throws "exists" run_wave(; extract=extraction(dir))
        flat = minkowski_case(T; L=one(T), ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
        @test_throws "leaves the domain" evolve!(
            T, flat; forest=gh_forest(T, flat; N=8, roots=1), q=q,
            ops=Operators(prolongation=q + 2, restriction=q + 2), t_end=T(1 // 8),
            chunk=T(1 // 8), extract=extraction(mktempdir(); radii=(100,), cadence=1 // 8))
        # The outer shells' nodes, where the radii belong: 8 a block, from the middle
        # sphere to the outer one, the same on a reduced ball.
        @test shell_radii(layout, 8) ≈ (5 / 2):(3 / 16):4
        @test shell_radii(small_ball(), 8) ≈ (5 / 2):(3 / 16):4
        @test TGHx.radius_label(100.0) == "0100" && TGHx.radius_label(12.5) == "0012.5"
    end

    # Guards the interior's mask at the sample's time, the default cadence and the ADM
    # integrals' signs on a hole on a brick: a Kerr-Schild hole's linearised energy is its
    # mass at every radius, and a sphere that reads the damping layer is refused.
    @tier :gate @testset "a hole's mass is read on a sphere, outside its layer only" begin
        case = hole_fixture(T; q=2, chunk=T(1 // 8))
        run_hole(; kw...) = evolve!(T, case; forest=hole_fixture_forest(T, case; N=8), q=2,
                                    ops=Operators(prolongation=4, restriction=4),
                                    t_end=T(1 // 8), kw...)
        out = run_hole(; extract=Extraction(; radii=(2,), directory=mktempdir(), lmax=8,
                                            adm=true))
        @test out.extraction.cadence == 1 / 8 && out.extraction.rows == 2
        @test all(r -> abs(only(r.extraction.adm_energy) - 1) < 2e-2, out.records)
        @test_throws "reaches inside r_1" run_hole(;
            extract=Extraction(; radii=(1.2,), directory=mktempdir(), lmax=8))
    end
end
