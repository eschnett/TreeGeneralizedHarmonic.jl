# The right-hand side split into several kernels (added 2027-01-01; `CODE.md`, "The
# right-hand side split into kernels"). `split.jl` computes the fused kernel's numbers in
# three launches that know nothing of a hole and a fourth that applies its layer, so what
# has to hold is that no branch of the fused kernel is lost on the way.
using KernelAbstractions: CPU
import SpacetimeMetrics
import TreeGeneralizedHarmonic.TreeMultiPatch
using TreeGeneralizedHarmonic: chunk_interior, default_relaxation_rate, holes_interior,
                               interior_point, is_frozen, point_position, seed_tracks,
                               statearray, with_split_rhs,
                               with_ρ_max

# The largest difference of the two right-hand sides of `u`, in units of the size of the
# fused one's terms: its largest entry where the equations are evolved, or 1.
function split_against_fused(p, u, t; matter=nothing)
    fused, split = fill!(similar(u), NaN), fill!(similar(u), NaN)
    gh_rhs!(fused, u, with_split_rhs(p, false), t; matter=matter)
    gh_rhs!(split, u, with_split_rhs(p, true), t; matter=matter)
    return (; fused, split, worst=maximum(abs.(split .- fused)) / max(1, maximum(abs, fused)))
end

function split_problem(::Type{T}, case, forest; q) where {T}
    fs = FieldSet{T}(forest, 20; G=q ÷ 2 + 1, centering=vertexcentered(3),
                     parity=state_parity(forest), rotation=state_rotation(forest))
    fill_exact!(fs, case, zero(T); interior=case.interior)
    u = statevector(fs)
    gather!(u, fs)
    ops = Operators(prolongation=q + 2, restriction=q + 2)
    p = GHProblem(fs, GhostSchedule(fs, ops), case; q=q, simd_width=1)
    case.interior === nothing && return p, u
    dt = gh_dt(p, u; cfl=T(1 // 4))
    return with_interior(p, chunk_interior(case, dt, nothing, default_relaxation_rate(case);
                                           default=true, interior=case.interior)), u
end

# A backend named as AMDGPU.jl's is; nothing is launched on it.
module FakeAMDSplit
using KernelAbstractions: Backend
struct ROCBackend <: Backend end
end

@testset "The split is an AMD GPU's default and no other's, survives a new interior, and the ball refuses it" begin
    # A switch lost at the next chunk would compare the fused kernel with itself below.
    T = Float64
    case = gauge_wave_case(T; ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
    p, = split_problem(T, case, gh_forest(T, case; N=6, roots=2); q=2)
    @test default_split_rhs(FakeAMDSplit.ROCBackend())
    @test !default_split_rhs(CPU()) && p.split === nothing
    p1 = with_split_rhs(p, true)
    @test p1.split.nvars == 13
    @test with_interior(p1, nothing).split === p1.split
    asked = GHProblem(p.U, p.schedule, case; q=2, split_rhs=true)
    @test asked.split !== nothing
    @test GHProblem(p.U, p.schedule, case; q=2, split_rhs=false).split === nothing
    layout = TreeMultiPatch.ThirteenPatchBall{T}(1, 5 // 2, 4, (2, 1, 1))
    bcase = ball_case(T, SpacetimeMetrics.Minkowski(); layout=layout, ε_KO=T(1 // 2),
                      γ0=one(T), γ2=zero(T))
    bforest = TreeMultiPatch.layout_forest(T, layout; N=8)
    @test GHProblem(bforest, bcase; q=2, layout=layout).split === nothing
    @test_throws "which the ball's shells do not have" GHProblem(bforest, bcase; q=2,
                                                                 layout=layout,
                                                                 split_rhs=true)
end

split_case_tier(label) = startswith(label, "the moving") ? :gate : :quick

@tier_each split_case_tier(label) @testset "The split right-hand side is the fused one: $label" for
    (label, q, make, t) in (
        ("the gauge wave", 4,
         T -> (c = gauge_wave_case(T; ε_KO=T(1 // 2), γ0=one(T), γ2=T(-1 // 2));
               (c, gh_forest(T, c; N=8, roots=2))), 0),
        ("the hole fixture, sampled source, layer and frozen core", 2,
         T -> (c = hole_fixture(T; q=2); (c, hole_fixture_forest(T, c; N=10))), 0),
        ("the moving quadrant hole, algebraic source and a core that follows", 2,
         T -> (c = kerr_schild_case(T; halfwidth=T(5 // 2), r_0=T(2 // 5),
                                    r_1=T(11 // 10), chunk=T(1 // 10), v=1 // 5,
                                    x0=-1 // 4, octant=:quadrant, gauge_source=:algebraic);
               (c, gh_forest(T, c; N=12, roots=(4, 2, 2)))), 1 // 8))
    # Guards each branch of the fused kernel: a term left out of the coefficients, a
    # source that reads another `∂ₜh`, a Π component added to another's source, a layer
    # that blends a stale `F` or skips a point are errors of the size of a term.
    T = Float64
    case, forest = make(T)
    p, u = split_problem(T, case, forest; q=q)
    r = split_against_fused(p, u, T(t))
    @test !any(isnan, r.fused) && !any(isnan, r.split)
    @info "the split right-hand side against the fused one" label bitwise = isequal(r.fused, r.split) worst_in_eps = r.worst / eps(T)
    @test r.worst ≤ 64 * eps(T)
end

@testset "A core whose F is a NaN leaves none in the split right-hand side" begin
    # The launches before the layer's run in the core, whose data are stale by design.
    # With the metric there made singular, `F` is a `NaN` at every core point; one that
    # reached `du` would be in the state after a step.
    T = Float64
    case = hole_fixture(T; q=2)
    p, u = split_problem(T, case, hole_fixture_forest(T, case; N=10); q=2)
    int = p.interior
    U = p.U
    u2 = copy(u)
    state = statearray(u2, U)
    ncore = 0
    for b in 1:nblocks(U), i3 in axes(state, 3), i2 in axes(state, 2), i1 in axes(state, 1)
        x = point_position(p.origins, p.spacings, b, (i1, i2, i3))
        if is_frozen(int, interior_point(int, zero(T), x))
            ncore += 1
            state[i1, i2, i3, 1:10, b] .= NaN
        end
    end
    @test ncore > 0
    r = split_against_fused(p, u2, zero(T))
    for b in 1:nblocks(U), i3 in axes(state, 3), i2 in axes(state, 2), i1 in axes(state, 1)
        x = point_position(p.origins, p.spacings, b, (i1, i2, i3))
        is_frozen(int, interior_point(int, zero(T), x)) || continue
        d = statearray(r.split, U)
        all(iszero, view(d, i1, i2, i3, :, b)) || (@test false; break)
    end
    @test isnan.(r.split) == isnan.(r.fused)
end

@tier :gate @testset "The split right-hand side has the matter's term" begin
    # The adapter is called in the source's kernel; without it a star's `∂ₜΠ` is wrong by
    # the matter's size.
    T = Float64
    case = star_case(T; λ=T(3 // 10))
    forest = gh_forest(T, case; N=8, roots=2)
    p, u = split_problem(T, case, forest; q=2)
    matter = SampledMatter(T, forest, case.background)
    r = split_against_fused(p, u, zero(T); matter=matter)
    @test r.worst ≤ 64 * eps(T)
    @test maximum(abs.(split_against_fused(p, u, zero(T)).split .- r.split)) > 1e-3
end

@tier :gate @testset "The split right-hand side is the fused one: the tracked fitted hole" begin
    # The cached target, and the shape's series at every layer point.
    out = tracked_fixture_run().out
    r = split_against_fused(out.problem, out.u, out.t)
    @info "the split right-hand side against the fused one" label = "fitted" worst_in_eps = r.worst / eps()
    @test r.worst ≤ 64 * eps()
end

@tier :gate @testset "The split right-hand side is the fused one: two holes" begin
    # The layer's launch chooses the hole that acts, as the fused kernel does.
    T = Float64
    unit = TrackedSpec(T; r_0=T(3 // 5), r_1=T(7 // 5), margin=4)
    pair = binary_case(T; holes=head_on_holes(T; d=8, masses=(1, 1), interior=unit),
                       halfwidth=8, chunk=T(1 // 10),
                       horizon=Horizon(T; every=1, N=12, spin=false))
    forest = holes_forest(T, pair; N=8, roots=2, radii=(T(4), T(3), T(8 // 5)))
    geom = with_ρ_max(holes_interior(pair, seed_tracks(pair, 0), zero(T)), T(4))
    U = FieldSet{T}(forest, 20; G=2, centering=vertexcentered(3))
    fill_exact!(U, pair, zero(T); interior=geom)
    u = statevector(U)
    gather!(u, U)
    p = GHProblem(U, GhostSchedule(U, Operators(prolongation=4, restriction=4)), pair; q=2,
                  interior=geom, margin_check=false, simd_width=1)
    r = split_against_fused(p, u, zero(T))
    @info "the split right-hand side against the fused one" label = "two holes" worst_in_eps = r.worst / eps()
    @test !any(isnan, r.split) && r.worst ≤ 64 * eps()
end
