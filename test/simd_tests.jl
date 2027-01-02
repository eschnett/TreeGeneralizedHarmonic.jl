# The right-hand-side kernel on SIMD lanes (added 2026-10-05).
#
# `CODE.md`, "The right-hand side on a CPU": on the CPU the kernel evaluates `W`
# neighbouring points along the first axis at once, as SIMD.jl's `Vec{W,T}`, through
# the package's own algebra. What has to hold is that this is the scalar kernel —
# every point written, the same numbers — on every branch the kernel has: no hole, a
# hole whose layer some groups straddle, the sampled and the algebraic gauge sources,
# a row whose length `W` does not divide (the overlapping last group), `Float32`.
#
# "The same numbers" is roundoff, not bits. Each lane does its point's scalar
# operations in the scalar order, but StaticArrays forms a matrix product with
# `muladd`, and LLVM fuses each into an FMA or not by the code around it, which the
# lanes change: on the gauge wave the two kernels agree bit for bit (its shift is
# zero), on the holes by 1.0–2.0 eps of the terms that cancel into `du`. So the
# comparison is the kernel test's own: against `rhs_scale`, the size of those terms
# (`evolution_tests.jl`), at points the kernel evolves.

using KernelAbstractions: CPU, Backend
using Random: Xoshiro
using SIMD: Vec
using StaticArrays: SVector
using TreeGeneralizedHarmonic: check_simd_width, chunk_interior, interior_point,
                               is_lane_leader, is_outside, point_position,
                               simd_vector_bytes

# A backend that is not the CPU, for the width rule; nothing is launched on it.
struct NotTheCPU <: Backend end

@testset "The lane width follows the backend, the type and the block" begin
    # Guards the rule that decides who gets lanes. A device given lanes would compile
    # SIMD.jl's vectors into a GPU kernel; a software type given lanes would fail to
    # build a `Vec`; a width above the row would reach past it.
    w64 = simd_vector_bytes() ÷ 8
    @test w64 ∈ (4, 8)
    @test default_simd_width(Float64, CPU(), 16) == w64
    @test default_simd_width(Float32, CPU(), 16) == 2w64
    @test default_simd_width(Float32, CPU(), 6) == 4          # halved to fit the row
    @test default_simd_width(Float64, CPU(), 2) == 2
    @test default_simd_width(Float64, NotTheCPU(), 16) == 1
    @test default_simd_width(BigFloat, CPU(), 16) == 1
    @test check_simd_width(1, BigFloat, NotTheCPU(), 4) == 1
    @test check_simd_width(4, Float64, CPU(), 4) == 4
    @test_throws "power of two" check_simd_width(3, Float64, CPU(), 16)
    @test_throws "only the CPU kernel" check_simd_width(4, Float64, NotTheCPU(), 16)
    @test_throws "hardware floating-point" check_simd_width(4, BigFloat, CPU(), 16)
    @test_throws "wider than a block's row" check_simd_width(16, Float64, CPU(), 8)
end

# A backend named as AMDGPU.jl's is, for the workgroup rule; nothing is launched on
# it. The package tells an AMD GPU by its backend's type name.
module FakeAMD
using KernelAbstractions: Backend
struct ROCBackend <: Backend end
end

@testset "An AMD GPU's workgroup is the one that measured fastest, and no other backend gets one" begin
    # Guards the device launch of the right-hand side (CODE.md, "The right-hand side
    # on an MI250X"). Without its workgroup an AMD GPU runs a hole's kernel three
    # times slower; any other backend given one would leave the launch the H200 was
    # tuned under. The shapes at 16³ and 32³ are the fastest of ten measured.
    shape(N) = TreeGeneralizedHarmonic.packed_workgroup((N + 1, N + 1, N + 1))
    @test default_workgroupsize(CPU(), (17, 17, 17)) === nothing
    @test default_workgroupsize(NotTheCPU(), (17, 17, 17)) === nothing
    @test default_workgroupsize(FakeAMD.ROCBackend(), (17, 17, 17)) === (17, 5, 3, 1)
    @test default_workgroupsize(FakeAMD.ROCBackend(), (33, 33, 33)) === (11, 11, 1, 1)
    # Every block size gets at most 256 lanes, inside the block, with most of them
    # full: a shape over 256 loses the kernel half of its registers.
    for N in 6:64
        w = shape(N)
        waves = prod(cld.(N + 1, w)) * cld(prod(w), 64)
        @test prod(w) ≤ 256 && all(w .≤ N + 1)
        @test (N + 1)^3 ≥ 0.75 * 64 * waves
    end
end

@testset "The kernel's workgroup is the default unless asked, and survives a new interior" begin
    # One that was asked for must not be lost at the next chunk, and `nothing` must
    # still mean the backend's own choice. On the CPU the size is ignored, so a
    # problem with one computes the same `du`.
    @test TreeGeneralizedHarmonic.check_workgroupsize((Int32(8), 4, 1, 1)) === (8, 4, 1, 1)
    @test_throws "a size per axis of its launch" TreeGeneralizedHarmonic.check_workgroupsize((64,))
    @test_throws "a size per axis of its launch" TreeGeneralizedHarmonic.check_workgroupsize((0, 1, 1, 1))
    T = Float64
    case = gauge_wave_case(T; ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
    forest = gh_forest(T, case; N=6, roots=2)
    fs = FieldSet{T}(forest, 20; G=3, centering=vertexcentered(3))
    fill_exact!(fs, case, zero(T))
    u = statevector(fs)
    gather!(u, fs)
    sched = GhostSchedule(fs, Operators(prolongation=6, restriction=6))
    p0 = GHProblem(fs, sched, case; q=4)
    p1 = GHProblem(fs, sched, case; q=4, workgroupsize=(8, 4, 1, 1))
    @test p0.workgroupsize === nothing && p1.workgroupsize === (8, 4, 1, 1)
    @test with_interior(p1, nothing).workgroupsize === (8, 4, 1, 1)
    du0, du1 = similar(u), similar(u)
    gh_rhs!(du0, u, p0, zero(T))
    gh_rhs!(du1, u, p1, zero(T))
    @test isequal(du0, du1)
end

@testset "The groups of lanes cover every row exactly once or overlap at its end" begin
    # Guards the overlapping tail. A point no group covers keeps whatever `du` held;
    # a group that starts past `N − W + 1` reads and writes the next row.
    for N in (2, 4, 6, 8, 10, 12, 16, 17), W in (1, 2, 4, 8)
        W ≤ N || continue
        starts = filter(i -> is_lane_leader(i, N, W), 1:N)
        covered = sort(unique(reduce(vcat, [collect(s:s + W - 1) for s in starts])))
        @test covered == 1:N
        @test all(s -> s + W - 1 ≤ N, starts)
        @test length(starts) == cld(N, W)
    end
end

# `du` from the scalar kernel and from the host's lanes on the same filled state, with
# the size of the terms at a sample of points in every block, at time `t` (added in
# step B1, for a gauge source that depends on it).
function lanes_against_scalar(::Type{T}, case, forest; q, t=zero(T)) where {T}
    ops = Operators(prolongation=q + 2, restriction=q + 2)
    fs = FieldSet{T}(forest, 20; G=q ÷ 2 + 1, centering=vertexcentered(3),
                     parity=state_parity(forest))
    fill_exact!(fs, case, zero(T); interior=case.interior)
    u = statevector(fs)
    gather!(u, fs)
    probs = map((1, nothing)) do W
        p = GHProblem(fs, GhostSchedule(fs, ops), case; q=q, simd_width=W)
        case.interior === nothing && return p
        dt = gh_dt(p, u; cfl=T(1 // 4))
        return with_interior(p, chunk_interior(case, dt, nothing,
                                               default_relaxation_rate(case);
                                               default=true, interior=case.interior))
    end
    dus = map(probs) do p
        du = fill!(similar(u), T(NaN))
        gh_rhs!(du, u, p, T(t))
        du
    end
    # The scale at points the kernel evolves: inside a hole's layer the stale core
    # data has steep differences that would make any bound loose.
    N = forest.N
    int = probs[1].interior
    evolved(b, o) = int === nothing ||
        is_outside(int, interior_point(int, T(t),
                                       point_position(probs[1].origins, probs[1].spacings,
                                                      b, o)))
    S = maximum(rhs_scale(fs, b, ntuple(d -> o[d] + fs.G[d], Val(3)), q)
                for b in 1:nblocks(fs),
                    o in ((1, 1, 1), (N ÷ 2, N ÷ 2, N ÷ 2), (N, 2, N - 1)) if evolved(b, o))
    return (; W=probs[2].valsimd, scalar=dus[1], lanes=dus[2], S)
end

# The quick tier keeps the Float64 gauge wave, both widths of its rows, and the
# hole fixture, whose layer and core are the hole's branches; the Float32 rows,
# the octant's algebraic source and the moving quadrant's roll-on are the gate's.
# Each of those sources is on lanes in the quick tier too, point by point, in the
# two testsets after this one.
simd_case_tier(label) =
    occursin("Float32", label) || startswith(label, "the octant") ||
    startswith(label, "the moving") ? :gate : :quick

@tier_each simd_case_tier(label) @testset "The lanes are the scalar kernel, every point written: $label" for
    (label, T, q, make, t) in (
        ("gauge wave, N = 8", Float64, 4,
         T -> (c = gauge_wave_case(T; ε_KO=T(1 // 2), γ0=one(T), γ2=T(-1 // 2));
               (c, gh_forest(T, c; N=8, roots=2))), 0),
        ("gauge wave, N = 10 (an overlapping group)", Float64, 4,
         T -> (c = gauge_wave_case(T; ε_KO=T(1 // 2), γ0=one(T), γ2=T(-1 // 2));
               (c, gh_forest(T, c; N=10, roots=2))), 0),
        ("gauge wave, Float32, N = 12", Float32, 4,
         T -> (c = gauge_wave_case(T; ε_KO=T(1 // 2), γ0=one(T), γ2=T(-1 // 2));
               (c, gh_forest(T, c; N=12, roots=2))), 0),
        ("the hole fixture: sampled source, layer, core, N = 10", Float64, 2,
         T -> (c = hole_fixture(T; q=2); (c, hole_fixture_forest(T, c; N=10))), 0),
        ("the octant hole, algebraic source", Float64, 2,
         T -> (c = kerr_schild_case(T; halfwidth=T(5 // 2), r_0=T(2 // 5),
                                    r_1=T(23 // 20), chunk=T(1 // 10), octant=true,
                                    gauge_source=:algebraic);
               (c, gh_forest(T, c; N=12, roots=2))), 0),
        # Added in step B1: the damped harmonic gauge rolled on from the moving
        # quadrant hole's own source, half way — both sources and the blend on
        # lanes, the Gaussian at each lane's position. (The composite's weights
        # and an accelerating hole's rate are the next testset's, lane by lane:
        # no case takes a source that does not make its background exact.)
        ("the moving quadrant hole, the roll-on to the damped harmonic gauge half way",
         Float64, 2,
         T -> (c0 = kerr_schild_case(T; halfwidth=T(5 // 2), r_0=T(2 // 5),
                                     r_1=T(11 // 10), chunk=T(1 // 10), v=1 // 5,
                                     x0=-1 // 4, octant=:quadrant, gauge_source=:algebraic);
               c = kerr_schild_case(T; halfwidth=T(5 // 2), r_0=T(2 // 5),
                                    r_1=T(11 // 10), chunk=T(1 // 10), v=1 // 5,
                                    x0=-1 // 4, octant=:quadrant,
                                    gauge_source=RolledGaugeSource(
                                        c0.gauge, DampedHarmonicSource(T; σ_r=32);
                                        σ_g=1, t_0=1));
               (c, gh_forest(T, c; N=12, roots=(4, 2, 2)))), 2))
    # Guards the lane kernel on every branch it takes: a lane read at the wrong
    # offset, a group that skips or overruns its row's end, a hole's group sent down
    # the lanes with a point inside the layer, a gauge source read for the wrong
    # point. Each of those is an error of the size of a term, not of its roundoff.
    case, forest = make(T)
    r = lanes_against_scalar(T, case, forest; q=q, t=t)
    @test r.W === Val(default_simd_width(T, CPU(), forest.N))
    @test r.W !== Val(1)
    @test !any(isnan, r.scalar)
    @test !any(isnan, r.lanes)
    worst = maximum(abs.(r.lanes .- r.scalar)) / r.S
    @info "lanes against the scalar kernel" label W = r.W bitwise = isequal(r.lanes, r.scalar) worst_in_eps = worst / eps(T)
    @test worst ≤ 64 * eps(T)
end

@testset "The algebraic source on lanes is the scalar source, lane by lane" begin
    # Guards `_select` in the closed form: a lane whose root is clamped beside a lane
    # whose root is not. A branch taken for all lanes at once would clamp the wrong
    # ones; the root of a negative argument would be a `NaN` where a zero belongs.
    T = Float64
    src = KerrSchildSource(T; M=1, spin=(0, 0, 9 // 10), velocity=(1 // 5, 0, 0))
    rng = Xoshiro(3)
    rad(h) = (w = TreeGeneralizedHarmonic._sym4(h) * src.u;
              src.M^2 - sum(src.S .* w)^2)
    hs = SVector{10,T}[]
    while length(hs) < 4
        h = SVector{10,T}((length(hs) < 2 ? 1 // 10 : 3) .* randn(rng, T, 10))
        (rad(h) > 0) == (length(hs) < 2) && push!(hs, h)
    end
    ds = [ntuple(_ -> SVector{10,T}(randn(rng, T, 10)), 4) for _ in 1:4]
    lane(xs, c) = Vec(ntuple(l -> xs[l][c], 4))
    hv = SVector{10}(ntuple(c -> lane(hs, c), 10))
    dv = ntuple(a -> SVector{10}(ntuple(c -> lane([d[a] for d in ds], c), 10)), 4)
    Hv, dHv = algebraic_gauge_source(src, hv, dv[1], (dv[2], dv[3], dv[4]))
    for l in 1:4
        Hs, dHs = algebraic_gauge_source(src, hs[l], ds[l][1], (ds[l][2], ds[l][3], ds[l][4]))
        scale = 1 + maximum(abs, Hs) + maximum(abs, dHs)
        @test maximum(abs.(map(x -> x[l], Hv) .- Hs)) ≤ 16 * eps(T) * scale
        @test maximum(abs.(map(x -> x[l], dHv) .- dHs)) ≤ 16 * eps(T) * scale
    end
end

@testset "The step-B1 sources on lanes are the scalar sources, lane by lane" begin
    # Guards what the lanes add to the new sources (added in step B1): a position
    # that is one `Vec` per axis (the composite's weights, the damped harmonic
    # gauge's Gaussian), `log` and `exp` of lane values, the integer powers, and
    # the scalar time beside them (the tracks, the roll-on). A lane read at
    # another lane's position, or a branch taken for all lanes at once, is an
    # error of the size of the source.
    T = Float64
    rng = Xoshiro(25)
    holes = (TrackedHole(T; M=1 // 2, spin=(0, 1 // 10, 2 // 5), center=(4, 1 // 2, 0),
                         velocity=(1 // 20, 9 // 50, 0), acceleration=(-3 // 250, 0, 0),
                         t_p=1 // 2),
             TrackedHole(T; M=9 // 20, spin=(0, 0, -1 // 5), center=(-4, -1 // 2, 0),
                         velocity=(0, -1 // 5, 0), acceleration=(1 // 80, 0, 0),
                         t_p=1 // 2))
    dh = DampedHarmonicSource(T; σ_r=8, A_L2=1 // 2, e_L2=1, center=(1, 0, 0))
    srcs = (("two tracked holes", CompositeKerrSchildSource(holes...)),
            ("one accelerating hole", CompositeKerrSchildSource(holes[1])),
            ("damped harmonic", dh),
            ("roll-on half way", RolledGaugeSource(CompositeKerrSchildSource(holes...), dh;
                                                   σ_g=1)))
    lane(xs, c) = Vec(ntuple(l -> xs[l][c], 4))
    hs = [SVector{10,T}(randn(rng, T, 10) / 10) for _ in 1:4]
    ds = [ntuple(_ -> SVector{10,T}(randn(rng, T, 10) / 10), 4) for _ in 1:4]
    xs = [SVector{3,T}(4 * randn(rng, T, 3)) for _ in 1:4]
    hv = SVector{10}(ntuple(c -> lane(hs, c), 10))
    dv = ntuple(a -> SVector{10}(ntuple(c -> lane([d[a] for d in ds], c), 10)), 4)
    xv = (lane(xs, 1), lane(xs, 2), lane(xs, 3))
    t = T(3 // 2)
    for (label, src) in srcs
        Hv, dHv = algebraic_gauge_source(src, xv, t, hv, dv[1], (dv[2], dv[3], dv[4]))
        worst = 0.0
        for l in 1:4
            Hs, dHs = algebraic_gauge_source(src, Tuple(xs[l]), t, hs[l], ds[l][1],
                                             (ds[l][2], ds[l][3], ds[l][4]))
            scale = 1 + maximum(abs, Hs) + maximum(abs, dHs)
            worst = max(worst, maximum(abs.(map(x -> x[l], Hv) .- Hs)) / scale,
                        maximum(abs.(map(x -> x[l], dHv) .- dHs)) / scale)
        end
        @test worst ≤ 16 * eps(T)
    end
end
