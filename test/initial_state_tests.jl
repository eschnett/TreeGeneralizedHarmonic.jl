# The initial state from 3+1 data sampled at the owned vertices (GH-9 of the coupling
# contract with TreeGRRMHD, added 2026-11-30).
#
# `CODE.md`, "The initial state from 3+1 data (GH-9)": a script whose data have no
# closed form — a solved binary sampled at the vertices — starts this package from
# `(α, β^i, γ_ij, K_ij)` at its owned vertices. The failures these tests exist to
# catch are an adapter read at the wrong index (the stored instead of the owned one
# gives the neighbouring vertex's metric, which looks like a metric), a curvature of
# the wrong sign or a transposed `D_iβ_j` (both still give a momentum), a gradient
# that is not the scheme's (the state is then right to the order of the data but
# its `C_a` is not roundoff), and a gauge source of the wrong kind in the `C_a`
# solve (right on a harmonic background, wrong on every other).

using StaticArrays: SVector, SMatrix
import SpacetimeMetrics as SM9
const GH9 = TreeGeneralizedHarmonic

# A SpacetimeMetrics metric in the coupling contract's adapter form, as TreeGRRMHD's
# `SampledADM` is: bound to a field set it answers `(; α, β, γ, K)` at an owned
# vertex, from the metric at that vertex's position.
struct SampledSlice{M,O,H,T}
    metric::M
    origins::O
    spacings::H
    t::T
end
# Its arrays reach the kernel as a device's: the struct is adapted as a kernel
# argument is (TreeAMR 0.4's CPU is a device too), as `BoundADMMetric` is.
GH9.Adapt.@adapt_structure SampledSlice
(s::SampledSlice)(::FieldSet) = s
@inline function (s::SampledSlice)(n::NTuple{3,Int}, b)
    x = GH9.point_position(s.origins, s.spacings, b, n)
    pt = SVector(s.t, x[1], x[2], x[3])
    α, β, γ = SM9.adm_decompose(s.metric, pt)
    return (; α, β, γ, K=SM9.ExtrinsicCurvature(s.metric, pt))
end
sampled_slice(metric, p, t) =
    SampledSlice(metric, p.origins, p.spacings, eltype(p.U.work)(t))

# The case off the hole: a box at `2 ≤ x, y, z ≤ 4`, all faces Dirichlet, so that no
# singular set is inside it and the problem has no interior.
slice_case(::Type{T}, bg; gauge_source=nothing) where {T} =
    GHCase(T, bg; box=ntuple(_ -> (T(2), T(4)), 3), periodic=(false, false, false),
           ε_KO=zero(T), γ0=one(T), γ2=zero(T), gauge_source=gauge_source)

# The settled state's `h` and `Π` at the owned vertices, as `(N+1)³ × 10 × blocks`.
function slice_parts(p, u, t)
    A = statearray(GH9.settle!(p, copy(u), t), p.U)
    return A[:, :, :, 1:10, :], A[:, :, :, 11:20, :]
end

@testset verbose = true "initial_state! from 3+1 data at the owned vertices (GH-9)" begin
    T = Float64
    q = 4

    @testset "On Harmonic(1, 0) sampled at the vertices, the state is fill_exact!'s to order q" begin
        # Guards the index the adapter is called at, `h` from `(α, β, γ)`, and `Π`
        # from the curvature and the scheme's gradient: `h` is the analytic offset
        # to roundoff, and `Π` differs from the analytic one by the stencil's
        # truncation, which converges at `q` only if every term is right.
        bg = SM9.Harmonic(one(T), zero(T))
        case = slice_case(T, bg)
        Ns = (8, 12, 16)
        rows = map(Ns) do N
            _, _, p = gh_setup(T, case; N=N, roots=1, q=q)
            ue = statevector(p.U)
            GH9.initial_state!(ue, p, zero(T))
            us = similar(ue)
            @test GH9.initial_state!(us, p, sampled_slice(bg, p, zero(T)), zero(T)) === us
            he, Πe = slice_parts(p, ue, zero(T))
            hs, Πs = slice_parts(p, us, zero(T))
            (; h=2 / N, dh=maximum(abs, hs - he), dΠ=maximum(abs, Πs - Πe),
             Πscale=maximum(abs, Πe))
        end
        @info "GH-9 on harmonic Schwarzschild" rows
        @test all(r -> r.dh < 64eps(T), rows)
        @test all(r -> r.Πscale > 1 // 100, rows)        # a test of something
        rates = [log(rows[i].dΠ / rows[i + 1].dΠ) / log(rows[i].h / rows[i + 1].h)
                 for i in 1:2]
        @test all(>(q - 1 // 4), rates)
        @test rows[end].dΠ < 1e-5
    end

    @testset "C_a at t = 0 is roundoff, under each kind of source" begin
        # Guards the `C_a = 0` solve: it is made with the gradient the constraint
        # monitor forms and under the problem's own source — none on a harmonic
        # background, the sampled `−Γ_a` on a static Kerr-Schild hole, and the
        # closed form where the case carries one. The analytic state beside it
        # has `C_a` at the stencil's truncation, which is what makes the roundoff
        # a statement about the solve.
        cases = (("harmonic, no source", SM9.Harmonic(one(T), zero(T)), nothing),
                 ("Kerr-Schild, the sampled source", SM9.KerrSchild(one(T), zero(T)), nothing),
                 ("Kerr-Schild, the algebraic source", SM9.KerrSchild(one(T), zero(T)),
                  KerrSchildSource(T; M=1)))
        for (label, bg, src) in cases
            case = slice_case(T, bg; gauge_source=src)
            _, _, p = gh_setup(T, case; N=8, roots=1, q=q)
            u = statevector(p.U)
            GH9.initial_state!(u, p, sampled_slice(bg, p, zero(T)), zero(T))
            gh_constraint!(p, u, zero(T))
            Cs = maximum(constraint_norms(p).gauge_linf)
            GH9.initial_state!(u, p, zero(T))
            gh_constraint!(p, u, zero(T))
            Ce = maximum(constraint_norms(p).gauge_linf)
            @info "GH-9's C_a, $label" Cs Ce
            @test Cs < 1e-13
            @test Ce > 1e-9
        end
    end

    # On the ball (GH-11, added 2026-12-18): the spinning harmonic hole of mass one,
    # boosted at `1/5` along `z` and centred at `(9, 4, −3)`, outside the ball of
    # radius 4 — an exact vacuum solution with no source, smooth on every patch,
    # with no symmetry that lines up with the ball's (`ball_tests.jl`'s). The start
    # from its slice at the vertices against its exact state, patch by patch.
    ball_slice(N) = begin
        layout = GH9.TreeMultiPatch.ThirteenPatchBall{T}(1, 5 // 2, 4, (2, 1, 1))
        line = GH9.HoleCenter(T, (9, 4, -3), (0, 0, 1 // 5))
        bg = GH9.hole_on_line(T, 1, 1 // 2, line; harmonic=true)
        case = ball_case(T, bg; layout=layout, ε_KO=T(1 // 2), γ0=one(T), γ2=zero(T))
        p = ball_problem(T, case, layout; N=N, q=q)
        t = T(1 // 3)
        ue = statevector(p.U)
        GH9.initial_state!(ue, p, t)
        us = similar(ue)
        GH9.initial_state!(us, p, sampled_slice(bg, p, t), t)
        he, Πe = slice_parts(p, ue, t)
        hs, Πs = slice_parts(p, us, t)
        pat = block_patches(p.U.forest)
        dΠ = [maximum(abs, Πs[:, :, :, :, pat .== k] - Πe[:, :, :, :, pat .== k])
              for k in 1:13]
        # `C_a` off the blocks' faces, and on them: a glued point's copies hold the
        # mean of the two patches' solves (the state is unified), which each
        # patch's monitor differentiates with its own stencil, and the sphere's
        # points hold the hook's state, which every fill prescribes there.
        Cface(v) = begin
            gh_constraint!(p, v, t)
            C = Array(p.diag.work)[:, :, :, GH9.DIAG_CGH:(GH9.DIAG_CGH + 3), :]
            inside, face = zero(T), zero(T)
            for b in axes(C, 5), k in 1:(N + 1), j in 1:(N + 1), i in 1:(N + 1)
                c = maximum(abs, C[i, j, k, :, b])
                onface = i in (1, N + 1) || j in (1, N + 1) || k in (1, N + 1)
                onface ? (face = max(face, c)) : (inside = max(inside, c))
            end
            (inside, face)
        end
        Cs, Csf = Cface(us)
        Ce, Cef = Cface(ue)
        (; dh=maximum(abs, hs - he), dΠ, Πscale=maximum(abs, Πe), Cs, Csf, Ce, Cef)
    end

    @testset "On the ball the start is the exact state to order q on every patch, its C_a roundoff" begin
        # Guards the shells' chain rule in the start's gradient and the cube's
        # physical spacing: without the chain rule a shell's `Π` is off by the map's
        # Jacobian, and with a gradient that is not the monitor's its `C_a` is not
        # roundoff off the blocks' faces. On them the start is no worse than the
        # exact state, to rounding: a glued point holds the mean of two solves,
        # and the sphere the hook's state. And the ball's refusal is gone.
        r = ball_slice(8)
        @info "GH-9 on the ball, N = 8" r.dh r.dΠ r.Πscale r.Cs r.Csf r.Ce r.Cef
        @test r.dh < 64eps(T)
        @test all(r.dΠ .< r.Πscale / 100)
        @test r.Cs < 1e-13
        @test r.Ce > 1e-9
        # The two are the same value where it is largest, the sphere, to rounding:
        # bit for bit on the M3, 3.5e−17 apart on Symmetry's Zen nodes (gate job
        # 644053).
        @test r.Csf <= r.Cef * (1 + 1e-9)
    end

    @tier :gate @testset "On the ball the start's Π converges at order q on every patch" begin
        rows = (ball_slice(8), ball_slice(16))
        order = log2.(rows[1].dΠ ./ rows[2].dΠ)
        @info "GH-9 on the ball: order by patch" order
        @test all(order .> q - 1 // 2)
        @test rows[2].Cs < 1e-13
    end

    @testset "a problem with an interior is refused" begin
        # Guards the core rule: it writes the background inside the core, where
        # sampled data have nothing, so a hole's problem is refused by name rather
        # than started from a mixture.
        case = kerr_schild_case(T; a=T(1 // 2), halfwidth=T(4), r_0=T(5 // 8),
                                r_1=T(23 // 16), chunk=T(1 // 2))
        forest = gh_forest(T, case; N=8, roots=2)
        fs = FieldSet{T}(forest, 20; G=q ÷ 2 + 1, centering=vertexcentered(3))
        ops = Operators(prolongation=q + 2, restriction=q + 2)
        p = GHProblem(fs, GhostSchedule(fs, ops), case; q=q, margin_check=false)
        u = statevector(fs)
        @test_throws "refuses a problem with an interior" GH9.initial_state!(
            u, p, sampled_slice(case.background, p, zero(T)), zero(T))
    end
end
