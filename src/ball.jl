# The cube and the shells (step B5): the state on TreeMultiPatch's
# thirteen-patch ball. The cube's blocks run the kernel of `evolution.jl`
# unchanged, with their physical origins and spacings; the shells' blocks run
# the same stencils in their logical coordinates with the map's chain rule
# contracted into the coefficients. The state stays in Cartesian components on
# every patch, so a glue interpolates each component as a scalar (TreeAMR's
# `glue = :interpolate`) and only the derivatives see the map. See `CODE.md`,
# "The cube and the shells".

"""
    BallGeometry

What a [`GHProblem`](@ref) on a forest of patches needs beyond the brick's: the
atlas `layout` (a TreeMultiPatch layout, `isbits`, a kernel argument), each local
block's patch, the cube's blocks' **physical** corners and spacings (the cube's
map is affine, `x = origin + scale ⋅ ξ`; a corner is `(lo, B)`, the patch's anchor
and the block's integer corner, from which [`point_position`](@ref) places a point
as TreeAMR's `nodeposition` does), and `hmin`, the smallest of the cube's
physical spacings and the shells' logical spacings over their largest logical
speed of light, which is what the time step reads. `frozen` makes the outer
sphere's hook the data at `t = 0` (`CODE.md`, "The outer boundary and the wave
zone", option 1). `walls` marks the points the hook prescribes, every copy of
every point of the outer sphere (`1`, else `0`, in the state's closed-box shape
without the variables; [`prescribed_points`](@ref)), where the right-hand side
writes the hook's rate ([`ball_wall_rates!`](@ref)). Built by
[`ball_geometry`](@ref).
"""
struct BallGeometry{L,P,O,V,T,W}
    layout::L
    patches::P
    corigins::O
    cspacings::V
    hmin::T
    frozen::Bool
    walls::W
end

"""
    ball_geometry(U::FieldSet, layout; frozen = false, schedule = nothing) -> BallGeometry

The [`BallGeometry`](@ref) of `U`'s forest under the atlas `layout`, which must
be the forest's (TreeMultiPatch's `check_layout`). `hmin` is a minimum over the
ranks. With `schedule`, `U`'s, the outer sphere's points are marked
([`prescribed_points`](@ref)), which a right-hand side needs; without it `walls`
is `nothing`, and [`rhs!`](@ref) refuses the problem.
"""
function ball_geometry(U::FieldSet{T,3}, layout; frozen::Bool=false,
                       schedule=nothing) where {T}
    forest = U.forest
    TreeMultiPatch.check_layout(layout, forest)
    TreeMultiPatch.affine_patch(layout, 1) || throw(ArgumentError(
        "the cube and the shells keep the holes and the refinement in patch 1, " *
        "whose map must be affine, and this layout's patch 1 is not"))
    backend = get_backend(U.work)
    patches = block_patches(forest)
    origins = block_origins(forest, T)
    spacings = block_spacings(forest, T)
    corners = block_corners(forest, T)
    o1, s1 = TreeMultiPatch.affine_map(layout, 1)
    scale = T(s1)
    # The cube's corners in physical coordinates: the anchor mapped, the integer
    # corner kept, so that a point is `fma(B + I − 1, scale h, o1 + scale lo)`.
    corigins = map(1:nblocks(U)) do b
        lo, B = corners[b]
        patches[b] == 1 ?
            (ntuple(d -> T(o1[d]) + scale * lo[d], Val(3)), B) : (lo, B)
    end
    cspacings = map(b -> patches[b] == 1 ? scale * spacings[b] : spacings[b],
                    1:nblocks(U))
    hmin = typemax(T)
    for b in 1:nblocks(U)
        if patches[b] == 1
            hmin = min(hmin, cspacings[b])
            continue
        end
        # The largest logical speed over a 3³ lattice of the closed block.
        h, o = spacings[b], origins[b]
        c = zero(T)
        for I in CartesianIndices((3, 3, 3))
            ξ = ntuple(d -> o[d] + (I[d] - 1) * (forest.N * h / 2), Val(3))
            c = max(c, T(TreeMultiPatch.logical_speed(layout, ξ, patches[b])))
        end
        hmin = min(hmin, h / c)
    end
    hmin = rank_reduce(min, forest, hmin; present=nblocks(U) > 0)
    walls = schedule === nothing ? nothing : prescribed_points(U, schedule)
    return BallGeometry(layout, to_backend(backend, patches),
                        to_backend(backend, corigins), to_backend(backend, cspacings),
                        hmin, frozen, walls)
end

"""
    prescribed_points(U::FieldSet, schedule) -> array

Which points of `U`'s closed boxes a prescribed hook writes — every copy of
every point on an outer face, the ball's sphere — as `1` (else `0`) in the
shape `(N+1, N+1, N+1, nblocks)`, on `U`'s backend.

Found by asking the fill itself, so that the rule is TreeAMR's and not a second
opinion of this package's: the working array zeroed, filled with a prescribed
hook that gives one everywhere, and read back on the closed boxes — the fill
writes the hook only at the wall's points and its copies, and moves nothing but
zeros elsewhere (the means across a glue, the parity of a mirror). `U`'s working
array is restored after, since a problem is built while it holds a state
(`evolve!`'s regrid gathers after the problem). Collective, as a fill is.
"""
function prescribed_points(U::FieldSet{T,3}, schedule) where {T}
    saved = copy(U.work)
    fill!(U.work, zero(T))
    hook = CellBoundary(WithPatch(AllVariables((ξ, q, δ) ->
        ntuple(_ -> one(ξ[1]), Val(2NC)))); wall=:prescribed)
    fill_ghosts!(U, schedule; boundary=hook)
    w = Array(U.work)
    copyto!(U.work, saved)
    G, N = U.G, U.forest.N
    mask = UInt8[w[G[1] + i, G[2] + j, G[3] + k, 1, b] != 0
                 for i in 1:(N + 1), j in 1:(N + 1), k in 1:(N + 1), b in 1:nblocks(U)]
    return to_backend(get_backend(U.work), mask)
end

"""
    ball_wall_rates!(du, p::GHProblem, t)

The right-hand side at the outer sphere's points, which the hook prescribes
(`wall = :prescribed`, [`ball_dirichlet`](@ref)): TreeAMR leaves these entries
of `du` to the application, "zero or the hook's time derivative" (its
`CellBoundary`). Zero for a frozen sphere, whose data are those at `t = 0`; for a
live one the background's rate at the point, `∂_t h` from the dual pass and
`∂_t Π` a centered difference ([`background_state_rate`](@ref), with
`δ = ε^{1/3} R`, `R` the sphere's radius). Without it the sphere's state would
follow the scheme's own `du` there and drift from the hook's data, which the
fill overwrites in the working array but nothing overwrites in the state
(`CODE.md`, "Every state is unified"). Called by [`rhs!`](@ref) before it
unifies `du`, so that the copies of a sphere point, evaluated at positions that
differ in the last bit across a glue, become one number.
"""
function ball_wall_rates!(du, p, t)
    g = p.ball
    g.walls === nothing && throw(ArgumentError(
        "this problem's ball geometry was built without its schedule, so it does not " *
        "know the outer sphere's points, whose du the right-hand side writes: build " *
        "the geometry with ball_geometry(U, layout; schedule), as GHProblem does."))
    T = eltype(p.U.work)
    δ = cbrt(eps(T)) * T(TreeMultiPatch.outer_radius(g.layout))
    map_blocks!(ball_wall_rate_kernel!, p.U, statearray(du, p.U), g.walls, p.origins,
                p.spacings, g.patches, g.layout, data_background(p.case), T(t), δ,
                g.frozen)
    return nothing
end

@kernel function ball_wall_rate_kernel!(du, @Const(walls), @Const(origins),
                                        @Const(spacings), @Const(patches), layout, bg,
                                        t, δ, frozen)
    I = @index(Global, NTuple)
    b = I[4]
    T = eltype(du)
    if walls[I[1], I[2], I[3], b] != 0
        if frozen
            for v in 1:(2NC)
                du[I[1], I[2], I[3], v, b] = zero(T)
            end
        else
            # The problem's corners are physical on every patch (`BallCorners`),
            # so the position is the point's, mapped once already.
            x = point_position(origins, spacings, b, I)
            _, _, ∂ₜh, ∂ₜΠ = background_state_rate(bg, t, x, δ)
            for v in 1:NC
                du[I[1], I[2], I[3], v, b] = ∂ₜh[v]
                du[I[1], I[2], I[3], NC + v, b] = ∂ₜΠ[v]
            end
        end
    end
end

"""
    state_positions(U, layout, backend) -> (origins, spacings)

The corners and spacings a kernel places `U`'s points with: the forest's on a
brick (`layout === nothing`), and on the ball the physical ones a problem uses
([`BallCorners`](@ref), `BallGeometry.cspacings`) — for a writer that runs
before any problem exists, the `:fitted` initial data (added 2026-12-02).
"""
function state_positions(U::FieldSet{T,3}, ::Nothing, backend) where {T}
    return (to_backend(backend, block_corners(U.forest, T)),
            to_backend(backend, block_spacings(U.forest, T)))
end
function state_positions(U::FieldSet{T,3}, layout, backend) where {T}
    g = ball_geometry(U, layout)
    return (BallCorners(g.corigins, g.patches, g.layout), g.cspacings)
end

ball_layout(::Nothing) = nothing
ball_layout(g::BallGeometry) = g.layout

"""
    BallCorners(corners, patches, layout)

The positions of a problem on the ball, in the place of the brick's
`origins` (holes in the cube, added 2026-11-30): every kernel that forms a
position through [`point_position`](@ref) gets the **physical** position of its
point on every patch. A cube block's corner is the cube's physical one
(`BallGeometry.corigins`), so the cube's positions are the cube kernel's, bit
for bit; a shell block's is its logical one, mapped through the atlas. With
`BallGeometry.cspacings` as the spacings, a kernel that reads a position and
the interior — the core rule, the paste, the range projection, the target's
cache, a mask — is right on the ball without knowing it. One that takes
derivatives is not: its spacings on a shell are logical and it has no chain
rule, so it refuses a ball ([`refuse_on_ball`](@ref)) or has a ball kernel of
its own.
"""
struct BallCorners{O,P,L}
    corners::O
    patches::P
    layout::L
end

Adapt.@adapt_structure BallCorners

"""
    check_interior_in_cube(g::BallGeometry, forest, interior, G; t = 0)

Refuse an interior that is not inside the ball's cube with room to spare: its
outermost radius (`r_1`, or a tracked layer's `r_out − offset`) plus `G` of the
cube's finest spacing about its center, at `t`, must lie inside the cube. The
interior's kernels run on the cube's blocks and its checks read the cube's
spacings ([`leaf_box`](@ref)); a shell holds no hole (holes in the cube, added
2026-11-30).

The cube's finest spacing is the forest's, over all its leaves
([`physical_min_spacing`](@ref)), not over this rank's blocks: a rank that holds
no block of the cube would otherwise refuse alone and leave the others waiting
in their next collective (found on the ball over MPI, 2026-12-09).
"""
# Several holes (step B4, added 2026-12-08): each hole's interior in the cube.
check_interior_in_cube(g::BallGeometry, forest, int::HoleInteriors{K}, G::Integer;
                       t=0) where {K} =
    (foreach(A -> check_interior_in_cube(g, forest, int.holes[A], G; t=t), 1:K); nothing)
function check_interior_in_cube(g::BallGeometry, forest, int, G::Integer; t=0)
    T = typeof(g.hmin)
    c = center_at(int.center, T(t))
    hc = physical_min_spacing(T, forest, g)
    r = interior_outer_radius(int) + G * hc
    # On a reduced ball the hole and its images lie in the full ball's cube, a
    # hole on a mirror plane or across a seam included (step B4).
    full = g.layout isa TreeMultiPatch.SymmetricBall ? g.layout.full : g.layout
    o, s = TreeMultiPatch.affine_map(full, 1)
    n = TreeMultiPatch.patch_roots(full, 1)
    lo = ntuple(d -> T(o[d]), Val(3))
    hi = ntuple(d -> T(o[d]) + T(s) * n[d], Val(3))
    inside = all(d -> lo[d] + r ≤ c[d] ≤ hi[d] - r, 1:3)
    inside || throw(ArgumentError(
        "the hole's interior reaches out of the ball's cube: its outermost radius " *
        "and a stencil's reach, $r, about the center $(Tuple(c)) at t = $t, against " *
        "the cube $(lo) … $(hi). The interior runs on the cube's blocks only; move " *
        "the hole inward or enlarge the cube (CODE.md, \"The cube and the shells\")."))
    return nothing
end

"""
    physical_min_spacing(T, forest, ball) -> T

The finest spacing of `forest` in physical units: TreeAMR's `minimum_spacing` on
a brick (`ball === nothing`), and on the ball (`ball` a [`BallGeometry`](@ref) or
the layout) the cube's finest, its logical spacing times the cube's scale — the
spacing a hole in the cube is resolved with (added 2026-12-02). The shells'
spacings are logical and hold no hole.
"""
physical_min_spacing(::Type{T}, forest, ::Nothing) where {T} = minimum_spacing(T, forest)
function physical_min_spacing(::Type{T}, forest, ball) where {T}
    h = T(Inf)
    for k in forest.leaves
        box = leaf_box(T, forest, k, ball)
        box === nothing || (h = min(h, box[2]))
    end
    return h
end

"""
    physical_leaf_spacing(T, forest, ball, x) -> Union{T,Nothing}

The physical spacing of the leaf holding the physical point `x`, or `nothing`
where no leaf holds it: on the ball only the cube's leaves, by their physical
boxes ([`leaf_box`](@ref)) — a search over the leaves, which is what
[`margin_efolds`](@ref)'s few hundred samples a find can afford (added
2026-12-02). The forest's logical coordinates are not the cube's affine image
of `[−1, 1]³`, so nothing here maps `x` back.
"""
function physical_leaf_spacing(::Type{T}, forest, ::Nothing, x) where {T}
    b = locate_point(forest, x)
    return b === nothing ? nothing : spacing(T, forest, forest.leaves[b])
end
function physical_leaf_spacing(::Type{T}, forest, ball, x) where {T}
    for k in forest.leaves
        box = leaf_box(T, forest, k, ball)
        box === nothing && continue
        ext, h = box
        all(d -> ext[d][1] ≤ x[d] ≤ ext[d][2], 1:3) && return h
    end
    return nothing
end

interior_outer_radius(int::Interior) = int.r_1
interior_outer_radius(int::FittedInterior) = int.r_out - int.offset

# A hole's center folded into a ball reduced by a symmetry (step B4, added
# 2026-12-08): the image under the group that lies on the reduced ball's side of
# every mirror and every turn's cut, so that an image hole outside the reduced
# ball is measured at its hole's spacing, which the symmetry makes the same. On
# a brick or a full ball, the center itself.
fold_center(ball, c) = c
fold_center(g::BallGeometry, c) = fold_center(g.layout, c)
function fold_center(l::TreeMultiPatch.SymmetricBall, c)
    x = SVector{3}(ntuple(d -> l.mirrors[d] ? abs(c[d]) : c[d], Val(3)))
    if l.turn == 2
        x[1] < 0 && (x = SVector(-x[1], -x[2], x[3]))
    elseif l.turn == 1
        for _ in 1:3
            (x[1] ≥ 0 && x[2] ≥ 0) && break
            x = SVector(x[2], -x[1], x[3])
        end
    end
    return x
end

leaf_box(::Type{T}, forest, k, g::BallGeometry) where {T} =
    leaf_box(T, forest, k, g.layout)

# The same from the atlas alone (the tracked hole in the cube, added
# 2026-12-02): `evolve!`'s geometry is built on a mesh before any problem, so it
# has the layout and no `BallGeometry`.
function leaf_box(::Type{T}, forest, k, layout) where {T}
    patch(forest, k) == 1 || return nothing
    o, s = TreeMultiPatch.affine_map(layout, 1)
    ext = block_extent(T, forest, k)
    S = T(s)
    return (ntuple(d -> (T(o[d]) + S * ext[d][1], T(o[d]) + S * ext[d][2]), Val(3)),
            S * spacing(T, forest, k))
end

@inline function point_position(c::BallCorners, spacings, b::Int, I)
    ξ = point_position(c.corners, spacings, b, I)
    p = Int(c.patches[b])
    return p == 1 ? ξ : TreeAMR.chart_map(c.layout, ξ, p)
end

# A kernel that forms positions from `p.origins` or takes derivatives without the
# map's chain rule would run on a ball and give a brick's numbers at logical
# positions. Under TreeAMR 0.2.12 such a launch was refused for the missing
# `appendix` keyword; TreeAMR 0.3 runs it, so the monitors refuse it here.
refuse_on_ball(p, what) = p.ball === nothing || throw(ArgumentError(
    "$what is not built on a ball: its kernel forms positions from TreeAMR's " *
    "logical origins and its derivatives have no chain rule for the shells' maps " *
    "(CODE.md, \"The cube and the shells\")."))

"""
    ball_case(T = Float64, background; layout, ε_KO, γ0, γ2, gauge_source = nothing,
              momentum = :superposition)

A [`GHCase`](@ref) of `background` on the ball `layout`: its box is the ball's
bounding cube, no face periodic or reflecting, so the outer sphere takes the
hook ([`ball_dirichlet`](@ref)). No hole (step B5). `gauge_source` is
[`GHCase`](@ref)'s: `nothing` samples a non-harmonic background's `H_a`
through the atlas, and an [`AlgebraicGaugeSource`](@ref) is evaluated at each
point's physical position (added 2026-12-02). `momentum` is [`GHCase`](@ref)'s too:
`:gauge` takes the data's and the outer sphere's `Π` from `C_a = 0` under
`gauge_source`.
"""
function ball_case(::Type{T}, background; layout, ε_KO, γ0, γ2,
                   gauge_source=nothing, momentum::Symbol=:superposition) where {T}
    R = T(TreeMultiPatch.outer_radius(layout))
    return GHCase(T, background; box=ntuple(_ -> (-R, R), Val(3)),
                  periodic=(false, false, false), ε_KO=ε_KO, γ0=γ0, γ2=γ2,
                  gauge_source=gauge_source, momentum=momentum)
end

"""
    ball_problem(T = Float64, case, layout; N, q, frozen = false, simd_width = nothing,
                 comm = nothing, backend = CPU()) -> GHProblem

The problem of `case` on TreeMultiPatch's `layout`, every patch at its roots, `N`
points a block: the forest (`layout_forest`), the state's field set interpolated
across every glue (`glue = :interpolate`) with `G = q/2 + 1`, and its schedule
with the atlas, prolongation and restriction at `q + 2` and the interpolation
across a glue at `q + 2` — exact to degree `q + 1`, as a second derivative of order
`q` needs (`CODE.md`, "The cube and the shells").

`layout` may be a ball reduced by a symmetry, TreeMultiPatch's `SymmetricBall`
(`ThirteenPatchBall(…; symmetry = :half_bitant)` and the like): its forest has
the patches' own mirror faces and turned glue entries (TreeAMR's M21), and the
state declares how it changes under them, [`state_parity`](@ref) per mirror
label, [`state_rotation`](@ref) under a quarter turn, [`state_halfturn`](@ref)
under a half turn (`CODE.md`, "The ball reduced by a symmetry").

`comm` distributes the forest over MPI ranks and `backend` puts the state on a
device, as for a brick's [`GHProblem`](@ref) (`CODE.md`, "Running distributed").
"""
function ball_problem(::Type{T}, case::GHCase{T}, layout; N, q, frozen::Bool=false,
                      simd_width=nothing, comm=nothing, backend=CPU()) where {T}
    forest = TreeMultiPatch.layout_forest(T, layout; N=N, comm=comm)
    return GHProblem(forest, case; q=q, layout=layout, backend=backend, frozen=frozen,
                     simd_width=simd_width)
end

# --- the map's chain rule ------------------------------------------------------
#
# With `K^a_i = ∂ξ^a/∂x^i` and the map's Hessian `H^k_bc = ∂²x^k/∂ξ^b∂ξ^c`,
#
#     ∂_i u = K^a_i ∂_a u,
#     ∂_i∂_j u = K^a_i K^b_j ∂_a∂_b u + (∂_i K^a_j) ∂_a u,
#     ∂_i K^a_j = −K^a_k H^k_bc K^b_i K^c_j .
#
# The Π components contract `∂_i∂_j h` with `A^{ij} = α√γ γ^{ij}`, `∂_i Π` with
# `β^i` and `∂_j h` with `∂_i A^{ij}`, so the map goes into the coefficients once
# per point, not into the twenty variables' derivatives:
#
#     Ã^{ab} = K^a_i A^{ij} K^b_j,   β̃^a = K^a_i β^i,
#     Ã^a = K^a_j ∂_i A^{ij} − K^a_k H^k_bc Ã^{bc},
#
# and a component is `β̃^a ∂_aΠ + (∂_iβ^i) Π + Ã^a ∂_a h + Ã^{ab} ∂_a∂_b h`, the
# cube's expression in logical derivatives. Everything here is generic in the
# number type: on the CPU's lanes `T` is a `Vec`.

# `K[a][i] = ∂ξ^a/∂x^i` from `J[i][a] = ∂x^i/∂ξ^a`, the adjugate over the
# determinant.
@inline function _inv3(J)
    j11, j12, j13 = J[1]
    j21, j22, j23 = J[2]
    j31, j32, j33 = J[3]
    c11 = j22 * j33 - j23 * j32
    c12 = j23 * j31 - j21 * j33
    c13 = j21 * j32 - j22 * j31
    c21 = j13 * j32 - j12 * j33
    c22 = j11 * j33 - j13 * j31
    c23 = j12 * j31 - j11 * j32
    c31 = j12 * j23 - j13 * j22
    c32 = j13 * j21 - j11 * j23
    c33 = j11 * j22 - j12 * j21
    id = one(j11) / (j11 * c11 + j12 * c12 + j13 * c13)
    return ((c11 * id, c21 * id, c31 * id), (c12 * id, c22 * id, c32 * id),
            (c13 * id, c23 * id, c33 * id))
end

"""
    shell_geometry(layout, ξ, p) -> (K, H)

The inverse Jacobian `K[a][i] = ∂ξ^a/∂x^i` and the Hessian `H[k][b][c] =
∂²x^k/∂ξ^b∂ξ^c` of patch `p`'s map at logical `ξ`, from TreeAMR's
`chart_jacobian` and `chart_hessian`.
"""
@inline function shell_geometry(layout, ξ, p)
    J = TreeAMR.chart_jacobian(layout, ξ, p)
    return _inv3(J), TreeAMR.chart_hessian(layout, ξ, p)
end

# The map's Hessian at a shell's point, evaluated where the head contracts it, after
# the source (added 2026-12-30): held from the start of the point, its 27 values were
# live across the register-heaviest part of the kernel. The CPU's lanes pack theirs
# beforehand and hand over the tuple.
struct LateHessian{L,X}
    layout::L
    ξ::X
    p::Int
end
@inline hessian_values(H::Tuple) = H
@inline hessian_values(H::LateHessian) = TreeAMR.chart_hessian(H.layout, H.ξ, H.p)

@inline _norm3(k) = sqrt(k[1] * k[1] + k[2] * k[2] + k[3] * k[3])

# `Ã^{ac} = (KA)^a_j K^c_j`.
@inline _kak(KA, K, a, c) = KA[a][1] * K[c][1] + KA[a][2] * K[c][2] + KA[a][3] * K[c][3]

"""
    gh_shell_head(T, work, Hwork, inner, b, x, t, var, st, sv, inv_h, γ0, γ2, εh, K,
                  H, ::Val{q}, ::Val{HASH}, ::Val{DISS}) -> (; ∂ₜh, msrc, β̃, divβ, Ã1, Ã)

[`gh_rhs_head`](@ref) on a shell: the same streaming order, with the stencils
along the logical axes, `inv_h` the logical spacing's inverse, `εh` the
dissipation's amplitude per logical axis, and the chain rule of `K` and `H` (see
the comment above). `H` is the Hessian's values, or a `LateHessian` that evaluates
them after the source. Returns the Π components' coefficients in logical
form: `β̃`, `∂_iβ^i`, `Ã^a` and `Ã^{ab}` (as `(11, 12, 13, 22, 23, 33)`).
"""
@inline function gh_shell_head(::Type{T}, work, Hwork, inner, b::Int, x, t, var::Int,
                               st, sv::Int, inv_h, γ0, γ2, εh, K, H, ::Val{q},
                               ::Val{HASH}, ::Val{DISS}, mat=nothing,
                               ::Val{HASMATTER}=Val(false)) where {T,q,HASH,DISS,
                                                                  HASMATTER}
    w1 = derivative_weights(T, Val(q), Val(1))
    wD = dissipation_weights(T, dissipation_rank(Val(q)))

    hv = SVector{NC,T}(@ntuple 10 v -> (@inbounds work[var + (v - 1) * sv]))
    Πv = SVector{NC,T}(@ntuple 10 v -> (@inbounds work[var + (NC + v - 1) * sv]))
    # The logical first derivatives of `h`, and the physical ones from them.
    Dh = @ntuple 3 a -> inv_h * SVector{NC,T}(@ntuple 10 v ->
        axis_stencil(w1, work, var + (v - 1) * sv, st[a]))
    ∂h = @ntuple 3 i -> (_scale(K[1][i], Dh[1]) + _scale(K[2][i], Dh[2])) +
                        _scale(K[3][i], Dh[3])
    g4, gu4, α, β, γu, sqrtγ = metric_quantities(_sym4(hv))
    a_div = α / sqrtγ
    β̃ = @ntuple 3 a -> K[a][1] * β[1] + K[a][2] * β[2] + K[a][3] * β[3]

    ∂ₜh = SVector{NC,T}(@ntuple 10 v ->
        _shell_dth(work, var + (v - 1) * sv, st, εh, β̃, a_div, Dh[1][v], Dh[2][v],
                   Dh[3][v], Πv[v], wD, Val(DISS)))

    Hl, dHl = gauge_source(T, Hwork, inner, b, Val(HASH), x, t, hv, ∂ₜh, ∂h)
    msrc = gh_node_source_lean(g4, gu4, α, sqrtγ, ∂ₜh, ∂h, Hl, dHl, γ0, γ2)
    if HASMATTER
        m = matter_at(T, mat, inner, b)
        msrc = msrc + matter_source(g4, α, β, γu, sqrtγ, m.ρ, m.S, m.Sij)
    end

    A = _scale(α * sqrtγ, γu)
    divβ, divA = metric_divergences(gu4, α, β, γu, sqrtγ, ∂h)
    # `Ã^{ab} = K^a_i A^{ij} K^b_j`, through `KA[a][j] = K^a_i A^{ij}`.
    KA = @ntuple 3 a -> (@ntuple 3 j -> K[a][1] * A[1, j] + K[a][2] * A[2, j] +
                                        K[a][3] * A[3, j])
    Ã = (_kak(KA, K, 1, 1), _kak(KA, K, 1, 2), _kak(KA, K, 1, 3), _kak(KA, K, 2, 2),
         _kak(KA, K, 2, 3), _kak(KA, K, 3, 3))
    Hx = hessian_values(H)
    # `H^k_bc Ã^{bc}` for each `k`, then `Ã^a = K^a_j ∂_i A^{ij} − K^a_k (H Ã)^k`.
    HÃ = @ntuple 3 k -> (Hx[k][1][1] * Ã[1] + Hx[k][2][2] * Ã[4] + Hx[k][3][3] * Ã[6]) +
                        2 * ((Hx[k][1][2] * Ã[2] + Hx[k][1][3] * Ã[3]) + Hx[k][2][3] * Ã[5])
    Ã1 = @ntuple 3 a -> (K[a][1] * divA[1] + K[a][2] * divA[2] + K[a][3] * divA[3]) -
                        (K[a][1] * HÃ[1] + K[a][2] * HÃ[2] + K[a][3] * HÃ[3])
    return (; ∂ₜh, msrc, β̃, divβ, Ã1, Ã)
end

# One component of `∂ₜh` on a shell: `β̃^a ∂_a h + (α/√γ) Π`, then the
# dissipation along each logical axis with that axis's amplitude.
@inline function _shell_dth(work, bh, st, εh, β̃, a_div, D1, D2, D3, Π_v, wD,
                            ::Val{DISS}) where {DISS}
    s = β̃[1] * D1 + β̃[2] * D2 + β̃[3] * D3 + a_div * Π_v
    DISS || return s
    return s + (εh[1] * axis_stencil(wD, work, bh, st[1]) +
                εh[2] * axis_stencil(wD, work, bh, st[2]) +
                εh[3] * axis_stencil(wD, work, bh, st[3]))
end

"""
    gh_shell_pi(T, work, var, st, sv, v, inv_h, εh, head, ::Val{q}, ::Val{DISS})

Component `v` of `∂ₜΠ` on a shell without its source: [`gh_rhs_pi`](@ref)'s
nine stencils of `h_v` and seven of `Π_v` along the logical axes, contracted with
[`gh_shell_head`](@ref)'s logical coefficients, and the dissipation per axis.
"""
@inline function gh_shell_pi(::Type{T}, work, var::Int, st, sv::Int, v::Int, inv_h, εh,
                             head, ::Val{q}, ::Val{DISS}) where {T,q,DISS}
    inv_h² = inv_h * inv_h
    w1 = derivative_weights(T, Val(q), Val(1))
    w2 = derivative_weights(T, Val(q), Val(2))
    wD = dissipation_weights(T, dissipation_rank(Val(q)))
    β̃, divβ, Ã1, Ã = head.β̃, head.divβ, head.Ã1, head.Ã
    bh = var + (v - 1) * sv
    bΠ = bh + NC * sv
    Π_v = @inbounds work[bΠ]
    D1 = inv_h * axis_stencil(w1, work, bh, st[1])
    D2 = inv_h * axis_stencil(w1, work, bh, st[2])
    D3 = inv_h * axis_stencil(w1, work, bh, st[3])
    E1 = inv_h * axis_stencil(w1, work, bΠ, st[1])
    E2 = inv_h * axis_stencil(w1, work, bΠ, st[2])
    E3 = inv_h * axis_stencil(w1, work, bΠ, st[3])
    s = β̃[1] * E1 + β̃[2] * E2 + β̃[3] * E3 + divβ * Π_v +
        Ã1[1] * D1 + Ã1[2] * D2 + Ã1[3] * D3
    s += Ã[1] * (inv_h² * axis_stencil(w2, work, bh, st[1])) +
         Ã[4] * (inv_h² * axis_stencil(w2, work, bh, st[2])) +
         Ã[6] * (inv_h² * axis_stencil(w2, work, bh, st[3]))
    D12 = inv_h² * mixed_stencil(w1, work, bh, st[1], st[2])
    D13 = inv_h² * mixed_stencil(w1, work, bh, st[1], st[3])
    D23 = inv_h² * mixed_stencil(w1, work, bh, st[2], st[3])
    s += 2 * (Ã[2] * D12 + Ã[3] * D13 + Ã[5] * D23)
    if DISS
        s += εh[1] * axis_stencil(wD, work, bΠ, st[1]) +
             εh[2] * axis_stencil(wD, work, bΠ, st[2]) +
             εh[3] * axis_stencil(wD, work, bΠ, st[3])
    end
    return s
end

# `F(u)` at one point of a shell, stored as each component is finished, as
# [`gh_rhs_store!`](@ref) does on the cube.
@inline function gh_shell_store!(du, o::Int, sd::Int, ::Type{T}, work, Hwork, inner,
                                 b::Int, x, t, var::Int, st, sv::Int, inv_h, γ0, γ2, εh,
                                 K, H, ::Val{q}, ::Val{HASH}, ::Val{DISS}, mat=nothing,
                                 ::Val{HASMATTER}=Val(false)) where {T,q,HASH,DISS,
                                                                    HASMATTER}
    head = gh_shell_head(T, work, Hwork, inner, b, x, t, var, st, sv, inv_h, γ0, γ2,
                         εh, K, H, Val(q), Val(HASH), Val(DISS), mat, Val(HASMATTER))
    ∂ₜh = head.∂ₜh
    @nexprs 10 v -> (@inbounds du[o + (v - 1) * sd] = ∂ₜh[v])
    msrc = head.msrc
    for v in 1:NC
        @inbounds du[o + (NC + v - 1) * sd] =
            gh_shell_pi(T, work, var, st, sv, v, inv_h, εh, head, Val(q), Val(DISS)) +
            msrc[v]
    end
    return nothing
end

"""
    gh_shell_point!(du, work, Hwork, origins, spacings, patches, layout, damping, γ2,
                    ε_KO, t, I, ::Val{G}, ::Val{q}, ::Val{HASH}, ::Val{DISS})

The right-hand side at one point `I = (i1, i2, i3, block)` of a shell's block:
its logical position from TreeAMR's origins and spacings, its physical one
through the atlas, the map's `K` and `H` there, and [`gh_shell_store!`](@ref).
The dissipation's amplitude along logical axis `a` is `ε_KO |∇ξ^a| / h`, the
cube's `ε_KO/h` with the physical spacing along that axis, `h/|∇ξ^a|`.
"""
@inline function gh_shell_point!(du, work, Hwork, origins, spacings, patches, layout,
                                 damping, γ2, ε_KO, t, I, ::Val{G}, ::Val{q},
                                 ::Val{HASH}, ::Val{DISS}, mat=nothing,
                                 ::Val{HASMATTER}=Val(false)) where {G,q,HASH,DISS,
                                                                    HASMATTER}
    b = I[4]
    inner = (I[1], I[2], I[3])
    T = eltype(du)
    inv_h = inv(spacings[b])
    st, sv, sb = work_strides(work)
    var = 1 + (b - 1) * sb +
          (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
          (I[3] + G[3] - 1) * st[3]
    ξ = point_position(origins, spacings, b, I)
    p = Int(patches[b])
    x = TreeAMR.chart_map(layout, ξ, p)
    K = _inv3(TreeAMR.chart_jacobian(layout, ξ, p))
    H = LateHessian(layout, ξ, p)
    γ0 = damping_rate(damping, t, x)
    εi = dissipation_rate(ε_KO, t, x) * inv_h
    εh = (εi * _norm3(K[1]), εi * _norm3(K[2]), εi * _norm3(K[3]))
    o, sd = state_offset(du, I)
    gh_shell_store!(du, o, sd, T, work, Hwork, inner, b, x, t, var, st, sv, inv_h, γ0,
                    γ2, εh, K, H, Val(q), Val(HASH), Val(DISS), mat, Val(HASMATTER))
    return nothing
end

# `W` points of a shell's row on SIMD lanes: the map evaluated per lane on the
# host's scalars and packed, then the chain rule and the stencils on the lanes.
@inline function gh_shell_lanes!(du, work, Hwork, origins, spacings, patches, layout,
                                 damping, γ2, ε_KO, t, I, ::Val{W}, ::Val{G}, ::Val{q},
                                 ::Val{HASH}, ::Val{DISS}, mat=nothing,
                                 ::Val{HASMATTER}=Val(false)) where {W,G,q,HASH,DISS,
                                                                    HASMATTER}
    b = I[4]
    inner = (I[1], I[2], I[3])
    T = eltype(du)
    V = Vec{W,T}
    inv_h = inv(spacings[b])
    st, sv, sb = work_strides(work)
    var = 1 + (b - 1) * sb +
          (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
          (I[3] + G[3] - 1) * st[3]
    p = Int(patches[b])
    ξs = ntuple(l -> point_position(origins, spacings, b, (I[1] + l - 1, I[2], I[3])),
                Val(W))
    xs = ntuple(l -> TreeAMR.chart_map(layout, ξs[l], p), Val(W))
    geo = ntuple(l -> shell_geometry(layout, ξs[l], p), Val(W))
    K = ntuple(a -> ntuple(i -> V(ntuple(l -> T(geo[l][1][a][i]), Val(W))), Val(3)),
               Val(3))
    H = ntuple(k -> ntuple(c -> ntuple(e -> V(ntuple(l -> T(geo[l][2][k][c][e]), Val(W))),
                                       Val(3)), Val(3)), Val(3))
    γ0 = V(ntuple(l -> damping_rate(damping, t, xs[l]), Val(W)))
    εi = V(ntuple(l -> dissipation_rate(ε_KO, t, xs[l]), Val(W))) * inv_h
    εh = (εi * _norm3(K[1]), εi * _norm3(K[2]), εi * _norm3(K[3]))
    xv = (V(ntuple(l -> xs[l][1], Val(W))), V(ntuple(l -> xs[l][2], Val(W))),
          V(ntuple(l -> xs[l][3], Val(W))))
    wl = lanes(Val(W), work)
    Hl = lanes(Val(W), Hwork)
    dl = lanes(Val(W), du)
    o, sd = state_offset(du, I)
    gh_shell_store!(dl, o, sd, V, wl, Hl, inner, b, xv, t, var, st, sv, inv_h, γ0,
                    V(γ2), εh, K, H, Val(q), Val(HASH), Val(DISS), mat, Val(HASMATTER))
    return nothing
end

# --- the kernel ---------------------------------------------------------------------

"""
    gh_ball_rhs_kernel!(du, work, Hwork, origins, spacings, corigins, cspacings,
                        patches, layout, bg, damping, γ2, ε_KO, interior, t, tw, t_f,
                        rate, trail, fitp, ::Val{G}, ::Val{q}, ::Val{HASH}, ::Val{DISS},
                        ::Val{INT}, ::Val{W}, mat, ::Val{HASMATTER})

The right-hand side on the ball, one launch over every block's closed box
`(N + 1)³` (TreeAMR 0.3), every copy of every shared point. The branch is per
block, on its patch:

- **the cube** runs [`gh_rhs_kernel!`](@ref)'s body — [`gh_rhs_point!`](@ref), or
  [`gh_rhs_lanes!`](@ref) on the CPU's lanes — with its physical origins and
  corners and spacings `corigins`, `cspacings`, so that it is the brick kernel's
  bits (`test/ball_tests.jl` compares them);
- **a shell** runs [`gh_shell_point!`](@ref) or [`gh_shell_lanes!`](@ref).

`du` is the state's array (`statearray(du, U)`), which the point functions store
into by a linear index. A point on a glued face is a copy on every patch holding
it, each evolved by its own patch's stencils; the fill makes them their mean
(TreeAMR's stage A, "Closed blocks across a kinked glue" in its `CODE.md`).
"""
@kernel function gh_ball_rhs_kernel!(du, @Const(work), Hwork, @Const(origins),
                                     @Const(spacings), @Const(corigins),
                                     @Const(cspacings), @Const(patches), layout, bg,
                                     damping, γ2, ε_KO, interior, t, tw, t_f, rate,
                                     trail, fitp, ::Val{G}, ::Val{q}, ::Val{HASH},
                                     ::Val{DISS}, ::Val{INT}, ::Val{W}, mat,
                                     ::Val{HASMATTER}) where {G,q,HASH,DISS,INT,W,
                                                              HASMATTER}
    I = @index(Global, NTuple)                    # (i1, i2, i3, block), closed
    b = I[4]
    cube = patches[b] == 1
    if W == 1
        if cube
            gh_rhs_point!(du, work, Hwork, corigins, cspacings, bg, damping, γ2, ε_KO,
                          interior, t, tw, t_f, rate, trail, fitp, I, Val(G), Val(q),
                          Val(HASH), Val(DISS), Val(INT), mat, Val(HASMATTER))
        else
            gh_shell_point!(du, work, Hwork, origins, spacings, patches, layout,
                            damping, γ2, ε_KO, t, I, Val(G), Val(q), Val(HASH),
                            Val(DISS), mat, Val(HASMATTER))
        end
    elseif is_lane_leader(I[1], size(du, 1), W)
        if cube
            gh_rhs_lanes!(du, work, Hwork, corigins, cspacings, bg, damping, γ2, ε_KO,
                          interior, t, tw, t_f, rate, trail, fitp, I, Val(W), Val(G),
                          Val(q), Val(HASH), Val(DISS), Val(INT), mat, Val(HASMATTER))
        else
            gh_shell_lanes!(du, work, Hwork, origins, spacings, patches, layout,
                            damping, γ2, ε_KO, t, I, Val(W), Val(G), Val(q),
                            Val(HASH), Val(DISS), mat, Val(HASMATTER))
        end
    end
end

# The ball's launch of the right-hand side: `rhs!` on a ball.
function ball_rhs!(du, p, t, at)
    g = p.ball
    args = gh_rhs_kernel_args(p, du, t, at)
    # `gh_rhs_kernel_args` begins with the state's array, the working array, the
    # gauge source, the corners and the spacings; the ball's kernel takes its own
    # geometry after TreeAMR's.
    # The shells read their logical corners and spacings, which are the shells'
    # entries of `corigins` and `cspacings`; the problem's own `origins` are the
    # physical `BallCorners`.
    rest = args[6:end]
    map_blocks!(gh_ball_rhs_kernel!, p.U, args[1], args[2], args[3], g.corigins,
                g.cspacings, g.corigins, g.cspacings, g.patches, g.layout, rest...;
                workgroupsize=p.workgroupsize)
    return nothing
end

# --- the hook, the data and the norms -------------------------------------------

"""
    ball_dirichlet(g::BallGeometry, case, t) -> CellBoundary

The outer sphere's hook: the case's background at each ghost's physical
position, through the atlas (TreeWave's `PlaneWaveHook`), at time `t`, or at
`t = 0` for a frozen sphere (`g.frozen`; `CODE.md`, "The outer boundary and the
wave zone", option 1).

The sphere's plane is **prescribed** (`wall = :prescribed`), not evolved as the
brick's walls are ([`dirichlet`](@ref)): the frozen hook's data are the boundary
condition itself, not the solution, which is the case TreeAMR 0.3's migration
note says to prescribe; and under half-open ownership the sphere was the outer
shells' high radial plane, a ghost the hook wrote, which is what step B5's rows
measured. The live hook takes the same rule, so that the two differ in their
time alone.
"""
ball_dirichlet(g::BallGeometry, case::GHCase, t) =
    ball_dirichlet(g.layout, case, t; frozen=g.frozen)

# A case of several holes holds its sphere at its data at `t = 0` whatever the
# problem asks (step B4, added 2026-12-08), as `dirichlet` holds a brick's faces:
# a superposition is not a solution, and has nothing to say at a later time.
frozen_sphere(case::GHCase) = case.interior isa HolesSpec

# The same hook from the atlas alone, for a caller with no problem — `evolve!`'s
# regrid and its initial-data cycle (added 2026-12-01).
function ball_dirichlet(layout, case::GHCase{T}, t; frozen::Bool=false) where {T}
    bg = case.background
    tt = frozen || frozen_sphere(case) ? zero(T) : T(t)
    if case.interior isa HolesSpec && case.interior.gauge_momentum
        # The data's own rule, `Π` from `C_a = 0` under the source at `t = 0`, as
        # the brick's faces write it (`dirichlet`; added 2026-12-10 for the
        # harmonic pair, whose data are made so).
        src = holes_data_source(T, case)
        return CellBoundary(WithPatch(AllVariables((ξ, q, δ) ->
            gauge_state_tuple(bg, src, nothing, tt, TreeAMR.chart_map(layout, ξ, q))));
            wall=:prescribed)
    end
    data = data_background(case)
    return CellBoundary(WithPatch(AllVariables((ξ, q, δ) ->
        state_tuple(data, tt, TreeAMR.chart_map(layout, ξ, q)))); wall=:prescribed)
end

"""
    check_ball_run(case; initial_data, common_horizon = nothing, handover = 0)

Refuse what [`evolve!`](@ref) does not run on the ball yet (holes in the cube,
added 2026-12-01): the common horizon and the handover (step B7). What runs is one
hole in the cube — the case's sphere
(`:damped`, `:frozen` or `:pasted`) or a tracked interior (`:fitted`, or the
tracked analytic target; added 2026-12-02), whose finds and fits interpolate the
state through the atlas — or several (step B4, added 2026-12-08), each hole's
interior in the cube and its geometry stated in the cube's physical spacings,
with every row of the record, adapting and regridding the cube, and checkpoints
and restarts (`CODE.md`, "A hole in the cube"). Data solved elsewhere
(`initial_data`, step S1's) start a run on the ball as on a brick (added
2026-12-10): sampled at the cube's and the shells' physical points at `t = 0`, and
the sphere frozen at the case's own data, as every binary's is.
"""
function check_ball_run(case; initial_data, common_horizon=nothing, handover=0)
    why = String[]
    common_horizon === nothing || push!(why,
        "common_horizon: the common find and the handover (step B7) are not built " *
        "on the ball yet")
    iszero(handover) || push!(why, "handover = $handover: see common_horizon")
    isempty(why) || throw(ArgumentError(
        "evolve! on the ball (layout given) runs holes in the cube, and refuses " *
        join(why, "; ") * " (CODE.md, \"A hole in the cube\")."))
    return nothing
end

# --- the holes on a reduced ball (step B4) -----------------------------------------

# The generators of a reduction's group, each a signed permutation `R` of the axes
# acting on positions, and the sign it gives a spin along `z`, an axial vector,
# `det(R) R_zz`: a mirror normal to `x` or `y` turns it over, the mirror in `z` and
# the turns about `z` keep it.
function symmetry_generators(::Type{T}, mirrors, turn) where {T}
    o, z = one(T), zero(T)
    gens = Tuple{String,SMatrix{3,3,T,9},Int}[]
    for d in 1:3
        mirrors[d] || continue
        R = SMatrix{3,3,T}(ntuple(k -> k == 4(d - 1) + 1 ? -o : (k - 1) % 4 == 0 ? o : z,
                                  Val(9)))
        push!(gens, ("the mirror in $("xyz"[d])", R, d == 3 ? 1 : -1))
    end
    turn == 1 && push!(gens, ("the quarter turn about z",
                              SMatrix{3,3,T}(z, o, z, -o, z, z, z, z, o), 1))
    turn == 2 && push!(gens, ("the half turn about z",
                              SMatrix{3,3,T}(-o, z, z, z, -o, z, z, z, o), 1))
    return gens
end

symmetry_name(mirrors, turn) =
    turn == 0 ? Dict((false, false, true) => :bitant, (true, true, false) => :quadrant,
                     (true, true, true) => :octant)[Tuple(mirrors)] :
    turn == 1 ? (mirrors[3] ? :quarter_bitant : :quarter) :
    (mirrors[3] ? :half_bitant : :half)

"""
    holes_symmetry(holes, symmetry) -> Vector{Vector{Int}}

Whether a reduction's group holds the holes (step B4, added 2026-12-08): every
generator — each of its mirrors, and its turn about `z` — must carry each hole
onto a hole of the same mass, spin, interior and chart, its center, velocity and
acceleration carried with it and its spin along `z` as the axial vector it is (a
mirror normal to `x` or `y` turns it over). Returns, per generator, the hole each
hole is carried onto; throws an `ArgumentError` naming the generator and the hole
it carries off the pair. `symmetry` is TreeMultiPatch's name (`:octant`,
`:half_bitant`, …) or `(mirrors, turn)`.

A reduced ball holds a part of the full ball and the rest is its image, so a
pair the group does not hold is a pair the reduced run is not the restriction of
(`CODE.md`, "The symmetric domains").
"""
holes_symmetry(holes, symmetry::Symbol) =
    holes_symmetry(holes, TreeMultiPatch.symmetry_parts(symmetry))
function holes_symmetry(holes, (mirrors, turn))
    T = typeof(holes[1].mass)
    K = length(holes)
    name = symmetry_name(mirrors, turn)
    return map(symmetry_generators(T, mirrors, turn)) do (what, R, sgn)
        map(1:K) do A
            h = holes[A]
            c, v, a = R * h.center, R * h.velocity, R * h.acceleration
            s = sgn * h.spin[3]
            B = findfirst(1:K) do B
                g = holes[B]
                g.center == c && g.velocity == v && g.acceleration == a &&
                    g.mass == h.mass && g.spin[3] == s && g.harmonic == h.harmonic &&
                    isequal(g.interior, h.interior)
            end
            B === nothing && throw(ArgumentError(
                "symmetry = :$name does not hold this pair: $what carries hole $A " *
                "(mass $(h.mass), spin $(h.spin[3]) along z, at $(Tuple(h.center)), " *
                "moving at $(Tuple(h.velocity))) to $(Tuple(c)), moving at " *
                "$(Tuple(v)) with spin $s, and no hole of the same mass, spin, " *
                "interior and chart is there. A reduced ball runs the restriction " *
                "of a full ball the group maps onto itself; use a smaller group, or " *
                "the full ball (CODE.md, \"The symmetric domains\")."))
            B
        end
    end
end

# A single hole on a reduced ball: its center and velocity on every generator's
# fixed set. Its spin, if any, is along `z`, which a mirror in `x` or `y` turns
# over: a spinning hole on such a reduction is refused.
function check_hole_symmetry(case::GHCase{T}, mirrors, turn) where {T}
    name = symmetry_name(mirrors, turn)
    c, v = case.center.c0, case.center.v
    sp = hole_spin(case.background)
    spin = sp === nothing ? zero(T) : T(sp isa Number ? sp : sp[3])
    for (what, R, sgn) in symmetry_generators(T, mirrors, turn)
        (R * c == c && R * v == v && (sgn == 1 || iszero(spin))) || throw(ArgumentError(
            "symmetry = :$name does not hold this hole: $what moves its center " *
            "$(Tuple(c)) or its velocity $(Tuple(v))" *
            (sgn == 1 ? "" : ", or turns its spin $spin over") *
            ". A reduced ball runs the restriction of a full ball the group maps " *
            "onto itself (CODE.md, \"The symmetric domains\")."))
    end
    return nothing
end

"""
    hole_images(holes, layout) -> Union{Nothing,Vector}

On a ball reduced by a symmetry, which holes are another hole's image (step B4,
added 2026-12-08): entry `B` is `(A, R)` when a generator `R` of the group
carries hole `A < B` onto hole `B`, and `nothing` for a hole tracked on its own;
`nothing` altogether on a full ball, or when no hole is another's image. An
image hole is not found: its track, its offset and its row are the image of
hole `A`'s ([`image_track`](@ref), [`image_row`](@ref)), so that the reduced
run's two holes are each other's image to the bit, as the full ball's data are
(`CODE.md`, "The symmetric domains"). The images are the mirrors' and the half
turn's; a quarter turn never carries one hole of a pair onto the other.
"""
hole_images(holes, layout) = nothing
function hole_images(holes, layout::TreeMultiPatch.SymmetricBall)
    T = typeof(holes[1].mass)
    mt = (layout.mirrors, Int(layout.turn))
    gens = symmetry_generators(T, mt...)
    perms = holes_symmetry(holes, mt)
    K = length(holes)
    out = Any[nothing for _ in 1:K]
    for B in 2:K, A in 1:(B - 1)
        out[A] === nothing || continue
        g = findfirst(p -> p[A] == B, perms)
        g === nothing && continue
        out[B] = (A, gens[g][2])
        break
    end
    return any(!isnothing, out) ? out : nothing
end

"""
    check_ball_symmetry(case, layout)

On a ball reduced by a symmetry, the case must be one its group holds
([`holes_symmetry`](@ref), or the single hole's center, velocity and spin); on a
full ball nothing is checked.
"""
check_ball_symmetry(case, layout) = nothing
function check_ball_symmetry(case::GHCase, layout::TreeMultiPatch.SymmetricBall)
    if case.interior isa HolesSpec
        holes_symmetry(case.holes, (layout.mirrors, Int(layout.turn)))
    elseif case.interior !== nothing
        check_hole_symmetry(case, layout.mirrors, Int(layout.turn))
    end
    return nothing
end

"""
    check_ball_reach(case, layout, t_end; margin = 2)

Refuses a run on the ball whose outer sphere can reach a hole before `t_end`
(added 2026-12-08). The sphere holds data that are not the solution — the
background at `t = 0`, or the background at `t` under a gauge the interior rolls
into — and the mismatch travels in at the speed of light from the start
(`CODE.md`, "The outer boundary and the wave zone": a production run's sphere is
causally disconnected, and the ball's departure under a roll-on was this front).
Each hole is carried along its seed, `c_A + v_A t + a_A t²/2`, and its region is
`margin` of its masses about that, which holds the horizon in either chart
(`2M` in Kerr-Schild's, `M` in the harmonic one): the run is admitted when
`t_end + max_A(|c_A(t_end)| + margin M_A) ≤ R`, `R` the outer sphere's radius. A
case without a hole (a wave on flat space) has nothing to reach.
`evolve!(…; causal_boundary = false)` lifts it for a run that measures the
sphere on purpose.
"""
function check_ball_reach(case::GHCase{T}, layout, t_end; margin=2) where {T}
    case.interior === nothing && return nothing
    R = T(TreeMultiPatch.outer_radius(layout))
    t = T(t_end)
    reach(c, v, a, M) = sqrt(sum(abs2, c + v * t + a * (t * t / 2))) + T(margin) * M
    far, what = if case.interior isa HolesSpec
        rs = [reach(h.center, h.velocity, h.acceleration, h.mass) for h in case.holes]
        maximum(rs), "the farthest of its $(length(rs)) holes"
    else
        reach(case.center.c0, case.center.v, zero(case.center.v),
              T(hole_mass(case.background))), "its hole"
    end
    t + far ≤ R || throw(ArgumentError(
        "this run on the ball ends at t = $t_end, but its outer sphere at R = $R " *
        "reaches $what (out to $(round(Float64(far); sigdigits=4)) from the centre, " *
        "$margin masses about the hole on its seed's path) at t = " *
        "$(round(Float64(R - far); sigdigits=4)): the sphere's data are not the " *
        "solution, and what they get wrong travels in at the speed of light from " *
        "t = 0. Put the sphere at R ≥ $(round(Float64(t + far); sigdigits=4)), " *
        "end the run before the front arrives, or pass causal_boundary = false to " *
        "measure the sphere on purpose (CODE.md, \"The outer boundary and the wave " *
        "zone\")."))
    return nothing
end

# The spacing the record reports as `h`: the brick's finest, and on the ball the
# cube's finest physical spacing, where the hole is — the shells' are logical.
record_spacing(p::GHProblem) = _record_spacing(p.ball, p)
_record_spacing(::Nothing, p::GHProblem{T}) where {T} = minimum_spacing(T, p.U.forest)
function _record_spacing(g::BallGeometry, p::GHProblem{T}) where {T}
    pats, hs = Array(g.patches), Array(g.cspacings)
    h = minimum((hs[b] for b in eachindex(hs) if pats[b] == 1); init=typemax(T))
    return rank_reduce(min, p.U.forest, h; present=any(==(1), pats))
end

# The physical-boundary hook of a problem at `t`: the brick's or the ball's.
gh_boundary(p, t) = _gh_boundary(p.ball, p.case, t)
_gh_boundary(::Nothing, case, t) = dirichlet(case, t)
_gh_boundary(g::BallGeometry, case, t) = ball_dirichlet(g, case, t)

"""
    gh_ball_error_kernel!(diag, work, origins, spacings, bg, t, ::Val{G})

`|u − u_exact|` over the twenty components at every point of the closed box,
every copy of a shared point, the exact state at the point's physical position
(`origins` is the problem's [`BallCorners`](@ref)), into `DIAG_ERR`, and `1` into
`DIAG_MASK`. [`ball_norms`](@ref) counts each point once, at its primary copy.
"""
@kernel function gh_ball_error_kernel!(diag, @Const(work), origins, @Const(spacings),
                                       bg, t, ::Val{G}) where {G}
    I = @index(Global, NTuple)
    b = I[4]
    T = eltype(diag)
    c = (I[1] + G[1], I[2] + G[2], I[3] + G[3])
    x = point_position(origins, spacings, b, I)
    ex = state_tuple(bg, t, x)
    s = zero(T)
    for v in 1:(2NC)
        d = work[c[1], c[2], c[3], v, b] - ex[v]
        s += d * d
    end
    diag[I[1], I[2], I[3], DIAG_ERR, b] = sqrt(s)
    diag[I[1], I[2], I[3], DIAG_MASK, b] = one(T)
end

"""
    ball_error!(p::GHProblem, u, t) -> p

The error of the state `u` at time `t` against the case's background on the
ball, at every point and with no interior's mask, into `p.diag`
([`gh_ball_error_kernel!`](@ref)) — step B5's monitor; [`gh_error!`](@ref) is the
masked one with the layer's rows, on the ball as on a brick. [`ball_norms`](@ref)
reads it. Like [`gh_error!`](@ref) it scatters `u` and reads it as it is, which
is every copy's value: every stored state is unified (`CODE.md`, "Every state is
unified").
"""
function ball_error!(p::GHProblem{T}, u, t) where {T}
    p.ball === nothing && throw(ArgumentError(
        "ball_error! is the error on a forest of patches, and this problem's is a " *
        "brick: use gh_error!"))
    scatter!(p.U, u)
    map_blocks!(gh_ball_error_kernel!, p.U, p.diag.work, p.U.work, p.origins,
                p.spacings, data_background(p.case), T(t), p.valG)
    return p
end

# The patch of the full ball that patch `p` of `layout` is, or is cut from: `p`
# itself on a full ball, TreeMultiPatch's `full_patch` on a reduced one.
ball_full_patch(layout, p) = Int(p)
ball_full_patch(layout::TreeMultiPatch.SymmetricBall, p) =
    TreeMultiPatch.full_patch(layout, p)

# The `√g`-weighted fold of one `diag` slot over the ball: `p.x` is the point's
# logical position and `p.tag` its patch, so the weight is the cell's physical
# volume `√g h³`. `lo:hi` selects patches by their number in the full ball.
struct BallSlotNorm{L}
    layout::L
    lo::Int
    hi::Int
end

@inline function (f::BallSlotNorm)(acc, p)
    q = Int(p.tag)
    keep = f.lo ≤ ball_full_patch(f.layout, q) ≤ f.hi
    z = zero(p.h)
    w = keep ? TreeMultiPatch.volume_element(f.layout, p.x, q) * p.h^3 : z
    u = keep ? p.u[1] : z
    return TreeAMR.combine(acc, (vol=Sum(w), s2=Sum(u * u * w), mx=Max(abs(u))))
end

"""
    ball_norms(p::GHProblem, slot; patches = 1:13) -> (l2, linf, volume)

The L2 norm of `diag` slot `slot` over the ball, each point weighted by its
physical volume `√g h³` (TreeMultiPatch's `volume_element`) and counted once
(TreeAMR's fold with `primaries = true`), divided by the ball's volume; and
its L∞. `patches`, a range, restricts both to those patches: `1:1` the cube,
`2:7` the inner shells, `8:13` the outer ones, numbered as in the full ball on a
ball reduced by a symmetry too. There a point is counted once in the reduced ball,
so the volume is the reduced ball's, a point on a mirror plane at its full weight.
"""
function ball_norms(p::GHProblem{T}, slot::Integer; patches::UnitRange=1:13) where {T}
    g = p.ball
    forest = p.diag.forest
    init = (vol=Sum(zero(T)), s2=Sum(zero(T)), mx=Max(zero(T)))
    r = mesh_fold(BallSlotNorm(g.layout, first(patches), last(patches)),
                  TreeAMR.combine, init, p.diag;
                  vars=Int(slot):Int(slot), tag=k -> Int32(patch(forest, k)),
                  primaries=true)
    return (l2=sqrt(r.s2.value / r.vol.value), linf=r.mx.value, volume=r.vol.value)
end

"""
    ball_state_callback(case::GHCase, layout, t; interior = case.interior) -> WithPatch

The case's exact state at time `t` on the patches of `layout`, as the
`WithPatch` callback `fill_by_coordinates!` takes: each point's logical `ξ` in
patch `q` mapped through the atlas, then the brick's [`state_callback`](@ref)
at that physical position, the core rule of `interior` included (holes in the
cube, added 2026-11-30).
"""
function ball_state_callback(case::GHCase{T}, layout, t;
                             interior=case.interior) where {T}
    f = state_callback(case, t; interior=interior).f
    return WithPatch(AllVariables((ξ, q) -> f(TreeAMR.chart_map(layout, ξ, q))))
end

# --- refinement ---------------------------------------------------------------------

"""
    gh_ball_tau_kernel!(diag, work, corners, spacings, patches, mask, scale, ε, slot,
                        ::Val{G})

The Löhner indicator on a ball (added 2026-12-01): the brick's
([`gh_tau_kernel!`](@ref)) on the cube's blocks, at their physical positions
(`BallGeometry.corigins`), and zero on every shell's. The indicator is a ratio of
differences along the grid's axes, so the cube's affine map changes none of it;
the shells' maps would, and their blocks never refine — every one lies on a
kinked glue, which TreeAMR's `regrid!` keeps at its level (`kept_blocks`) — so
they report nothing, and `τ_max`, the marks and the centroid are the cube's.
"""
@kernel function gh_ball_tau_kernel!(diag, @Const(work), @Const(corners),
                                     @Const(spacings), @Const(patches), mask, scale,
                                     ε, slot, ::Val{G}) where {G}
    I = @index(Global, NTuple)
    b = I[4]
    inner = ntuple(d -> I[d], Val(3))
    T = eltype(diag)

    st, sv, sb = work_strides(work)
    base = 1 + (b - 1) * sb +
           (I[1] + G[1] - 1) * st[1] + (I[2] + G[2] - 1) * st[2] +
           (I[3] + G[3] - 1) * st[3]

    keep = patches[b] == 1 &&
           is_evolved(mask, point_position(corners, spacings, b, I))
    diag[inner..., slot, b] =
        keep ? cell_tau(work, base, st, sv, scale, ε) : zero(T)
end

# The reference amplitude on a ball: `field_scales`' fold over the cube's points
# alone (the tag), at their physical positions `o + s x`. These round differently
# from `corigins`' `fma` in the last bit, which moves a point across the mask's
# sphere only at a tie, and the amplitude is a noise floor's scale.
struct CubeScaleFold{M,T}
    mask::M
    o::NTuple{3,T}
    s::T
end

@inline function (f::CubeScaleFold)(acc, p)
    T = typeof(p.h)
    keep = p.tag && is_evolved(f.mask, ntuple(d -> f.o[d] + f.s * p.x[d], Val(3)))
    return TreeAMR.combine(acc, ntuple(v -> Max(keep ? abs(p.u[v]) : zero(T)), Val(NC)))
end

"""
    ball_field_scale(U::FieldSet, mask, layout) -> T

[`field_scale`](@ref) on a ball: the largest `|h_v|` over the cube's evolved
points, the region the indicator flags (added 2026-12-01).
"""
function ball_field_scale(U::FieldSet{T,3}, mask, layout) where {T}
    forest = U.forest
    o, s = TreeMultiPatch.affine_map(layout, 1)
    fold = CubeScaleFold(mask, ntuple(d -> T(o[d]), Val(3)), T(s))
    r = mesh_fold(fold, TreeAMR.combine, ntuple(_ -> Max(zero(T)), Val(NC)), U;
                  vars=1:NC, primaries=false, tag=k -> patch(forest, k) == 1)
    return maximum(m -> m.value, r)
end

"""
    ball_tau!(τfs, U, g::BallGeometry, mask; scale, ε, slot = DIAG_TAU)

[`gh_tau!`](@ref) on a ball, through [`gh_ball_tau_kernel!`](@ref).
"""
function ball_tau!(τfs::FieldSet{T,3}, U::FieldSet{T,3}, g::BallGeometry, mask;
                   scale, ε, slot::Integer=DIAG_TAU) where {T}
    map_blocks!(gh_ball_tau_kernel!, U, τfs.work, U.work, g.corigins, g.cspacings,
                g.patches, mask, T(scale), T(ε), Int(slot), Val(U.G))
    return τfs
end

"""
    glue_kept(U::FieldSet, schedule) -> Vector{Bool}

Which of this rank's blocks TreeAMR's `regrid!` keeps at their level on a forest
of patches whose set is interpolated across the glues: TreeAMR's own answer,
`kept_blocks(forest, (U => schedule,))` (TreeAMR 0.3.12; amended 2026-12-18,
GH-11) — every block on a kinked glued face, and every block the glue's stencils
read, their sources and the neighbors that fill the ghosts those read. How deep
the second reaches depends on `N` and the shells' spacing: on the ball `(1, 3, 4)`
of roots `(6, 1, 1)` it is the cube's second ring of blocks at `N = 8` and none of
it at `N = 16`, so no fixed ring of blocks would do.
`regrid!` drops the flags of these blocks silently, so a mark that asks for them
is lost.

A mirror plane and a turned face of a reduced ball keep nothing, so a refinement
may cross them. Until 2026-12-18 this function asked its own face test, which
kept every cube block touching the forest's root boundary — on a reduced ball the
mirror planes too, the plane `z = 0` of a bitant among them, where its holes are
(`HISTORY.md`, "Building GH-11").
"""
glue_kept(U::FieldSet, schedule) = TreeAMR.kept_blocks(U.forest, (U => schedule,))

"""
    check_refined_kept(U::FieldSet, schedule)

Refuse a forest of patches with a refined block that TreeAMR's `regrid!` keeps at
its level ([`glue_kept`](@ref); added 2026-12-14): a block on a kinked glued
face — the cube's faces glued to the inner shells, the shells' faces — or one the
glue stencils read. Such a block is one the run could never coarsen or follow, and a refinement that 2:1 balance would carry
into it is refused at the first regrid. A reduced ball's mirror plane and
half-turn seam keep nothing, so its holes' refinement may cross them. Collective
over the ranks, as `kept_blocks` is. Called by [`evolve!`](@ref) once `U` and its
schedule exist; [`holes_forest`](@ref) cannot ask, since the rule depends on the
schedule.
"""
function check_refined_kept(U::FieldSet, schedule)
    forest = U.forest
    kept = glue_kept(U, schedule)
    range = blockrange(forest)
    bad = count(b -> kept[b] && level(forest.leaves[range[b]]) > 0, eachindex(kept))
    bad = rank_reduce(+, forest, bad)
    bad == 0 || throw(ArgumentError(
        "$bad refined blocks lie where the ball's regrid keeps every block at its level " *
        "(TreeAMR's kept_blocks: on a face glued to another patch without a turn, such " *
        "as the cube's faces glued to the shells, or read by the glue's stencils): the " *
        "run could never coarsen or follow them. Keep the holes' refinement clear of " *
        "the cube's glued faces: enlarge the cube (Lc and its roots, so that its " *
        "spacing stays) or shrink the outer radii."))
    return nothing
end

# The flags of `refine_flags` with every block TreeAMR's `regrid!` keeps at its
# level kept, bare; a brick's flags as they are. `flags` is this rank's, one per
# local block, and so is `kept`, `glue_kept`'s. Which blocks the glue's stencils
# read depends on the schedule, so a forest of patches needs `kept`: there is no
# rule from the forest alone.
function freeze_glue_flags(forest, flags, kept=nothing)
    any(k -> patch(forest, k) != 1, forest.leaves) || return flags
    kept === nothing && throw(ArgumentError(
        "the flags of a forest of patches need the blocks TreeAMR's regrid! keeps at " *
        "their level: pass kept = glue_kept(U, schedule) (TreeAMR's kept_blocks). " *
        "Which blocks the glue stencils read depends on the schedule, so the forest " *
        "alone does not say."))
    return [kept[b] ? Keep : flags[b] for b in eachindex(flags)]
end
