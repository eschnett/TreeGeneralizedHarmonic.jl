# Gravitational-wave extraction inside a run: the adapter to GravitationalWaveExtraction
# (step B6). `CODE.md`, "The waveform".
#
# The spheres, the worldtube data and their files, `Ψ₄`, the ADM integrals and
# the radiated energy and momenta are GravitationalWaveExtraction's, which never sees a mesh:
# it asks a *provider* for the metric and its derivatives at a batch of points.
# This file is what it needs from the solver, as `horizon.jl` is what
# ApparentHorizonFinder needs:
#
#   1. **the provider**, [`GHMetricProvider`](@ref): the state interpolated at
#      the points, and `∂_t g` (and `∂_i ∂_t g`) from the evolution equation;
#   2. **the specification** of an extraction, [`Extraction`](@ref), which
#      `evolve!` takes as `extract`;
#   3. **the run's side of it**, `ExtractionRun`: when to sample, the files, and
#      what a checkpoint carries so that a restart continues them.
#
# Three things are easy to get wrong here:
#
#   * **The derivative index is last in GravitationalWaveExtraction**, `∂g[a, b, i] = ∂_i
#     g_ab`, and first in this package's pointwise algebra. The conversion is in
#     `metric_jet1` and `metric_jet2` and nowhere else.
#   * **The samples lie at equal distances in time**, or the characteristic
#     evolution refuses the file. So the steps of a chunk are a multiple of its
#     samples, and `evolve!` sizes them so: the cadence decides numbers of the run
#     and is in a checkpoint's recipe.
#   * **Over MPI all of it is rank 0's** (`on_root`), the other ranks serving the
#     ghost fill and the interpolations; only rank 0 has the files.

import GravitationalWaveExtraction
using GravitationalWaveExtraction: ExtractionSphere, MetricJet1, MetricJet2, RadiatedIntegrals

# --- the provider -----------------------------------------------------------

# The derivatives the second kind of provider asks for: the value, the three
# first derivatives, and the six second ones in the order of `SECOND_SLOT`.
const INTERP_VALUE_GRAD_HESS = (INTERP_VALUE_GRAD..., (2, 0, 0), (1, 1, 0), (1, 0, 1),
                                (0, 2, 0), (0, 1, 1), (0, 0, 2))

# Where `∂_i ∂_j` is among the six second derivatives, `(xx, xy, xz, yy, yz, zz)`.
const SECOND_SLOT = SMatrix{3,3,Int}(1, 2, 3, 2, 4, 5, 3, 5, 6)

"""
    GHMetricProvider(fs, q, mask; atlas = nothing, order = 1)

The metric provider GravitationalWaveExtraction samples a sphere with: called with an array
of Cartesian points, it returns an array of the same shape of its `MetricJet1`
(`order = 1`: `g_ab`, `∂_i g_ab` and `∂_t g_ab`) or `MetricJet2` (`order = 2`:
`∂_i ∂_j g_ab` and `∂_i ∂_t g_ab` as well, which `Ψ₄` needs), in Cartesian
components, `Float64` whatever the run computes in.

The state is interpolated as [`gh_interpolate_grad`](@ref) does, through the
`atlas` on a ball, whose derivatives are then physical ones by TreeAMR's chain
rule. The time derivatives are the evolution equation's,

    ∂_t g_ab     = β^i ∂_i g_ab + (α/√γ) Π_ab
    ∂_j ∂_t g_ab = ∂_jβ^i ∂_i g_ab + β^i ∂_i∂_j g_ab + ∂_j(α/√γ) Π_ab + (α/√γ) ∂_jΠ_ab

so nothing is differenced in time. With the `q + 2` points of the interpolation
the values converge at order `q + 2`, the first derivatives and `∂_t g` at
`q + 1`, and the second derivatives at `q`.

It is bound to what is in `fs`: fill the state first ([`fill_state!`](@ref), or
any monitor of that time). A point whose footprint reaches a point `mask` does
not evolve is refused, as the horizon finder's is. [`gh_metric_provider`](@ref)
builds it for a problem.
"""
struct GHMetricProvider{F,M,A}
    fs::F
    q::Int
    mask::M
    atlas::A
    order::Int
end

function GHMetricProvider(fs::FieldSet{T,3}, q::Integer, mask; atlas=nothing,
                          order::Integer=1) where {T}
    check_interpolation_order(q)
    fs.nvars == 2NC || throw(ArgumentError(
        "the metric provider reads the packed state (h, Π), $(2NC) variables, but this " *
        "field set holds $(fs.nvars)."))
    order in (1, 2) || throw(ArgumentError(
        "the metric provider returns the first derivatives of the metric (order = 1) " *
        "or the second ones too (order = 2), got order = $order."))
    return GHMetricProvider(fs, Int(q), mask, atlas, Int(order))
end

"""
    gh_metric_provider(p::GHProblem, t; order = 1) -> GHMetricProvider

The provider for this problem at this time: its state field set, its `q`, the
atlas of its ball, and the interior's mask at `t` as the guard. The state must
have been filled at `t` ([`fill_state!`](@ref)).
"""
gh_metric_provider(p::GHProblem{T,G,q}, t; order::Integer=1) where {T,G,q} =
    GHMetricProvider(p.U, q, interior_mask(p.interior, T(t)); atlas=ball_layout(p.ball),
                     order=order)

function (p::GHMetricProvider)(xs::AbstractArray)
    if p.order == 1
        vals = interpolate_state(p.fs, xs, p.q, p.mask, INTERP_VALUE_GRAD; atlas=p.atlas)
        return reshape([metric_jet1(vals, j) for j in axes(vals, 3)], size(xs))
    else
        vals = interpolate_state(p.fs, xs, p.q, p.mask, INTERP_VALUE_GRAD_HESS;
                                 atlas=p.atlas)
        return reshape([metric_jet2(vals, j) for j in axes(vals, 3)], size(xs))
    end
end

# `h` and `Π` of point `j` in derivative slot `k`, packed.
@inline packed_h(vals::AbstractArray{T,3}, k, j) where {T} =
    SVector{NC,T}(ntuple(v -> vals[v, k, j], Val(NC)))
@inline packed_Π(vals::AbstractArray{T,3}, k, j) where {T} =
    SVector{NC,T}(ntuple(v -> vals[NC + v, k, j], Val(NC)))

# GravitationalWaveExtraction's `[a, b, i]` from one 4×4 matrix per direction.
@inline derivative_last(d::NTuple{3,SMatrix{4,4,T,16}}) where {T} =
    SArray{Tuple{4,4,3},T}((d[1]..., d[2]..., d[3]...))

@inline function metric_jet1(vals::AbstractArray{T,3}, j) where {T}
    g = _sym4(packed_h(vals, 1, j)) + _η4(T)
    ∂g = derivative_last(ntuple(i -> _sym4(packed_h(vals, i + 1, j)), Val(3)))
    ∂tg = GravitationalWaveExtraction.metric_time_derivative(g, ∂g, _sym4(packed_Π(vals, 1, j)))
    return MetricJet1(tofloat64.(g), tofloat64.(∂g), tofloat64.(∂tg))
end

@inline function metric_jet2(vals::AbstractArray{T,3}, j) where {T}
    first_kind = metric_jet1(vals, j)
    _, gu4, α, β, γu, sqrtγ = metric_quantities(_sym4(packed_h(vals, 1, j)))
    ∂h = ntuple(i -> packed_h(vals, i + 1, j), Val(3))
    dg = map(_sym4, ∂h)
    ddg = ntuple(s -> _sym4(packed_h(vals, s + 4, j)), Val(6))
    Π = _sym4(packed_Π(vals, 1, j))
    ∂∂g = SArray{Tuple{4,4,3,3},T}(ddg[SECOND_SLOT[i, k]][a, b]
                                   for a in 1:4, b in 1:4, i in 1:3, k in 1:3)
    # `∂_i ∂_t g`, one direction `i` at a time.
    ∂∂tg = derivative_last(ntuple(Val(3)) do i
        dα, dβ, dsqrtγ, _ = metric_derivatives_along(gu4, α, β, γu, sqrtγ, ∂h[i])
        dweight = (dα - α * dsqrtγ / sqrtγ) / sqrtγ             # ∂_i (α/√γ)
        dβ[1] * dg[1] + dβ[2] * dg[2] + dβ[3] * dg[3] +
        β[1] * ddg[SECOND_SLOT[1, i]] + β[2] * ddg[SECOND_SLOT[2, i]] +
        β[3] * ddg[SECOND_SLOT[3, i]] +
        dweight * Π + (α / sqrtγ) * _sym4(packed_Π(vals, i + 1, j))
    end)
    return MetricJet2(first_kind.g, first_kind.∂g, first_kind.∂tg, tofloat64.(∂∂g),
                      tofloat64.(∂∂tg))
end

# --- the specification --------------------------------------------------------

"""
    Extraction(; radii, directory, lmax, cadence = nothing, center = (0, 0, 0),
               psi4 = false, psi4_lmax = min(8, lmax), tetrad = :coordinate,
               adm = false)

What [`evolve!`](@ref)`(…; extract)` records on coordinate spheres while it runs,
through GravitationalWaveExtraction (`CODE.md`, "The waveform"). In `directory`, which must
exist, each radius `R` gets

- `worldtube_R….h5`, always: the worldtube data for the characteristic
  extraction, which GravitationalWaveExtraction's `extract_waveform` turns into the waveform
  at scri⁺, also while the run is still going on;
- `psi4_R….csv` and `radiated_R….csv` with `psi4 = true`: the modes of `R Ψ₄` up to
  `psi4_lmax` at that radius, and the energy and momenta radiated through it since
  the start. `tetrad` is GravitationalWaveExtraction's, `:coordinate` (WeylScal4's) or
  `:normal`;
- `adm_R….csv` with `adm = true`: the ADM energy, momentum and angular momentum as
  integrals over the sphere, linearised and with the physical metric.

`lmax` is the spheres' angular resolution. `cadence` is the time between two
samples: `nothing` is `M/8`, `M` the holes' total mass, half a characteristic step,
and is refused for a case without a hole, which has no `M`. A chunk must be a whole
number of samples, and the time step is shortened so that every sample falls on a
step.

The spheres stand still, about `center`. On a ball a sphere about the origin in the
outer shells must lie on one of their radial nodes ([`shell_radii`](@ref)), where
the interpolation is along the sphere only.
"""
struct Extraction
    spheres::Vector{ExtractionSphere}
    directory::String
    cadence::Union{Nothing,Rational{Int},Float64}
    psi4::Bool
    psi4_lmax::Int
    tetrad::Symbol
    adm::Bool
end

function Extraction(; radii, directory::AbstractString, lmax::Integer, cadence=nothing,
                    center=(0, 0, 0), psi4::Bool=false,
                    psi4_lmax::Integer=min(8, lmax), tetrad::Symbol=:coordinate,
                    adm::Bool=false)
    isempty(radii) && throw(ArgumentError(
        "an extraction needs at least one radius; to run without one pass " *
        "extract = nothing to evolve!."))
    allunique(radii) || throw(ArgumentError(
        "the extraction radii $(Tuple(radii)) are not distinct: each has files of its " *
        "own, named by the radius."))
    cadence === nothing || (isfinite(cadence) && cadence > 0) || throw(ArgumentError(
        "the extraction's cadence is the time between two samples and must be " *
        "positive, got $cadence."))
    psi4 && !(2 ≤ psi4_lmax ≤ lmax) && throw(ArgumentError(
        "the modes of Ψ₄ start at ℓ = 2 and end at the spheres' lmax = $lmax, so " *
        "psi4_lmax = $psi4_lmax cannot be recorded."))
    tetrad in (:coordinate, :normal) || throw(ArgumentError(
        "the tetrads of Ψ₄ are :coordinate, WeylScal4's, and :normal, from the " *
        "sphere's unit normal, got :$tetrad."))
    spheres = [ExtractionSphere(center, R, lmax) for R in radii]
    step = cadence === nothing || cadence isa Rational{Int} ? cadence :
           cadence isa Union{Integer,Rational} ? Rational{Int}(cadence) : Float64(cadence)
    return Extraction(spheres, String(directory), step, psi4, Int(psi4_lmax), tetrad, adm)
end

sphere_lmax(x::Extraction) = first(x.spheres).grid.lmax

# The cadence in the run's type, `M/8` where none was given.
function extraction_cadence(::Type{T}, x::Extraction, case::GHCase) where {T}
    x.cadence === nothing || return T(x.cadence)
    case.interior === nothing && throw(ArgumentError(
        "an extraction's default cadence is M/8, and this case has no hole and so no " *
        "M: give the cadence, Extraction(; cadence = …)."))
    M = case.holes === nothing ? T(hole_mass(case.background)) :
        sum(h -> T(h.mass), case.holes)
    return M / 8
end

# How many samples of `cadence` lie in `span`, which must be a whole number to a few ulp
# of the run's type.
function sample_count(span::T, cadence::T, what) where {T}
    ratio = tofloat64(span / cadence)
    n = round(Int, ratio)
    n ≥ 1 && abs(ratio - n) ≤ 16 * tofloat64(eps(T)) * n || throw(ArgumentError(
        "$what = $span is $ratio of the extraction's samples, one every $cadence: the " *
        "samples lie at equal distances in time and one falls on every chunk " *
        "boundary, so it must be a whole number of them. Change the cadence or $what."))
    return n
end

"""
    shell_radii(layout, N) -> Vector

The radii of the outer shells' radial nodes on TreeMultiPatch's `layout` with `N`
cells a block: the coordinate spheres that are grid surfaces, where an extraction
sphere about the origin belongs. Empty for a ball whose shells have none.
"""
function shell_radii(layout, N::Integer)
    p = TreeMultiPatch.npatches(layout)
    TreeMultiPatch.factored_volume(layout, p) == 0 && return Float64[]
    k = TreeMultiPatch.radial_dimension(layout, p)
    n = TreeMultiPatch.patch_roots(layout, p)
    return map(0:(n[k] * N)) do j
        x = TreeAMR.chart_map(layout, ntuple(d -> d == k ? j / N : n[d] / 2, Val(3)), p)
        Float64(sqrt(x[1]^2 + x[2]^2 + x[3]^2))
    end
end

# The spheres against the domain, before anything is built: a sphere that leaves it,
# and on a ball one in the outer shells that is not on a node.
function check_extraction_spheres(x::Extraction, case::GHCase, layout, N::Integer)
    c, Rs = first(x.spheres).center, [s.radius for s in x.spheres]
    if layout === nothing
        for d in 1:3
            lo, hi = Float64.(case.box[d])
            # A reflecting face, or a rotating seam, continues the domain by its image.
            seam = d in abs.(case.rotating)
            lo = (case.reflecting[d][1] || seam) ? 2lo - hi : lo
            hi = case.reflecting[d][2] ? 2hi - lo : hi
            R = maximum(Rs)
            lo ≤ c[d] - R && c[d] + R ≤ hi || throw(ArgumentError(
                "the extraction sphere of radius $R about $(Tuple(c)) leaves the " *
                "domain along $("xyz"[d]), which is [$lo, $hi] there: there is no " *
                "state to sample."))
        end
        return nothing
    end
    Rout = Float64(TreeMultiPatch.outer_radius(layout))
    maximum(Rs) + sqrt(sum(abs2, c)) ≤ Rout || throw(ArgumentError(
        "the extraction sphere of radius $(maximum(Rs)) about $(Tuple(c)) leaves the " *
        "ball of radius $Rout: there is no state to sample."))
    nodes = shell_radii(layout, N)
    (iszero(c) && !isempty(nodes)) || return nothing
    for R in Rs
        R < first(nodes) * (1 - 1e-12) && continue      # in the cube or the inner shells
        near = nodes[argmin(abs.(nodes .- R))]
        abs(near - R) ≤ 1e-9 * R || throw(ArgumentError(
            "the extraction radius $R lies in the outer shells between two of their " *
            "radial nodes, the nearest at $near: a sphere there is a grid surface, " *
            "and off it the interpolation's error is the radial spacing's. Put the " *
            "radius on a node (shell_radii(layout, N) lists them)."))
    end
    return nothing
end

# What the extraction adds to a checkpoint's recipe: everything that decides a
# number, and not the directory, which a job chain may move with its files.
extraction_recipe(::Type{T}, x::Extraction, case) where {T} =
    (; radii=[s.radius for s in x.spheres], center=collect(first(x.spheres).center),
     lmax=sphere_lmax(x), cadence=plain_reals(extraction_cadence(T, x, case)),
     psi4=x.psi4, psi4_lmax=x.psi4 ? x.psi4_lmax : 0,
     tetrad=x.psi4 ? x.tetrad : :none, adm=x.adm)

# --- the CSV files --------------------------------------------------------------

# A time series as text, one row a sample, every number printed so that it reads back
# to the bit. A restart keeps the rows the checkpoint counted.
mutable struct SampleTable
    const io::IOStream
    rows::Int
end

function open_table(path, header; keep=nothing, t=nothing)
    if keep === nothing
        io = open(path, "w")
        println(io, header)
    else
        lines = readlines(path)
        length(lines) > keep && lines[1] == header || throw(ArgumentError(
            "$path has $(max(0, length(lines) - 1)) rows, or other columns than this " *
            "run's, where the checkpoint has written $keep: it is not this run's file."))
        keep == 0 || parse(Float64, first(split(lines[keep + 1], ','))) == t ||
            throw(ArgumentError(
                "row $keep of $path is not at the checkpoint's last sample, t = $t: it " *
                "is not this run's file."))
        # Written beside and moved into place, so that a job killed here leaves the old
        # file.
        open(path * ".new", "w") do new
            foreach(l -> println(new, l), lines[1:(keep + 1)])
        end
        mv(path * ".new", path; force=true)
        io = open(path, "a")
    end
    flush(io)
    return SampleTable(io, something(keep, 0))
end

function Base.push!(s::SampleTable, row)
    println(s.io, join(row, ','))
    flush(s.io)
    s.rows += 1
    return s
end

Base.close(s::SampleTable) = close(s.io)

vector_columns(name) = join(("$(name)_$c" for c in "xyz"), ',')
const RADIATED_HEADER = "t,energy," * vector_columns("momentum") * "," *
                        vector_columns("angular_momentum")
const ADM_HEADER = "t," * join(("$(form)_energy," * vector_columns("$(form)_momentum") *
                                "," * vector_columns("$(form)_angular_momentum")
                                for form in ("linear", "physical")), ',')
psi4_header(lmax) = "t," * join(("re_$(l)_$m,im_$(l)_$m" for l in 2:lmax for m in (-l):l),
                                ',')
psi4_row(m) = (m.t, Iterators.flatten(reim(m.modes[l^2 + l + k + 1])
                                      for l in 2:(m.lmax) for k in (-l):l)...)

# `R` as it is written in a file's name: `0100` for `100`, `0012.5` for `12.5`.
function radius_label(R::Float64)
    whole = floor(Int, R)
    return lpad(whole, 4, '0') * (R == whole ? "" : string(R)[length(string(whole))+1:end])
end

# The files of one radius.
function extraction_paths(x::Extraction, s::ExtractionSphere)
    file(kind, ext) = joinpath(x.directory, "$(kind)_R$(radius_label(s.radius)).$ext")
    return (worldtube=file("worldtube", "h5"), psi4=file("psi4", "csv"),
            radiated=file("radiated", "csv"), adm=file("adm", "csv"))
end

# Those of them this extraction writes.
extraction_paths_written(x::Extraction, s) =
    (P = extraction_paths(x, s);
     [P.worldtube; x.psi4 ? [P.psi4, P.radiated] : String[]; x.adm ? [P.adm] : String[]])

# --- the run's side ----------------------------------------------------------------

# One radius's open files, rank 0's alone.
struct SphereFiles
    worldtube::GravitationalWaveExtraction.WorldtubeFile
    psi4::Union{Nothing,SampleTable}
    radiated::Union{Nothing,SampleTable}
    adm::Union{Nothing,SampleTable}
end

function Base.close(f::SphereFiles)
    for x in (f.worldtube, f.psi4, f.radiated, f.adm)
        x === nothing || close(x)
    end
    return nothing
end

# The extraction as `evolve!` carries it: how many samples have been taken, at what
# time the last was, and the running integrals, the same on every rank; the files on
# rank 0; and the wall time of the samples.
mutable struct ExtractionRun{T}
    const spec::Extraction
    const cadence::T
    const perchunk::Int                 # the samples in a whole chunk
    const total::Int                    # and to `t_end`, without the first
    rows::Int
    t::Float64
    radiated::Union{Nothing,Vector{RadiatedIntegrals}}
    last::NamedTuple                    # what the record's row shows of the last sample
    files::Union{Nothing,Vector{SphereFiles}}
    seconds::NamedTuple{(:fill, :sample, :write),NTuple{3,Float64}}
    nsampled::Int                       # by this call
end

# The time of sample `n`, `0, 1, …`: a multiple of the cadence and not a sum, and in
# `Float64` whatever the run computes in, so that the rows lie at equal distances.
sample_time(x::ExtractionRun, n::Integer) = n * tofloat64(x.cadence)

# How many samples chunk `c` of `nchunks` ends with, the last chunk's being what is left.
chunk_samples(x::ExtractionRun, c, nchunks) =
    c < nchunks ? x.perchunk : x.total - (nchunks - 1) * x.perchunk

# The checks that need no mesh, and the run's side before its files are open. The
# files are looked at on rank 0's file system and the refusal is every rank's.
function start_extraction(::Type{T}, spec::Extraction, case; chunk, t_end, layout, N,
                          restarting::Bool, comm) where {T}
    cadence = extraction_cadence(T, spec, case)
    perchunk = sample_count(chunk, cadence, "chunk")
    total = t_end > 0 ? sample_count(t_end, cadence, "t_end") : 0
    check_extraction_spheres(spec, case, layout, N)
    on_root(comm) do
        isdir(spec.directory) || throw(ArgumentError(
            "the extraction's directory $(repr(spec.directory)) does not exist: evolve! " *
            "writes files into it and does not make it."))
        for s in spec.spheres, path in extraction_paths_written(spec, s)
            restarting == ispath(path) || throw(ArgumentError(
                restarting ?
                "the checkpoint's run was extracting to $path, which is not there: " *
                "without the rows before the restart the file would have a gap. Put the " *
                "run's files into the extraction's directory." :
                "$path exists, and a run from its start makes a new file: delete it, " *
                "choose another directory, or continue its run with restart_file."))
        end
    end
    return ExtractionRun{T}(spec, cadence, perchunk, total, 0, -Inf, nothing, (;), nothing,
                            (fill=0.0, sample=0.0, write=0.0), 0)
end

# Open the files: new ones, or a checkpoint's cut back to the samples it counted.
function open_extraction!(x::ExtractionRun, comm, saved=nothing)
    if saved !== nothing
        x.rows, x.t = saved.rows, only(saved.t)
        x.radiated = saved.radiated === nothing ? nothing :
                     [radiated_from_plain(r) for r in saved.radiated]
        x.last = saved.last
    end
    spec, keep, t = x.spec, saved === nothing ? nothing : x.rows, x.t
    TreeAMR.commrank(comm) == 0 && (x.files = SphereFiles[])
    files = x.files
    on_root(comm) do
        for s in spec.spheres
            P = extraction_paths(spec, s)
            table(on, path, header) = on ? open_table(path, header; keep, t) : nothing
            # The checkpoint's last sample is in the file and stays: the cut is just
            # after it.
            w = GravitationalWaveExtraction.open_worldtube(P.worldtube, s;
                                               restart=keep === nothing ? nothing :
                                                       nextfloat(t))
            if keep !== nothing && (w.nrows, w.tlast) != (keep, t)
                close(w)
                throw(ArgumentError(
                    "$(P.worldtube) has $(w.nrows) rows up to t = $(w.tlast), where the " *
                    "checkpoint has written $keep up to t = $t: a gap, or another run's " *
                    "file."))
            end
            modes = table(spec.psi4, P.psi4, psi4_header(spec.psi4_lmax))
            radiated = table(spec.psi4, P.radiated, RADIATED_HEADER)
            push!(files, SphereFiles(w, modes, radiated,
                                     table(spec.adm, P.adm, ADM_HEADER)))
        end
        nothing
    end
    return x
end

function close_extraction!(x::ExtractionRun)
    x.files === nothing || foreach(close, x.files)
    x.files = nothing
    return nothing
end

"""
    extract!(x::ExtractionRun, p, u, t)

Take the next sample: fill the ghosts of the state `u` with the hook of its time
`t`, ask the provider for the metric on every sphere, and append a row to every
file. Collective; rank 0 does it and the others serve its fill and its
interpolations. It reads `u` and changes only the working array `p.U`, as a find
between two steps does.
"""
function extract!(x::ExtractionRun{T}, p::GHProblem{T}, u, t) where {T}
    row_t = sample_time(x, x.rows)
    # The row's time is the exact multiple of the cadence; the step's own is that to
    # rounding, or the driver has sized the steps wrongly.
    slack = max(1e-6 * tofloat64(x.cadence), 16 * tofloat64(eps(T)) * row_t)
    abs(tofloat64(t) - row_t) ≤ slack || error(
        "internal error: sample $(x.rows) of the extraction is due at t = $row_t and " *
        "was taken at t = $t.")
    spec, files, before = x.spec, x.files, x.radiated
    got = on_root(p.U.forest; serve=(p, u)) do
        t0 = time_ns()
        fill_state!(p, u, t)
        t1 = time_ns()
        provider = gh_metric_provider(p, t; order=spec.psi4 ? 2 : 1)
        samples = [GravitationalWaveExtraction.sample(provider, s, row_t) for s in spec.spheres]
        t2 = time_ns()
        done = [write_sample!(spec, files[k], s, before === nothing ? nothing : before[k])
                for (k, s) in enumerate(samples)]
        t3 = time_ns()
        (radiated=spec.psi4 ? [d.radiated for d in done] : nothing,
         energy=spec.adm ? Tuple(d.energy for d in done) : nothing,
         seconds=(fill=(t1 - t0) / 1e9, sample=(t2 - t1) / 1e9, write=(t3 - t2) / 1e9))
    end
    x.radiated = got.radiated
    x.rows += 1
    x.t = row_t
    x.last = (; (got.energy === nothing ? (;) : (; adm_energy=got.energy))...,
              (got.radiated === nothing ? (;) :
               (; radiated_energy=Tuple(r.energy for r in got.radiated)))...)
    x.seconds = map(+, x.seconds, got.seconds)
    x.nsampled += 1
    return x
end

# One sphere's row in each of its files, and what the next sample needs of it.
function write_sample!(spec::Extraction, f::SphereFiles, s, before)
    push!(f.worldtube, GravitationalWaveExtraction.worldtube_modes(s))
    radiated = nothing
    if spec.psi4
        m = GravitationalWaveExtraction.psi4_modes(s; lmax=spec.psi4_lmax, tetrad=spec.tetrad)
        push!(f.psi4, psi4_row(m))
        # A new object: what the run carries is replaced after the analysis, on every
        # rank, and not changed inside it.
        radiated = before === nothing ? RadiatedIntegrals(m) : push!(deepcopy(before), m)
        push!(f.radiated, (radiated.t, radiated.energy, radiated.momentum...,
                           radiated.angular_momentum...))
    end
    energy = nothing
    if spec.adm
        l = GravitationalWaveExtraction.adm_integrals(s; form=:linear)
        h = GravitationalWaveExtraction.adm_integrals(s; form=:physical)
        push!(f.adm, (l.t, l.energy, l.momentum..., l.angular_momentum...,
                      h.energy, h.momentum..., h.angular_momentum...))
        energy = l.energy
    end
    return (; radiated, energy)
end

# How many steps a chunk of `span` takes at a step of at most `dt`, with `samples` of
# them falling on steps at equal distances: `evolve!`'s count where there are none.
sampled_steps(span, dt, samples::Integer) =
    samples * max(1, ceilint(span / (samples * dt)))

# The checkpoint's part: the count and the time of the last sample, up to which every
# file is valid, and the running integrals.
extraction_state(x::ExtractionRun) =
    (; rows=x.rows, t=[x.t], last=x.last,
     radiated=x.radiated === nothing ? nothing :
              Tuple(radiated_to_plain(r) for r in x.radiated))

plain_modes(z::Vector{ComplexF64}) = collect(reinterpret(Float64, z))
modes_from_plain(a) = collect(reinterpret(ComplexF64, Vector{Float64}(a)))

radiated_to_plain(r::RadiatedIntegrals) =
    (; t=[r.t], radius=[r.radius], lmax=r.lmax, psi4=plain_modes(r.psi4),
     I1=plain_modes(r.I1), I2=plain_modes(r.I2), energy=[r.energy],
     momentum=collect(r.momentum), angular_momentum=collect(r.angular_momentum))
radiated_from_plain(v) =
    RadiatedIntegrals(only(v.t), only(v.radius), Int(v.lmax), modes_from_plain(v.psi4),
                      modes_from_plain(v.I1), modes_from_plain(v.I2), only(v.energy),
                      SVector{3,Float64}(v.momentum),
                      SVector{3,Float64}(v.angular_momentum))
