# SIMD lanes for the right-hand side on the CPU (added 2026-10-05).
#
# `CODE.md`, "The right-hand side on a CPU": the kernel's algebra is generic in its
# number type, so on the CPU it is evaluated on SIMD.jl's `Vec{W,T}` — `W`
# neighbouring points along the first axis at once — which is 2.0–2.4× the scalar
# kernel on Symmetry's EPYC nodes and the same `du` bit for bit. What that takes
# lives here: the width, the array accessor that turns one index into `W`
# neighbouring elements, which work items lead a group, and the `Vec` methods of
# the three helpers `pointwise.jl` gives the algebra (`_scale` needs none). Nothing
# here adds a method for a type this package does not own: SIMD.jl's `Vec` gets
# methods of the package's own helpers only.

"""
    default_simd_width(T, backend, N) -> Int

How many points the right-hand-side kernel evaluates at once: `1` unless the
backend is the CPU and `T` is a type SIMD.jl has lanes for (`Float32`, `Float64`),
and otherwise as many `T` as one vector register holds — 64 bytes with AVX-512,
32 bytes otherwise (AVX2; on aarch64 four `Float64` lanes measured 1.3× faster than
one, though a NEON register holds two) — halved until it is at most the block size
`N`. A device runs the scalar kernel: its threads are the lanes.
"""
function default_simd_width(::Type{T}, backend, N::Integer) where {T}
    backend isa CPU || return 1
    (T === Float64 || T === Float32) || return 1
    LANE_BUILTINS[] || return 1
    W = simd_vector_bytes() ÷ sizeof(T)
    while W > N
        W ÷= 2
    end
    return W
end

"""
    default_workgroupsize(backend, extents) -> Union{Nothing,NTuple{4,Int}}

The right-hand-side kernel's workgroup on `backend` for blocks whose closed box holds
`extents` points: on an AMD GPU the shape that launches the fewest wavefronts
([`packed_workgroup`](@ref)), and `nothing`, the backend's own choice, elsewhere
(`CODE.md`, "The right-hand side on an MI250X").

AMDGPU.jl bounds a kernel's registers by the workgroup it is built for. Without one the
compiler budgets for 1024 lanes, and a hole's kernel spills some 2800 registers and takes
30 ns a point on an MI250X GCD; built for a packed workgroup it takes 9.5 to 12. The
backend is told by its type's name, since the package depends on no device package.
Every other backend keeps its own choice, which the H200's kernel was tuned under.
"""
default_workgroupsize(backend, extents::NTuple{3,Integer}) =
    is_amd_gpu(backend) ? (packed_workgroup(extents)..., 1) : nothing

# AMDGPU.jl's backend, by its type's name: the package depends on no device package.
is_amd_gpu(backend) = nameof(typeof(backend)) === :ROCBackend

"""
    packed_workgroup(extents; lanes = 256, wavefront = 64) -> NTuple{3,Int}

The workgroup of at most `lanes` points that covers a box of `extents` points with the
fewest wavefronts of `wavefront` lanes. A wavefront costs the same (0.5 µs of a hole's
kernel on an MI250X) whether its lanes hold points or not, and a block's `N + 1` points an
edge are no multiple of a power of two, so `(64, 1, 1)` leaves half of them empty or more.
Among equals it is the workgroup of the fewest wavefronts, then the longest in the first
axis, then in the second: the order measured at `16³` and `32³`. Up to 256 lanes a
kernel has all of the GCD's registers.
"""
function packed_workgroup(extents::NTuple{3,Integer}; lanes::Integer=256,
                          wavefront::Integer=64)
    nx, ny, nz = Int.(extents)
    best, least = (1, 1, 1), (typemax(Int), 0, 0, 0)
    for x in 1:min(nx, lanes), y in 1:min(ny, lanes ÷ x), z in 1:min(nz, lanes ÷ (x * y))
        waves = cld(x * y * z, wavefront)
        cost = (cld(nx, x) * cld(ny, y) * cld(nz, z) * waves, waves, -x, -y)
        cost < least && ((best, least) = ((x, y, z), cost))
    end
    return best
end

# A workgroup as GHProblem takes it: `nothing`, or a size per axis of the kernel's
# launch (a block's three and the block axis).
check_workgroupsize(::Nothing) = nothing
function check_workgroupsize(wg)
    wg isa Tuple && length(wg) == 4 && all(n -> n isa Integer && n ≥ 1, wg) ||
        throw(ArgumentError(
            "the right-hand-side kernel's workgroup is a size per axis of its " *
            "launch, a block's three and the block axis, such as (64, 1, 1, 1), " *
            "or nothing for the backend's own choice, but got $(repr(wg))"))
    return ntuple(d -> Int(wg[d]), Val(4))
end

# The width of the host's vector registers in bytes, as the kernel uses them.
function simd_vector_bytes()
    Sys.ARCH === :x86_64 || return 32
    CPUID = Base.BinaryPlatforms.CPUID
    return CPUID.test_cpu_feature(CPUID.JL_X86_avx512f) ? 64 : 32
end

# A width a caller asks for, refused where the kernel could not honour it.
function check_simd_width(W::Integer, ::Type{T}, backend, N::Integer) where {T}
    W ≥ 1 && ispow2(W) || throw(ArgumentError(
        "the SIMD width is the number of points the kernel evaluates at once, a " *
        "power of two, but simd_width = $W"))
    W == 1 && return Int(W)
    backend isa CPU || throw(ArgumentError(
        "simd_width = $W asks for SIMD lanes, which only the CPU kernel has; on a " *
        "device every point is a thread of its own. Pass simd_width = 1, or leave " *
        "it to default_simd_width."))
    LANE_BUILTINS[] || throw(ArgumentError(
        "simd_width = $W asks for SIMD lanes, whose math the CPU kernel's compiler " *
        "was not told about at load time (register_lane_builtins!: SPIRVIntrinsics' " *
        "SIMD extension was not found), so a lane kernel would not compile. Pass " *
        "simd_width = 1."))
    (T === Float64 || T === Float32) || throw(ArgumentError(
        "simd_width = $W asks for SIMD lanes of $T, and SIMD.jl has lanes only for " *
        "hardware floating-point types. Pass simd_width = 1 for $T."))
    W ≤ N || throw(ArgumentError(
        "simd_width = $W is wider than a block's row of N = $N points: a group of " *
        "lanes would reach past the row it belongs to."))
    return Int(W)
end

# The lanes' math, made known to the CPU kernel's compiler (KernelAbstractions 0.10,
# added 2026-12-16). The CPU kernel is device code (PoCL), where `sqrt`, `log`, `exp`,
# `abs`, `min` and the rest of a `Vec` are OpenCL's vector builtins (`sqrt(double4)`
# is `_Z4sqrtDv4_d`), supplied by SPIRVIntrinsics' SIMD extension. That extension
# records their names in a list of its own, which the compiler's validator never
# reads (SPIRVIntrinsics 1.6.2), so every lane kernel was refused as calling an
# unknown function. `__init__` copies the names into the list the validator reads;
# where that cannot be done the kernel is the scalar one (`default_simd_width`).
const LANE_BUILTINS = Ref(false)

function register_lane_builtins!()
    S = KernelAbstractions.POCL.SPIRVIntrinsics
    ext = Base.get_extension(S, :SPIRVIntrinsicsSIMDExt)
    ext === nothing && return false
    known = S.known_intrinsics
    have = Set(known)
    for name in ext.known_intrinsics
        name in have || push!(known, name)
    end
    return true
end

"""
    Lanes{W}(a)

The dense array `a` read and written `W` consecutive elements at a time: `l[i]` is
the `Vec{W}` of `a[i] … a[i + W − 1]`, and `l[i] = v` stores them. A stencil along
the first axis then reads `W` neighbouring points, and one along another axis `W`
neighbouring rows, with the linear indices the scalar kernel forms. The cartesian
`l[i, j, k, v, b]` is the same for the sampled gauge source, which is read at the
owned index.
"""
struct Lanes{W,A}
    a::A
end
@inline Lanes{W}(a::A) where {W,A} = Lanes{W,A}(a)

# What the lanes read and write through a pointer: a dense array, or the
# `(N, N, N, nvars, nblocks)` reshape of one segment of a longer state vector —
# a view with one unit range, so contiguous — which is what `du` is when a script
# calls `rhs!` on its segment of a multi-set state vector (GH-4, added 2026-11-09).
# A view with a step would load the wrong elements, and is not admitted.
const _ContiguousSegment = SubArray{<:Any,1,<:DenseArray,<:Tuple{AbstractUnitRange{Int}},true}
const LaneArray = Union{DenseArray,_ContiguousSegment,
                        Base.ReshapedArray{<:Any,<:Any,<:_ContiguousSegment}}

# The address of `a[i]`, down to the array that holds the memory (KernelAbstractions
# 0.10, added 2026-12-16). The CPU kernel is device code (PoCL): an array argument
# arrives as its device array, whose `pointer` is an `LLVMPtr`, and a `@Const` one as
# `KernelAbstractions.POCL.Const`, which has no `pointer`. Base forms the pointer of a
# view or a reshape through `Ptr`, which a device array has not, so a segment is
# unwrapped here to its parent and the parent's offset.
@inline lane_pointer(a::DenseArray, i::Int) = pointer(a, i)
@inline lane_pointer(a::KernelAbstractions.POCL.Const, i::Int) = lane_pointer(a.a, i)
@inline lane_pointer(a::_ContiguousSegment, i::Int) = lane_pointer(parent(a), a.offset1 + i)
@inline lane_pointer(a::Base.ReshapedArray, i::Int) = lane_pointer(parent(a), i)

@inline function Base.getindex(l::Lanes{W}, i::Int) where {W}
    a = l.a
    return GC.@preserve a vload(Vec{W,eltype(a)}, lane_pointer(a, i))
end
@inline function Base.getindex(l::Lanes{W}, I::Vararg{Int,M}) where {W,M}
    return @inbounds l[LinearIndices(l.a)[I...]]
end
@inline function Base.setindex!(l::Lanes{W}, v::Vec{W}, i::Int) where {W}
    a = l.a
    GC.@preserve a vstore(v, lane_pointer(a, i))
    return l
end

# An array argument of the kernel as the lanes see it; anything else — `nothing`,
# an algebraic gauge source — as it is.
@inline lanes(::Val{W}, a::LaneArray) where {W} = Lanes{W}(a)
@inline lanes(::Val{W}, x) where {W} = x

"""
    is_lane_leader(i, N, W) -> Bool

Whether the work item at owned index `i` along the first axis starts a group of `W`
points: every `W`-th from the first, as far as a whole group fits, and the group
that ends at the row's last point `N` — which overlaps the one before when `W` does
not divide `N`. Every point is in some group, and no group reaches past the row.
"""
@inline function is_lane_leader(i::Int, N::Int, W::Int)
    last = N - W + 1
    return (i ≤ last && (i - 1) % W == 0) || i == last
end

# The helpers of `pointwise.jl` on lanes: a damping rate is nonzero if it is in
# any lane, and a choice is made lane by lane.
@inline _anynonzero(x::Vec) = any(x != zero(x))
@inline _select(c::Vec{W,Bool}, x, y) where {W} = vifelse(c, x, y)

# The matter adapter on lanes (GH-3, added 2026-11-09): the adapter answers one
# point, so it is called once per lane — at the `W` neighbouring owned points along
# the first axis that the group evaluates — and its three fields are packed into
# `Vec`s, component by component. The CPU only, where a closure is no cost.
@inline function matter_at(::Type{Vec{W,T}}, at, inner, b::Int) where {W,T}
    i, j, k = inner
    ms = ntuple(l -> at((i + l - 1, j, k), b), Val(W))
    ρ = Vec{W,T}(ntuple(l -> T(ms[l].ρ), Val(W)))
    S = SVector{3,Vec{W,T}}(ntuple(c -> Vec{W,T}(ntuple(l -> T(ms[l].S[c]), Val(W))),
                                   Val(3)))
    Sij = SMatrix{3,3,Vec{W,T}}(ntuple(c -> Vec{W,T}(ntuple(l -> T(ms[l].Sij[c]),
                                                            Val(W))), Val(9)))
    return (; ρ, S, Sij)
end
