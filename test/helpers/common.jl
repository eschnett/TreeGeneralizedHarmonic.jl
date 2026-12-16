# What every test file of the suite uses without saying so: `Test` and the two
# packages under test. A test file states its other `using`s itself, so that it
# runs on its own after the helper files (TreeAMR's TESTING.md, "Assigning a test
# to a tier"); until 2026-12-06 `runtests.jl` loaded these, and several files
# leaned on `using`s of the files before them.

using Test
using TreeAMR
using TreeGeneralizedHarmonic

# The tier of one instance of a claim made at several element types: the quick
# tier keeps `Float64`, and every other type is the gate's (TreeAMR's
# TESTING.md: one float type per claim in the quick tier, both in the gate).
float_tier(::Type{T}) where {T} = T === Float64 ? :quick : :gate

# A kernel's result against the same function evaluated on the host (TreeAMR 0.4):
# KernelAbstractions 0.10 runs a CPU kernel as device code (PoCL), whose `sin`,
# `exp` and `sqrt` are PoCL's library and whose `muladd` is an `fma`, so the two
# agree to rounding and no longer bit for bit (TreeAMR's `docs/src/migration04.md`;
# `CODE.md`, "Precision, threads, devices"). Rounding is a few ulps of the largest
# value: a value near zero may be off by many of its own ulps, never by more than
# the scale's (1.7 measured on the M3). A `NaN` must be where the host has one.
function agrees_to_rounding(a, ref; ulps=8)
    T = eltype(ref)
    isequal(isnan.(a), isnan.(ref)) || return false
    scale = maximum(x -> isnan(x) ? zero(x) : abs(x), ref)
    return all(i -> isnan(ref[i]) || abs(a[i] - ref[i]) ≤ ulps * eps(T) * scale,
               eachindex(ref))
end
