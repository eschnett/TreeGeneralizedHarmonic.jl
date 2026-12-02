# Compares two states `test/ball_tracked_runs.jl save=<file>` wrote (added
# 2026-12-02): the tracked `:damped` hole against the untracked sphere with its
# radii, which a hole at rest that is found exactly should reproduce. Prints the
# largest difference over the state and over the points outside a radius.
#
#     julia test/ball_tracked_compare.jl a.jls b.jls
using Serialization, Printf
a, b = deserialize(ARGS[1]), deserialize(ARGS[2])
d = abs.(a.u .- b.u)
@printf("max |Δu| %.3e  (max |u| %.3e)  identical %s\n", maximum(d),
        maximum(abs, a.u), isequal(a.u, b.u))
for (ra, rb) in zip(a.records, b.records)
    @printf("t %.4f  err %.4e / %.4e   C_a %.4e / %.4e   residual %.4e / %.4e\n",
            ra.t, ra.err_linf, rb.err_linf, ra.gauge_linf, rb.gauge_linf,
            ra.residual, rb.residual)
end
