# Step H5's orbit (added 2026-12-30): the tables of `CODE.md`'s "The orbit,
# measured", from the `binary.csv` of a `test/binary_runs.jl orbit=1` run. Plain
# Julia, no package:
#
#     julia test/orbit_study.jl [file=.claude/data/h5-orbit/s96v/binary.csv] [every=60]
#
# A restarted run repeats rows; the last copy of a time counts. The rows must be
# `1 M` apart (`chunk=1`). The orbit's phase is hole 1's track's about the origin.
# It is compared with the circular post-Newtonian inspiral, TaylorT4's
# `dx/dt` in `x = (mΩ)^{2/3}` for equal masses without spin (Boyle et al.,
# Phys. Rev. D 76, 124038 (2007)), a gauge-invariant relation, with one parameter:
# `x` at `t0`, fixed by the run's phase over the first radial cycle. The run is
# slightly eccentric, so its phase swings about the circular one.
using Printf

opts = Dict(split(a, '='; limit=2)[1] => split(a, '='; limit=2)[2] for a in ARGS)
file = get(opts, "file", joinpath(@__DIR__, "..", ".claude", "data", "h5-orbit", "s96v",
                                  "binary.csv"))
every = parse(Float64, get(opts, "every", "60"))

lines = readlines(file)
header = split(lines[1], ',')
number(s) = s == "true" ? 1.0 : s == "false" ? 0.0 : something(tryparse(Float64, s), NaN)
rows = Dict{Float64,Vector{Float64}}()
for l in lines[2:end]
    v = number.(split(l, ','))
    rows[v[1]] = v
end
ts = sort!(collect(keys(rows)))
all(==(1.0), diff(ts)) || error("the rows of $file are not 1 M apart")
column(n) = (i = findfirst(==(n), header); [rows[t][i] for t in ts])
at(t) = findfirst(==(t), ts)

d = column("sep_track")
φ = atan.(column("h1_cy"), column("h1_cx"))
for i in 2:length(φ)
    φ[i] += 2π * round((φ[i-1] - φ[i]) / 2π)
end
m = column("h1_Mirr")[1] + column("h2_Mirr")[1]
η = 1 / 4
rate(f, i) = (f[i+1] - f[i-1]) / (ts[i+1] - ts[i-1])

println("rows $(length(lines) - 1), distinct times $(length(ts)), to t = $(ts[end]); ",
        "m = Σ M_irr = $(round(m; digits=5))")
println("finds that succeeded: hole 1 $(count(==(1), column("h1_succ"))), ",
        "hole 2 $(count(==(1), column("h2_succ")))")
for n in ("h1_area", "h1_Mirr", "h1_J", "h1_rmin", "ham_l2", "gauge_l2", "gauge_linf")
    v = column(n)
    w = v[ts .>= 30]
    @printf("%-10s from t = 30: min %.7g, max %.7g; last %.7g\n", n, extrema(w)..., v[end])
end

println("\n| `t` | separation | `ḋ` | `Ω` | orbits | `ℋ` | largest `C_a` |")
println("|---|---|---|---|---|---|---|")
H, C = column("ham_l2"), column("gauge_linf")
for i in 2:length(ts)-1
    ts[i] % every == 0 || i == length(ts) - 1 || continue
    @printf("| `%.0f` | `%.3f` | `%+.4f` | `%.5f` | `%.2f` | `%.1e` | `%.1e` |\n", ts[i],
            d[i], rate(d, i), rate(φ, i), (φ[i] - φ[1]) / 2π, H[i], C[i])
end

# The constraints by the distance from the nearer hole, early and late. A band's
# average is over its points. The kept quarter of the ball holds hole 1, hole 2 or
# parts of both, so a band is read from whichever hole has it.
println("\nthe bands' averages over [60, 160] and [563, 663]:")
println("| distance | `C_a` | | `ℋ` | | `ℳ` | |\n|---|---|---|---|---|---|---|")
for e in ("0.5", "0.75", "1.0", "1.5", "2.0", "3.0", "4.0")
    cells = String[]
    for q in ("gauge", "ham", "mom")
        u, v = column("h1_r$(e)_$(q)_l2"), column("h2_r$(e)_$(q)_l2")
        w = [isnan(a) ? b : isnan(b) ? a : sqrt((a^2 + b^2) / 2) for (a, b) in zip(u, v)]
        for (a, b) in ((60, 160), (563, 663))
            x = filter(isfinite, w[a .<= ts .<= b])
            push!(cells, @sprintf("`%.1e`", sum(x) / length(x)))
        end
    end
    println("| from `$e` | ", join(cells, " | "), " |")
end

# TaylorT4, to `order` half powers of `x` beyond the leading one (`7` is 3.5PN).
function dxdt(x, order)
    γE = Float64(MathConstants.eulergamma)
    c = (1.0, 0.0, -743 / 336 - 11 / 4 * η, 4π,
         34103 / 18144 + 13661 / 2016 * η + 59 / 18 * η^2,
         -π * (4159 / 672 + 189 / 8 * η),
         16447322263 / 139708800 - 1712 / 105 * γE + 16 / 3 * π^2 -
         856 / 105 * log(16x) + (451 / 48 * π^2 - 56198689 / 217728) * η +
         541 / 896 * η^2 - 5605 / 2592 * η^3,
         π * (-4415 / 4032 + 358675 / 6048 * η + 91495 / 1512 * η^2))
    return 64 / 5 * η / m * x^5 * sum(c[k+1] * x^(k / 2) for k in 0:order)
end

# The phase from `t0`, at the whole `M` to `t1` (RK4, Simpson for the phase).
function inspiral(x, t0, t1, order; n=20)
    phase, out = 0.0, Dict(t0 => 0.0)
    dt = 1 / n
    f(y) = dxdt(y, order)
    for k in 1:round(Int, (t1 - t0) * n)
        a = f(x)
        b = f(x + dt / 2 * a)
        c = f(x + dt / 2 * b)
        x1 = x + dt / 6 * (a + 2b + 2c + f(x + dt * c))
        phase += dt / 6 * (x^1.5 + 4 * (x + dt / 4 * (a + b))^1.5 + x1^1.5) / m
        x = x1
        k % n == 0 && (out[t0+k÷n] = phase)
    end
    return out
end
function matched(t0, t1, order)
    Δ = φ[at(t1)] - φ[at(t0)]
    lo, hi = 0.07, 0.12
    for _ in 1:50
        mid = (lo + hi) / 2
        inspiral(mid, t0, t1, order)[t1] < Δ ? (lo = mid) : (hi = mid)
    end
    return inspiral((lo + hi) / 2, t0, ts[end], order)
end

println("\nThe run's phase less TaylorT4's (rad), matched over the first radial cycle:")
marks = (420.0, 480.0, 540.0, 600.0, 663.0)
println("| order | matched over | ", join(("`t = $(Int(t))`" for t in marks), " | "), " |")
println("|---|---|", "---|"^length(marks))
for order in (4, 7), t0 in (60.0, 90.0, 120.0)
    o = matched(t0, t0 + 270, order)
    δ = [φ[at(t)] - φ[at(t0)] - o[t] for t in marks]
    println("| $(order / 2)PN | `[$(Int(t0)), $(Int(t0 + 270))]` | ",
            join((@sprintf("`%+.2f`", x) for x in δ), " | "), " |")
end

# The eccentricity: a slow part, quadratic in `t`, and one oscillation.
let is = findall(t -> 40 <= t <= 420, ts)
    best = (Inf, 0.0, 0.0)
    for P in 150.0:350.0
        τ = (ts[is] .- 230) ./ 190
        A = hcat(ones(length(is)), τ, τ .^ 2, cos.(2π / P .* ts[is]), sin.(2π / P .* ts[is]))
        c = A \ d[is]
        r = sqrt(sum(abs2, A * c - d[is]) / length(is))
        r < best[1] && (best = (r, P, hypot(c[4], c[5])))
    end
    @printf("\nthe separation's oscillation over [40, 420]: period %.0f, amplitude %.2f, ", best[2],
            best[3])
    @printf("e ≈ %.3f; rms residual %.4f\n", best[3] / (sum(d[is]) / length(is)), best[1])
end
