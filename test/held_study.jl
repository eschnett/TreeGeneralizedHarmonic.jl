# Step I2's screen and promotion, read back (added in step I2; `CODE.md`, "A held
# interior", and `SINGULARITY_HANDLING.md`, "A held interior (step I2)").
#
# Reads the `octant.csv` and `records.csv` of `test/octant_runs.jl` rows in one
# directory per row and prints the Markdown tables: each row's outcome against
# the brief's pass criteria, the ball's deviation `‖δ‖_∞` and its growth, `ℋ` and
# the error in the shells against the row's control (`:damped` on the same
# domain), the horizon, and the line's claim — the ball four cells off (Q5)
# against the layer's target one cell off (Q1). No package needed:
#
#     julia test/held_study.jl dir=.claude/data/step-I2 [times=1,2,4,8] [t_from=4]
#                              [octant=H0,H1,…] [quadrant=Q0,Q1,…] [family=…]
#
# `family=label16,label24,label32:16,24,32` prints the orders of a promoted row's
# shells between the spacings (`1/N` at the hole), at `times`.

using Printf

const OPTIONS = Dict{String,String}()
for arg in ARGS
    k, v = occursin('=', arg) ? split(arg, '='; limit=2) : (arg, "")
    OPTIONS[String(k)] = String(v)
end
opt(k, d) = get(OPTIONS, k, d)
dir = opt("dir", ".claude/data/step-I2")
times = parse.(Float64, split(opt("times", "1,2,4,8"), ','))
t_from = parse(Float64, opt("t_from", "4"))

function readcsv(path)
    isfile(path) || return nothing
    lines = readlines(path)
    isempty(lines) && return nothing
    head = split(lines[1], ',')
    cols = Dict{String,Vector{Float64}}(h => Float64[] for h in head)
    for l in lines[2:end]
        f = split(l, ',')
        length(f) == length(head) || continue
        f[1] == "t" && continue
        for (h, x) in zip(head, f)
            push!(cols[h], something(tryparse(Float64, x), NaN))
        end
    end
    # A restart appends: keep the last row of each time.
    t = cols["t"]
    keep = [i for i in eachindex(t) if i == lastindex(t) || t[i + 1] > t[i]]
    return Dict(h => v[keep] for (h, v) in cols)
end

run(label) = (csv=readcsv(joinpath(dir, label, "octant.csv")),
              rec=readcsv(joinpath(dir, label, "records.csv")))

function at(c, col, t)
    c === nothing && return NaN
    haskey(c, col) || return NaN
    i = findfirst(x -> abs(x - t) < 1e-9, c["t"])
    return i === nothing ? NaN : c[col][i]
end

tend(c) = c === nothing || isempty(c["t"]) ? NaN : c["t"][end]
const SUPER = Dict(zip("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"))
function fmt(x)
    isnan(x) && return "—"
    isinf(x) && return "∞"
    x == 0 && return "0"
    1e-2 ≤ abs(x) < 1e3 && return @sprintf("%.3g", x)
    m, e = split(@sprintf("%.2e", x), 'e')
    k = parse(Int, e)
    return m * "·10" * join(SUPER[c] for c in string(k))
end

# The slope of `log y` over `[t0, t1]` from the rows there (least squares), per M.
function logslope(t, y, t0, t1)
    idx = [i for i in eachindex(t) if t0 - 1e-9 ≤ t[i] ≤ t1 + 1e-9 && y[i] > 0 && isfinite(y[i])]
    length(idx) ≥ 2 || return NaN
    x = t[idx]
    z = log.(y[idx])
    xm, zm = sum(x) / length(x), sum(z) / length(z)
    return sum((x .- xm) .* (z .- zm)) / sum((x .- xm) .^ 2)
end

function linslope(t, y, t0, t1)
    idx = [i for i in eachindex(t) if t0 - 1e-9 ≤ t[i] ≤ t1 + 1e-9 && isfinite(y[i])]
    length(idx) ≥ 2 || return NaN
    x, z = t[idx], y[idx]
    xm, zm = sum(x) / length(x), sum(z) / length(z)
    return sum((x .- xm) .* (z .- zm)) / sum((x .- xm) .^ 2)
end

const SHELL_H = "ham_l2_r2"
const SHELL_E = "err_l2_r2"

function table_rows(labels, control; t_end=8.0, h=1 / 16)
    ctl = run(control).csv
    late_notes = String[]
    println("| row | reached | `‖δ‖_∞` ball at $(Int(t_end)) M | its e-folding time over [$(Int(t_from)), $(Int(t_end))] M | `ℋ [2, 9/4)` at $(Int(t_end)) M | / control | error `[2, 9/4)` | / control | `ℋ` 8M/4M | `dM_irr/dt` | origin off, cells | outcome |")
    println("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for l in labels
        r = run(l)
        c = r.csv
        c === nothing && (println("| $l | not run | | | | | | | | | | |"); continue)
        te = tend(c)
        δ = at(c, "delta_linf", t_end)
        rate = haskey(c, "delta_linf") ? logslope(c["t"], c["delta_linf"], t_from, t_end) : NaN
        efold = isnan(rate) ? NaN : rate ≤ 0 ? Inf : 1 / rate
        hm = at(c, SHELL_H, t_end)
        er = at(c, SHELL_E, t_end)
        hc = at(ctl, SHELL_H, t_end)
        ec = at(ctl, SHELL_E, t_end)
        flat = hm / at(c, SHELL_H, t_from)
        # "Flat or falling from 4 M": no faster rise over [4, 8] M than the
        # control's own, which is still settling there (H0: `1.21×`).
        flat_ctl = at(ctl, SHELL_H, t_end) / at(ctl, SHELL_H, t_from)
        rec = r.rec
        dM = rec === nothing || !haskey(rec, "M_irr") ? NaN :
             linslope(rec["t"], rec["M_irr"], t_from, t_end)
        off = haskey(c, "hz_off_hole") ? at(c, "hz_off_hole", t_end) / h : NaN
        finite = haskey(c, "state_linf") && all(isfinite, c["state_linf"])
        ok = te ≥ t_end - 1e-9 && finite &&
             (isnan(δ) || isnan(efold) || efold > 50 || efold == Inf) &&
             hm ≤ 3hc && er ≤ 3ec && flat ≤ max(1.05, flat_ctl) &&
             (isnan(off) || off ≤ 0.1)
        # A row that ran past `t_end` (H4L): its deviation's e-folding time over
        # each later window too, beside the criterion's reading at `t_end`.
        if te > t_end + 1e-9 && haskey(c, "delta_linf")
            late = [(a, b) for (a, b) in ((t_end, 2t_end), (2t_end, 3t_end)) if b ≤ te + 1e-9]
            notes = join(("over [$(Int(a)), $(Int(b))] M $(fmt(1 / logslope(c["t"], c["delta_linf"], a, b)))"
                          for (a, b) in late), ", ")
            isempty(late) || push!(late_notes, "$l: `‖δ‖_∞` e-folds " * notes *
                                               " (the criterion reads [$(Int(t_from)), $(Int(t_end))] M)")
        end
        println("| $l | $(fmt(te)) M | $(fmt(δ)) | $(efold == Inf ? "falling" : fmt(efold)) | $(fmt(hm)) | $(fmt(hm / hc)) | $(fmt(er)) | $(fmt(er / ec)) | $(fmt(flat)) | $(fmt(dM)) | $(fmt(off)) | $(ok ? "passes" : "fails") |")
    end
    isempty(late_notes) || println("\n" * join(("- " * n for n in late_notes), "\n"))
end

function shells(labels; t=8.0)
    names = ["ball", "in1", "in", "r2", "r2.25", "r3", "r5", "r8"]
    println("\n`ℋ` (point-weighted L2) per shell at $(Int(t)) M:\n")
    println("| row | " * join(names, " | ") * " | r ≥ 3/2 |")
    println("|---|" * repeat("---|", length(names) + 1))
    for l in labels
        c = run(l).csv
        c === nothing && continue
        vals = [fmt(at(c, "ham_l2_$n", t)) for n in names]
        out = haskey(c, "ham_l2_out") ? at(c, "ham_l2_out", t) : at(c, "ham_l2", t)
        println("| $l | " * join(vals, " | ") * " | $(fmt(out)) |")
    end
    println("\nThe error per shell at $(Int(t)) M:\n")
    println("| row | " * join(names, " | ") * " | r ≥ 3/2 |")
    println("|---|" * repeat("---|", length(names) + 1))
    for l in labels
        c = run(l).csv
        c === nothing && continue
        vals = [fmt(at(c, "err_l2_$n", t)) for n in names]
        out = haskey(c, "err_l2_out") ? at(c, "err_l2_out", t) : at(c, "err_l2", t)
        println("| $l | " * join(vals, " | ") * " | $(fmt(out)) |")
    end
end

function series(labels, col)
    println("\n`$col` at t = " * join(fmt.(times), ", ") * ":\n")
    println("| row | " * join(("$(fmt(t)) M" for t in times), " | ") * " |")
    println("|---|" * repeat("---|", length(times)))
    for l in labels
        c = run(l).csv
        c === nothing && continue
        println("| $l | " * join((fmt(at(c, col, t)) for t in times), " | ") * " |")
    end
end

octant = split(opt("octant", "H0,H1,H2,H3,H4,H5,H6,H7,H8,H9,H10"), ',')
quadrant = split(opt("quadrant", "Q0,Q1,Q2,Q3,Q4,Q5,Q6,Q7"), ',')

if !haskey(OPTIONS, "family")
    println("## The octant rows against H0\n")
    table_rows(octant, octant[1])
    shells(octant)
    series(octant, "delta_linf")
    series(octant, SHELL_H)
    println("\n## The quadrant rows against Q0\n")
    table_rows(quadrant, quadrant[1])
    shells(quadrant)
    series(quadrant, "delta_linf")
    series(quadrant, SHELL_H)
    series(quadrant, "hz_off_hole")
    # The line's claim: the ball four cells off (Q5) costs less over Q3 in [2, 9/4)
    # at 8 M than the layer's target one cell off (Q1) over Q0.
    q = Dict(l => run(l).csv for l in ("Q0", "Q1", "Q3", "Q5"))
    if all(l -> q[l] !== nothing, keys(q))
        h0, h1, h3, h5 = (at(q[l], SHELL_H, 8.0) for l in ("Q0", "Q1", "Q3", "Q5"))
        e0, e1, e3, e5 = (at(q[l], SHELL_E, 8.0) for l in ("Q0", "Q1", "Q3", "Q5"))
        println("\n**The line's claim** at 8 M in `[2, 9/4)`: ℋ Q5/Q3 = $(fmt(h5 / h3)) " *
                "against Q1/Q0 = $(fmt(h1 / h0)); the error Q5/Q3 = $(fmt(e5 / e3)) " *
                "against Q1/Q0 = $(fmt(e1 / e0)) — " *
                (h5 / h3 < h1 / h0 ? "holds" : "does not hold") * " (ℋ).")
    end
else
    # A promoted row's family: `labels:N` — the orders between consecutive spacings.
    spec = split(OPTIONS["family"], ':')
    labs = split(spec[1], ',')
    Ns = parse.(Int, split(spec[2], ','))
    println("## Family " * join(labs, ", ") * "\n")
    cols = [SHELL_H, "ham_l2_r2.25", "ham_l2_r3", SHELL_E, "err_l2_r2.25", "err_l2_r3",
            "delta_linf"]
    for col in cols
        println("\n`$col`:\n")
        println("| t | " * join(("1/$N" for N in Ns), " | ") * " | " *
                join(("order $(Ns[i])→$(Ns[i + 1])" for i in 1:(length(Ns) - 1)), " | ") * " |")
        println("|---|" * repeat("---|", 2 * length(Ns) - 1))
        for t in times
            v = [at(run(l).csv, col, t) for l in labs]
            ords = [log(v[i] / v[i + 1]) / log(Ns[i + 1] / Ns[i]) for i in 1:(length(Ns) - 1)]
            println("| $(fmt(t)) | " * join(fmt.(v), " | ") * " | " * join(fmt.(ords), " | ") * " |")
        end
    end
    println("\n`dM_irr/dt` over [$(t_from), $(maximum(times))] M:\n")
    for l in labs
        rec = run(l).rec
        dM = rec === nothing ? NaN : linslope(rec["t"], rec["M_irr"], t_from, maximum(times))
        println("- $l: $(fmt(dM))")
    end
end
