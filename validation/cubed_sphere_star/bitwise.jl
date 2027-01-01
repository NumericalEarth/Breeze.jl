# The present scheme on flat and terrain-following cubes after five steps, to compare two Breeze trees bit for bit.
# Usage: julia bitwise.jl OUTPUT.jls  |  julia bitwise.jl A.jls B.jls
using Serialization, Printf
if length(ARGS) == 2
    a, b = deserialize(ARGS[1]), deserialize(ARGS[2])
    for name in sort!(collect(keys(a))), key in keys(a[name])
        x, y = a[name][key], b[name][key]
        d = maximum(maximum(abs, p .- q) for (p, q) in zip(x, y))
        @printf("BITWISE %s %s max difference %.3e equal %s\n", name, key, d, all(x .== y))
    end
else
    include(joinpath(@__DIR__, "terrain_tests.jl"))
    N = 12
    results = Dict{String, Any}()
    for (name, topography) in (("flat", nothing), ("terrain", mountain(mountain_center("vertex", N), 2000.0)))
        model = build_model("old", case_definition("jet"), N; topography)
        initialize!(model, case_definition("jet"), "set")
        for _ in 1:5
            time_step!(model, 600.0)
        end
        copy_panels(f) = [Array(parent(getregion(f, p))) for p in 1:6]
        results[name] = (ρ = copy_panels(model.dynamics.dry_density), ρu = copy_panels(model.momentum.ρu), ρv = copy_panels(model.momentum.ρv),
                         ρw = copy_panels(model.momentum.ρw), w = copy_panels(model.velocities.w))
    end
    serialize(ARGS[1], results)
end
