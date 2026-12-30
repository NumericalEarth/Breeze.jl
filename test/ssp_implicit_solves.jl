include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.TimeSteppers: implicit_stage_step!, solve_stage_fields!
using Oceananigans
using Oceananigans: prognostic_fields
using Oceananigans.TimeSteppers: time_step!
using Oceananigans.TurbulenceClosures: VerticalScalarDiffusivity, VerticallyImplicitTimeDiscretization
using Test

vertically_implicit_closures(FT) =
    ("TKE closure" => TKEBasedTurbulenceClosure(FT),
     "scalar diffusivity" => VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(), FT; ν = 5, κ = 10))

interiors(model) = map(u -> Array(interior(u)), values(prognostic_fields(model)))

@testset "Solving several fields of a stage per column thread changes no bit [$FT, $name]" for FT in test_float_types(),
    (name, closure) in vertically_implicit_closures(FT)

    grid = RectilinearGrid(default_arch, FT; size = (6, 6, 16), halo = (5, 5, 5), x = (0, 4000), y = (0, 4000), z = (0, 3000))
    model = AtmosphereModel(grid; closure, tracers = (:a, :b, :c), advection = WENO(FT))
    set!(model; θ = (x, y, z) -> 300 + z / 1000 + sin(x / 600) / 10, u = (x, y, z) -> 5 + z / 500, v = (x, y, z) -> cos(y / 600),
         w = (x, y, z) -> sin(π * z / 3000) * cos(x / 600) / 10, a = (x, y, z) -> z / 3000, b = (x, y, z) -> exp(-z / 500),
         c = (x, y, z) -> sin(z / 300))
    time_step!(model, 5)

    prognostic = prognostic_fields(model)
    names = keys(prognostic)
    before = map(u -> Array(parent(u)), values(prognostic))
    unsolved = interiors(model)

    foreach(name -> implicit_stage_step!(model, name, prognostic[name], FT(20)), names)
    one_by_one = interiors(model)
    foreach((u, a) -> copyto!(parent(u), a), values(prognostic), before)
    solve_stage_fields!(model, names, FT(20))

    @test interiors(model) == one_by_one
    @test one_by_one != unsolved
end
