include(joinpath(dirname(@__DIR__), "setup.jl"))

using Breeze
using Breeze.CompressibleEquations: PolarFilter, average_polar_scalars!, correct_polar_pressure_force!, filter_slow_tendency!
using Breeze.TerrainFollowingDiscretization: LinearDecay, materialize_terrain!
using CUDA
using Oceananigans
using Oceananigans.Architectures: ReactantState, on_architecture
using Reactant
using Test

Reactant.set_default_backend(default_arch isa GPU ? "gpu" : "cpu")

# The filtered rows are two bands of fixed rows, which compile to slices: a gather or a scatter means a row index that depends on the band
@testset "Compiled PolarFilter on one device [$FT]" for FT in test_float_types()
    function filtered_model(arch)
        z = TerrainFollowingVerticalDiscretization(collect(range(0, 8e3; length=9)); formulation=LinearDecay())
        grid = LatitudeLongitudeGrid(CPU(), FT; size=(36, 18, 8), halo=(5, 5, 5), longitude=(0, 360), latitude=(-90, 90), z,
                                     topology=(Periodic, Bounded, Bounded))
        materialize_terrain!(grid, (λ, φ) -> 500 * (1 + cosd(3λ)) * exp(-((abs(φ) - 78) / 8)^2))
        time_discretization = SplitExplicitTimeDiscretization(; polar_filter=PolarFilter(latitude=60))
        dynamics = CompressibleDynamics(time_discretization; reference_potential_temperature=300)
        return AtmosphereModel(on_architecture(arch, grid); dynamics, tracers=:c)
    end

    fields(model) = (Oceananigans.prognostic_fields(model)..., model.timestepper.substepper.momentum_perturbation...,
                     model.timestepper.substepper.density_potential_temperature_perturbation)

    function apply_filter!(model)
        substepper = model.timestepper.substepper
        filter = substepper.polar_filter
        filter_slow_tendency!(filter, model.grid, model.momentum.ρu)
        filter_slow_tendency!(filter, model.grid, model.momentum.ρv, Face())
        average_polar_scalars!(filter, model)
        correct_polar_pressure_force!(filter, substepper, model, FT(2), FT(2))
        return nothing
    end

    model, compiled_model = filtered_model(CPU()), filtered_model(ReactantState())
    for (n, (a, b)) in enumerate(zip(fields(model), fields(compiled_model)))
        parent(a) .= [1 + sin(FT(n * m)) / 10 for m in LinearIndices(parent(a))]
        copyto!(parent(b), parent(a))
    end

    program = repr(Reactant.@code_hlo raise=true apply_filter!(compiled_model))
    @test !occursin("stablehlo.gather", program)
    @test !occursin("stablehlo.scatter", program)

    apply_filter!(model)
    Reactant.@jit raise=true apply_filter!(compiled_model)
    for (a, b) in zip(fields(model), fields(compiled_model))
        @test Array(parent(b)) ≈ parent(a)
    end
end
