include(joinpath(dirname(@__DIR__), "setup.jl"))

using Breeze
using Breeze.CompressibleEquations: _recover_full_state!, no_residual
using Breeze.RoundingTreatments: RoundToNearest
using Breeze.TerrainFollowingDiscretization: materialize_terrain!
using Oceananigans
using Oceananigans.Architectures: ReactantState, architecture, on_architecture
using Oceananigans.Utils: launch!
using CUDA
using Reactant
using Test

Reactant.set_default_backend(default_arch isa GPU ? "gpu" : "cpu")

# A vertical index clamped at the boundary levels compiles to a gather unless its launch is split by level
@testset "Compiled recovery of the acoustic state over terrain [$FT]" for FT in test_float_types()
    function terrain_model(arch)
        z = TerrainFollowingVerticalDiscretization(collect(range(0, 8e3; length = 9)))
        grid = RectilinearGrid(CPU(), FT; size = (12, 10, 8), halo = (5, 5, 5), x = (0, 12e3), y = (0, 10e3), z,
                               topology = (Periodic, Periodic, Bounded))
        materialize_terrain!(grid, (x, y) -> 300 * (1 + sinpi(x / 6e3) * cospi(y / 5e3)))
        return AtmosphereModel(on_architecture(arch, grid); dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization()))
    end

    function recover!(model)
        grid, dynamics, momentum = model.grid, model.dynamics, model.momentum
        substepper = model.timestepper.substepper
        ρ, ρθ = dynamics.dry_density, model.formulation.potential_temperature_density
        ρ′, ρθ′ = substepper.density_perturbation, substepper.density_potential_temperature_perturbation
        m′ = substepper.momentum_perturbation
        launch!(architecture(grid), grid, :xyz, _recover_full_state!, ρ, ρθ, momentum, ρ′, ρθ′, m′.u, m′.v, m′.w,
                ρ, momentum.ρu, momentum.ρv, momentum.ρw, ρθ, grid, dynamics, RoundToNearest(), nothing, no_residual)
        return nothing
    end

    model = terrain_model(CPU())
    compiled_model = terrain_model(ReactantState())
    for (m, m̂) in ((model.momentum, compiled_model.momentum),
                   (model.timestepper.substepper.momentum_perturbation, compiled_model.timestepper.substepper.momentum_perturbation))
        for (seed, (a, â)) in enumerate(zip(m, m̂))
            parent(a) .= [sin(FT(seed * n)) for n in LinearIndices(parent(a))]
            copyto!(parent(â), parent(a))
        end
    end

    compiled_recover! = Reactant.@compile sync = true raise = true recover!(compiled_model)
    @test !occursin("stablehlo.gather", repr(Reactant.@code_hlo raise = true recover!(compiled_model)))

    recover!(model)
    compiled_recover!(compiled_model)
    for (a, â) in zip(model.momentum, compiled_model.momentum)
        @test Array(interior(â)) ≈ interior(a)
    end
end
