include(joinpath(dirname(@__DIR__), "setup.jl"))

using Breeze
using Oceananigans
using Oceananigans.Architectures: ReactantState
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Utils: AdaptiveVerticallyImplicitDiscretization
using Reactant
using Test

Reactant.set_default_backend(default_arch isa GPU ? "gpu" : "cpu")

# Compiled models compute the tendencies of WENO advection from stored fluxes, other models face by face in the kernels
function terrain_model(arch)
    z = TerrainFollowingVerticalDiscretization(collect(range(0, 10000, length=9)); formulation=LinearDecay())
    grid = LatitudeLongitudeGrid(arch; size=(12, 10, 8), halo=(5, 5, 5), longitude=(0, 60), latitude=(-30, 30), z,
                                 topology=(Bounded, Bounded, Bounded))
    materialize_terrain!(grid, (λ, φ) -> 200 * cosd(3φ)^2 * cosd(3λ)^2)

    time_discretization = AdaptiveVerticallyImplicitDiscretization(cfl=0.5)
    weno = WENO(; order=5, time_discretization)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps=4); reference_potential_temperature = z -> 300 + 3e-3 * z)
    model = AtmosphereModel(grid; dynamics, coriolis=SphericalCoriolis(), momentum_advection=weno, tracers=:c,
                            scalar_advection=(; ρθ=weno, ρqᵉ=WENO(; order=5, bounds=(0, 1), time_discretization), c=weno),
                            microphysics=SaturationAdjustment(equilibrium=WarmPhaseEquilibrium()))
    set!(model; θ = (λ, φ, z) -> 300 + 3e-3 * z + 0.5 * cosd(6λ) * sind(6φ) * exp(-z / 2000),
                qᵗ = (λ, φ, z) -> 0.01 * exp(-z / 3000) * (λ > 30),
                u = (λ, φ, z) -> 10 * cosd(φ) + sind(6λ), v = (λ, φ, z) -> 3 * sind(6λ) * cosd(6φ),
                c = (λ, φ, z) -> sind(6λ) * cosd(6φ), ρ = model.dynamics.reference_state.density)
    return model
end

@testset "Tendencies from stored fluxes over terrain" begin
    model = terrain_model(default_arch)
    compiled_model = terrain_model(ReactantState())
    update_state!(model)
    @jit raise=true update_state!(compiled_model)

    for (name, G) in pairs(model.timestepper.Gⁿ)
        @test Array(interior(compiled_model.timestepper.Gⁿ[name])) ≈ Array(interior(G)) rtol=1e-10
    end
end
