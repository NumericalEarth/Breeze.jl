include(joinpath(dirname(@__DIR__), "setup.jl"))

using Breeze
using Oceananigans
using Oceananigans.Architectures: ReactantState, on_architecture
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Utils: AdaptiveVerticallyImplicitDiscretization
using Reactant
using Test

Reactant.set_default_backend(default_arch isa GPU ? "gpu" : "cpu")

# Compiled models compute the tendencies of WENO advection from stored fluxes, other models face by face in the kernels
function terrain_model(arch, (Nλ, longitude, TX))
    z = TerrainFollowingVerticalDiscretization(collect(range(0, 10000, length=9)); formulation=LinearDecay())
    grid = LatitudeLongitudeGrid(CPU(); size=(Nλ..., 10, 8), halo=(5, 5, 5)[end-length(Nλ)-1:end], longitude, latitude=(-30, 30), z,
                                 topology=(TX, Bounded, Bounded))
    materialize_terrain!(grid, (x...) -> 200 * cosd(3first(x))^2 * cosd(3last(x))^2)
    grid = on_architecture(arch, grid)

    time_discretization = AdaptiveVerticallyImplicitDiscretization(cfl=0.5)
    weno = WENO(; order=5, time_discretization)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps=4); reference_potential_temperature = z -> 300 + 3e-3 * z)
    model = AtmosphereModel(grid; dynamics, coriolis=SphericalCoriolis(), momentum_advection=weno, tracers=:c,
                            scalar_advection=(; ρθ=weno, ρqᵉ=WENO(; order=5, bounds=(0, 1), time_discretization), c=weno),
                            microphysics=SaturationAdjustment(equilibrium=WarmPhaseEquilibrium()))

    # x is (longitude, latitude, height), or (latitude, height) without longitude
    set!(model; θ = (x...) -> 300 + 3e-3 * x[end] + 0.5 * cosd(6x[1]) * sind(6x[end-1]) * exp(-x[end] / 2000),
                qᵗ = (x...) -> 0.01 * exp(-x[end] / 3000) * (x[1] > 0),
                u = (x...) -> 10 * cosd(x[end-1]) + sind(6x[1]), v = (x...) -> 3 * sind(6x[1]) * cosd(6x[end-1]),
                c = (x...) -> sind(6x[1]) * cosd(6x[end-1]), ρ = model.dynamics.reference_state.density)
    return model
end

@testset "Tendencies from stored fluxes over terrain, $(last(dimension)) longitude" for dimension in ((12, (-30, 30), Bounded), ((), 0, Flat))
    model = terrain_model(default_arch, dimension)
    compiled_model = terrain_model(ReactantState(), dimension)
    update_state!(model)
    @jit raise=true update_state!(compiled_model)

    for (name, G) in pairs(model.timestepper.Gⁿ)
        @test Array(interior(compiled_model.timestepper.Gⁿ[name])) ≈ Array(interior(G)) rtol=1e-10
    end
end
