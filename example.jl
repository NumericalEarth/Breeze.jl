using Breeze, Oceananigans
using Breeze.CompressibleEquations: AdjointPressureFlux

formulation = TwoLevelDecay(large_scale_height=2800, small_scale_height=1200)
z = TerrainFollowingVerticalDiscretization(collect(0.0:500:16000); formulation)
grid = RectilinearGrid(CPU(); size=(64, 32), halo=(5, 5), x=(-16000, 16000), z,
                       topology=(Periodic, Flat, Bounded))
materialize_terrain!(grid, x -> 500 + 250cospi(x/2000))

td = SplitExplicitTimeDiscretization(; substeps=4)
dynamics = CompressibleDynamics(td; terrain_discretization=AdjointPressureFlux(),
                                reference_potential_temperature=300)
model = AtmosphereModel(grid; dynamics, timestepper=:MultirateInfinitesimalStep,
                        advection=Centered(order=2))
set!(model; ρ=model.dynamics.reference_state.density, θ=300, u=10, w=0,
     enforce_mass_conservation=false)
time_step!(model, 0.25)
