include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.AtmosphereModels: VerticalBorrowing, vertical_borrow!
using Oceananigans
using Oceananigans.Advection: AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Grids: inactive_cell
using Oceananigans.Operators: Δzᶜᶜᶜ
using Test

# Solid cells under a grid-fitted bottom keep the state `set!` gives them, so no kernel that reads
# them (buoyancy, hydrostatic pressure, static stability, TKE, implicit vertical transport) divides
# by a zero density or temperature there.
function grid_fitted_bottom(FT)
    underlying = RectilinearGrid(default_arch, FT; size=(8, 8, 8), halo=(4, 4, 4),
                                 x=(0, 800), y=(0, 800), z=(0, 800))
    return ImmersedBoundaryGrid(underlying, GridFittedBottom((x, y) -> x < 400 ? 250 : 50))
end

all_finite(model) = all(f -> all(isfinite, interior(f)), values(Oceananigans.prognostic_fields(model)))

@testset "Time stepping above a grid-fitted bottom stays finite [$FT]" for FT in test_float_types()
    aiva() = WENO(FT; time_discretization=AdaptiveVerticallyImplicitDiscretization(FT; cfl=FT(0.5)))
    anelastic(grid) = AnelasticDynamics(ReferenceState(grid; base_pressure=1e5, potential_temperature=300))
    split_explicit(grid) = CompressibleDynamics(SplitExplicitTimeDiscretization())

    configurations = [
        ("anelastic, θ, TKE", anelastic, (; closure=TKEBasedTurbulenceClosure()), 0.5),
        ("anelastic, static energy, TKE", anelastic, (; formulation=:StaticEnergy, closure=TKEBasedTurbulenceClosure()), 0.5),
        ("anelastic, saturation adjustment, adaptive implicit advection", anelastic,
         (; microphysics=SaturationAdjustment(FT), advection=aiva()), 0.5),
        ("compressible, split-explicit, TKE", split_explicit, (; closure=TKEBasedTurbulenceClosure()), 1),
        ("compressible, acoustic RK3, adaptive implicit advection", split_explicit,
         (; timestepper=:AcousticRungeKutta3, advection=aiva()), 1),
    ]

    θ₀(x, y, z) = 300 + 3z / 1000

    for (name, dynamics, kw, Δt) in configurations
        @testset "$name" begin
            grid = grid_fitted_bottom(FT)
            model = AtmosphereModel(grid; dynamics=dynamics(grid), kw...)

            if model.dynamics isa CompressibleDynamics
                set!(model; θ=θ₀, qᵗ=0.005, u=2, ρ=HydrostaticallyBalancedDensity(surface_pressure=1e5))
            else
                set!(model; θ=θ₀, qᵗ=0.005, u=2)
            end

            @test all_finite(model)
            for _ in 1:3
                time_step!(model, Δt)
            end
            @test all_finite(model)
        end
    end
end

@testset "Vertical borrowing stays in the fluid above a grid-fitted bottom [$FT]" for FT in test_float_types()
    underlying = RectilinearGrid(CPU(), FT; size=(1, 1, 4), x=(0, 1), y=(0, 1), z=(0, 4))
    grid = ImmersedBoundaryGrid(underlying, GridFittedBottom((x, y) -> 1))
    @test inactive_cell(1, 1, 1, grid) && !inactive_cell(1, 1, 2, grid)

    fluid_water(ρq) = sum(ρq[1, 1, k] * Δzᶜᶜᶜ(1, 1, k, grid) for k in 2:4)

    # A deficit in the lowest fluid cell borrows from the fluid above, not from the rock below
    ρq = CenterField(grid)
    interior(ρq, 1, 1, :) .= FT[7, -1//100, 3//100, 2//100]
    before = fluid_water(ρq)
    vertical_borrow!(ρq, 1, 1, grid, VerticalBorrowing())
    @test ρq[1, 1, 1] == 7
    @test all(ρq[1, 1, k] ≥ 0 for k in 2:4)
    @test fluid_water(ρq) ≈ before

    # A deficit aloft sweeps down to the lowest fluid cell and stops there
    interior(ρq, 1, 1, :) .= FT[7, 5//100, 2//100, -1//100]
    before = fluid_water(ρq)
    vertical_borrow!(ρq, 1, 1, grid, VerticalBorrowing())
    @test ρq[1, 1, 1] == 7
    @test all(ρq[1, 1, k] ≥ 0 for k in 2:4)
    @test fluid_water(ρq) ≈ before
end
