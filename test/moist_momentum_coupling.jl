include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Oceananigans
using Test
using GPUArraysCore: @allowscalar

using Oceananigans: prognostic_fields
using Oceananigans.Fields: OneField, ZeroField
using Oceananigans.TimeSteppers: update_state!
using Breeze.AtmosphereModels: dynamics_mass_fractionᶠᶜᶜ, dynamics_mass_fractionᶜᶜᶠ
using Breeze.CompressibleEquations: assemble_slow_vertical_momentum_tendency!

#####
##### The mixture momentum balance carries -∇p and -g ρ with total ρ = ρᵈ + Σρˣ, but momentum is
##### dry-coupled (ρu = ρᵈ u), so both forces carry the face fraction qᵈ = ρᵈ/ρ. Without it a moist
##### parcel accelerates by 1/(1 - qᵗ) too much. qᵗ = 0 is the negative control.
#####

# The assertions below are exact, so one moist point suffices — any mis-weighting fails at any qᵗ.
const moisture_fractions = (0, 0.02)

const L = 1000
const N = 8

column_grid() = RectilinearGrid(default_arch; size=(N, N), halo=(5, 5),
                                x=(0, L), z=(0, L),
                                topology=(Periodic, Flat, Bounded))

# A moist model at rest. `reference_state = nothing` keeps the full-pressure form (tendency is
# exactly -∂z p - g ρ, with no reference cancellation); the default uniform ρ and θ make p uniform,
# isolating gravity.
function moist_model(time_discretization, qᵗ, grid; ρ=1.1)
    dynamics = CompressibleDynamics(time_discretization; reference_state=nothing)
    model = AtmosphereModel(grid; dynamics)
    set!(model; θ=300, ρ, qᵗ)
    update_state!(model)
    return model
end

# The tendency that actually reaches ρw: the ordinary one under explicit stepping, the assembled
# slow tendency (where split-explicit puts the PGF and buoyancy) under acoustic substepping.
# `update_state!` has already built `Gⁿ`, without the PGF and buoyancy under split-explicit.
vertical_momentum_tendency(model, ::ExplicitTimeStepping) =
    Array(interior(model.timestepper.Gⁿ.ρw))

function vertical_momentum_tendency(model, ::SplitExplicitTimeDiscretization)
    substepper = model.timestepper.substepper
    assemble_slow_vertical_momentum_tendency!(substepper, model)
    return Array(interior(substepper.slow_vertical_momentum_tendency))
end

@testset "Free fall of a uniform moist column [$FT]" for FT in test_float_types()
    old_FT = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT
    grid = column_grid()

    time_discretizations = (ExplicitTimeStepping(), SplitExplicitTimeDiscretization(substeps=4))

    for time_discretization in time_discretizations, qᵗ in moisture_fractions
        model = moist_model(time_discretization, qᵗ, grid)
        g = FT(model.thermodynamic_constants.gravitational_acceleration)
        ρᵈ = Array(interior(model.dynamics.dry_density))
        ρ = Array(interior(model.dynamics.total_density))
        p = Array(interior(model.dynamics.pressure))
        Gρw = vertical_momentum_tendency(model, time_discretization)

        # Sanity: moist, uniform, uniform pressure.
        @test ρᵈ[2, 1, 2] ≈ (1 - qᵗ) * ρ[2, 1, 2]
        @test maximum(p) - minimum(p) ≈ 0 atol=eps(FT) * maximum(p)

        @test @allowscalar(dynamics_mass_fractionᶜᶜᶠ(2, 1, 3, grid, model.dynamics)) ≈ 1 - qᵗ
        @test @allowscalar(dynamics_mass_fractionᶠᶜᶜ(2, 1, 3, grid, model.dynamics)) ≈ 1 - qᵗ

        for k in 2:size(grid, 3)
            ρᵈᶜᶜᶠ = (ρᵈ[2, 1, k] + ρᵈ[2, 1, k - 1]) / 2
            # dw/dt = Gρw / ℑᶻ(ρᵈ) is -g whatever the moisture load.
            @test Gρw[2, 1, k] / ρᵈᶜᶜᶠ ≈ -g rtol=10eps(FT)
        end
    end

    # Anelastic carries a single density, so the weight is exactly one.
    anelastic_model = AtmosphereModel(grid)
    @test @allowscalar(dynamics_mass_fractionᶜᶜᶠ(2, 1, 3, grid, anelastic_model.dynamics)) == 1
    @test @allowscalar(dynamics_mass_fractionᶠᶜᶜ(2, 1, 3, grid, anelastic_model.dynamics)) == 1

    Oceananigans.defaults.FloatType = old_FT
end

@testset "Horizontal pressure acceleration of moist air [$FT]" for FT in test_float_types()
    old_FT = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT

    grid = column_grid()

    # Varying ρ gives a horizontal pressure gradient; at rest, Gρu is that force alone.
    ρᵢ(x, z) = 1.1 * (1 + 0.05 * sinpi(2x / L))

    for qᵗ in moisture_fractions
        model = moist_model(ExplicitTimeStepping(), qᵗ, grid; ρ=ρᵢ)

        ρᵈ = Array(interior(model.dynamics.dry_density))
        ρ = Array(interior(model.dynamics.total_density))
        p = Array(interior(model.dynamics.pressure))
        Gρu = Array(interior(model.timestepper.Gⁿ.ρu))
        Δx = FT(L / N)

        @test maximum(p) - minimum(p) > 0

        for i in 2:N, k in 2:size(grid, 3)
            ρᵈᶠᶜᶜ = (ρᵈ[i, 1, k] + ρᵈ[i - 1, 1, k]) / 2
            ρᶠᶜᶜ = (ρ[i, 1, k] + ρ[i - 1, 1, k]) / 2
            ∂x_p = (p[i, 1, k] - p[i - 1, 1, k]) / Δx
            # du/dt = Gρu / ℑˣ(ρᵈ) is the mixture acceleration -∂x p / ℑˣ(ρ).
            @test Gρu[i, 1, k] / ρᵈᶠᶜᶜ ≈ -∂x_p / ρᶠᶜᶜ rtol=100eps(FT)
        end
    end

    Oceananigans.defaults.FloatType = old_FT
end

@inline θ_dependent_flux(x, t, θ) = θ / 10

# A `ZeroField` moisture density builds a dry model: moisture is not prognostic and qᵈ = 1 is not stored.
@testset "Dry model [$FT]" for FT in test_float_types()
    old_FT = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = FT
    grid = column_grid()
    θᵢ(x, z) = 300 + sinpi(2x / L) * sinpi(z / L)

    # A bulk surface flux reads the moisture density at the wall, and `field_dependencies`
    # are read from `fields(model)` by position
    heat_flux = BulkSensibleHeatFlux(coefficient=2e-3, surface_temperature=310)
    momentum_flux = FluxBoundaryCondition(θ_dependent_flux, field_dependencies=:θ)
    boundary_conditions = (ρθ = FieldBoundaryConditions(bottom=heat_flux),
                           ρu = FieldBoundaryConditions(bottom=momentum_flux))

    for time_discretization in (ExplicitTimeStepping(), SplitExplicitTimeDiscretization(substeps=4))
        dynamics = CompressibleDynamics(time_discretization; reference_state=nothing)
        default_model = AtmosphereModel(grid; dynamics, boundary_conditions)
        dry_model = AtmosphereModel(grid; dynamics, boundary_conditions, moisture_density=ZeroField())

        for model in (default_model, dry_model)
            set!(model; θ=θᵢ, ρ=1.1)
            time_step!(model, 0.1)
        end

        @test all(qᵈ -> qᵈ isa OneField, dry_model.dynamics.dry_mass_fraction)
        @test keys(dry_model.timestepper.Gⁿ) == (:ρᵈ, :ρu, :ρv, :ρw, :ρθ)

        # The step is that of the default model without moisture, up to the rounding of its kernels
        for (name, field) in pairs(prognostic_fields(dry_model))
            @test Array(interior(field)) ≈ Array(interior(prognostic_fields(default_model)[name]))
        end
    end

    Oceananigans.defaults.FloatType = old_FT
end

# A moist bubble under the split-explicit core, which needs the slow assembly, the horizontal step
# and the tridiagonal pair to be consistent, is run in "Post-loop scalar tendencies keep a uniform
# mass fraction uniform" of `post_loop_scalar_tendencies.jl`.
