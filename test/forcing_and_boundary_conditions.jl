include(joinpath(@__DIR__, "setup.jl"))

using Adapt: adapt
using Breeze
using Breeze.AtmosphereModels: thermodynamic_density, thermodynamic_density_name, base_pressure, standard_pressure,
                                 total_density, continuity_density, closure_scalar_index,
                                 field_vertical_boundary_flux_storage, vertical_boundary_flux_storage,
                                 deferred_vertical_boundary_fluxes, vertical_flux_bc_target, compute_vertical_flux_bc!,
                                 apply_deferred_vertical_boundary_fluxes!, implicit_step_scheme,
                                 deferred_boundary_damping_diagonal, VerticalBoundaryFluxTendency
using Breeze.BoundaryConditions: BulkDrag, BulkSensibleHeatFlux, BulkVaporFlux, EnergyFluxBoundaryCondition,
                                 FilteredSurfaceVelocities, wall_air_pressure, wall_thermodynamic_value,
                                 wall_specific_humidity, surface_layer_state
using Breeze.CompressibleEquations: TerrainCompressibleModel, AcousticSubstepper, implicit_steps_in_place!,
                                    implicit_step_scratch
using Breeze.Microphysics: DCMIP2016KesslerMicrophysics
using Breeze.Thermodynamics: potential_temperature_from_temperature, temperature_from_potential_temperature,
                             dry_air_gas_constant, vapor_gas_constant, saturation_vapor_pressure,
                             TetensFormula, LiquidIcePotentialTemperatureState, exner_function
using Breeze.TimeSteppers: AcousticRungeKutta3, acoustic_rk3_substep!, implicit_substep!
using CloudMicrophysics: CloudMicrophysics
using GPUArraysCore: @allowscalar
using Oceananigans: Oceananigans, prognostic_fields, fields, TendencyCallsite
using Oceananigans.BoundaryConditions: BoundaryCondition, Bottom, Top, Flux, fill_halo_regions!
using Oceananigans.Fields: location
using Oceananigans.Grids: XDirection
using Oceananigans.Models: boundary_condition_args
using Oceananigans.Operators: ℑxᶠᵃᵃ, Δzᶜᶜᶠ
using Oceananigans.TimeSteppers: compute_flux_bc_tendencies!, maybe_prepare_first_time_step!, update_state!
using Oceananigans.TurbulenceClosures: VerticalScalarDiffusivity, VerticallyImplicitTimeDiscretization, ExplicitTimeDiscretization
using Oceananigans.Utils: @apply_regionally
using Test

BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
using .BreezeCloudMicrophysicsExt: OneMomentCloudMicrophysics, TwoMomentCloudMicrophysics

# Most grids below have 4 × 4 × 4 cells, even where fewer would do: the size is part of the type of the fields, so
# every other size compiles what the models share again.

function setup_forcing_model(grid, forcing)
    model = AtmosphereModel(grid; tracers=:ρc, forcing)
    θ₀ = model.dynamics.reference_state.potential_temperature
    set!(model; θ=θ₀)
    return model
end

increment_tolerance(::Type{Float32}) = 1f-5
increment_tolerance(::Type{Float64}) = 1e-10

@testset "AtmosphereModel forcing increments prognostic fields [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100))

    # Test a representative subset of forcing types (reduced from 4 to 2)
    forcings = [
        Returns(one(FT)),
        Forcing(Returns(one(FT)), field_dependencies=(:ρs, :ρqᵛ, :ρu), discrete_form=true),
    ]

    Δt = convert(FT, 1e-6)

    @testset "Forcing increments prognostic fields ($FT, $(typeof(forcing)))" for forcing in forcings
        # One model forces all three: uniform momentum forcing is divergence-free on this
        # horizontally periodic grid, and static energy does not include kinetic energy, so the
        # forcings do not interfere.
        model = setup_forcing_model(grid, (; ρu=forcing, ρv=forcing, ρE=forcing))
        ρs_before = deepcopy(static_energy_density(model))
        time_step!(model, Δt)
        @test maximum(model.momentum.ρu) ≈ Δt
        @test maximum(model.momentum.ρv) ≈ Δt
        @test maximum(static_energy_density(model)) ≈ maximum(ρs_before) + Δt
    end

    @testset "Forcing on non-existing field errors" begin
        # `:u` is the specific alias of `:ρu`, so it's a valid key. Use a name that is
        # neither a prognostic ρ-name nor a known specific alias.
        bad = (; bogus=forcings[1])
        @test_throws ArgumentError AtmosphereModel(grid; forcing=bad)
    end
end

#####
##### The energy key `ρE` and validation of `boundary_conditions` / `forcing` names
#####

@testset "Unrecognized boundary condition names error [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100))
    bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(100)))

    # A key that names no field used to be merged in and then never looked up, silently
    # replacing the requested flux with a default no-flux condition (issue #956).
    @test_throws ArgumentError AtmosphereModel(grid; boundary_conditions=(; ρe=bcs))
    @test_throws ArgumentError AtmosphereModel(grid; boundary_conditions=(; bogus=bcs))

    # `T` and `qᵛ` are model fields, but not ones that carry boundary conditions
    @test_throws ArgumentError AtmosphereModel(grid; boundary_conditions=(; T=bcs))

    # `ρs` names static energy, so it is a key only when static energy is prognostic
    @test_throws ArgumentError AtmosphereModel(grid; boundary_conditions=(; ρs=bcs))
    static_energy_model = AtmosphereModel(grid; formulation=:StaticEnergy,
                                                boundary_conditions=(; ρs=bcs))
    @test static_energy_model.formulation.energy_density.boundary_conditions.bottom.condition == FT(100)

    # The moisture prognostic of `SaturationAdjustment` is `ρqᵉ`, not `ρqᵛ`
    microphysics = SaturationAdjustment()
    @test_throws ArgumentError AtmosphereModel(grid; microphysics, boundary_conditions=(; ρqᵛ=bcs))
    equilibrium_model = AtmosphereModel(grid; microphysics, boundary_conditions=(; ρqᵉ=bcs))
    @test equilibrium_model.moisture_density.boundary_conditions.bottom.condition == FT(100)
end

@testset "Water boundary conditions under ρqᵗ reach the moisture variable [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100))
    bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(100)))

    # `ρqᵗ` names the water input, so the same key works whatever the scheme calls its
    # prognostic moisture: `ρqᵛ` without microphysics, `ρqᵉ` under saturation adjustment.
    for microphysics in (nothing, SaturationAdjustment())
        model = AtmosphereModel(grid; microphysics, boundary_conditions=(; ρqᵗ=bcs))
        @test model.moisture_density.boundary_conditions.bottom.condition == FT(100)

        # `ρqᵗ` names an interface, not a field: it must not survive into the model
        @test !(:ρqᵗ ∈ keys(model.timestepper.Gⁿ))
    end

    # Water enters the prognostic moisture unconverted, so a `ρqᵗ` boundary condition and one
    # supplied under the scheme's own name give the same thing
    ρqᵛ_model = AtmosphereModel(grid; boundary_conditions=(; ρqᵛ=bcs))
    ρqᵗ_model = AtmosphereModel(grid; boundary_conditions=(; ρqᵗ=bcs))
    @test ρqᵗ_model.moisture_density.boundary_conditions.bottom.condition ==
          ρqᵛ_model.moisture_density.boundary_conditions.bottom.condition

    # Supplying both would sum them into one flux
    @test_throws ArgumentError AtmosphereModel(grid; boundary_conditions=(; ρqᵗ=bcs, ρqᵛ=bcs))
    @test_throws ArgumentError AtmosphereModel(grid; microphysics=SaturationAdjustment(),
                                                     boundary_conditions=(; ρqᵗ=bcs, ρqᵉ=bcs))
end

@testset "Microphysical boundary conditions reach the prognostic fields [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100))
    J = FT(1e-4)

    # The function-valued condition is evaluated whenever the microphysical halos are filled
    ρqʳ_bcs = FieldBoundaryConditions(bottom = FluxBoundaryCondition(J),
                                      top = ValueBoundaryCondition(Returns(zero(FT))))

    for microphysics in (OneMomentCloudMicrophysics(), TwoMomentCloudMicrophysics(),
                         PredictedParticlePropertiesMicrophysics())
        model = AtmosphereModel(grid; microphysics, boundary_conditions=(; ρqʳ=ρqʳ_bcs))
        set!(model; θ=model.dynamics.reference_state.potential_temperature)

        fill!(parent(model.timestepper.Gⁿ.ρqʳ), 0)
        compute_flux_bc_tendencies!(model)
        @test all(Array(interior(model.timestepper.Gⁿ.ρqʳ, :, :, 1)) .≈ J / FT(25))
    end
end

# Boundary conditions must capture P3's lookup tables on the model architecture (issue #1051)
@testset "Surface boundary conditions capture the model's microphysics [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100))
    coefficient = PolynomialCoefficient()
    Tˢ = FT(290)

    ρE_bcs  = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(100)))
    ρu_bcs  = FieldBoundaryConditions(bottom=BulkDrag(; coefficient, surface_temperature=Tˢ))
    ρqᵗ_bcs = FieldBoundaryConditions(bottom=BulkVaporFlux(; coefficient, surface_temperature=Tˢ))
    boundary_conditions = (; ρE=ρE_bcs, ρu=ρu_bcs, ρqᵗ=ρqᵗ_bcs)

    model = AtmosphereModel(grid; microphysics=PredictedParticlePropertiesMicrophysics(), boundary_conditions)

    energy_flux = thermodynamic_density(model.formulation).boundary_conditions.bottom.condition
    drag = model.momentum.ρu.boundary_conditions.bottom.condition
    vapor_flux = model.moisture_density.boundary_conditions.bottom.condition

    @test energy_flux.microphysics === model.microphysics
    @test drag.coefficient.virtual_potential_temperature.microphysics === model.microphysics
    @test vapor_flux.coefficient.virtual_potential_temperature.microphysics === model.microphysics

    set!(model; θ=model.dynamics.reference_state.potential_temperature, u=FT(5), qᵗ=FT(0.01))
    time_step!(model, 1e-6)
    @test model.clock.iteration == 1
end

@testset "Water forcing under ρqᵗ reaches the moisture variable [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100))

    F = FT(1e-4)  # water tendency, kg / m³ / s
    Δt = FT(1e-3)

    for microphysics in (nothing, SaturationAdjustment())
        moisture_name = moisture_prognostic_name(microphysics)
        model = AtmosphereModel(grid; microphysics, forcing=(; ρqᵗ=Returns(F)))

        # The interface key is re-keyed onto the prognostic moisture, and does not linger
        @test moisture_name ∈ keys(model.forcing)
        @test !(:ρqᵗ ∈ keys(model.forcing))

        θ₀ = model.dynamics.reference_state.potential_temperature
        set!(model; θ=θ₀, qᵗ=FT(0.01))
        ρq = model.moisture_density
        ρq_before = @allowscalar ρq[2, 2, 2]
        time_step!(model, Δt)

        # A water source enters unconverted: Δρqᵛᵉ = F Δt
        @test @allowscalar(ρq[2, 2, 2]) ≈ ρq_before + F * Δt
    end

    # The specific alias `qᵗ` picks up the reference density, as `E` does for energy
    model = AtmosphereModel(grid; forcing=(; qᵗ=Returns(F)))
    θ₀ = model.dynamics.reference_state.potential_temperature
    set!(model; θ=θ₀, qᵗ=FT(0.01))
    ρᵣ = @allowscalar model.dynamics.reference_state.density[2, 2, 2]
    ρq = model.moisture_density
    ρq_before = @allowscalar ρq[2, 2, 2]
    time_step!(model, Δt)
    @test @allowscalar(ρq[2, 2, 2]) ≈ ρq_before + ρᵣ * F * Δt

    # The interface key and the prognostic's own name at one weighting are one source
    @test_throws ArgumentError AtmosphereModel(grid; forcing=(; ρqᵗ=Returns(F), ρqᵛ=Returns(F)))
    @test_throws ArgumentError AtmosphereModel(grid; forcing=(; qᵗ=Returns(F), qᵛ=Returns(F)))

    # At different weightings they are two sources: Δρqᵛ = (1 + ρᵣ) F Δt
    mixed = AtmosphereModel(grid; forcing=(; ρqᵗ=Returns(F), qᵛ=Returns(F)))
    set!(mixed; θ=mixed.dynamics.reference_state.potential_temperature, qᵗ=FT(0.01))
    ρᵣ_mixed = @allowscalar mixed.dynamics.reference_state.density[2, 2, 2]
    ρq_mixed = mixed.moisture_density
    ρq_mixed_before = @allowscalar ρq_mixed[2, 2, 2]
    time_step!(mixed, Δt)
    @test @allowscalar(ρq_mixed[2, 2, 2]) ≈ ρq_mixed_before + (1 + ρᵣ_mixed) * F * Δt

    @test AtmosphereModel(grid; forcing=(; qᵗ=Returns(F), ρqᵛ=Returns(F))) isa AtmosphereModel

    # The same combination under the scheme's own names, which a nested child produces when a
    # density-weighted relaxation merges with a caller's specific forcing
    @test AtmosphereModel(grid; microphysics=SaturationAdjustment(),
                                forcing=(; ρqᵉ=Returns(F), qᵉ=Returns(F))) isa AtmosphereModel
end

@testset "Energy forcing under ρE reaches the thermodynamic variable [$(FT)]" for FT in test_float_types()
    using Breeze.Thermodynamics: mixture_heat_capacity, MoistureMassFractions
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100))

    F = FT(1)     # energy tendency, W/m³
    Δt = FT(1e-3)

    # Static energy *is* an energy per unit mass, so `ρE` increments `ρs` one-for-one
    model = AtmosphereModel(grid; formulation=:StaticEnergy, forcing=(; ρE=Returns(F)))
    θ₀ = model.dynamics.reference_state.potential_temperature
    set!(model; θ=θ₀, qᵗ=FT(0.01))
    ρs = static_energy_density(model)
    ρs_before = @allowscalar ρs[2, 2, 2]
    time_step!(model, Δt)
    @test @allowscalar(ρs[2, 2, 2]) ≈ ρs_before + F * Δt

    # For `ρθ` the same forcing enters as F / (cᵖᵐ Π). Read the tendency rather than differencing
    # the state: the increment is a thirty-second of one ULP of ρθ in Float32, so a finite
    # difference of it is exactly zero there. At rest with no closure or radiation every other term
    # in the tendency is zero, so what is left is the conversion. Unsaturated here, so Π = T / θ.
    model = AtmosphereModel(grid; forcing=(; ρE=Returns(F)))
    θᵣ = model.dynamics.reference_state.potential_temperature
    set!(model; θ=θᵣ, qᵗ=FT(0.01))
    cᵖᵐ = mixture_heat_capacity(MoistureMassFractions(FT(0.01)), model.thermodynamic_constants)
    Π = @allowscalar(model.temperature[2, 2, 2]) / θᵣ

    update_state!(model)
    @test @allowscalar(model.timestepper.Gⁿ.ρθ[2, 2, 2]) ≈ F / (cᵖᵐ * Π)

    # `E` is the specific alias: Breeze applies the ρ factor at kernel time
    model = AtmosphereModel(grid; formulation=:StaticEnergy, forcing=(; E=Returns(F)))
    set!(model; θ=θ₀, qᵗ=FT(0.01))
    ρᵣ = @allowscalar model.dynamics.reference_state.density[2, 2, 2]
    ρs = static_energy_density(model)
    ρs_before = @allowscalar ρs[2, 2, 2]
    time_step!(model, Δt)
    @test @allowscalar(ρs[2, 2, 2]) ≈ ρs_before + ρᵣ * F * Δt

    # `ρs`/`s` are forcing keys only when static energy is prognostic
    @test_throws ArgumentError AtmosphereModel(grid; forcing=(; ρs=Returns(F)))
    @test_throws ArgumentError AtmosphereModel(grid; forcing=(; s=Returns(F)))

    # Under `:StaticEnergy` the energy key and the thermodynamic density are the same quantity in
    # the same units, so the two names at one weighting are a single source supplied twice
    for forcing in ((; ρs=Returns(F), ρE=Returns(F)), (; s=Returns(F), E=Returns(F)))
        @test_throws ArgumentError AtmosphereModel(grid; formulation=:StaticEnergy, forcing)
    end

    # At different weightings they are two sources, which no single key can express
    mixed = AtmosphereModel(grid; formulation=:StaticEnergy, forcing=(; ρs=Returns(F), E=Returns(F)))
    set!(mixed; θ=mixed.dynamics.reference_state.potential_temperature, qᵗ=FT(0.01))
    ρᵣ_mixed = @allowscalar mixed.dynamics.reference_state.density[2, 2, 2]
    ρs_mixed = static_energy_density(mixed)
    ρs_mixed_before = @allowscalar ρs_mixed[2, 2, 2]
    time_step!(mixed, Δt)
    @test @allowscalar(ρs_mixed[2, 2, 2]) ≈ ρs_mixed_before + (1 + ρᵣ_mixed) * F * Δt

    @test AtmosphereModel(grid; formulation=:StaticEnergy,
                                forcing=(; s=Returns(F), ρE=Returns(F))) isa AtmosphereModel

    # A density-keyed and specific-keyed forcing of the same input still combine
    both = AtmosphereModel(grid; formulation=:StaticEnergy, forcing=(; ρE=Returns(F), E=Returns(F)))
    θ₀ = both.dynamics.reference_state.potential_temperature
    set!(both; θ=θ₀, qᵗ=FT(0.01))
    ρᵣ = @allowscalar both.dynamics.reference_state.density[2, 2, 2]
    ρs = static_energy_density(both)
    ρs_before = @allowscalar ρs[2, 2, 2]
    time_step!(both, Δt)
    @test @allowscalar(ρs[2, 2, 2]) ≈ ρs_before + (1 + ρᵣ) * F * Δt

    # For `ρθ` the two are different quantities, so both may be supplied
    @test AtmosphereModel(grid; forcing=(; ρθ=Returns(F), ρE=Returns(F))) isa AtmosphereModel
end

@testset "Forcing field_dependencies resolve consistently at materialize and runtime [$FT]" for FT in test_float_types()
    # ContinuousForcing resolves `field_dependencies` to positional indices into the
    # materialize-time `model_fields`, then dereferences those positions against the
    # runtime `fields(model)` tuple. The two orderings must agree, or a forcing reads
    # the wrong field. This test catches the order drift via a forcing that returns
    # its `:u` dependency: under a misaligned ordering Gρθ would equal `θ` instead.
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100))

    @inline u_dep(x, y, z, t, u) = u
    u_forcing = Forcing(u_dep, field_dependencies=(:u,))
    model = AtmosphereModel(grid; forcing=(; ρθ=u_forcing))

    θ₀ = model.dynamics.reference_state.potential_temperature
    u_value = 13
    set!(model; θ=θ₀, u=u_value)
    update_state!(model)

    Gρθ = interior(model.timestepper.Gⁿ.ρθ) |> Array
    @test all(isapprox.(Gρθ, u_value))
end

#####
##### Bulk boundary condition tests
#####

@testset "Boundary-condition field dependencies align with model fields [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch;
                           size = (8, 8, 8), halo = (5, 5, 5),
                           x = (0, 1), y = (0, 1), z = (0, 1),
                           topology = (Periodic, Periodic, Bounded))

    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps = 2,
                                                                    damping = NoDivergenceDamping());
                                    reference_potential_temperature = FT(300),
                                    base_pressure = FT(1e5),
                                    standard_pressure = FT(1e5))

    @inline first_dependency(x, y, t, a, b, p) = a
    @inline second_dependency(x, y, t, a, b, p) = b

    # One model reads the second dependency in the bottom flux of ρu and the first in that of ρv:
    # each reads the other field, so a lookup that returned the condition's own field, or a
    # misaligned one, shows in either tendency.
    function bottom_flux_tendencies(dependencies)
        flux(condition) = FieldBoundaryConditions(bottom = FluxBoundaryCondition(condition,
                                                                                 field_dependencies = dependencies,
                                                                                 parameters = (;)))
        boundary_conditions = (; ρu = flux(second_dependency), ρv = flux(first_dependency))
        model = AtmosphereModel(grid; dynamics, boundary_conditions)

        set!(model, ρ = (x, y, z) -> FT(1),
                    θ = (x, y, z) -> FT(300),
                    u = (x, y, z) -> FT(-8.75),
                    v = (x, y, z) -> FT(0))
        update_state!(model; compute_tendencies = false)
        fill!(parent(model.timestepper.Gⁿ.ρu), 0)
        fill!(parent(model.timestepper.Gⁿ.ρv), 0)
        compute_flux_bc_tendencies!(model)
        return (Array(interior(model.timestepper.Gⁿ.ρu, :, :, 1)),
                Array(interior(model.timestepper.Gⁿ.ρv, :, :, 1)))
    end

    Δz = FT(1 / 8)
    for dependencies in ((:u, :v), (:ρu, :ρv))
        Gρu, Gρv = bottom_flux_tendencies(dependencies)
        @test all(Gρu .== 0)
        @test all(Gρv .≈ FT(-8.75) / Δz)
    end
end

# The same positional lookup, under `AnelasticDynamics`, whose pressure and density are
# dimension-reduced reference profiles rather than the compressible case's three-dimensional
# prognostics. `Adapt.adapt` unwraps a three-dimensional `Field` to its data array but keeps a
# reduced one wrapped, so admitting either to `fields(model)` would leave a `Field` among the
# device-side arrays, and the GPU compiler then rejects every kernel that looks one up. Adapting
# with `nothing` reproduces those device-side types on CPU CI as well. The lookup itself is not
# concrete: Oceananigans encodes the array size in its type, so face-located fields in a `Bounded`
# direction differ from centred ones; it is resolved at compile time through `Val` indices.
@testset "Model field tuple stays positionally inferable [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 1), y=(0, 1), z=(0, 1))

    @inline u_dependency(x, y, t, u, p) = u
    ρu_bcs = FieldBoundaryConditions(bottom = FluxBoundaryCondition(u_dependency,
                                                                    field_dependencies = :u,
                                                                    parameters = (;)))
    model = AtmosphereModel(grid; boundary_conditions = (; ρu = ρu_bcs))

    model_fields = adapt(nothing, Oceananigans.fields(model))
    lookup = Base.infer_return_type(getindex, Tuple{typeof(model_fields), Int})
    @test all(T -> T <: AbstractArray && !(T <: Oceananigans.Fields.AbstractField), Base.uniontypes(lookup))

    # The thermodynamic pressure and density surface fluxes read reach them through the second
    # field tuple instead, which is where they have to live for the lookup above to compile.
    surface_fields = surface_layer_state(model)
    @test haskey(surface_fields, :p)
    @test haskey(surface_fields, :ρ)

    set!(model; θ = model.dynamics.reference_state.potential_temperature, u = FT(-8.75))
    update_state!(model; compute_tendencies = false)
    fill!(parent(model.timestepper.Gⁿ.ρu), 0)
    compute_flux_bc_tendencies!(model)

    Δz = FT(1 / 4)
    @test all(Array(interior(model.timestepper.Gⁿ.ρu, :, :, 1)) .≈ FT(-8.75) / Δz)
end

# Under `CompressibleDynamics` the pressure and density are three-dimensional fields, so they join
# `fields(model)` and forcings can read them by name.
@testset "Compressible pressure and density reach forcings [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch;
                           size = (8, 8, 8), halo = (5, 5, 5),
                           x = (0, 1), y = (0, 1), z = (0, 1),
                           topology = (Periodic, Periodic, Bounded))

    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps = 2,
                                                                    damping = NoDivergenceDamping());
                                    reference_potential_temperature = FT(300),
                                    base_pressure = FT(1e5),
                                    standard_pressure = FT(1e5))

    @inline pressure_times_density(i, j, k, grid, clock, fields) = @inbounds fields.p[i, j, k] * fields.ρ[i, j, k]
    forcing = (; ρc = Forcing(pressure_times_density, discrete_form = true))
    model = AtmosphereModel(grid; dynamics, tracers = :ρc, forcing)

    model_fields = Oceananigans.fields(model)
    @test model_fields.p === model.dynamics.pressure
    @test model_fields.ρ === model.dynamics.total_density

    adapted_fields = adapt(nothing, model_fields)
    lookup = Base.infer_return_type(getindex, Tuple{typeof(adapted_fields), Int})
    @test all(T -> T <: AbstractArray && !(T <: Oceananigans.Fields.AbstractField), Base.uniontypes(lookup))

    set!(model, ρ = (x, y, z) -> FT(1), θ = (x, y, z) -> FT(300))
    update_state!(model)

    expected = Array(interior(model.dynamics.pressure)) .* Array(interior(model.dynamics.total_density))
    @test Array(interior(model.timestepper.Gⁿ.ρc)) ≈ expected
end

@testset "Time-dependent Open BC on momentum [$FT]" for FT in test_float_types()
    # Regression test for #717: `compute_velocities!` refilled the density and
    # momentum halos without threading `model.clock`/`fields(model)`, so a
    # time-dependent Open BC on momentum hit a `getbc` signature that could not
    # evaluate the time argument (continuous callables → MethodError;
    # FieldTimeSeries → BoundsError on the `getbc(::AbstractArray, ...)` fallback).
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(8, 8, 4),
                           x=(0, 1000), y=(0, 1000), z=(0, 200),
                           topology=(Bounded, Bounded, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                    reference_potential_temperature=FT(300),
                                    base_pressure=FT(1e5))

    @inline ρu_west(y, z, t, p) = p.ρ * cos(p.ω * t)
    ρu_bcs = FieldBoundaryConditions(
        west = NormalFlowBoundaryCondition(ρu_west; parameters=(; ρ=FT(1.17), ω=FT(0.01))))

    # `set!` triggers `update_state!` → `compute_velocities!` → momentum halo fill.
    # Pre-#717 this threw before any explicit time step.
    model = AtmosphereModel(grid; dynamics, boundary_conditions=(; ρu=ρu_bcs))
    set!(model; θ=FT(300), ρ=FT(1.17))

    # West boundary face (i=1) carries the prescribed value at the current time.
    bc_value(t) = FT(1.17) * cos(FT(0.01) * t)
    @test @allowscalar(model.momentum.ρu[1, 1, 1]) ≈ bc_value(model.clock.time)

    # Stepping re-evaluates the BC at the new time without error.
    time_step!(model, FT(10))
    @test model.clock.iteration == 1
    @test @allowscalar(model.momentum.ρu[1, 1, 1]) ≈ bc_value(model.clock.time)
    @test !any(isnan, parent(model.momentum.ρu))
end

@testset "FieldTimeSeries Open BC on momentum [$FT]" for FT in test_float_types()
    # Regression test for #717, array-backed branch: a `FieldTimeSeries` Open BC
    # on momentum previously hit `getbc(::AbstractArray, i, j, ...)` (→ BoundsError
    # on `condition[i, j]`) during the clock-less momentum halo fill. With the clock
    # threaded through, `getbc` dispatches to the FTS method and interpolates in time.
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(8, 8, 4),
                           x=(0, 1000), y=(0, 1000), z=(0, 200),
                           topology=(Bounded, Bounded, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                    reference_potential_temperature=FT(300),
                                    base_pressure=FT(1e5))

    # 2-D (y, z) boundary slice for a west OBC on ρu (Face, Center, Center).
    # Slice values 1, 2, 3 at times 0, 10, 20 so the boundary value linearly
    # interpolates to 1.5 at t = 5.
    times = FT[0, 10, 20]
    ρu_fts = FieldTimeSeries{Nothing, Center, Center}(grid, times)
    for n in eachindex(times)
        set!(ρu_fts[n], (y, z) -> FT(n))
    end

    ρu_bcs = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(ρu_fts))
    model = AtmosphereModel(grid; dynamics, boundary_conditions=(; ρu=ρu_bcs))
    set!(model; θ=FT(300), ρ=FT(1.17))

    # t = 0: west boundary face equals the first slice.
    @test @allowscalar(model.momentum.ρu[1, 1, 1]) ≈ FT(1)

    # t = 5: halfway between slices 1 and 2 → linear interpolation gives 1.5.
    time_step!(model, FT(5))
    @test model.clock.iteration == 1
    @test @allowscalar(model.momentum.ρu[1, 1, 1]) ≈ FT(1.5)
    @test !any(isnan, parent(model.momentum.ρu))
end

@testset "Time-dependent Value BC on density and ρθ [$FT]" for FT in test_float_types()
    # Regression test: the auxiliary-variable halo fills inside `update_state!`
    # (`compute_auxiliary_dynamics_variables!`, `compute_terrain_temperature_and_pressure!`)
    # refilled the dry density and the formulation prognostics without threading
    # `model.clock`/`fields(model)`, re-evaluating a time-dependent lateral BC with no
    # clock and clobbering the correctly-timed halo `compute_velocities!` had just used.
    # (Those refills were redundant and are gone; this guards against their return.)
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(8, 8, 4),
                           x=(0, 1000), y=(0, 1000), z=(0, 200),
                           topology=(Bounded, Bounded, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                    reference_potential_temperature=FT(300),
                                    base_pressure=FT(1e5))

    ρ₀ = FT(1.2)
    θ₀ = FT(300)
    U  = FT(5)
    parameters = (; ρ₀, θ₀)

    # The prescribed wall density grows linearly in time, so the expected halo value at
    # any clock time is analytic and no reference run is needed.
    @inline ρᵈ_west(y, z, t, p) = p.ρ₀ * (1 + t)
    @inline ρθ_west(y, z, t, p) = p.ρ₀ * (1 + t) * p.θ₀

    boundary_conditions = (ρᵈ = FieldBoundaryConditions(west = ValueBoundaryCondition(ρᵈ_west; parameters)),
                           ρθ = FieldBoundaryConditions(west = ValueBoundaryCondition(ρθ_west; parameters)),
                           ρu = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(ρ₀ * U)))

    model = AtmosphereModel(grid; dynamics, boundary_conditions)

    # Write the dry density directly: `set!(model; ρ=...)` refills the ρᵈ halo without a
    # clock, which a continuous boundary condition cannot be evaluated with.
    set!(model.dynamics.dry_density, ρ₀)
    set!(model; θ=θ₀)

    t★ = FT(3)
    model.clock.time = t★
    update_state!(model)

    ρᵈ = model.dynamics.dry_density
    ρθ = thermodynamic_density(model.formulation)

    # A `Value` BC prescribes the boundary-face value, so the west halo satisfies
    # ℑxᶠᵃᵃ(ρ) = ρ_wall(t) at i = 1 — with t the current clock time, not 0.
    ρᵈ_boundary = @allowscalar ℑxᶠᵃᵃ(1, 1, 1, grid, ρᵈ)
    ρθ_boundary = @allowscalar ℑxᶠᵃᵃ(1, 1, 1, grid, ρθ)
    @test ρᵈ_boundary ≈ ρ₀ * (1 + t★)      # a stale halo would hold ρ₀
    @test ρθ_boundary ≈ ρ₀ * (1 + t★) * θ₀ # a stale halo would hold ρ₀ θ₀

    # `_compute_velocities!` sets u = ρu / ℑxᶠᵃᵃ(ρᵈ) over 1:Nx+1, so the west boundary
    # face satisfies ρu = ℑxᶠᵃᵃ(ρᵈ) u unless the density halo is refilled behind it.
    ρu_boundary = @allowscalar model.momentum.ρu[1, 1, 1]
    u_boundary = @allowscalar model.velocities.u[1, 1, 1]
    @test ρu_boundary ≈ u_boundary * ρᵈ_boundary
end

@testset "Time-dependent Value BC on density and ρθ over terrain [$FT]" for FT in test_float_types()
    # Regression test for the terrain-following twin of the fill above:
    # `compute_terrain_temperature_and_pressure!` refilled the dry density and the
    # formulation prognostics without threading `model.clock`/`fields(model)`.
    Oceananigans.defaults.FloatType = FT
    Lx = Ly = FT(1000)
    Lz = FT(200)
    Nz = 4
    z_faces = TerrainFollowingVerticalDiscretization(collect(range(0, Lz, length=Nz+1));
                                                     formulation = LinearDecay())
    grid = RectilinearGrid(default_arch; size=(8, 8, Nz),
                           x=(0, Lx), y=(0, Ly), z=z_faces,
                           topology=(Bounded, Bounded, Bounded))
    materialize_terrain!(grid, (x, y) -> 20 * sin(2π * x / Lx) * sin(2π * y / Ly))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                    reference_potential_temperature=FT(300),
                                    base_pressure=FT(1e5))

    ρ₀ = FT(1.2)
    θ₀ = FT(300)
    U  = FT(5)
    parameters = (; ρ₀, θ₀)

    @inline ρᵈ_west_terrain(y, z, t, p) = p.ρ₀ * (1 + t)
    @inline ρθ_west_terrain(y, z, t, p) = p.ρ₀ * (1 + t) * p.θ₀

    boundary_conditions = (ρᵈ = FieldBoundaryConditions(west = ValueBoundaryCondition(ρᵈ_west_terrain; parameters)),
                           ρθ = FieldBoundaryConditions(west = ValueBoundaryCondition(ρθ_west_terrain; parameters)),
                           ρu = FieldBoundaryConditions(west = NormalFlowBoundaryCondition(ρ₀ * U)))

    model = AtmosphereModel(grid; dynamics, boundary_conditions)

    # The terrain fill is only reached through `compute_terrain_temperature_and_pressure!`.
    @test model isa TerrainCompressibleModel

    # Write the dry density directly: `set!(model; ρ=...)` still refills the ρᵈ halo without
    # a clock inside the density reconciliation (`reconcile_densities!`).
    set!(model.dynamics.dry_density, ρ₀)
    set!(model; θ=θ₀)

    t★ = FT(3)
    model.clock.time = t★
    update_state!(model)

    ρᵈ = model.dynamics.dry_density
    ρθ = thermodynamic_density(model.formulation)

    @test @allowscalar(ℑxᶠᵃᵃ(1, 1, 1, grid, ρᵈ)) ≈ ρ₀ * (1 + t★)      # a stale halo would hold ρ₀
    @test @allowscalar(ℑxᶠᵃᵃ(1, 1, 1, grid, ρθ)) ≈ ρ₀ * (1 + t★) * θ₀ # a stale halo would hold ρ₀ θ₀
end

@inline clock_and_field_wall_value(i, j, grid, clock, fields) = clock.time + fields.u[i, j, 1]

@testset "Discrete Value BC reading the clock and model fields on ρᵈ and ρθ (terrain=$terrain) [$FT]" for FT in test_float_types(),
                                                                                                        terrain in (false, true)
    # Regression test: a discrete-form condition is called as f(i, j, grid, clock, fields).
    # `update_state!` used to refill ρᵈ and ρθ in `compute_auxiliary_dynamics_variables!`
    # (flat and terrain) without the clock and fields, so such a condition threw a MethodError.
    # Every halo fill of ρᵈ and ρθ in `update_state!` must thread them.
    Oceananigans.defaults.FloatType = FT
    z = terrain ? TerrainFollowingVerticalDiscretization(collect(FT, 0:100:400); formulation=LinearDecay()) : (0, 400)
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 400), y=(0, 400), z)
    terrain && materialize_terrain!(grid, (x, y) -> 0)

    # Both fields carry the condition in one model; each halo is checked on its own below
    wall = ValueBoundaryCondition(clock_and_field_wall_value; discrete_form=true)
    boundary_conditions = (ρᵈ = FieldBoundaryConditions(bottom=wall),
                           ρθ = FieldBoundaryConditions(bottom=wall))
    model = AtmosphereModel(grid; boundary_conditions, advection=Centered(),
                            dynamics=CompressibleDynamics(; reference_state=nothing))

    model.clock.time = 5
    fill!(parent(model.velocities.u), 2)
    fill!(parent(model.dynamics.dry_density), 1)
    fill!(parent(model.dynamics.total_density), 1)
    fill!(parent(thermodynamic_density(model.formulation)), 300)

    checked_fields = (ρᵈ = model.dynamics.dry_density, ρθ = thermodynamic_density(model.formulation))
    for field in checked_fields
        @allowscalar field[1, 1, 0] = -900 # sentinel
    end
    update_state!(model; compute_tendencies=false)

    # A `Value` condition sets the boundary-face value, so the halo is 2 f - interior. The
    # prognostic halos are filled before the velocities are diagnosed, so `fields.u` is still 2.
    @testset "$name" for (name, field) in pairs(checked_fields)
        expected = 2 * (5 + 2) - @allowscalar(field[1, 1, 1])
        @test @allowscalar(field[1, 1, 0]) ≈ expected
    end
end

@testset "Time-dependent Value BC on a microphysical prognostic [$FT]" for FT in test_float_types()
    # Regression test: `compute_auxiliary_thermodynamic_variables!` refilled the
    # microphysical fields without threading `model.clock`/`fields(model)`, so a
    # time-dependent BC on a prognostic moment could not be evaluated at all.
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(8, 8, 4),
                           x=(0, 1000), y=(0, 1000), z=(0, 200),
                           topology=(Bounded, Bounded, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                    reference_potential_temperature=FT(300),
                                    base_pressure=FT(1e5))

    # DCMIP2016 Kessler is the scheme whose prognostic moments (ρqᶜˡ, ρqʳ) carry user
    # boundary conditions; it requires Tetens saturation vapor pressure.
    constants = ThermodynamicConstants(FT; saturation_vapor_pressure = TetensFormula(FT))
    microphysics = DCMIP2016KesslerMicrophysics(FT)

    ρqʳ₀ = FT(1e-3)
    @inline ρqʳ_west(y, z, t, p) = p.ρqʳ₀ * (1 + t)
    boundary_conditions = (; ρqʳ = FieldBoundaryConditions(west = ValueBoundaryCondition(ρqʳ_west; parameters=(; ρqʳ₀))))

    model = AtmosphereModel(grid; dynamics, microphysics, boundary_conditions,
                            thermodynamic_constants = constants)
    set!(model; ρ=FT(1.2), θ=FT(300))

    t★ = FT(3)
    model.clock.time = t★
    update_state!(model)

    ρqʳ = model.microphysical_fields.ρqʳ
    @test @allowscalar(ℑxᶠᵃᵃ(1, 1, 1, grid, ρqʳ)) ≈ ρqʳ₀ * (1 + t★) # a stale halo would hold ρqʳ₀
end

@testset "Bulk boundary conditions [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100))
    Cᴰ = 1e-3
    gustiness = 0.1
    Tˢ = 290

    # The bulk conditions are applied in a model in "Combined bulk boundary conditions" below.
    @testset "BulkDrag construction [$FT]" begin
        drag = BulkDrag()
        @test drag isa BoundaryCondition

        drag = BulkDrag(coefficient=2e-3, gustiness=0.5)
        @test drag isa BoundaryCondition

        # Test that BulkDrag on a scalar field throws an error
        ρθ_bcs = FieldBoundaryConditions(bottom=BulkDrag(coefficient=Cᴰ))
        @test_throws ArgumentError AtmosphereModel(grid; boundary_conditions=(ρθ=ρθ_bcs,))

        # CompressibleDynamics has no default surface temperature for BulkDrag;
        # constructing a model without an explicit surface_temperature must error.
        compressible_dyn = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps=2);
                                                reference_potential_temperature = FT(300),
                                                base_pressure = FT(1e5),
                                                standard_pressure = FT(1e5))
        ρu_bcs_no_Tˢ = FieldBoundaryConditions(bottom=BulkDrag(coefficient=Cᴰ, gustiness=gustiness))
        @test_throws ArgumentError AtmosphereModel(grid; dynamics=compressible_dyn,
                                                         boundary_conditions=(; ρu=ρu_bcs_no_Tˢ))
    end

    @testset "BulkSensibleHeatFlux construction [$FT]" begin
        bc = BulkSensibleHeatFlux(surface_temperature=Tˢ, coefficient=Cᴰ, gustiness=gustiness)
        @test bc isa BoundaryCondition
    end

    @testset "BulkSensibleHeatFlux uses surface-equivalent θ [$FT]" begin
        using Oceananigans.Models: BoundaryConditionOperation

        bc = BulkSensibleHeatFlux(surface_temperature=FT(Tˢ), coefficient=FT(Cᴰ), gustiness=FT(gustiness))
        ρθ_bcs = FieldBoundaryConditions(bottom=bc)
        model = AtmosphereModel(grid; boundary_conditions=(; ρθ=ρθ_bcs))

        constants = model.thermodynamic_constants
        pˢᵗ = standard_pressure(model.dynamics)
        set!(model; θ=model.dynamics.reference_state.potential_temperature, u=FT(5))
        model_fields = surface_layer_state(model)
        pˢ = @allowscalar wall_air_pressure(1, 1, 1, grid, Bottom(), nothing, model_fields, constants)
        θ_surface = potential_temperature_from_temperature(FT(Tˢ), pˢ, pˢᵗ, constants)

        @test pˢ != pˢᵗ
        @test abs(θ_surface - FT(Tˢ)) > increment_tolerance(FT)

        set!(model; θ=θ_surface)

        ρθ = thermodynamic_density(model.formulation)
        Jᶿ_op = BoundaryConditionOperation(ρθ, :bottom, model)
        Jᶿ_field = Field(Jᶿ_op)
        compute!(Jᶿ_field)

        @test all(abs.(interior(Jᶿ_field)) .<= increment_tolerance(FT))
    end

    @testset "BulkSensibleHeatFlux uses surface-equivalent filtered θ [$FT]" begin
        using Oceananigans.Models: BoundaryConditionOperation

        fv = FilteredSurfaceVelocities(grid; filter_timescale=FT(3600))
        bc = BulkSensibleHeatFlux(surface_temperature = FT(Tˢ),
                                  coefficient = FT(Cᴰ),
                                  gustiness = FT(gustiness),
                                  filtered_velocities = fv)
        ρθ_bcs = FieldBoundaryConditions(bottom=bc)
        model = AtmosphereModel(grid; boundary_conditions=(; ρθ=ρθ_bcs))

        constants = model.thermodynamic_constants
        pˢᵗ = standard_pressure(model.dynamics)
        set!(model; θ=model.dynamics.reference_state.potential_temperature, u=FT(5))
        model_fields = surface_layer_state(model)
        pˢ = @allowscalar wall_air_pressure(1, 1, 1, grid, Bottom(), nothing, model_fields, constants)
        θ_surface = potential_temperature_from_temperature(FT(Tˢ), pˢ, pˢᵗ, constants)

        set!(model; θ=θ_surface)
        Oceananigans.initialize!(model)

        ρθ = thermodynamic_density(model.formulation)
        bc_condition = Oceananigans.boundary_conditions(ρθ).bottom.condition
        @test bc_condition.filtered_scalar !== nothing

        Jᶿ_op = BoundaryConditionOperation(ρθ, :bottom, model)
        Jᶿ_field = Field(Jᶿ_op)
        compute!(Jᶿ_field)

        @test all(abs.(interior(Jᶿ_field)) .<= increment_tolerance(FT))
    end

    @testset "BulkDrag uses ρˢ, filtered u and θᵥ [$FT]" begin
        using Oceananigans.Models: BoundaryConditionOperation
        using Breeze.Thermodynamics: surface_density

        fv = FilteredSurfaceVelocities(grid; filter_timescale=FT(3600))

        drag = BulkDrag(coefficient = FT(Cᴰ),
                        gustiness = FT(gustiness),
                        surface_temperature = FT(Tˢ),
                        filtered_velocities = fv)
        ρu_bcs = FieldBoundaryConditions(bottom = drag)
        model = AtmosphereModel(grid; boundary_conditions=(; ρu=ρu_bcs))

        U = FT(5)
        set!(model; θ=model.dynamics.reference_state.potential_temperature, u=U)
        Oceananigans.initialize!(model)

        # Shared FilteredSurfaceVelocities should now expose a θᵥ field
        bc_condition = Oceananigans.boundary_conditions(model.momentum.ρu).bottom.condition
        @test bc_condition.filtered_velocities === fv
        @test !hasproperty(bc_condition, :base_pressure)

        Jᵘ_op = BoundaryConditionOperation(model.momentum.ρu, :bottom, model)
        Jᵘ_field = Field(Jᵘ_op)
        compute!(Jᵘ_field)

        constants = model.thermodynamic_constants
        model_fields = surface_layer_state(model)
        pˢ = @allowscalar wall_air_pressure(1, 1, 1, grid, Bottom(), XDirection(), model_fields, constants)
        ρˢ = surface_density(pˢ, FT(Tˢ), constants)
        Ũ = sqrt(U^2 + FT(gustiness)^2)
        Jᵘ_expected = - ρˢ * FT(Cᴰ) * Ũ * U

        @test all(abs.(Array(interior(Jᵘ_field)) .- Jᵘ_expected) .<= increment_tolerance(FT))
    end

    @testset "Static-energy surface state includes local geopotential [$FT]" begin
        using Oceananigans.Models: BoundaryConditionOperation

        raised_grid = RectilinearGrid(default_arch; size=(4, 4, 4),
                                      x=(0, 100), y=(0, 100), z=(FT(2000), FT(2400)))
        constants = ThermodynamicConstants(FT)
        reference_state = ReferenceState(raised_grid, constants; potential_temperature=FT(300))
        dynamics = AnelasticDynamics(reference_state)
        Tˢ = Breeze.AtmosphereModels.default_drag_surface_temperature(dynamics,
                                                                      raised_grid,
                                                                      constants)
        bc = BulkSensibleHeatFlux(surface_temperature=Tˢ, coefficient=FT(Cᴰ), gustiness=FT(1))
        ρE_bcs = FieldBoundaryConditions(bottom=bc)
        model = AtmosphereModel(raised_grid; formulation=:StaticEnergy, dynamics,
                                thermodynamic_constants=constants,
                                boundary_conditions=(; ρE=ρE_bcs))
        set!(model; θ=FT(300), qᵗ=0, u=FT(5))

        ρs = thermodynamic_density(model.formulation)
        Jˢ = Field(BoundaryConditionOperation(ρs, :bottom, model))
        compute!(Jˢ)
        @test all(abs.(Array(interior(Jˢ))) .< FT(0.05))
    end

    @testset "BulkVaporFlux construction [$FT]" begin
        bc = BulkVaporFlux(surface_temperature=Tˢ, coefficient=Cᴰ, gustiness=gustiness)
        @test bc isa BoundaryCondition
    end

    @testset "BulkVaporFlux moisture_availability [$FT]" begin
        using Oceananigans.BoundaryConditions: getbc
        using Oceananigans.TimeSteppers: update_state!

        # The surface humidity is qˢ = β qᵛ⁺ + (1 - β) qᵛ, so the vapor flux over a surface with
        # moisture availability β is β times the flux over a saturated surface
        function surface_vapor_flux(; coefficient=Cᴰ, kw...)
            bc = BulkVaporFlux(; surface_temperature=Tˢ, coefficient, gustiness, kw...)
            model = AtmosphereModel(grid; boundary_conditions=(; ρqᵛ=FieldBoundaryConditions(bottom=bc)))
            set!(model; θ=model.dynamics.reference_state.potential_temperature, u=FT(5), qᵗ=FT(0.005))
            update_state!(model)
            bf = model.moisture_density.boundary_conditions.bottom.condition
            args = Oceananigans.Models.boundary_condition_args(model)
            Jᵛ = @allowscalar getbc(bf, 1, 1, grid, args...)
            return bf, Jᵛ
        end

        bf₁, Jᵛ₁ = surface_vapor_flux()
        bf₀, Jᵛ₀ = surface_vapor_flux(moisture_availability=0)
        bfₕ, Jᵛₕ = surface_vapor_flux(moisture_availability=0.5)

        @test bf₁.moisture_availability == 1
        @test bf₀.moisture_availability == 0
        @test Jᵛ₁ != 0
        @test Jᵛ₀ == 0
        @test Jᵛₕ ≈ Jᵛ₁ / 2

        # A PolynomialCoefficient carries its own surface phase and moisture availability, which
        # the vapor flux inherits so that evaporation and the stability correction agree
        coef = PolynomialCoefficient(surface=PlanarIceSurface(), moisture_availability=0.25)
        bf, Jᵛ = surface_vapor_flux(coefficient=coef)
        @test bf.moisture_availability == FT(0.25)
        @test bf.surface isa PlanarIceSurface
        @test bf.coefficient.moisture_availability == FT(0.25)
        @test Jᵛ != 0

        @test_throws ArgumentError surface_vapor_flux(coefficient=coef, moisture_availability=0.5)
        @test_throws ArgumentError BulkVaporFlux(surface_temperature=Tˢ, coefficient=Cᴰ, moisture_availability=1.5)
    end

    @testset "materialize_surface_field [$FT]" begin
        using Breeze.BoundaryConditions: materialize_surface_field

        # Test Number passthrough
        T_number = FT(300)
        result = materialize_surface_field(T_number, grid)
        @test result === T_number

        # Test Field passthrough
        T_field = Field{Center, Center, Nothing}(grid)
        set!(T_field, FT(295))
        result = materialize_surface_field(T_field, grid)
        @test result === T_field

        # Functions are kept as functions and evaluated at the wall at every call, with the
        # non-Flat wall coordinates followed by the time
        T_func(x, y, t) = FT(290) + FT(5) * sin(2π * x / 100)
        result = materialize_surface_field(T_func, grid)
        @test result === T_func
    end

    @testset "Combined bulk boundary conditions [$FT]" begin
        ρu_bcs = FieldBoundaryConditions(bottom=BulkDrag(coefficient=Cᴰ, gustiness=gustiness))
        ρv_bcs = FieldBoundaryConditions(bottom=BulkDrag(coefficient=Cᴰ, gustiness=gustiness))
        ρE_bcs = FieldBoundaryConditions(bottom=BulkSensibleHeatFlux(surface_temperature=Tˢ,
                                                                     coefficient=Cᴰ, gustiness=gustiness))
        ρqᵛ_bcs = FieldBoundaryConditions(bottom=BulkVaporFlux(surface_temperature=Tˢ,
                                                               coefficient=Cᴰ, gustiness=gustiness))

        # The sensible heat flux is keyed by ρE, which the potential-temperature formulation routes onto ρθ
        boundary_conditions = (; ρu=ρu_bcs, ρv=ρv_bcs, ρE=ρE_bcs, ρqᵛ=ρqᵛ_bcs)
        model = AtmosphereModel(grid; boundary_conditions)

        θ₀ = model.dynamics.reference_state.potential_temperature
        set!(model; θ=θ₀)
        time_step!(model, 1e-6)
        @test true
    end

    @testset "Combined bulk boundary conditions with StaticEnergyFormulation [$FT]" begin
        ρu_bcs = FieldBoundaryConditions(bottom=BulkDrag(coefficient=Cᴰ, gustiness=gustiness))
        ρv_bcs = FieldBoundaryConditions(bottom=BulkDrag(coefficient=Cᴰ, gustiness=gustiness))
        ρs_bcs = FieldBoundaryConditions(bottom=BulkSensibleHeatFlux(surface_temperature=Tˢ,
                                                                     coefficient=Cᴰ, gustiness=gustiness))
        ρqᵛ_bcs = FieldBoundaryConditions(bottom=BulkVaporFlux(surface_temperature=Tˢ,
                                                               coefficient=Cᴰ, gustiness=gustiness))

        boundary_conditions = (; ρu=ρu_bcs, ρv=ρv_bcs, ρs=ρs_bcs, ρqᵛ=ρqᵛ_bcs)
        model = AtmosphereModel(grid; formulation=:StaticEnergy, boundary_conditions)

        θ₀ = model.dynamics.reference_state.potential_temperature
        set!(model; θ=θ₀, qᵗ=FT(0.01))
        time_step!(model, 1e-6)
        @test true
    end

    @testset "PolynomialCoefficient full model build + time step [$FT]" begin
        coef = PolynomialCoefficient()
        # The vapor flux takes the coefficient without a stability correction.
        neutral_coef = PolynomialCoefficient(stability_function=nothing)

        ρu_bcs  = FieldBoundaryConditions(bottom=BulkDrag(coefficient=coef, gustiness=gustiness, surface_temperature=Tˢ))
        ρv_bcs  = FieldBoundaryConditions(bottom=BulkDrag(coefficient=coef, gustiness=gustiness, surface_temperature=Tˢ))
        ρθ_bcs  = FieldBoundaryConditions(bottom=BulkSensibleHeatFlux(coefficient=coef, gustiness=gustiness, surface_temperature=Tˢ))
        ρqᵛ_bcs = FieldBoundaryConditions(bottom=BulkVaporFlux(coefficient=neutral_coef, gustiness=gustiness, surface_temperature=Tˢ))

        boundary_conditions = (; ρu=ρu_bcs, ρv=ρv_bcs, ρθ=ρθ_bcs, ρqᵛ=ρqᵛ_bcs)
        model = AtmosphereModel(grid; boundary_conditions)

        θ₀_ref = model.dynamics.reference_state.potential_temperature
        set!(model; θ=θ₀_ref, u=FT(5), qᵗ=FT(0.01))
        time_step!(model, 1e-6)
        @test true

        # Compressible boundary conditions are materialized before the dynamics. The polynomial
        # coefficient must remain constructible there while deferring its state reads to live fields.
        compressible_model = AtmosphereModel(grid;
                                             dynamics=CompressibleDynamics(),
                                             boundary_conditions=(; ρu=ρu_bcs))
        @test compressible_model.dynamics.reference_state !== nothing

        # The stability diagnostic must read prognostic compressible pressure and density from
        # the boundary-condition field tuple, rather than a construction-time reference profile.
        materialized_bc = Oceananigans.boundary_conditions(compressible_model.momentum.ρu).bottom
        materialized_coef = materialized_bc.condition.coefficient
        θᵥ = materialized_coef.virtual_potential_temperature
        model_fields = surface_layer_state(compressible_model)
        set!(model_fields.T, FT(300))
        set!(model_fields.ρ, FT(1))
        set!(model_fields.qᵛ, FT(0))
        set!(model_fields.p, FT(1e5))
        θᵥ_1000hPa = @allowscalar θᵥ(1, 1, 1, grid, model_fields)
        set!(model_fields.p, FT(8e4))
        θᵥ_800hPa = @allowscalar θᵥ(1, 1, 1, grid, model_fields)
        κᵈ = dry_air_gas_constant(compressible_model.thermodynamic_constants) /
             compressible_model.thermodynamic_constants.dry_air.heat_capacity
        # No pressure or density captured at materialization: both come from the field tuple.
        @test !any(f -> f isa Oceananigans.AbstractField, ntuple(i -> getfield(θᵥ, i), fieldcount(typeof(θᵥ))))
        @test θᵥ_1000hPa ≈ FT(300)
        @test θᵥ_800hPa ≈ FT(300) * FT(0.8)^(-κᵈ)
    end
end

#####
##### Energy flux boundary condition tests (consolidated)
#####

@testset "Energy flux boundary conditions [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    using Breeze.Thermodynamics: mixture_heat_capacity, MoistureMassFractions
    using Oceananigans.Models: BoundaryConditionOperation

    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100))
    θ₀ = FT(290)
    qᵗ₀ = FT(0.01)

    # ρE fluxes become the same `EnergyFluxBoundaryCondition` a caller can put on ρθ directly; each
    # face's conversion is checked in "Energy flux converts at each face's own cell", and a time
    # step through it in "getbc coverage for all boundary faces".

    @testset "Energy to θ flux conversion is correct [$FT]" begin
        𝒬 = FT(1000)

        # Two base pressures discriminate the conversions: 𝒬 / cᵖᵐ is identical for both, while
        # Π is ≈1 at sea level and ≈0.90 at 700 hPa.
        fluxes = FT[]
        for p₀ in (FT(101325), FT(70000))
            constants = ThermodynamicConstants(FT)
            reference_state = ReferenceState(grid, constants; base_pressure=p₀, standard_pressure=FT(1e5))
            ρE_bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(𝒬))
            model = AtmosphereModel(grid; dynamics=AnelasticDynamics(reference_state),
                                    boundary_conditions=(; ρE=ρE_bcs))

            θ₀_ref = model.dynamics.reference_state.potential_temperature
            set!(model; θ=θ₀_ref, qᵗ=qᵗ₀)

            q = MoistureMassFractions(qᵗ₀)
            cᵖᵐ = mixture_heat_capacity(q, model.thermodynamic_constants)

            # Read the condition the model will apply, rather than restating the arithmetic.
            Jᶿ = Field(BoundaryConditionOperation(thermodynamic_density(model.formulation), :bottom, model))
            compute!(Jᶿ)

            time_step!(model, FT(1e-6))

            # Π in the boundary cell, from the same reference pressure the `ρE` forcing divides by.
            pᵣ = @allowscalar dynamics_pressure(model.dynamics)[1, 1, 1]
            𝒰 = LiquidIcePotentialTemperatureState(zero(FT), q, standard_pressure(model.dynamics), pᵣ)
            Π = exner_function(𝒰, model.thermodynamic_constants)

            @test cᵖᵐ > 1000
            @test all(interior(Jᶿ) .≈ 𝒬 / (cᵖᵐ * Π))

            push!(fluxes, @allowscalar interior(Jᶿ)[1, 1, 1])
        end

        # Dividing by cᵖᵐ alone would make these equal; dividing by cᵖᵐ Π separates them by ~1/Π.
        @test fluxes[2] > 1.05 * fluxes[1]
    end

    @testset "Error when specifying both ρθ and ρE boundary conditions [$FT]" begin

        ρθ_bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(100)))
        ρE_bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(200)))

        @test_throws ArgumentError AtmosphereModel(grid; boundary_conditions=(ρθ=ρθ_bcs, ρE=ρE_bcs))

        # On different sides they are two halves of one specification: a lateral Dirichlet value of
        # the prognostic variable together with a surface energy flux
        bounded = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100),
                                  topology=(Bounded, Bounded, Bounded))
        both_sides = AtmosphereModel(bounded; boundary_conditions =
                         (ρθ = FieldBoundaryConditions(west=ValueBoundaryCondition(FT(360))),
                          ρE = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(100)))))
        ρθ_bcs_split = thermodynamic_density(both_sides.formulation).boundary_conditions
        @test ρθ_bcs_split.west.condition == FT(360)
        @test ρθ_bcs_split.bottom.condition.condition == FT(100)

        # A side the caller wrote under both keys is in contention even when one of them is an
        # explicit no-flux, which says something about that side rather than nothing
        @test_throws ArgumentError AtmosphereModel(bounded; boundary_conditions =
            (ρθ = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(7))),
             ρE = FieldBoundaryConditions(west=ValueBoundaryCondition(FT(360)),
                                          bottom=FluxBoundaryCondition(nothing))))
    end

    @testset "static_energy_density returns Field with energy flux BCs [$FT]" begin
        𝒬₀ = FT(500)

        ρE_bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(𝒬₀))
        model = AtmosphereModel(grid; boundary_conditions=(ρE=ρE_bcs,))

        θ₀_ref = model.dynamics.reference_state.potential_temperature
        set!(model; θ=θ₀_ref, qᵗ=qᵗ₀)

        ρs = static_energy_density(model)
        𝒬_op = BoundaryConditionOperation(ρs, :bottom, model)
        𝒬_field = Field(𝒬_op)
        compute!(𝒬_field)
        @test all(interior(𝒬_field) .≈ 𝒬₀)
        end
    end

#####
##### Lateral boundary condition tests (consolidated - test one representative case per boundary)
#####

@testset "Lateral energy flux boundary conditions [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    using Breeze.BoundaryConditions: EnergyFluxBoundaryCondition
    using Oceananigans.Models: BoundaryConditionOperation

        grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100),
                               topology=(Bounded, Bounded, Bounded))

    𝒬 = FT(100)
        θ₀ = FT(290)
        qᵗ₀ = FT(0.01)

    @testset "static_energy_density works for lateral EnergyFluxBC [$FT]" begin
        𝒬_west = 200
        ρE_bcs = FieldBoundaryConditions(west=FluxBoundaryCondition(𝒬_west))
        model = AtmosphereModel(grid; boundary_conditions=(ρE=ρE_bcs,))

        θ₀_ref = model.dynamics.reference_state.potential_temperature
        set!(model; θ=θ₀_ref, qᵗ=qᵗ₀)

        ρs = static_energy_density(model)
        𝒬_op = BoundaryConditionOperation(ρs, :west, model)
        𝒬_field = Field(𝒬_op)
        compute!(𝒬_field)
        @test all(interior(𝒬_field) .≈ 𝒬_west)
    end
end

#####
##### Helper function and edge case tests (consolidated)
#####

@testset "Boundary condition helper functions [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    using Breeze.BoundaryConditions: has_nondefault_bcs, convert_energy_bcs,
                                     theta_to_energy_bcs, EnergyFluxBoundaryCondition,
                                     EnergyFluxBoundaryConditionFunction, ThetaFluxBoundaryConditionFunction,
                                     ThetaFluxBCType
    using Oceananigans.Models: boundary_condition_location

    @testset "has_nondefault_bcs [$FT]" begin
        @test has_nondefault_bcs(nothing) == false
        @test has_nondefault_bcs(:some_symbol) == false
        @test has_nondefault_bcs(FieldBoundaryConditions()) == false
        @test has_nondefault_bcs(FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(100)))) == true
    end

    @testset "boundary_condition_location [$FT]" begin
        LZ = boundary_condition_location(:bottom, Center, Center, Center)[3]
        @test LZ === Nothing

        LX = boundary_condition_location(:west, Center, Center, Center)[1]
        @test LX === Nothing
    end

    @testset "convert_energy_bcs with Symbol formulation [$FT]" begin
        bcs = (; ρE=FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(100))))

        result = convert_energy_bcs(bcs, :LiquidIcePotentialTemperature)
        @test :ρθ ∈ keys(result)
        @test :ρE ∉ keys(result)

        # `ρE` lands on `ρs` wrapped to scale the energy flux by ρᵈ / ρ
        result = convert_energy_bcs(bcs, :StaticEnergy)
        @test :ρs ∈ keys(result)
        @test :ρE ∉ keys(result)
        @test result.ρs.bottom.condition isa Breeze.BoundaryConditions.StaticEnergyFluxBoundaryConditionFunction
        @test result.ρs.bottom.condition.condition == FT(100)
    end

    @testset "theta_to_energy_bcs correctly converts BCs [$FT]" begin
        Jᶿ = FT(0.5)
        ρθ_bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(Jᶿ))
        ρs_bcs = theta_to_energy_bcs(ρθ_bcs)
        @test ρs_bcs.bottom isa ThetaFluxBCType

        𝒬 = FT(500)
        ρθ_bcs_with_energy = FieldBoundaryConditions(bottom=EnergyFluxBoundaryCondition(𝒬))
        ρs_bcs_extracted = theta_to_energy_bcs(ρθ_bcs_with_energy)
        @test ρs_bcs_extracted.bottom.condition == 𝒬
    end

    @testset "EnergyFluxBoundaryConditionFunction summary [$FT]" begin
        ef_number = EnergyFluxBoundaryConditionFunction(500, nothing, nothing, nothing, nothing, nothing)
        s = summary(ef_number)
        @test occursin("500", s) || occursin("5", s)

        𝒬_func(x, y, t) = 100
        ef_func = EnergyFluxBoundaryConditionFunction(𝒬_func, nothing, nothing, nothing, nothing, nothing)
        s_func = summary(ef_func)
        @test occursin("Function", s_func) || occursin("function", s_func)
    end

    @testset "ThetaFluxBoundaryConditionFunction summary [$FT]" begin
        tf_number = ThetaFluxBoundaryConditionFunction(FT(0.5), nothing, nothing, nothing)
        s = summary(tf_number)
        @test occursin("0.5", s) || occursin("5", s)

        Jᶿ_func(x, y, t) = FT(0.1)
        tf_func = ThetaFluxBoundaryConditionFunction(Jᶿ_func, nothing, nothing, nothing)
        s_func = summary(tf_func)
        @test occursin("Function", s_func) || occursin("function", s_func)
    end
end

#####
##### getbc coverage tests (consolidated - test all boundaries in one model)
#####

@testset "getbc coverage for all boundary faces [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100),
                           topology=(Bounded, Bounded, Bounded))

    𝒬 = FT(1000)
    θ₀ = FT(290)
    qᵗ₀ = FT(0.01)
    Δt = FT(1)   # 1e-6 puts the increment below eps(ρθ) in Float32

    # Test a representative subset of boundaries (bottom and west are sufficient for coverage)
    for ρE_bcs in [
        FieldBoundaryConditions(bottom=FluxBoundaryCondition(𝒬)),
        FieldBoundaryConditions(west=FluxBoundaryCondition(𝒬)),
    ]
        model = AtmosphereModel(grid; boundary_conditions=(ρE=ρE_bcs,))
        set!(model; θ=θ₀, qᵗ=qᵗ₀)

        ρθ = thermodynamic_density(model.formulation)
        ρθ_before = @allowscalar ρθ[1, 1, 1]
        time_step!(model, Δt)
        ρθ_after = @allowscalar ρθ[1, 1, 1]

        Δρθ = ρθ_after - ρθ_before
        @test Δρθ != 0
    end
end

@testset "Energy flux converts at each face's own cell [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    using Oceananigans.Models: BoundaryConditionOperation

    # The six `getbc` methods differ only in which boundary cell they hand the conversion. Before
    # `Π` entered this path that index reached only `qᵛ` and density, where the wrong cell costs a
    # percent. Over this column `Π` runs ≈0.97 at the lowest cell to ≈0.53 at the highest, so a
    # misread cell now fails loudly instead of rounding away.
    grid = RectilinearGrid(default_arch; size=(4, 4, 8), x=(0, 100), y=(0, 100), z=(0, 15000),
                           topology=(Bounded, Bounded, Bounded))

    𝒬ᵀ = FT(1000)
    qᵗ₀ = FT(0.01)

    ρE_bcs = FieldBoundaryConditions(bottom = FluxBoundaryCondition(𝒬ᵀ),
                                     top    = FluxBoundaryCondition(𝒬ᵀ),
                                     west   = FluxBoundaryCondition(𝒬ᵀ),
                                     east   = FluxBoundaryCondition(𝒬ᵀ),
                                     south  = FluxBoundaryCondition(𝒬ᵀ),
                                     north  = FluxBoundaryCondition(𝒬ᵀ))

    model = AtmosphereModel(grid; boundary_conditions=(; ρE=ρE_bcs))

    # No θ: nothing the conversion reads depends on it. Density and pressure are the anelastic
    # reference fields, built at construction, and `exner_function` ignores the state's θ. Moisture
    # stays vapor-only because the default microphysics is `nothing`, so `grid_moisture_fractions`
    # returns `MoistureMassFractions(qᵛ)` unpartitioned. Give this model a microphysics and θ does
    # become load-bearing: `set!` would then split `qᵗ` into condensate using temperature.
    set!(model; qᵗ=qᵗ₀)

    q = MoistureMassFractions(qᵗ₀)
    constants = model.thermodynamic_constants
    cᵖᵐ = mixture_heat_capacity(q, constants)
    pˢᵗ = standard_pressure(model.dynamics)
    p = Array(interior(dynamics_pressure(model.dynamics)))
    Nx, Ny, Nz = size(grid)

    # The anelastic reference pressure is a column, so `Π` varies in `k` only. That is enough to
    # catch any error in the vertical index, and any error that confuses a horizontal index with
    # it; a pure i↔j or 1↔N mix-up between two horizontal faces would not show here.
    p_cell(i, j, k) = FT(p[min(i, size(p, 1)), min(j, size(p, 2)), k])
    Π_cell(i, j, k) = exner_function(LiquidIcePotentialTemperatureState(zero(FT), q, pˢᵗ, p_cell(i, j, k)),
                                     constants)

    # Premise for everything below: `Π` must vary enough across the column that reading the wrong
    # cell is visible. Without it the six assertions would pass under any index.
    @test Π_cell(1, 1, 1) / Π_cell(1, 1, Nz) > 1.5

    ρθ = thermodynamic_density(model.formulation)

    # The cell each side's method must read, in the order `interior` returns it.
    cells = (bottom = [(i, j, 1)  for i in 1:Nx, j in 1:Ny],
             top    = [(i, j, Nz) for i in 1:Nx, j in 1:Ny],
             west   = [(1, j, k)  for j in 1:Ny, k in 1:Nz],
             east   = [(Nx, j, k) for j in 1:Ny, k in 1:Nz],
             south  = [(i, 1, k)  for i in 1:Nx, k in 1:Nz],
             north  = [(i, Ny, k) for i in 1:Nx, k in 1:Nz])

    for side in (:bottom, :top, :west, :east, :south, :north)
        Jᶿ = Array(interior(Field(BoundaryConditionOperation(ρθ, side, model))))
        expected = [𝒬ᵀ / (cᵖᵐ * Π_cell(c...)) for c in getproperty(cells, side)]
        @test vec(Jᶿ) ≈ vec(expected)
    end

end

@testset "Compressible energy flux heats the dry-coupled ρθ like interior heating [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    using Oceananigans.Models: BoundaryConditionOperation
    using Breeze.Thermodynamics: vapor_equivalent_heat_capacity

    # An enthalpy flux changes h at -(1/ρ) ∇⋅𝒬ᵀ, so ρθ = ρᵈ θ gains (ρᵈ / ρ) 𝒬ᵀ / (ĉᵖ Π), the same
    # ρᵈ / ρ the interior ρE forcing and radiative heating take. qᵛ = 0.2 makes ρᵈ / ρ = 0.8 visible.
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 1000),
                           topology=(Periodic, Periodic, Bounded))

    𝒬ᵀ = FT(1000)
    qᵛ₀ = FT(0.2)
    dynamics = CompressibleDynamics(ExplicitTimeStepping(); base_pressure=FT(1e5), standard_pressure=FT(1e5))
    model = AtmosphereModel(grid; dynamics,
                            boundary_conditions=(; ρE=FieldBoundaryConditions(bottom=FluxBoundaryCondition(𝒬ᵀ))))
    set!(model; ρ=FT(1.25), qᵛ=qᵛ₀, θ=FT(300))
    update_state!(model)

    q = MoistureMassFractions(qᵛ₀)
    constants = model.thermodynamic_constants
    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    pˢᵗ = standard_pressure(model.dynamics)
    p = Array(interior(dynamics_pressure(model.dynamics)))[:, :, 1]
    ρ = Array(interior(total_density(model.dynamics)))[:, :, 1]
    ρᵈ = Array(interior(continuity_density(model.dynamics)))[:, :, 1]
    Π = [exner_function(LiquidIcePotentialTemperatureState(zero(FT), q, pˢᵗ, pᵢⱼ), constants) for pᵢⱼ in p]

    ρθ = thermodynamic_density(model.formulation)
    Jᶿ = Array(interior(Field(BoundaryConditionOperation(ρθ, :bottom, model))))[:, :, 1]
    @test all(ρᵈ ./ ρ .≈ FT(0.8))
    @test Jᶿ ≈ @. ρᵈ / ρ * 𝒬ᵀ / (ĉᵖ * Π)
end

@testset "Energy flux on ρs scales by ρᵈ / ρ [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    using Breeze.BoundaryConditions: StaticEnergyFluxBoundaryConditionFunction
    using Oceananigans.BoundaryConditions: getbc, Top

    # ρs = ρᵈ s gains (ρᵈ / ρ) 𝒬ᵀ from an enthalpy flux, as for ρθ. StaticEnergyFormulation does not
    # yet run on CompressibleDynamics, so the conversion is checked directly with ρᵈ / ρ = 0.8.
    grid = RectilinearGrid(default_arch; size=(1, 1, 4), extent=(1, 1, 1))
    𝒬ᵀ = FT(1000)
    ρᵈ = fill(FT(1), 1, 1, 4)
    ρ = fill(FT(1.25), 1, 1, 4)
    clock = Clock(time=zero(FT))

    for (side, k) in ((Bottom(), 1), (Top(), 4))
        sf = StaticEnergyFluxBoundaryConditionFunction(𝒬ᵀ, side, ρᵈ)
        @test getbc(sf, 1, 1, grid, clock, (;), (; ρ)) ≈ FT(0.8) * 𝒬ᵀ
        # With no captured density (compressible) the dry density is read from the model fields
        sf = StaticEnergyFluxBoundaryConditionFunction(𝒬ᵀ, side, nothing)
        @test getbc(sf, 1, 1, grid, clock, (; ρᵈ), (; ρ)) ≈ FT(0.8) * 𝒬ᵀ
    end
end

@testset "ThetaFluxBC getbc coverage [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    using Oceananigans.Models: BoundaryConditionOperation

    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 100), y=(0, 100), z=(0, 100),
                           topology=(Bounded, Bounded, Bounded))

    Jᶿ = FT(0.5)
    θ₀ = FT(290)
    qᵗ₀ = FT(0.01)

    # Test bottom boundary only (representative case)
    ρθ_bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(Jᶿ))
    model = AtmosphereModel(grid; boundary_conditions=(ρθ=ρθ_bcs,))
    set!(model; θ=θ₀, qᵗ=qᵗ₀)

    ρs = static_energy_density(model)
    𝒬_op = BoundaryConditionOperation(ρs, :bottom, model)
    𝒬_field = Field(𝒬_op)
    compute!(𝒬_field)

    # Energy flux = Jᶿ × cᵖᵐ where cᵖᵐ ≈ 1000-1100 J/(kg·K)
    @test all(interior(𝒬_field) .> 250)
end

#####
##### Split-explicit deferred vertical flux boundary conditions
#####

@testset "Split-explicit deferred vertical flux boundary conditions [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    @testset "Stage-entry routing and cache allocation [$FT]" begin
        grid = RectilinearGrid(default_arch, FT; size=(4, 4, 8),
                               x=(0, 1000), y=(0, 1000), z=(0, 1000),
                               topology=(Bounded, Bounded, Bounded))
        Δx, Δy, Δz = FT(250), FT(250), FT(125)
        Jᵘ_bot, Jᵘ_top, Jᵘ_lat = FT(0.2), FT(-0.05), FT(0.1)
        Jᵛ_bot, Jᵛ_lat = FT(-0.1), FT(0.08)
        Jᶿ_bot, Jᶿ_top, Jᶿ_lat = FT(0.05), FT(-0.02), FT(0.03)
        Jᵛᵃᵖ_bot, Jᵛᵃᵖ_top = FT(1e-4), FT(-2e-5)

        bcs = (ρu  = FieldBoundaryConditions(bottom=FluxBoundaryCondition(Jᵘ_bot),
                                             top=FluxBoundaryCondition(Jᵘ_top),
                                             south=FluxBoundaryCondition(Jᵘ_lat)),
               ρv  = FieldBoundaryConditions(bottom=FluxBoundaryCondition(Jᵛ_bot),
                                             west=FluxBoundaryCondition(Jᵛ_lat)),
               ρθ  = FieldBoundaryConditions(bottom=FluxBoundaryCondition(Jᶿ_bot),
                                             top=FluxBoundaryCondition(Jᶿ_top),
                                             east=FluxBoundaryCondition(Jᶿ_lat)),
               ρqᵛ = FieldBoundaryConditions(bottom=FluxBoundaryCondition(Jᵛᵃᵖ_bot),
                                             top=FluxBoundaryCondition(Jᵛᵃᵖ_top)))

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps=4);
                                        base_pressure=FT(1e5),
                                        standard_pressure=FT(1e5),
                                        reference_potential_temperature=FT(300))
        implicit_closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=FT(10), κ=FT(10))
        model = AtmosphereModel(grid; dynamics, closure=implicit_closure, boundary_conditions=bcs)
        set!(model; θ=FT(300), ρ=model.dynamics.reference_state.density, u=FT(1), v=FT(-0.5), qᵗ=FT(0.01))
        update_state!(model)

        deferred = deferred_vertical_boundary_fluxes(model.timestepper)
        @test deferred === model.timestepper.substepper.vertical_boundary_flux_cache
        @test keys(deferred) == (:ρu, :ρv, :ρθ, :ρqᵛ)
        @test deferred.ρu isa VerticalBoundaryFluxTendency{<:Field{Face, Center, Nothing}, <:Field{Face, Center, Nothing}, Nothing, Nothing}
        @test deferred.ρv isa VerticalBoundaryFluxTendency{<:Field{Center, Face, Nothing}, Nothing, Nothing, Nothing}
        @test deferred.ρθ isa VerticalBoundaryFluxTendency{<:Field{Center, Center, Nothing}, <:Field{Center, Center, Nothing}, Nothing, Nothing}
        @test deferred.ρqᵛ isa VerticalBoundaryFluxTendency{<:Field{Center, Center, Nothing}, <:Field{Center, Center, Nothing}, Nothing, Nothing}

        # z-Face fields (:ρw) cannot enter the z-Center deferred vertical-flux storage or diagonal.
        @test_throws MethodError field_vertical_boundary_flux_storage(grid, prognostic_fields(model).ρw)
        @test_throws MethodError deferred_boundary_damping_diagonal(1, 1, 1, grid, Center(), Center(), Face(),
                                                                    FT(1), deferred.ρθ.bottom_explicit, nothing,
                                                                    continuity_density(model.dynamics))

        for G in model.timestepper.Gⁿ
            fill!(parent(G), 0)
        end
        compute_flux_bc_tendencies!(model)

        # Deferred z-Center vertical fluxes (ρu, ρv, ρθ, ρqᵛ) are stored in the 2D cache and withheld
        # from Gⁿ, while lateral BCs still write directly into Gⁿ.
        Gρu = Array(interior(model.timestepper.Gⁿ.ρu))
        Gρv = Array(interior(model.timestepper.Gⁿ.ρv))
        Gρθ = Array(interior(model.timestepper.Gⁿ.ρθ))
        Gρqᵛ = Array(interior(model.timestepper.Gⁿ.ρqᵛ))

        @test all(iszero, Gρu[1:4, 2:4, 1])
        @test all(iszero, Gρu[1:4, 2:4, 8])
        @test all(Gρu[1:4, 1, 2:7] .≈ Jᵘ_lat / Δy)

        @test all(iszero, Gρv[2:4, 1:4, 1])
        @test all(iszero, Gρv[2:4, 1:4, 8])
        @test all(Gρv[1, 1:4, :] .≈ Jᵛ_lat / Δx)

        @test all(iszero, Gρθ[1:3, :, 1])
        @test all(iszero, Gρθ[1:3, :, 8])
        @test all(Gρθ[4, :, 2:7] .≈ -Jᶿ_lat / Δx)

        @test all(iszero, Gρqᵛ[:, :, 1])
        @test all(iszero, Gρqᵛ[:, :, 8])

        @test all(Array(interior(deferred.ρu.bottom_explicit))[1:4, :, 1] .≈ Jᵘ_bot / Δz)
        @test all(Array(interior(deferred.ρu.top_explicit))[1:4, :, 1]    .≈ -Jᵘ_top / Δz)
        @test all(Array(interior(deferred.ρv.bottom_explicit))[:, 1:4, 1] .≈ Jᵛ_bot / Δz)
        @test all(Array(interior(deferred.ρθ.bottom_explicit))  .≈ Jᶿ_bot / Δz)
        @test all(Array(interior(deferred.ρθ.top_explicit))     .≈ -Jᶿ_top / Δz)
        @test all(Array(interior(deferred.ρqᵛ.bottom_explicit)) .≈ Jᵛᵃᵖ_bot / Δz)
        @test all(Array(interior(deferred.ρqᵛ.top_explicit))    .≈ -Jᵛᵃᵖ_top / Δz)

        # Verify split allocation for unfiltered vs filtered bulk fluxes:
        # unfiltered BulkDrag -> damping only; unfiltered BulkSensibleHeatFlux & BulkVaporFlux -> both explicit & damping;
        # filtered BulkDrag / BulkSensibleHeatFlux / BulkVaporFlux -> explicit only.
        fv = FilteredSurfaceVelocities(grid; filter_timescale=FT(3600))
        bulk_bcs = (ρu  = FieldBoundaryConditions(bottom=BulkDrag(coefficient=FT(1e-3), surface_temperature=FT(300))),
                    ρv  = FieldBoundaryConditions(bottom=BulkDrag(coefficient=FT(1e-3), surface_temperature=FT(300), filtered_velocities=fv)),
                    ρθ  = FieldBoundaryConditions(bottom=BulkSensibleHeatFlux(coefficient=FT(1e-3), surface_temperature=FT(305))),
                    ρqᵛ = FieldBoundaryConditions(bottom=BulkVaporFlux(coefficient=FT(1e-3), surface_temperature=FT(305))))
        bulk_model = AtmosphereModel(grid; dynamics, closure=implicit_closure, boundary_conditions=bulk_bcs)
        bulk_deferred = deferred_vertical_boundary_fluxes(bulk_model.timestepper)
        @test bulk_deferred.ρu  isa VerticalBoundaryFluxTendency{Nothing, Nothing, <:Field{Face, Center, Nothing}, Nothing}
        @test bulk_deferred.ρv  isa VerticalBoundaryFluxTendency{<:Field{Center, Face, Nothing}, Nothing, Nothing, Nothing}
        @test bulk_deferred.ρθ  isa VerticalBoundaryFluxTendency{<:Field{Center, Center, Nothing}, Nothing, <:Field{Center, Center, Nothing}, Nothing}
        @test bulk_deferred.ρqᵛ isa VerticalBoundaryFluxTendency{<:Field{Center, Center, Nothing}, Nothing, <:Field{Center, Center, Nothing}, Nothing}

        filt_scalar_bcs = (ρθ  = FieldBoundaryConditions(bottom=BulkSensibleHeatFlux(coefficient=FT(1e-3), surface_temperature=FT(305), filtered_velocities=fv)),
                           ρqᵛ = FieldBoundaryConditions(bottom=BulkVaporFlux(coefficient=FT(1e-3), surface_temperature=FT(305), filtered_velocities=fv)))
        filt_scalar_model = AtmosphereModel(grid; dynamics, closure=implicit_closure, boundary_conditions=filt_scalar_bcs)
        filt_scalar_deferred = deferred_vertical_boundary_fluxes(filt_scalar_model.timestepper)
        @test filt_scalar_deferred.ρθ  isa VerticalBoundaryFluxTendency{<:Field{Center, Center, Nothing}, Nothing, Nothing, Nothing}
        @test filt_scalar_deferred.ρqᵛ isa VerticalBoundaryFluxTendency{<:Field{Center, Center, Nothing}, Nothing, Nothing, Nothing}

        # Explicit closures, no closures, and SSPRungeKutta3 do not defer vertical fluxes.
        for closure in (nothing, VerticalScalarDiffusivity(ExplicitTimeDiscretization(); ν=FT(10), κ=FT(10)))
            explicit_model = AtmosphereModel(grid; dynamics, closure, boundary_conditions=bcs)
            @test isnothing(deferred_vertical_boundary_fluxes(explicit_model.timestepper))
            @test isnothing(explicit_model.timestepper.substepper.vertical_boundary_flux_cache)
            for G in explicit_model.timestepper.Gⁿ
                fill!(parent(G), 0)
            end
            compute_flux_bc_tendencies!(explicit_model)
            @test all(Array(interior(explicit_model.timestepper.Gⁿ.ρu))[1:4, 2:4, 1] .≈ Jᵘ_bot / Δz)
            @test all(Array(interior(explicit_model.timestepper.Gⁿ.ρθ))[1:3, :, 1] .≈ Jᶿ_bot / Δz)
        end

        ssp_model = AtmosphereModel(grid;
                                    dynamics=CompressibleDynamics(ExplicitTimeStepping(); reference_potential_temperature=FT(300)),
                                    closure=implicit_closure,
                                    boundary_conditions=bcs)
        @test isnothing(deferred_vertical_boundary_fluxes(ssp_model.timestepper))
    end

    @testset "StaticEnergy (:ρs) vertical flux deferral component tests [$FT]" begin
        # CompressibleDynamics does not yet support formulation=:StaticEnergy, so exercise
        # :ρs vertical-flux deferral via AcousticSubstepper, AcousticRungeKutta3, and
        # compute_vertical_flux_bc! / apply_deferred_vertical_boundary_fluxes! directly.
        @test thermodynamic_density_name(:StaticEnergy) === :ρs

        grid = RectilinearGrid(default_arch, FT; size=(4, 4, 8),
                               x=(0, 1000), y=(0, 1000), z=(0, 1000),
                               topology=(Bounded, Bounded, Bounded))
        Δz = FT(125)
        Jˢ_bot, Jˢ_top, Jˢ_lat = FT(120), FT(-40), FT(60)
        closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=FT(10), κ=FT(10))
        ρs_bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(Jˢ_bot),
                                         top=FluxBoundaryCondition(Jˢ_top),
                                         east=FluxBoundaryCondition(Jˢ_lat))
        ρu_bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(0.2)))
        se_model = AtmosphereModel(grid; formulation=:StaticEnergy, closure,
                                   boundary_conditions=(; ρu=ρu_bcs, ρs=ρs_bcs))
        set!(se_model; θ=FT(300), qᵗ=FT(0.01))
        update_state!(se_model)

        @test thermodynamic_density_name(se_model.formulation) === :ρs

        @test isnothing(deferred_vertical_boundary_fluxes(se_model.timestepper))

        prognostic = prognostic_fields(se_model)
        comp_td = CompressibleDynamics(SplitExplicitTimeDiscretization(substeps=4);
                                       reference_potential_temperature=FT(300))
        substepper = AcousticSubstepper(grid, comp_td.time_discretization;
                                        deferred_vertical_flux_fields=prognostic[(:ρu, :ρv, :ρs, :ρqᵛ)],
                                        prognostic_momentum=se_model.momentum)
        @test keys(substepper.vertical_boundary_flux_cache) == (:ρu, :ρv, :ρs, :ρqᵛ)
        @test substepper.vertical_boundary_flux_cache.ρs isa VerticalBoundaryFluxTendency{<:Field{Center, Center, Nothing}, <:Field{Center, Center, Nothing}, Nothing, Nothing}

        ark3_se = AcousticRungeKutta3(grid, prognostic;
                                      dynamics=comp_td,
                                      implicit_solver=se_model.timestepper.implicit_solver,
                                      deferred_vertical_flux_names=(:ρu, :ρv, thermodynamic_density_name(se_model.formulation), :ρqᵛ))
        @test keys(deferred_vertical_boundary_fluxes(ark3_se)) == (:ρu, :ρv, :ρs, :ρqᵛ)

        ark3_no_solver = AcousticRungeKutta3(grid, prognostic;
                                             dynamics=comp_td,
                                             implicit_solver=nothing,
                                             deferred_vertical_flux_names=(:ρu, :ρv, :ρs, :ρqᵛ))
        @test isnothing(deferred_vertical_boundary_fluxes(ark3_no_solver))

        deferred = vertical_boundary_flux_storage(grid, prognostic[(:ρu, :ρv, :ρs, :ρqᵛ)])
        Gⁿ = se_model.timestepper.Gⁿ
        for G in Gⁿ
            fill!(parent(G), 0)
        end

        target = vertical_flux_bc_target(Gⁿ, deferred, Val(:ρs))
        @test target === deferred.ρs
        args = boundary_condition_args(se_model)
        compute_vertical_flux_bc!(target, prognostic.ρs, se_model, se_model.architecture, args...)

        @test all(iszero, Array(interior(Gⁿ.ρs)))
        @test all(Array(interior(deferred.ρs.bottom_explicit)) .≈ Jˢ_bot / Δz)
        @test all(Array(interior(deferred.ρs.top_explicit))    .≈ -Jˢ_top / Δz)

        col_volume = FT(250 * 250 * Δz)
        integral_before = sum(Array(interior(prognostic.ρs))) * col_volume
        Δt = FT(4)
        Breeze.AtmosphereModels.add_explicit_vertical_fluxes!(se_model, deferred)
        interior(prognostic.ρs) .+= Δt .* interior(Gⁿ.ρs)
        integral_after = sum(Array(interior(prognostic.ρs))) * col_volume

        expected_change = FT(1000 * 1000) * (Jˢ_bot - Jˢ_top) * Δt
        @test isapprox(integral_after - integral_before, expected_change;
                       rtol = 100 * eps(FT), atol = 100 * eps(FT) * abs(integral_before))
    end

    @testset "Column-integrated conservation over multiple steps [$FT]" begin
        grid = RectilinearGrid(default_arch, FT; size=(4, 4, 8),
                               x=(0, 4000), y=(0, 4000), z=(0, 4000),
                               topology=(Periodic, Periodic, Bounded))
        area = FT(4000 * 4000)
        cell_volume = FT(1000 * 1000 * 500)

        Jᵘ_bot, Jᵘ_top = FT(0.2), FT(-0.05)
        Jᵛ_bot, Jᵛ_top = FT(-0.1), FT(0.03)
        Jᶿ_bot, Jᶿ_top = FT(0.5), FT(-0.2)
        Jᵛᵃᵖ_bot, Jᵛᵃᵖ_top = FT(1e-4), FT(-2e-5)

        bcs = (ρu  = FieldBoundaryConditions(bottom=FluxBoundaryCondition(Jᵘ_bot),
                                             top=FluxBoundaryCondition(Jᵘ_top)),
               ρv  = FieldBoundaryConditions(bottom=FluxBoundaryCondition(Jᵛ_bot),
                                             top=FluxBoundaryCondition(Jᵛ_top)),
               ρθ  = FieldBoundaryConditions(bottom=FluxBoundaryCondition(Jᶿ_bot),
                                             top=FluxBoundaryCondition(Jᶿ_top)),
               ρqᵛ = FieldBoundaryConditions(bottom=FluxBoundaryCondition(Jᵛᵃᵖ_bot),
                                             top=FluxBoundaryCondition(Jᵛᵃᵖ_top)))

        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                        base_pressure=FT(1e5),
                                        standard_pressure=FT(1e5),
                                        reference_potential_temperature=FT(300))
        closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=FT(10), κ=FT(10))
        model = AtmosphereModel(grid; dynamics, closure, boundary_conditions=bcs)
        set!(model; θ=FT(300), ρ=model.dynamics.reference_state.density, u=FT(1), v=FT(-0.5), qᵗ=FT(0.01))

        fields = prognostic_fields(model)
        # Summed in Float64, so that the tolerance is for the round-off of the model alone.
        integral(field) = sum(Float64, Array(interior(field))) * cell_volume
        initial_integrals = map(integral, (; fields.ρu, fields.ρv, fields.ρθ, fields.ρqᵛ))

        Δt = FT(5)
        Nt = 4
        for _ in 1:Nt
            time_step!(model, Δt)
        end
        t_total = Nt * Δt

        expected_Δ = (ρu  = area * (Jᵘ_bot   - Jᵘ_top)   * t_total,
                      ρv  = area * (Jᵛ_bot   - Jᵛ_top)   * t_total,
                      ρθ  = area * (Jᶿ_bot   - Jᶿ_top)   * t_total,
                      ρqᵛ = area * (Jᵛᵃᵖ_bot - Jᵛᵃᵖ_top) * t_total)

        # The round-off of a few steps, against which every flux makes a change that stands out.
        for name in (:ρu, :ρv, :ρθ, :ρqᵛ)
            actual_Δ = integral(fields[name]) - initial_integrals[name]
            round_off = 20 * eps(FT) * abs(initial_integrals[name])
            @test abs(expected_Δ[name]) > 5 * round_off
            @test abs(actual_Δ - expected_Δ[name]) < round_off
        end
    end

    @testset "Bottom-cell hydrostatic balance under surface sensible heat flux [$FT]" begin
        z_faces = FT[0, 15, 35, 65, 110, 180, 290, 460, 720]
        grid = RectilinearGrid(default_arch, FT; size=(4, 4, 8),
                               x=(0, 4000), y=(0, 4000), z=z_faces,
                               topology=(Periodic, Periodic, Bounded))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                        base_pressure=FT(1e5),
                                        standard_pressure=FT(1e5),
                                        reference_potential_temperature=FT(300))
        closure = TKEBasedTurbulenceClosure()
        ρE_bcs = FieldBoundaryConditions(bottom=FluxBoundaryCondition(FT(250)))
        model = AtmosphereModel(grid; dynamics, closure, boundary_conditions=(; ρE=ρE_bcs))
        set!(model; θ=(x, y, z) -> FT(300) + FT(0.35) * exp(-z / FT(25)), ρ=HydrostaticallyBalancedDensity(), u=FT(10), ρe=FT(2))

        Δt = FT(18)
        time_step!(model, Δt)

        p = model.dynamics.pressure
        ρ = total_density(model.dynamics)
        g = model.thermodynamic_constants.gravitational_acceleration
        @allowscalar begin
            p₁, p₂ = p[1, 1, 1], p[1, 1, 2]
            ρ₁, ρ₂ = ρ[1, 1, 1], ρ[1, 1, 2]
            Δz = Δzᶜᶜᶠ(1, 1, 2, grid)
            @test abs((p₁ - p₂) - FT(0.5) * (ρ₁ + ρ₂) * g * Δz) < FT(5)
        end

        set!(model; θ=FT(300), ρ=HydrostaticallyBalancedDensity(), u=FT(5), ρe=FT(5))
        for _ in 1:20
            time_step!(model, Δt)
        end

        @allowscalar begin
            p₁, p₂ = p[1, 1, 1], p[1, 1, 2]
            ρ₁, ρ₂ = ρ[1, 1, 1], ρ[1, 1, 2]
            Δz = Δzᶜᶜᶠ(1, 1, 2, grid)
            @test abs((p₁ - p₂) - FT(0.5) * (ρ₁ + ρ₂) * g * Δz) < FT(5)
        end
    end

    @testset "Stiff thin-cell BulkDrag passivity and BulkSensibleHeatFlux maximum principle [$FT]" begin
        z_faces = FT[0, 2, 10, 30, 70, 150, 300, 600, 1000]
        grid = RectilinearGrid(default_arch, FT; size=(4, 4, 8),
                               x=(0, 4000), y=(0, 4000), z=z_faces,
                               topology=(Periodic, Periodic, Bounded))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization();
                                        base_pressure=FT(1e5),
                                        standard_pressure=FT(1e5),
                                        reference_potential_temperature=FT(300))
        weak_closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=FT(1e-6), κ=FT(1e-6))

        # 1. Stiff BulkDrag (Cᴰ Ũ Δt / Δz₁ ≈ 2.5 > 2): monotonic non-overshooting damping
        #    and unconditional passivity under acoustic / body-force velocity reversal.
        drag = BulkDrag(coefficient=FT(0.05), gustiness=FT(1.0), surface_temperature=FT(300))
        drag_model = AtmosphereModel(grid; dynamics, closure=weak_closure,
                                     boundary_conditions=(; ρu=FieldBoundaryConditions(bottom=drag)))
        set!(drag_model; θ=FT(300), ρ=HydrostaticallyBalancedDensity(), u=FT(10))
        time_step!(drag_model, FT(10))
        u₁ = Array(interior(drag_model.velocities.u))[:, :, 1]
        @test all(0 .<= u₁ .< FT(10))

        # Opposing body forcing reverses u across the stage; implicit drag shrinks |u₁| passively.
        F_rev = -FT(1.8)
        reverse_forcing = Forcing((x, y, z, t) -> F_rev)
        rev_model = AtmosphereModel(grid; dynamics, closure=weak_closure,
                                    forcing=(; ρu=reverse_forcing),
                                    boundary_conditions=(; ρu=FieldBoundaryConditions(bottom=drag)))
        set!(rev_model; θ=FT(300), ρ=HydrostaticallyBalancedDensity(), u=FT(10))
        time_step!(rev_model, FT(10))
        u_rev = Array(interior(rev_model.velocities.u))[:, :, 1]
        u₂_rev = Array(interior(rev_model.velocities.u))[:, :, 2]
        @test all(FT(-10) .< u_rev .<= 0)
        @test all(abs.(u_rev) .< abs.(u₂_rev))

        # 2. Stiff BulkSensibleHeatFlux on :ρθ (Cᵀ Ũ Δt / Δz₁ ≈ 2.5 > 1): discrete maximum principle
        #    and isothermal invariance under acoustic compression.
        heat = BulkSensibleHeatFlux(coefficient=FT(0.05), gustiness=FT(1.0), surface_temperature=FT(315))
        heat_model = AtmosphereModel(grid; dynamics, closure=weak_closure,
                                     boundary_conditions=(; ρE=FieldBoundaryConditions(bottom=heat)))
        set!(heat_model; θ=FT(300), ρ=HydrostaticallyBalancedDensity(), u=FT(10))
        update_state!(heat_model)
        pˢ = @allowscalar wall_air_pressure(1, 1, 1, grid, Bottom(), nothing,
                                            surface_layer_state(heat_model), heat_model.thermodynamic_constants)
        θ_bf = heat_model.formulation.potential_temperature_density.boundary_conditions.bottom.condition
        θˢ = @allowscalar wall_thermodynamic_value(1, 1, 1, grid, Bottom(), θ_bf.formulation, θ_bf,
                                                    FT(315), surface_layer_state(heat_model), pˢ)
        time_step!(heat_model, FT(10))
        θ₁ = Array(interior(heat_model.formulation.potential_temperature))[:, :, 1]
        @test all(FT(300) .< θ₁ .<= θˢ)

        # Isothermal column θ ≡ θ₀ under 10% bottom-cell dry-density compression stays θ₀ to eps.
        Tˢ_iso = temperature_from_potential_temperature(FT(300), pˢ, standard_pressure(heat_model.dynamics),
                                                      heat_model.thermodynamic_constants)
        iso_heat = BulkSensibleHeatFlux(coefficient=FT(0.05), gustiness=FT(1.0), surface_temperature=Tˢ_iso)
        iso_model = AtmosphereModel(grid; dynamics, closure=weak_closure,
                                    boundary_conditions=(; ρE=FieldBoundaryConditions(bottom=iso_heat)))
        set!(iso_model; θ=FT(300), ρ=HydrostaticallyBalancedDensity(), u=FT(10))
        update_state!(iso_model)
        compute_flux_bc_tendencies!(iso_model)
        @allowscalar begin
            interior(iso_model.dynamics.dry_density)[:, :, 1] .*= FT(1.10)
            interior(iso_model.formulation.potential_temperature_density)[:, :, 1] .*= FT(1.10)
        end
        fill_halo_regions!(iso_model.dynamics.dry_density)
        implicit_substep!(iso_model, FT(10))
        θ_iso = Array(interior(iso_model.formulation.potential_temperature_density))[:, :, 1] ./
                Array(interior(continuity_density(iso_model.dynamics)))[:, :, 1]
        @test isapprox(θ_iso, fill(FT(300), 4, 4); rtol=100 * eps(FT))

        # 3. Stiff BulkVaporFlux on :ρqᵛ and :ρqᵉ (Cᵛ Ũ Δt / Δz₁ ≈ 2.5 > 1): discrete maximum principle,
        #    strict positivity under dew deposition onto qᵛˢ = 0, Bowen-ratio symmetry with sensible heat,
        #    and equilibrium invariance in surface fog under SaturationAdjustment.
        vap = BulkVaporFlux(coefficient=FT(0.05), gustiness=FT(1.0), surface_temperature=FT(310))
        vap_model = AtmosphereModel(grid; dynamics, closure=weak_closure,
                                    boundary_conditions=(; ρqᵗ=FieldBoundaryConditions(bottom=vap)))
        set!(vap_model; θ=FT(300), ρ=HydrostaticallyBalancedDensity(), u=FT(10), qᵗ=FT(0.005))
        update_state!(vap_model)
        pˢ_vap = @allowscalar wall_air_pressure(1, 1, 1, grid, Bottom(), nothing,
                                                surface_layer_state(vap_model), vap_model.thermodynamic_constants)
        q_bf = vap_model.moisture_density.boundary_conditions.bottom.condition
        qᵛˢ = @allowscalar wall_specific_humidity(1, 1, grid, Bottom(), q_bf, FT(310), vap_model.clock, pˢ_vap)
        # A saturated wall displaces dry air at fixed pressure.
        constants = vap_model.thermodynamic_constants
        pᵛˢ = saturation_vapor_pressure(FT(310), constants, q_bf.surface)
        ρᵛˢ = pᵛˢ / (vapor_gas_constant(constants) * FT(310))
        ρᵈˢ = (pˢ_vap - pᵛˢ) / (dry_air_gas_constant(constants) * FT(310))
        @test qᵛˢ ≈ ρᵛˢ / (ρᵛˢ + ρᵈˢ)
        time_step!(vap_model, FT(10))
        q₁ = Array(interior(vap_model.microphysical_fields.qᵛ))[:, :, 1]
        @test all(FT(0.005) .< q₁ .<= qᵛˢ)

        # Dew deposition onto a completely dry wall (surface_relative_humidity = 0 => qᵛˢ = 0):
        # explicit BulkVaporFlux would drive q₁ < 0 at Cᵛ Ũ Δt / Δz₁ ≈ 2.5, whereas IMEX keeps 0 < q₁ < q₀.
        dew = BulkVaporFlux(coefficient=FT(0.05), gustiness=FT(1.0), surface_temperature=FT(300),
                            surface_relative_humidity=FT(0))
        dew_model = AtmosphereModel(grid; dynamics, closure=weak_closure,
                                    boundary_conditions=(; ρqᵗ=FieldBoundaryConditions(bottom=dew)))
        set!(dew_model; θ=FT(300), ρ=HydrostaticallyBalancedDensity(), u=FT(10), qᵗ=FT(0.012))
        time_step!(dew_model, FT(10))
        q_dew = Array(interior(dew_model.microphysical_fields.qᵛ))[:, :, 1]
        @test all(0 .< q_dew .< FT(0.012))

        # Bowen-ratio symmetry: with Cᵀ = Cᵛ and κ_θ = κ_q, θ₁ and ρqᵛ₁ / ρ₁⁻ = qᵛ₁ / qᵈ₁ relax
        # toward their stage-entry frozen wall targets by the exact same tridiagonal IMEX factor on
        # Stage 1 (from hydrostatically balanced U⁰) and agree to O(Δρᵈ / ρᵈ) across all 3 stages.
        bowen_C = FT(0.05)
        bowen_closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=FT(1e-6), κ=FT(5))
        bowen_bcs = (ρE  = FieldBoundaryConditions(bottom=BulkSensibleHeatFlux(coefficient=bowen_C, gustiness=FT(1.0), surface_temperature=FT(310))),
                     ρqᵗ = FieldBoundaryConditions(bottom=BulkVaporFlux(coefficient=bowen_C, gustiness=FT(1.0), surface_temperature=FT(310))))
        bowen_model = AtmosphereModel(grid; dynamics, closure=bowen_closure, advection=nothing, boundary_conditions=bowen_bcs)
        set!(bowen_model; θ=FT(300), ρ=HydrostaticallyBalancedDensity(), u=FT(10), qᵗ=FT(0))
        maybe_prepare_first_time_step!(bowen_model, FT(10), ())
        for name in keys(bowen_model.timestepper.U⁰)
            copyto!(parent(bowen_model.timestepper.U⁰[name]), parent(prognostic_fields(bowen_model)[name]))
        end
        bowen_model.clock.stage = 1
        acoustic_rk3_substep!(bowen_model, FT(10), FT(1 / 3))
        update_state!(bowen_model)
        def_b = deferred_vertical_boundary_fluxes(bowen_model.timestepper)
        θˢ₁ = @allowscalar def_b.ρθ.bottom_explicit[1, 1, 1] / def_b.ρθ.bottom_damping[1, 1, 1]
        qˢ₁ = @allowscalar def_b.ρqᵛ.bottom_explicit[1, 1, 1] / def_b.ρqᵛ.bottom_damping[1, 1, 1]
        qᵈ₁ = @allowscalar bowen_model.dynamics.dry_density[1, 1, 1] / bowen_model.dynamics.total_density[1, 1, 1]
        θ_frac₁ = (@allowscalar(bowen_model.formulation.potential_temperature[1, 1, 1]) - FT(300)) / (θˢ₁ - FT(300))
        q_frac₁ = (@allowscalar(bowen_model.microphysical_fields.qᵛ[1, 1, 1]) / qᵈ₁) / qˢ₁
        @test isapprox(θ_frac₁, q_frac₁; rtol = 10 * sqrt(eps(FT)))

        set!(bowen_model; θ=FT(300), ρ=HydrostaticallyBalancedDensity(), u=FT(10), qᵗ=FT(0))
        time_step!(bowen_model, FT(10))
        θˢ₃ = @allowscalar def_b.ρθ.bottom_explicit[1, 1, 1] / def_b.ρθ.bottom_damping[1, 1, 1]
        qˢ₃ = @allowscalar def_b.ρqᵛ.bottom_explicit[1, 1, 1] / def_b.ρqᵛ.bottom_damping[1, 1, 1]
        qᵈ₃ = @allowscalar bowen_model.dynamics.dry_density[1, 1, 1] / bowen_model.dynamics.total_density[1, 1, 1]
        θ_frac₃ = (@allowscalar(bowen_model.formulation.potential_temperature[1, 1, 1]) - FT(300)) / (θˢ₃ - FT(300))
        q_frac₃ = (@allowscalar(bowen_model.microphysical_fields.qᵛ[1, 1, 1]) / qᵈ₃) / qˢ₃
        @test FT(0.3) < θ_frac₃ < FT(0.95)
        @test FT(0.3) < q_frac₃ < FT(0.95)
        @test isapprox(θ_frac₃, q_frac₃; rtol=FT(0.06))

        # With fog over a wall at the initial air temperature, condensate alone
        # should not drive deposition. Set the dry hydrostatic density first,
        # since HydrostaticallyBalancedDensity rejects condensate.
        fog_micro = SaturationAdjustment(FT; equilibrium=WarmPhaseEquilibrium())
        fog_model = AtmosphereModel(grid; dynamics, microphysics=fog_micro, closure=weak_closure, advection=nothing,
                                    boundary_conditions=(; ρqᵗ=FieldBoundaryConditions(bottom=BulkVaporFlux(coefficient=FT(0.05), gustiness=FT(1.0), surface_temperature=FT(295)))))
        set!(fog_model; θ=FT(290), ρ=HydrostaticallyBalancedDensity(), u=FT(0))
        set!(fog_model; qᵗ=FT(0.025))
        update_state!(fog_model)
        T₁_fog = @allowscalar fog_model.temperature[1, 1, 1]
        @test @allowscalar(fog_model.microphysical_fields.qˡ[1, 1, 1]) > FT(1e-3)
        fog_eq_bc = FieldBoundaryConditions(bottom=BulkVaporFlux(coefficient=FT(0.05), gustiness=FT(1.0), surface_temperature=T₁_fog))
        fog_eq_model = AtmosphereModel(grid; dynamics, microphysics=fog_micro, closure=weak_closure, advection=nothing,
                                       boundary_conditions=(; ρqᵗ=fog_eq_bc))
        set!(fog_eq_model; θ=FT(290), ρ=HydrostaticallyBalancedDensity(), u=FT(0))
        set!(fog_eq_model; qᵗ=FT(0.025))
        update_state!(fog_eq_model)
        # Integrate over the stretched layers. The horizontal area is constant.
        layer_thickness = reshape(diff(z_faces), 1, 1, :)
        column_water(m) = sum(layer_thickness .* Array(interior(m.moisture_density)))
        water_before = column_water(fog_eq_model)
        Δt = FT(5)
        time_step!(fog_eq_model, Δt)
        water_after = column_water(fog_eq_model)
        @test isapprox(water_after, water_before; rtol=FT(1e-4))

        # The air can warm slightly as the moist column adjusts. Account for any
        # deposition using the actual final-stage tendency in the bottom layer.
        exchange = deferred_vertical_boundary_fluxes(fog_eq_model.timestepper).ρqᵉ
        @test all(iszero, interior(exchange.bottom_damping))
        wall_input = Δt * first(layer_thickness) * sum(interior(exchange.bottom_explicit))
        @test isapprox(water_after, water_before + wall_input; rtol=8eps(FT))

        # A change of equilibrium moisture in cloud at fixed temperature changes condensate
        # alone. The flux must retain its diagnosed vapor value when the implicit solve moves it.
        compute_flux_bc_tendencies!(fog_model)
        fog_flux = deferred_vertical_boundary_fluxes(fog_model.timestepper).ρqᵉ
        @test all(iszero, interior(fog_flux.bottom_damping))
        @test !iszero(maximum(abs, interior(fog_flux.bottom_explicit)))

        # 4. Stiff BulkSensibleHeatFlux on :ρs (StaticEnergy component test): maximum principle
        #    and isothermal compression invariance.
        se_heat = BulkSensibleHeatFlux(coefficient=FT(0.05), gustiness=FT(1.0), surface_temperature=FT(315))
        se_model = AtmosphereModel(grid; formulation=:StaticEnergy, closure=weak_closure,
                                   boundary_conditions=(; ρE=FieldBoundaryConditions(bottom=se_heat)))
        set!(se_model; θ=FT(300), u=FT(10))
        update_state!(se_model)
        se_prognostic = prognostic_fields(se_model)
        se_deferred = vertical_boundary_flux_storage(grid, se_prognostic[(:ρu, :ρv, :ρs)])
        @test se_deferred.ρs isa VerticalBoundaryFluxTendency{<:Field{Center, Center, Nothing}, Nothing,
                                                              <:Field{Center, Center, Nothing}, Nothing}

        compute_vertical_flux_bc!(se_deferred.ρs, se_prognostic.ρs, se_model, se_model.architecture,
                                  boundary_condition_args(se_model)...)
        s₀ = @allowscalar interior(se_model.formulation.specific_energy)[1, 1, 1]
        pˢ_se = @allowscalar wall_air_pressure(1, 1, 1, grid, Bottom(), nothing,
                                               surface_layer_state(se_model), se_model.thermodynamic_constants)
        s_bf = se_prognostic.ρs.boundary_conditions.bottom.condition
        sˢ = @allowscalar wall_thermodynamic_value(1, 1, 1, grid, Bottom(), s_bf.formulation, s_bf,
                                                    FT(315), surface_layer_state(se_model), pˢ_se)

        apply_deferred_vertical_boundary_fluxes!(se_deferred, se_prognostic, keys(se_deferred), grid, FT(10))
        se_scheme = implicit_step_scheme(nothing, continuity_density(se_model.dynamics),
                                         se_deferred.ρs.bottom_damping, se_deferred.ρs.top_damping)
        se_scratch = implicit_step_scratch(AcousticSubstepper(grid, dynamics.time_discretization;
                                                              prognostic_momentum=se_model.momentum),
                                           se_model.timestepper.implicit_solver)
        @apply_regionally implicit_steps_in_place!([(se_prognostic.ρs, closure_scalar_index(se_model, :ρs), se_scheme, (; w=se_model.velocities.w))],
                                                    se_model.timestepper.implicit_solver, se_scratch,
                                                    se_model.closure, se_model.closure_fields, se_model.clock,
                                                    fields(se_model), FT(10), continuity_density(se_model.dynamics))
        ρᵈ₁ = @allowscalar continuity_density(se_model.dynamics)[1, 1, 1]
        s₁ = Array(interior(se_prognostic.ρs)[:, :, 1]) ./ ρᵈ₁
        @test all(s₀ .< s₁ .<= sˢ)

        # Isothermal StaticEnergy column under compression preserves s ≡ sˢ.
        Tˢ_se = FT(300)
        iso_se_heat = BulkSensibleHeatFlux(coefficient=FT(0.05), gustiness=FT(1.0), surface_temperature=Tˢ_se)
        iso_se_model = AtmosphereModel(grid; formulation=:StaticEnergy, closure=weak_closure,
                                       boundary_conditions=(; ρE=FieldBoundaryConditions(bottom=iso_se_heat)))
        set!(iso_se_model; θ=FT(300), u=FT(10))
        update_state!(iso_se_model)
        iso_se_prog = prognostic_fields(iso_se_model)
        iso_se_def = vertical_boundary_flux_storage(grid, iso_se_prog[(:ρu, :ρv, :ρs)])
        s_bf_iso = iso_se_prog.ρs.boundary_conditions.bottom.condition
        pˢ_iso_se = @allowscalar wall_air_pressure(1, 1, 1, grid, Bottom(), nothing,
                                                   surface_layer_state(iso_se_model), iso_se_model.thermodynamic_constants)
        sˢ_iso = @allowscalar wall_thermodynamic_value(1, 1, 1, grid, Bottom(), s_bf_iso.formulation, s_bf_iso,
                                                       Tˢ_se, surface_layer_state(iso_se_model), pˢ_iso_se)
        compressed_ρᵈ = CenterField(grid)
        @allowscalar for k in 1:size(grid, 3)
            ρk = continuity_density(iso_se_model.dynamics)[1, 1, k]
            interior(compressed_ρᵈ)[:, :, k] .= ρk
            interior(iso_se_prog.ρs)[:, :, k] .= sˢ_iso * ρk
        end
        fill_halo_regions!(compressed_ρᵈ)
        fill_halo_regions!(iso_se_prog.ρs)
        compute_vertical_flux_bc!(iso_se_def.ρs, iso_se_prog.ρs, iso_se_model, iso_se_model.architecture,
                                  boundary_condition_args(iso_se_model)...)
        @allowscalar begin
            interior(compressed_ρᵈ)[:, :, 1] .*= FT(1.10)
            interior(iso_se_prog.ρs)[:, :, 1] .*= FT(1.10)
        end
        fill_halo_regions!(compressed_ρᵈ)
        apply_deferred_vertical_boundary_fluxes!(iso_se_def, iso_se_prog, keys(iso_se_def), grid, FT(10))
        iso_se_scheme = implicit_step_scheme(nothing, compressed_ρᵈ,
                                             iso_se_def.ρs.bottom_damping, iso_se_def.ρs.top_damping)
        @apply_regionally implicit_steps_in_place!([(iso_se_prog.ρs, closure_scalar_index(iso_se_model, :ρs), iso_se_scheme, (; w=iso_se_model.velocities.w))],
                                                    iso_se_model.timestepper.implicit_solver, se_scratch,
                                                    iso_se_model.closure, iso_se_model.closure_fields, iso_se_model.clock,
                                                    fields(iso_se_model), FT(10), continuity_density(iso_se_model.dynamics))
        s_iso = Array(interior(iso_se_prog.ρs))[:, :, 1] ./ Array(interior(compressed_ρᵈ))[:, :, 1]
        @test isapprox(s_iso, fill(sˢ_iso, 4, 4); rtol=100 * eps(FT))
    end
end
Oceananigans.defaults.FloatType = Float64

@testset "Equal surface heating and interior cooling leave acoustic balance undisturbed" begin
    grid = RectilinearGrid(default_arch; size=6, z=(0, 600), topology=(Flat, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=0, κ=0)
    boundary_conditions = (; ρθ=FieldBoundaryConditions(bottom=FluxBoundaryCondition(0.25)))
    forcing = (; ρθ=Forcing((z, t) -> ifelse(z < 100, -0.25 / 100, 0.0)))
    model = AtmosphereModel(grid; dynamics, closure, boundary_conditions, forcing)
    set!(model; θ=300, ρ=HydrostaticallyBalancedDensity())
    update_state!(model)
    pressure = copy(interior(model.dynamics.pressure))
    time_step!(model, 10.0)
    @test maximum(abs, interior(model.dynamics.pressure) .- pressure) < 1e-8
    @test maximum(abs, interior(model.velocities.w)) < 1e-10
end

@testset "Vapor exchange at fixed humidity under compression" begin
    grid = RectilinearGrid(default_arch; size=6, z=(0, 600), topology=(Flat, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=0, κ=0)
    vapor = BulkVaporFlux(coefficient=0.05, gustiness=10, surface_temperature=300)
    boundary_conditions = (; ρqᵗ=FieldBoundaryConditions(bottom=vapor))
    model = AtmosphereModel(grid; dynamics, closure, boundary_conditions, advection=nothing)
    set!(model; θ=300, ρ=model.dynamics.reference_state.density, qᵗ=0.005)
    update_state!(model)
    Breeze.TimeSteppers.cache_advecting_state!(model)
    compute_flux_bc_tendencies!(model)
    ts = model.timestepper
    flux = deferred_vertical_boundary_fluxes(ts).ρqᵛ
    # Match the frozen wall target exactly to the air and choose a unit damping number.
    q = @allowscalar model.microphysical_fields.qᵛ[1, 1, 1]
    Δt = @allowscalar total_density(model.dynamics)[1, 1, 1] / flux.bottom_damping[1, 1, 1]
    interior(flux.bottom_explicit) .= q .* interior(flux.bottom_damping)

    # The acoustic loop compressed dry air and the explicit transport compressed vapor equally.
    initial = copy(interior(model.moisture_density))
    interior(ts.U⁰.ρqᵛ) .= initial
    interior(ts.Gⁿ.ρqᵛ) .= (0.1 / Δt) .* initial
    interior(continuity_density(model.dynamics)) .*= 1.1
    Breeze.TimeSteppers.scalar_rk3_substep!(model, Δt, ts.rounding)
    @test Array(interior(model.moisture_density)) ≈ 1.1 .* Array(initial)
end

@testset "Post-loop moisture sinks share their budget with an outward vapor flux" begin
    grid = RectilinearGrid(default_arch; size=6, z=(0, 600), topology=(Flat, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=0, κ=0)
    # In one second the surface takes 70% of the bottom-cell vapor. A sink asking
    # for another 40% must be limited against the remaining 30%.
    boundary_conditions = (; ρqᵗ=FieldBoundaryConditions(bottom=FluxBoundaryCondition(-0.07)))
    model = AtmosphereModel(grid; dynamics, closure, boundary_conditions, advection = nothing,
                            timestepper_kwargs = (; post_loop_scalar_tendencies=true))
    set!(model; θ=300, ρᵈ=model.dynamics.reference_state.density, ρqᵛ=0.001)
    maybe_prepare_first_time_step!(model, 3.0, ())
    Breeze.TimeSteppers.store_initial_state!(model)

    # Apply the same limiter as a fused microphysics kernel, before the scalar update.
    function remove_vapor!(m)
        stage = Breeze.AtmosphereModels.StageStart(m, fields -> (; fields.ρqᵛ))
        G = m.timestepper.Gⁿ.ρqᵛ
        φ = @allowscalar Breeze.AtmosphereModels.patankar_sink_fraction(1, 1, 1, G, stage, Val(:ρqᵛ), 0.0004)
        view(interior(G), :, :, 1) .-= φ * 0.0004
    end
    callback = Callback(remove_vapor!, IterationInterval(1); callsite=TendencyCallsite())
    acoustic_rk3_substep!(model, 3.0, 1 / 3, model.timestepper.rounding, (callback,))
    expected = 0.0003 - 0.0004 * Breeze.AtmosphereModels.patankar_fraction(0.0003, 1.0, 0.0004)
    @test @allowscalar(model.moisture_density[1, 1, 1]) ≈ expected
end

@testset "Frozen wall exchange balances opposite interior tendencies" begin
    grid = RectilinearGrid(default_arch; size=6, z=(0, 600), topology=(Flat, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=0, κ=0)
    wall = (; coefficient=0.02, gustiness=5, surface_temperature=305)
    boundary_conditions = (ρE = FieldBoundaryConditions(bottom=BulkSensibleHeatFlux(; wall...)),
                           ρqᵗ = FieldBoundaryConditions(bottom=BulkVaporFlux(; wall...)),
                           ρu = FieldBoundaryConditions(bottom=BulkDrag(; wall...)))
    reference = AtmosphereModel(grid; dynamics, closure, boundary_conditions)
    set!(reference; θ=300, u=2, ρ=HydrostaticallyBalancedDensity())
    update_state!(reference)
    compute_flux_bc_tendencies!(reference)
    wall_flux = deferred_vertical_boundary_fluxes(reference.timestepper)
    cooling = @allowscalar 300 * wall_flux.ρθ.bottom_damping[1, 1, 1] - wall_flux.ρθ.bottom_explicit[1, 1, 1]
    drying = @allowscalar -wall_flux.ρqᵛ.bottom_explicit[1, 1, 1]
    acceleration = @allowscalar 2 * wall_flux.ρu.bottom_damping[1, 1, 1]
    bottom_source(F) = Forcing((z, t) -> ifelse(z < 100, F, 0.0))
    for (name, bc, source) in ((:ρθ, (; ρE=boundary_conditions.ρE), cooling),
                               (:ρqᵛ, (; ρqᵗ=boundary_conditions.ρqᵗ), drying),
                               (:ρu, (; ρu=boundary_conditions.ρu), acceleration))
        forcing = NamedTuple{(name,)}((bottom_source(source),))
        model = AtmosphereModel(grid; dynamics, closure, boundary_conditions=bc, forcing)
        set!(model; θ=300, u=2, ρ=HydrostaticallyBalancedDensity())
        update_state!(model)
        pressure = copy(interior(model.dynamics.pressure))
        time_step!(model, 10.0)
        @test maximum(abs, interior(model.dynamics.pressure) .- pressure) < 1e-8
        @test maximum(abs, interior(model.velocities.w)) < 1e-10
        @test maximum(abs, interior(model.velocities.u) .- 2) < 1e-10
        @test maximum(abs, interior(model.timestepper.substepper.time_averaged_velocities.u) .- 2) < 1e-10
    end
end

function predict_scalar_tendencies!(model, Δt)
    ts = model.timestepper
    densities = Breeze.CompressibleEquations.moisture_content_densities(ts.substepper, model, ts.U⁰)
    return Breeze.CompressibleEquations.predict_scalar_diffusion!(ts.substepper, model, ts.U⁰, densities, Δt)
end

@testset "Acoustic diffusion includes interior mixing and both walls" begin
    grid = RectilinearGrid(default_arch; size=4, z=(0, 40), topology=(Flat, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    κ = 10.0
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=0, κ)
    heat = BulkSensibleHeatFlux(coefficient=0.05, gustiness=5, surface_temperature=305)
    vapor = BulkVaporFlux(coefficient=0.05, gustiness=5, surface_temperature=305)
    mixed = (ρE = FieldBoundaryConditions(bottom=FluxBoundaryCondition(100.0), top=heat),
             ρqᵗ = FieldBoundaryConditions(bottom=FluxBoundaryCondition(1e-4), top=vapor))

    for boundary_conditions in ((;), mixed)
        model = AtmosphereModel(grid; dynamics, closure, boundary_conditions, advection=nothing)
        set!(model; θ=z -> 300 + 0.01z, ρ=model.dynamics.reference_state.density, qᵗ=z -> 0.005 + 1e-5z)
        update_state!(model)
        ts = model.timestepper
        Breeze.TimeSteppers.store_initial_state!(model)
        compute_flux_bc_tendencies!(model)
        Breeze.AtmosphereModels.add_explicit_vertical_fluxes!(model)
        Δt = 10.0
        Dθ, predicted = predict_scalar_tendencies!(model, Δt)
        column(field) = vec(Array(interior(field)))
        for (name, D, density) in ((:ρθ, Dθ, continuity_density(model.dynamics)),
                                   (:ρqᵛ, predicted.Gρqᵐ.implicit, total_density(model.dynamics)))
            # Reconstruct the fluxes independently from the end of the predicted ramp.
            ρ = column(density)
            rate = column(D)
            ψ = (column(ts.U⁰[name]) .+ Δt .* (column(ts.Gⁿ[name]) .+ rate)) ./ ρ
            J = -κ .* (ρ[1:3] .+ ρ[2:4]) ./ 2 .* diff(ψ) ./ 10
            wall = deferred_vertical_boundary_fluxes(ts)[name]
            top = isnothing(wall.top_damping) ? 0.0 :
                  10 * (only(column(wall.top_damping)) * ψ[end] - only(column(wall.top_explicit)))
            @test rate ≈ -diff([0.0; J; top]) ./ 10
            @test !all(iszero, rate)
        end
    end
end

# The pressure takes the condensates' diffusion only through its liquid and ice sums. A closure that diffuses
# every condensate alike solves for the sums; the sums of a solve for each condensate are the reference.
@testset "Diffusion of condensate sums matches the sum over condensates" begin
    grid = RectilinearGrid(default_arch; size=4, z=(0, 400), topology=(Flat, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=290)
    closure = Breeze.TurbulenceClosures.TKEBasedTurbulenceClosure()
    cloud = BreezeCloudMicrophysicsExt.one_moment_cloud_microphysics_categories(Float64).parameters.cloud
    cloud_formation = NonEquilibriumCloudFormation(cloud.liquid, cloud.ice)
    microphysics = OneMomentCloudMicrophysics(; cloud_formation)
    model = AtmosphereModel(grid; dynamics, closure, microphysics)
    set!(model; θ=z -> 290 - 0.01z, u=z -> 0.1z, ρ=model.dynamics.reference_state.density, ρe=1, qᵗ=0.01,
         qᶜˡ=z -> 1e-3 * exp(-z / 100), qᶜⁱ=z -> 1e-6z, qʳ=z -> 2e-6z, qˢⁿ=z -> 1e-3 * exp(-z / 200))
    update_state!(model)
    Breeze.TimeSteppers.store_initial_state!(model)
    compute_flux_bc_tendencies!(model)
    Breeze.AtmosphereModels.add_explicit_vertical_fluxes!(model)

    CE = Breeze.CompressibleEquations
    ts = model.timestepper
    densities = CE.moisture_content_densities(ts.substepper, model, ts.U⁰)
    names = CE.condensate_field_names(model.microphysics)
    water = ts.U⁰[(CE.moisture_prognostic_name(model.microphysics), names...)]
    D = ts.substepper.scaled_thermodynamic_tendency
    predictions = map((name, G) -> CE.water_prediction(D, model, name, ts.U⁰, G, densities, water, 60.0), names, densities.Gρqᶜ)
    fractions = CE.condensate_liquid_fractions(model.microphysics, map(Val, names))
    @test CE.condensates_share_system(model, predictions)

    sums, reference = ntuple(_ -> (CenterField(grid), CenterField(grid)), 2)
    CE.predict_phase_sums!(sums..., predictions, fractions, model, 60.0)
    CE.predict_each_condensate!(reference..., predictions, fractions, model, 60.0)
    for (D, Dʳ) in zip(sums, reference)
        scale = maximum(abs, interior(Dʳ))
        @test scale > 1e-8
        @test maximum(abs, interior(D) .- interior(Dʳ)) < 1e-10 * scale
    end
end

# Isolate the implicit vapor solve with no other moisture tendency. Establish dry
# hydrostatic balance before adding equilibrium moisture, which can contain cloud.
function equilibrium_vapor_column(grid, κ, q₀, walls)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=290)
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=0, κ)
    microphysics = SaturationAdjustment(Float64; equilibrium=WarmPhaseEquilibrium())
    model = AtmosphereModel(grid; dynamics, microphysics, closure, advection = nothing,
                             boundary_conditions = (; ρqᵗ=walls))
    set!(model; θ=290, ρ=HydrostaticallyBalancedDensity())
    set!(model; qᵗ=q₀)
    update_state!(model)
    Breeze.TimeSteppers.store_initial_state!(model)
    compute_flux_bc_tendencies!(model)
    ts = model.timestepper
    fill!(parent(ts.Gⁿ.ρqᵉ), 0)
    Breeze.AtmosphereModels.add_explicit_vertical_fluxes!(model)
    return model
end

@testset "Bulk vapor exchange crosses saturation within a stage" begin
    grid = RectilinearGrid(default_arch; size=4, z=(0, 8), topology=(Flat, Flat, Bounded))
    for (q₀, humidity, exchange) in ((0.025, 0.0, 5.0), (0.005, 1.0, 1.0))
        vapor = BulkVaporFlux(coefficient=0.05, gustiness=10, surface_temperature=310,
                              surface_relative_humidity=humidity)
        model = equilibrium_vapor_column(grid, 0, q₀, FieldBoundaryConditions(bottom=vapor))
        ts = model.timestepper
        flux = deferred_vertical_boundary_fluxes(ts).ρqᵉ
        cache = flux.bottom_saturation
        ρ = @allowscalar total_density(model.dynamics)[1, 1, 1]
        q_sat = @allowscalar cache.vapor_density[1, 1, 1] / ρ
        Γ = @allowscalar cache.damping[1, 1, 1]
        q_wall = @allowscalar cache.source[1, 1, 1] / Γ
        Δt = exchange * ρ / Γ
        @test all(iszero, interior(ts.Gⁿ.ρqᵉ))
        # With no intervening transport, pressure should see exactly the vapor
        # exchange that the final solve applies, even across the cloud edge.
        _, predicted = predict_scalar_tendencies!(model, Δt)
        rate = @allowscalar predicted.Gρqᵐ.implicit[1, 1, 1]
        Breeze.TimeSteppers.scalar_rk3_substep!(model, Δt, ts.rounding)
        q = @allowscalar model.moisture_density[1, 1, 1] / ρ
        @test q ≈ q₀ + Δt * rate / ρ
        @test q > 0
        @test (q₀ - q_sat) * (q - q_sat) < 0
        @test q - q₀ ≈ exchange * (q_wall - min(q, q_sat))
    end
end

@testset "Diffusion uses the transported mass of a tracer without wall fluxes" begin
    grid = RectilinearGrid(default_arch; size=4, z=(0, 40), topology=(Flat, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=0, κ=10)
    model = AtmosphereModel(grid; dynamics, closure, tracers=:ρc, advection=nothing)
    set!(model; θ=300, ρ=model.dynamics.reference_state.density, qᵗ=0.005)
    update_state!(model)
    ts = model.timestepper
    # The lower layer gains vapor while the upper layer expands. Transport a
    # passive tracer with the resulting mass so its specific value stays uniform.
    Δt = 10.0
    copyto!(parent(ts.U⁰.ρqᵛ), parent(model.moisture_density))
    fill!(parent(ts.Gⁿ.ρqᵛ), 0)
    fill!(parent(ts.Gⁿ.ρc), 0)
    view(interior(ts.Gⁿ.ρqᵛ), :, :, 1) .= 0.002 / Δt
    dry = interior(continuity_density(model.dynamics))
    view(dry, :, :, 4) .*= 0.95
    vapor = interior(ts.U⁰.ρqᵛ) .+ Δt .* interior(ts.Gⁿ.ρqᵛ)
    mass = dry .+ vapor
    interior(ts.U⁰.ρc) .= 0.1 .* mass
    Breeze.TimeSteppers.scalar_rk3_substep!(model, Δt, ts.rounding)
    @test Array(interior(prognostic_fields(model).ρc)) ≈ 0.1 .* Array(mass)
    @test sum(interior(model.moisture_density)) ≈ sum(vapor)
end

@testset "An IMEX wall damps the prognostic density" begin
    grid = RectilinearGrid(default_arch; size=4, z=(0, 40), topology=(Flat, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=0, κ=0)
    reference = AtmosphereModel(grid; dynamics, closure)
    set!(reference; θ=300, ρ=HydrostaticallyBalancedDensity())
    target = @allowscalar thermodynamic_density(reference.formulation)[1, 1, 1]
    flux = Oceananigans.BoundaryConditions.IMEXFluxBoundaryCondition(0.1 * target, -0.1)
    boundary_conditions = (; ρθ=FieldBoundaryConditions(bottom=flux))
    model = AtmosphereModel(grid; dynamics, closure, boundary_conditions)
    set!(model; θ=300, ρ=HydrostaticallyBalancedDensity())
    update_state!(model)
    p = copy(interior(model.dynamics.pressure))
    time_step!(model, 1.0)
    @test maximum(abs, interior(model.dynamics.pressure) .- p) < 1e-8
    @test maximum(abs, interior(model.velocities.w)) < 1e-10
end

@testset "Two vapor walls conserve the water exchanged with a mixed column" begin
    faces = [0.0, 2.0, 5.0, 9.0, 11.0]
    grid = RectilinearGrid(default_arch; size=4, z=faces, topology=(Flat, Flat, Bounded))
    dry = BulkVaporFlux(coefficient=0.05, gustiness=10, surface_temperature=290, surface_relative_humidity=0)
    wet = BulkVaporFlux(coefficient=0.05, gustiness=10, surface_temperature=310)
    model = equilibrium_vapor_column(grid, 0.1, 0.025, FieldBoundaryConditions(bottom=dry, top=wet))
    ts = model.timestepper
    flux = deferred_vertical_boundary_fluxes(ts).ρqᵉ
    Δt = 10.0
    column(f) = vec(Array(interior(f)))
    ρ = column(total_density(model.dynamics))
    initial = column(model.moisture_density)
    Breeze.TimeSteppers.scalar_rk3_substep!(model, Δt, ts.rounding)
    final = column(model.moisture_density)
    function exchange(cache, k)
        vapor = min(final[k], only(column(cache.vapor_density)))
        return only(column(cache.source)) - only(column(cache.damping)) * vapor / ρ[k]
    end
    bottom = exchange(flux.bottom_saturation, 1)
    top = exchange(flux.top_saturation, 4)
    @test bottom < 0 < top
    @test all(>(0), final)
    @test sum((final .- initial) .* diff(faces)) ≈ Δt * (2 * bottom + 2 * top)
end

@testset "Acoustic compression alone preserves uniform potential temperature" begin
    grid = RectilinearGrid(default_arch; size=8, z=(0, 800), topology=(Flat, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    model = AtmosphereModel(grid; dynamics, advection=nothing)
    set!(model; θ=300, ρ=HydrostaticallyBalancedDensity(), w=z -> sinpi(z / 800))
    ρ₀ = copy(interior(continuity_density(model.dynamics)))
    time_step!(model, 0.1)
    @test maximum(abs, interior(continuity_density(model.dynamics)) .- ρ₀) > 1e-6
    @test maximum(abs, interior(model.formulation.potential_temperature) .- 300) < 1e-10
end

@testset "Without advection a potential temperature wave stays in place" begin
    grid = RectilinearGrid(default_arch; size=(16, 4), halo=(5, 5), x=(0, 16000), z=(0, 2000),
                           topology=(Periodic, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    model = AtmosphereModel(grid; dynamics, advection=nothing)
    set!(model; θ=(x, z) -> 300 + 0.5 * sinpi(x / 8000), u=20, ρ=HydrostaticallyBalancedDensity())
    θ = model.formulation.potential_temperature
    initial = copy(interior(θ))
    foreach(_ -> time_step!(model, 5.0), 1:4)
    # The wind would carry the wave by 400 m, which changes θ by up to 0.08 K.
    @test maximum(abs, interior(θ) .- initial) < 1e-3
end

# A layer of cloud in air of uniform θ, whose liquid-ice θ is lower by the latent heat of the liquid.
# The microphysics leaves the liquid alone within a step.
function cloud_layer_model(discretization)
    grid = RectilinearGrid(default_arch; size=20, z=(0, 1000), topology=(Flat, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    closure = VerticalScalarDiffusivity(discretization; ν=0, κ=20)
    constants = ThermodynamicConstants(Float64; saturation_vapor_pressure=TetensFormula(Float64))
    model = AtmosphereModel(grid; dynamics, closure, microphysics=DCMIP2016KesslerMicrophysics(),
                            thermodynamic_constants=constants)
    set!(model; θ=300, ρ=HydrostaticallyBalancedDensity(), qᵛ=0)
    ρᵈ = Array(interior(continuity_density(model.dynamics)))
    Π = Array(interior(model.temperature)) ./ 300
    z = reshape(collect(znodes(grid, Center())), 1, 1, :)
    qˡ = @. 1e-3 * exp(-((z - 525) / 60)^2)
    ℒ, cᵖ = constants.liquid.reference_latent_heat, constants.dry_air.heat_capacity
    set!(model; ρqᶜˡ = ρᵈ .* qˡ, ρθ = ρᵈ .* (300 .- ℒ ./ (cᵖ .* Π) .* qˡ))
    return model
end

@testset "Acoustic loop feels the diffusion of condensate with that of heat" begin
    # Mixing the layer moves liquid and liquid-ice θ in opposite senses, whose pressures nearly
    # cancel. Predicting only the second makes a sound wave of 10⁻³ m/s.
    vertical_velocity(discretization) = (model = cloud_layer_model(discretization); time_step!(model, 2.0);
                                         Array(interior(model.velocities.w)))
    explicit = vertical_velocity(ExplicitTimeDiscretization())
    implicit = vertical_velocity(VerticallyImplicitTimeDiscretization())
    @test maximum(abs, implicit .- explicit) < 5e-5
end

@testset "Predicted drag balances the pressure gradient of a steady flow" begin
    grid = RectilinearGrid(default_arch; size=(8, 4), halo=(5, 5), x=(0, 8000), z=(0, 40),
                           topology=(Periodic, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    closure = VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν=0, κ=0)
    drag = BulkDrag(coefficient=0.05, gustiness=10, surface_temperature=300)
    model = AtmosphereModel(grid; dynamics, closure, boundary_conditions=(; ρu=FieldBoundaryConditions(bottom=drag)))
    ρᵣ = Array(interior(model.dynamics.reference_state.density))
    wave = reshape([1 + 1e-6 * cospi(i / 4) for i in 1:8], 8, 1, 1)
    set!(model; θ=300, ρ=ρᵣ .* wave)
    update_state!(model)
    compute_flux_bc_tendencies!(model)
    ts = model.timestepper
    damping = deferred_vertical_boundary_fluxes(ts).ρu.bottom_damping

    # The bottom layer moves at the speed whose drag balances the pressure gradient.
    ∂x_p = Field(KernelFunctionOperation{Face, Center, Center}(Breeze.AtmosphereModels.x_pressure_gradient, grid, model.dynamics))
    compute!(∂x_p)
    force = -Array(interior(∂x_p))[:, 1, 1]
    γ = Array(interior(damping))[:, 1, 1] ./ Array(interior(total_density(model.dynamics)))[:, 1, 1]
    ρu = zeros(8, 1, 4)
    ρu[:, 1, 1] .= force ./ γ
    set!(model; ρu)

    # Over five damping times the drag stays what it is, rather than decaying with the flow.
    Δt = 5 / maximum(γ)
    maybe_prepare_first_time_step!(model, Δt, ())
    Breeze.TimeSteppers.store_initial_state!(model)
    compute_flux_bc_tendencies!(model)
    D = ts.substepper.predicted_stress
    Breeze.CompressibleEquations.predict_stress!(D, ts.substepper, model, ts.U⁰, Δt)
    @test Array(interior(D.ρu))[:, 1, 1] ≈ -force rtol=1e-3
end
