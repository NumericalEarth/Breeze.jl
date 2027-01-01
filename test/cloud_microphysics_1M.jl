include(joinpath(@__DIR__, "setup.jl"))

#####
##### OneMomentCloudMicrophysics: construction, processes, sedimentation, positivity, the number
##### concentration diagnostic, and the reference state of precipitating microphysics. The tests share
##### their one-moment models, so they are in one file, where those compile once.
#####

using Breeze
using Breeze.AtmosphereModels: microphysical_velocities, sedimentation_velocity, condensate_liquid_fraction,
                               total_density, continuity_density, standard_pressure,
                               implicit_advection_velocities, density_weighted_advection_diagonal,
                               implicit_advection_density, implicit_step_scheme, closure_scalar_index,
                               liquid_fraction_content, specific_prognostic_moisture
using Breeze.Thermodynamics: MoistureMassFractions, LiquidIcePotentialTemperatureState,
                             LiquidIceDensityState, StaticEnergyState, mixture_gas_constant
using CloudMicrophysics
using CloudMicrophysics.Microphysics1M: conv_q_lcl_to_q_rai, accretion
using CloudMicrophysics.Parameters: CloudLiquid, CloudIce, Microphysics1MParams
using GPUArraysCore: @allowscalar
using Oceananigans
using Test

BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
using .BreezeCloudMicrophysicsExt: OneMomentCloudMicrophysics
using Breeze.Microphysics: ConstantRateCondensateFormation

using Oceananigans.BoundaryConditions: ImpenetrableBoundaryCondition, fill_halo_regions!
using Oceananigans.TimeSteppers: update_state!, implicit_step!
using Oceananigans: fields
using Oceananigans.Fields: ZeroField, ZFaceField
using Oceananigans.Operators: ℑzᵃᵃᶠ
using Oceananigans.Advection: materialize_advection, adapt_advection_order

# The grid size of every model that does not need another. The size is part of the type of the fields, so a
# test on a grid of another size compiles its whole model again, even where an earlier test has the same model.
const shared_size = (2, 2, 8)

struct MockSurfaceFluxTransportModel{G, D, V, M, A, S, W}
    grid :: G
    dynamics :: D
    velocities :: V
    microphysical_fields :: M
    advection :: A
    sedimentation :: S
    transport_w :: W
end

Breeze.AtmosphereModels.transport_velocities(model::MockSurfaceFluxTransportModel) =
    (; u = ZeroField(), v = ZeroField(), w = model.transport_w)

# Synthetic condensate contents for the sedimentation coupling tests, passed in place of the
# formulation so that `condensate_content` dispatches to them: a uniform content with no
# enthalpy contrast, and contents indexed by the cell that identify the cell each flux draws its
# enthalpy from and the cell that converts it.
struct UniformContent{FT}
    χ :: FT
end
struct EnthalpyContent end
struct LocalContent end
struct GeneralContent end

@inline Breeze.AtmosphereModels.condensate_content(i, j, k, grid, content::UniformContent, args...) =
    (; χ = (content.χ, zero(content.χ)), h = (zero(content.χ), zero(content.χ)), ∂φ∂h = one(content.χ))

@inline function Breeze.AtmosphereModels.condensate_content(i, j, k, grid, ::EnthalpyContent, args...)
    FT = eltype(grid)
    return (; χ = (FT(k), FT(10k)), h = (FT(k), FT(10k)), ∂φ∂h = one(FT))
end

@inline function Breeze.AtmosphereModels.condensate_content(i, j, k, grid, ::LocalContent, args...)
    FT = eltype(grid)
    return (; χ = (FT(k), FT(10k)), h = (zero(FT), zero(FT)), ∂φ∂h = one(FT))
end

@inline function Breeze.AtmosphereModels.condensate_content(i, j, k, grid, ::GeneralContent, args...)
    FT = eltype(grid)
    return (; χ = (FT(k), FT(10k)), h = (FT(k^2), FT(-k)), ∂φ∂h = FT(1) / 2)
end

#####
##### One-moment microphysics tests
#####

@testset "OneMomentCloudMicrophysics construction [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    # Default construction (non-equilibrium)
    μ1 = OneMomentCloudMicrophysics()
    @test μ1 isa BulkMicrophysics
    @test μ1.cloud_formation isa NonEquilibriumCloudFormation
    @test μ1.cloud_formation.liquid isa ConstantRateCondensateFormation
    @test μ1.cloud_formation.ice === nothing
    @test μ1.categories.parameters isa Microphysics1MParams
    @test μ1.categories.hydrometeor_velocities.blk1m === μ1.categories.parameters.terminal_velocity
    @test μ1.categories.freezing_temperature === FT(273.15)

    converted_categories = BreezeCloudMicrophysicsExt.one_moment_cloud_microphysics_categories(
        FT;
        freezing_temperature = 273,
    )
    @test converted_categories.freezing_temperature === FT(273)

    # Disabled formation options materialize as zero-rate Breeze models.
    disabled_microphysics = Microphysics1MParams(
        FT;
        cloud_liquid_formation = nothing,
        cloud_ice_formation = nothing,
    )
    disabled_categories = BreezeCloudMicrophysicsExt.one_moment_cloud_microphysics_categories(
        FT;
        parameters = disabled_microphysics,
    )
    μ1_disabled = OneMomentCloudMicrophysics(FT; categories = disabled_categories)
    @test iszero(μ1_disabled.cloud_formation.liquid.rate)
    @test μ1_disabled.cloud_formation.ice === nothing

    disabled_mixed_formation = NonEquilibriumCloudFormation(nothing, CloudIce(FT))
    μ1_disabled_mixed = OneMomentCloudMicrophysics(
        FT;
        categories = disabled_categories,
        cloud_formation = disabled_mixed_formation,
    )
    @test iszero(μ1_disabled_mixed.cloud_formation.ice.rate)

    μ1_vertical = OneMomentCloudMicrophysics(FT;
                                             negative_moisture_correction = Breeze.AtmosphereModels.VerticalBorrowing())
    @test μ1_vertical.negative_moisture_correction isa Breeze.AtmosphereModels.VerticalBorrowing

    # Mixed-phase non-equilibrium
    μ1_mixed = OneMomentCloudMicrophysics(cloud_formation = NonEquilibriumCloudFormation(nothing, ConstantRateCondensateFormation(FT(0))))
    @test μ1_mixed.cloud_formation.ice isa ConstantRateCondensateFormation

    # Check prognostic fields for non-equilibrium
    prog_fields = Breeze.AtmosphereModels.prognostic_field_names(μ1)
    @test :ρqᶜˡ in prog_fields
    @test :ρqʳ in prog_fields
end

# Precision of CloudMicrophysics parameters should match that of Breeze model fields
@testset "Accretion options stored at another precision [$(FT)]" for FT in all_float_types()
    other_FT = FT === Float32 ? Float64 : Float32

    parameters = Microphysics1MParams(FT)

    # Accretion parameter values stored at another precision than the model fields
    process_params = merge(parameters.process_params,
                           (cloud_liquid_rain_accretion = (; e = other_FT(0.8)),
                            cloud_ice_rain_accretion = (; e = other_FT(1)),
                            rain_snow_accretion = (; e = other_FT(1), coeff_disp = other_FT(0.2))))
    cloud_liquid = parameters.cloud.liquid
    cloud_ice = parameters.cloud.ice
    rain = parameters.precip.rain
    snow = parameters.precip.snow
    rain_velocity = parameters.terminal_velocity.rain
    snow_velocity = parameters.terminal_velocity.snow

    qᶜ = FT(1e-4)
    qᵖ = FT(1e-5)
    ρ = FT(1)

    Sᵃᶜᶜ = BreezeCloudMicrophysicsExt.cloud_precipitation_accretion(
        process_params.cloud_liquid_rain_accretion, cloud_liquid, rain, rain_velocity, qᶜ, qᵖ, ρ)
    @test Sᵃᶜᶜ isa FT

    Sᵃᶜᶜʳⁱ = BreezeCloudMicrophysicsExt.rain_sink_accretion(
        process_params.cloud_ice_rain_accretion, rain, cloud_ice, rain_velocity, qᶜ, qᵖ, ρ)
    @test Sᵃᶜᶜʳⁱ isa FT

    Sʳˢ = BreezeCloudMicrophysicsExt.rain_snow_accretion(
        process_params.rain_snow_accretion, snow, rain, snow_velocity, rain_velocity, qᶜ, qᵖ, ρ)
    @test Sʳˢ isa FT
end

@testset "OneMomentCloudMicrophysics with SaturationAdjustment [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    # Warm-phase saturation adjustment
    cloud_formation_warm = SaturationAdjustment(FT; equilibrium=WarmPhaseEquilibrium())
    μ1_warm = OneMomentCloudMicrophysics(FT; cloud_formation=cloud_formation_warm)
    @test μ1_warm.cloud_formation isa SaturationAdjustment
    @test μ1_warm.cloud_formation.equilibrium isa WarmPhaseEquilibrium

    prog_fields_warm = Breeze.AtmosphereModels.prognostic_field_names(μ1_warm)
    @test :ρqʳ in prog_fields_warm
    @test :ρqᶜˡ ∉ prog_fields_warm

    # Mixed-phase saturation adjustment
    cloud_formation_mixed = SaturationAdjustment(FT; equilibrium=MixedPhaseEquilibrium(FT))
    μ1_mixed = OneMomentCloudMicrophysics(FT; cloud_formation=cloud_formation_mixed)
    @test μ1_mixed.cloud_formation.equilibrium isa MixedPhaseEquilibrium

    prog_fields_mixed = Breeze.AtmosphereModels.prognostic_field_names(μ1_mixed)
    @test :ρqʳ in prog_fields_mixed
    @test :ρqˢⁿ in prog_fields_mixed
end

@testset "OneMomentCloudMicrophysics non-equilibrium time-stepping [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 1_000), y=(0, 1_000), z=(0, 1_000))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, microphysics)

    set!(model; θ=300, qᵗ=0.015)

    @test haskey(model.microphysical_fields, :ρqᶜˡ)
    @test haskey(model.microphysical_fields, :ρqʳ)
    @test haskey(model.microphysical_fields, :qᶜˡ)
    @test haskey(model.microphysical_fields, :qʳ)

    test_kernel_functions_inferred(model)

    # Single time step (reduced from 6 iterations)
    time_step!(model, 1)
    @test model.clock.time == 1
    @test model.clock.iteration == 1
end

@testset "OneMomentCloudMicrophysics saturation adjustment time-stepping [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 1_000), y=(0, 1_000), z=(0, 1_000))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    cloud_formation = SaturationAdjustment(FT; equilibrium=WarmPhaseEquilibrium())
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
    model = AtmosphereModel(grid; dynamics, microphysics)

    set!(model; θ=300, qᵗ=0.015)

    @test haskey(model.microphysical_fields, :ρqʳ)
    @test haskey(model.microphysical_fields, :qᶜˡ)
    @test haskey(model.microphysical_fields, :qʳ)

    # Single time step (reduced from 6 iterations)
    time_step!(model, 1)
    @test model.clock.time == 1
end

@testset "OneMomentCloudMicrophysics mixed-phase time-stepping [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 1_000), y=(0, 1_000), z=(0, 1_000))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    cloud_formation = SaturationAdjustment(FT; equilibrium=MixedPhaseEquilibrium(FT))
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
    model = AtmosphereModel(grid; dynamics, microphysics)

    set!(model; θ=300, qᵗ=0.015)

    @test haskey(model.microphysical_fields, :ρqʳ)
    @test haskey(model.microphysical_fields, :ρqˢⁿ)
    @test haskey(model.microphysical_fields, :qᶜˡ)
    @test haskey(model.microphysical_fields, :qᶜⁱ)

    # Single time step (reduced from 6 iterations)
    time_step!(model, 1)
    @test model.clock.time == 1
end

@testset "OneMomentCloudMicrophysics precipitation rate diagnostic [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 1_000), y=(0, 1_000), z=(0, 1_000))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    # Test non-equilibrium scheme only (saturation adjustment is tested elsewhere)
    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, microphysics)
    set!(model; θ=300, qᵗ=0.015)
    time_step!(model, 1)

    P = precipitation_rate(model, :liquid)
    @test P isa Field
    compute!(P)
    @test isfinite(maximum(P))

    P_ice = precipitation_rate(model, :ice)
    @test P_ice === nothing
end

@testset "NonEquilibriumCloudFormation construction [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    cloud_formation_default = NonEquilibriumCloudFormation(CloudLiquid(FT), nothing)
    @test cloud_formation_default.liquid isa CloudLiquid
    @test cloud_formation_default.ice === nothing

    cloud_formation_mixed = NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT))
    @test cloud_formation_mixed.liquid isa CloudLiquid
    @test cloud_formation_mixed.ice isa CloudIce

    μ1 = OneMomentCloudMicrophysics(FT; cloud_formation=cloud_formation_default)
    @test μ1.cloud_formation isa NonEquilibriumCloudFormation
    @test μ1.cloud_formation.liquid.rate == inv(FT(10.0))
end

@testset "Setting specific microphysical variables [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, microphysics)

    ρᵣ = @allowscalar reference_state.density[1, 1, 1]

    qᶜˡ_value = FT(0.001)
    qʳ_value = FT(0.002)
    set!(model; θ=300, qᵗ=0.020, qᶜˡ=qᶜˡ_value, qʳ=qʳ_value)

    @test @allowscalar model.microphysical_fields.ρqᶜˡ[1, 1, 1] ≈ ρᵣ * qᶜˡ_value
    @test @allowscalar model.microphysical_fields.ρqʳ[1, 1, 1] ≈ ρᵣ * qʳ_value
    @test @allowscalar model.microphysical_fields.qᶜˡ[1, 1, 1] ≈ qᶜˡ_value
    @test @allowscalar model.microphysical_fields.qʳ[1, 1, 1] ≈ qʳ_value

    time_step!(model, 1)
    @test model.clock.iteration == 1
end

@testset "Bottom precipitation flux diagnostic [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    dynamics = CompressibleDynamics(ExplicitTimeStepping(); reference_potential_temperature=300)

    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, microphysics)

    set!(model; ρ = 2, θ = 300, qᵗ = 0.020, qᶜˡ = 0.0001, qʳ = 0.005,
         enforce_mass_conservation = false)

    production = precipitation_rate(model, :liquid)
    compute!(production)

    parameters = microphysics.categories.parameters
    qᶜˡ = @allowscalar model.microphysical_fields.qᶜˡ[1, 1, 1]
    qʳ = @allowscalar model.microphysical_fields.qʳ[1, 1, 1]
    ρ = @allowscalar total_density(model.dynamics)[1, 1, 1]
    accretion_params = parameters.process_params.cloud_liquid_rain_accretion
    expected_production =
        conv_q_lcl_to_q_rai(parameters.processes.rain_autoconversion, parameters, nothing, (; q_lcl = qᶜˡ), (; w = zero(qᶜˡ))) +
        accretion(parameters.cloud.liquid, parameters.precip.rain, parameters.terminal_velocity.rain,
                  accretion_params.e, qᶜˡ, qʳ, ρ)
    @test @allowscalar production[1, 1, 1] ≈ expected_production

    spf = bottom_precipitation_flux(model)
    @test spf isa Field
    compute!(spf)

    # The bottom precipitation flux uses the advection scheme's face reconstruction.
    # For uniform condensate fields with Centered(order=2) advection, each
    # face-reconstructed tracer equals its cell-center value. The density is
    # face-interpolated (ℑz) to match the advection operator.
    wᶜˡ = @allowscalar model.microphysical_fields.wᶜˡ[1, 1, 1]
    wʳ = @allowscalar model.microphysical_fields.wʳ[1, 1, 1]
    qᶜˡ = @allowscalar model.microphysical_fields.qᶜˡ[1, 1, 1]
    qʳ = @allowscalar model.microphysical_fields.qʳ[1, 1, 1]
    ρ_face = @allowscalar ℑzᵃᵃᶠ(1, 1, 1, grid, total_density(model.dynamics))
    ρ_reference_face = @allowscalar ℑzᵃᵃᶠ(1, 1, 1, grid, model.dynamics.reference_state.density)
    expected_flux = -ρ_face * (wᶜˡ * qᶜˡ + wʳ * qʳ)

    # A supplied `ρ` is the total density: `set!` weights the specific condensate inputs by it
    # and backs out the dry density ρᵈ = ρ − Σρqˣ, so the total density stays the supplied value.
    @test ρ_face ≈ FT(2)
    @test !isapprox(ρ_face, ρ_reference_face)
    @test @allowscalar spf[1, 1] ≈ expected_flux
    @test @allowscalar spf[1, 1] > 0
end

@testset "Bounds-preserving WENO bottom precipitation flux [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    # The limiter is computed in the first horizontal halo layer, so WENO(order=5) needs halo 4.
    grid = RectilinearGrid(default_arch; size=(6, 6, 6), halo=(4, 4, 4), extent=(100, 100, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)
    microphysics = OneMomentCloudMicrophysics()
    scalar_advection = (; ρqʳ = WENO(FT; order=5, bounds=(0, 1)))
    model = AtmosphereModel(grid; dynamics, microphysics, scalar_advection)

    set!(model; θ=300, qᵗ=0.020, qᶜˡ=0, qʳ=0.001)
    flux = bottom_precipitation_flux(model)
    compute!(flux)

    wʳ = @allowscalar model.microphysical_fields.wʳ[1, 1, 1]
    qʳ = @allowscalar model.microphysical_fields.qʳ[1, 1, 1]
    ρ_face = @allowscalar ℑzᵃᵃᶠ(1, 1, 1, grid, total_density(model.dynamics))
    @test @allowscalar flux[1, 1] ≈ -ρ_face * wʳ * qʳ
end

@testset "Adaptive implicit sedimentation includes boundary outflow [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(6, 6, 6), extent=(100, 100, 1))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)
    microphysics = OneMomentCloudMicrophysics()
    adaptive_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl=0.5)
    scalar_advection = (; ρqʳ = WENO(FT; order=5, time_discretization=adaptive_discretization))
    model = AtmosphereModel(grid; dynamics, microphysics, scalar_advection)

    set!(model; θ=300, qᵗ=0.020, qᶜˡ=0, qʳ=0.001)
    advection = model.advection.ρqʳ
    td = Oceananigans.TimeSteppers.time_discretization(advection)
    Δt = FT(10)
    td.Δt[] = Δt

    velocities = implicit_advection_velocities(model.dynamics, model.velocities, :ρqʳ,
                                                model.microphysics, model.microphysical_fields)
    ρ = total_density(model.dynamics)

    # The Breeze-owned seam every scalar's implicit solve passes through (see
    # `DensityWeightedImplicitOperator`): with the bottom face unmasked, the outflow term makes
    # the bottom-cell diagonal positive, where the impermeable upstream coefficient vanishes.
    diagonal = @allowscalar density_weighted_advection_diagonal(1, 1, 1, grid, advection, velocities.w,
                                                                Δt, Center(), Center(), Center(), ρ)
    @test diagonal > 0

    flux = bottom_precipitation_flux(model)
    compute!(flux)
    wʳ = @allowscalar model.microphysical_fields.wʳ[1, 1, 1]
    qʳ = @allowscalar model.microphysical_fields.qʳ[1, 1, 1]
    ρ_face = @allowscalar ℑzᵃᵃᶠ(1, 1, 1, grid, ρ)
    @test @allowscalar flux[1, 1] ≈ -ρ_face * wʳ * qʳ
end

@testset "Adaptive implicit sedimentation heat follows the solved mass [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    Nz = 8
    Δz = FT(20)
    grid = RectilinearGrid(default_arch; size=Nz, z=(0, Nz * Δz), topology=(Flat, Flat, Bounded))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)
    microphysics = OneMomentCloudMicrophysics()
    adaptive_discretization = AdaptiveVerticallyImplicitDiscretization(FT; cfl=0.5)
    scalar_advection = (; ρqʳ = WENO(FT; order=5, time_discretization=adaptive_discretization))
    model = AtmosphereModel(grid; dynamics, microphysics, scalar_advection)
    μ = model.microphysical_fields

    # A rain shaft above a dry lower half, falling at 8 m/s through 20 m cells over 10 s: a fall
    # Courant number of 4, of which the explicit fraction carries 1/8 and the solve the rest.
    Δt = FT(10)
    w₀ = FT(-8)
    set!(model; θ=300, qᵗ=0.005, qᶜˡ=0, qʳ=z -> ifelse(z > Nz * Δz / 2, FT(1e-3), FT(0)))
    set!(μ.wʳ, z -> ifelse(z < Nz * Δz, w₀, FT(0)))
    set!(μ.wᶜˡ, 0)
    td = Oceananigans.TimeSteppers.time_discretization(model.advection.ρqʳ)
    td.Δt[] = Δt

    # The rain's implicit solve, exactly as the time steppers issue it
    ρqʳ = μ.ρqʳ
    ρqʳ⁰ = Array(interior(ρqʳ, 1, 1, :))
    implicit_step!(ρqʳ, model.timestepper.implicit_solver, model.closure, model.closure_fields,
                   closure_scalar_index(model, :ρqʳ), model.clock, fields(model), Δt,
                   implicit_step_scheme(model.advection.ρqʳ),
                   implicit_advection_velocities(model.dynamics, model.velocities, :ρqʳ, model.microphysics, μ),
                   implicit_advection_density(model.dynamics, model.formulation, :ρqʳ))
    Δρqʳ = Array(interior(ρqʳ, 1, 1, :)) .- ρqʳ⁰

    # Nothing enters through the top, so the top cell only drains: backward Euler leaves it
    # 1 / (1 + C) of its rain at the face-weighted implicit Courant number C, where an estimate at
    # the pre-solve state, C q, overstates the loss by the factor 1 + C.
    ρ = total_density(model.dynamics)
    ρᶠ = @allowscalar ℑzᵃᵃᶠ(1, 1, Nz, grid, ρ)
    ρᶜ = @allowscalar ρ[1, 1, Nz]
    α = -w₀ * Δt / Δz
    C = α * (1 - FT(0.5) / α) * ρᶠ / ρᶜ
    @test C > 3
    @test Δρqʳ[Nz] ≈ -C / (1 + C) * ρqʳ⁰[Nz]

    # With a uniform synthetic content and enthalpy (no sensible heat moves between cells), the
    # heat the post-solve step moves is χ times the mass the solve moved, cell by cell (the
    # anelastic continuity-to-total density ratio is one), outflow through the bottom included,
    # so the column loses deficit with the rain that leaves.
    χ = FT(-2500)
    uniform_content = UniformContent(χ)
    ρθ = model.formulation.potential_temperature_density
    ρθ⁰ = Array(interior(ρθ, 1, 1, :))
    Breeze.AtmosphereModels.implicit_sedimentation_step!(model, Δt, model.velocities, uniform_content)
    Δρθ = Array(interior(ρθ, 1, 1, :)) .- ρθ⁰
    @test Δρθ ≈ χ .* Δρqʳ
    @test sum(Δρqʳ) < 0
    @test sum(Δρθ) > 0

    # With resolved transport and diffusion in the solves as well, the order matters: adding the
    # content to ρθ* before ρθ's solve keeps ρθ = χ ρqʳ exactly for a uniform content, adding it
    # after exempts it from the transport and diffusion that acted on the rest of ρθ (see
    # `implicit_sedimentation_step!`). Here the resolved Courant number is one (half of it
    # implicit), the fall Courant number 1.5 (four fifths of it implicit), and κ Δt / Δz² = 1/4.
    adaptive() = WENO(FT; order=5, time_discretization=AdaptiveVerticallyImplicitDiscretization(FT; cfl=0.5))
    transport_model = AtmosphereModel(grid; dynamics, microphysics,
                                      closure = ScalarDiffusivity(VerticallyImplicitTimeDiscretization(); κ=10),
                                      scalar_advection = (; ρθ = adaptive(), ρqʳ = adaptive()))
    μₜ = transport_model.microphysical_fields
    set!(transport_model; θ=300, qᵗ=0.005, qᶜˡ=0, qʳ=z -> ifelse(z > Nz * Δz / 2, FT(1e-3), FT(0)))
    set!(μₜ.wʳ, z -> ifelse(z < Nz * Δz, FT(-3), FT(0)))
    set!(μₜ.wᶜˡ, 0)
    set!(transport_model.velocities.w, z -> ifelse(0 < z < Nz * Δz, FT(-2), FT(0)))
    for name in (:ρθ, :ρqʳ)
        Oceananigans.TimeSteppers.time_discretization(transport_model.advection[name]).Δt[] = Δt
    end

    ρqʳₜ = μₜ.ρqʳ
    ρθₜ = transport_model.formulation.potential_temperature_density
    ρqʳₜ⁰ = CenterField(grid)
    set!(ρqʳₜ⁰, ρqʳₜ)
    interior(ρθₜ) .= χ .* interior(ρqʳₜ)

    solve!(name, u) = implicit_step!(u, transport_model.timestepper.implicit_solver, transport_model.closure,
                                     transport_model.closure_fields, closure_scalar_index(transport_model, name),
                                     transport_model.clock, fields(transport_model), Δt,
                                     implicit_step_scheme(transport_model.advection[name]),
                                     implicit_advection_velocities(transport_model.dynamics, transport_model.velocities,
                                                                   name, transport_model.microphysics, μₜ),
                                     implicit_advection_density(transport_model.dynamics, transport_model.formulation, name))

    # The order the time steppers issue: the tracer's solve, the content of the mass it moved,
    # the thermodynamic variable's solve.
    solve!(:ρqʳ, ρqʳₜ)
    Breeze.AtmosphereModels.implicit_sedimentation_step!(transport_model, Δt, transport_model.velocities, uniform_content)
    solve!(:ρθ, ρθₜ)
    ρqʳ¹ = Array(interior(ρqʳₜ, 1, 1, :))
    moved = maximum(abs.(χ .* (ρqʳ¹ .- Array(interior(ρqʳₜ⁰, 1, 1, :)))))
    @test moved > 0
    @test Array(interior(ρθₜ, 1, 1, :)) ≈ χ .* ρqʳ¹

    # The reverse order leaves the moved content out of the transport that acted on the rest of ρθ.
    interior(ρθₜ) .= χ .* interior(ρqʳₜ⁰)
    solve!(:ρθ, ρθₜ)
    Breeze.AtmosphereModels.implicit_sedimentation_step!(transport_model, Δt, transport_model.velocities, uniform_content)
    @test maximum(abs.(Array(interior(ρθₜ, 1, 1, :)) .- χ .* ρqʳ¹)) > moved / 10

    # The step is wired into both time steppers: one step with the fall speed above the
    # explicit CFL leaves finite fields on the anelastic SSP path ...
    time_step!(model, Δt)
    @test all(isfinite, interior(ρθ))
    @test all(isfinite, interior(ρqʳ))

    # ... and on the compressible acoustic path. There the thermodynamic variable's implicit
    # vertical transport is solved inside the acoustic substep loop, before the tracers' solves,
    # so the content moved after them takes only the post-loop diffusion solve: a change of the
    # finite-step splitting (first order in Δt), while the mass the content follows and the water
    # budget are unchanged; no energy-conservation statement is implied. At the
    # operator level the step moves χ times the mass the tracer's solve moved, weighted by the
    # cell's dry mass fraction, with a nonzero implicit remainder.
    acoustic_grid = RectilinearGrid(default_arch; size=Nz, z=(0, 800), topology=(Flat, Flat, Bounded))
    acoustic_dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    acoustic_advection = (; ρqʳ = WENO(FT; order=5, time_discretization=AdaptiveVerticallyImplicitDiscretization(FT; cfl=0.05)))
    acoustic_model = AtmosphereModel(acoustic_grid; dynamics=acoustic_dynamics, microphysics=OneMomentCloudMicrophysics(),
                                     scalar_advection=acoustic_advection)
    set!(acoustic_model; ρ=acoustic_model.dynamics.reference_state.density, θ=300, qᵗ=0.005, qᶜˡ=0,
         qʳ=z -> ifelse(z > 400, FT(1e-3), FT(0)))
    μₐ = acoustic_model.microphysical_fields
    Δtₐ = FT(10)
    Oceananigans.TimeSteppers.time_discretization(acoustic_model.advection.ρqʳ).Δt[] = Δtₐ
    ρqʳₐ⁰ = Array(interior(μₐ.ρqʳ, 1, 1, :))
    implicit_step!(μₐ.ρqʳ, acoustic_model.timestepper.implicit_solver, acoustic_model.closure,
                   acoustic_model.closure_fields, closure_scalar_index(acoustic_model, :ρqʳ),
                   acoustic_model.clock, fields(acoustic_model), Δtₐ,
                   implicit_step_scheme(acoustic_model.advection.ρqʳ),
                   implicit_advection_velocities(acoustic_model.dynamics, acoustic_model.velocities, :ρqʳ,
                                                 acoustic_model.microphysics, μₐ),
                   implicit_advection_density(acoustic_model.dynamics, acoustic_model.formulation, :ρqʳ))
    Δρqʳₐ = Array(interior(μₐ.ρqʳ, 1, 1, :)) .- ρqʳₐ⁰
    @test maximum(abs.(Δρqʳₐ)) > 0
    ρθₐ = acoustic_model.formulation.potential_temperature_density
    ρθₐ⁰ = Array(interior(ρθₐ, 1, 1, :))
    Breeze.AtmosphereModels.implicit_sedimentation_step!(acoustic_model, Δtₐ, acoustic_model.velocities, uniform_content)
    Δρθₐ = Array(interior(ρθₐ, 1, 1, :)) .- ρθₐ⁰
    qᵈₐ = Array(interior(continuity_density(acoustic_model.dynamics), 1, 1, :)) ./
          Array(interior(total_density(acoustic_model.dynamics), 1, 1, :))
    @test Δρθₐ ≈ qᵈₐ .* χ .* Δρqʳₐ

    # A full acoustic step at that fall Courant number leaves finite fields.
    interior(μₐ.ρqʳ, 1, 1, :) .= Oceananigans.on_architecture(default_arch, ρqʳₐ⁰)
    interior(ρθₐ, 1, 1, :) .= Oceananigans.on_architecture(default_arch, ρθₐ⁰)
    update_state!(acoustic_model)
    time_step!(acoustic_model, Δtₐ)
    @test all(isfinite, interior(acoustic_model.formulation.potential_temperature_density))
    @test all(isfinite, interior(acoustic_model.microphysical_fields.ρqʳ))
end

@testset "Adaptive implicit sedimentation heat follows the solved mass after an acoustic loop [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    Nz = 8
    Δz = FT(100)
    Δt = FT(10)
    grid = RectilinearGrid(default_arch; size=Nz, z=(0, Nz * Δz), topology=(Flat, Flat, Bounded))
    adaptive = AdaptiveVerticallyImplicitDiscretization(FT; cfl=0.05)
    column(f) = Array(interior(f, 1, 1, :))

    # The scalar update of one acoustic stage, with no explicit tendency, after a loop that changed the
    # dry density by the factor `compression`: the total density is still that of the stage entry.
    for ε in (0, FT(1e-2))
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
        scalar_advection = (; ρqʳ = WENO(FT; order=5, time_discretization=adaptive))
        model = AtmosphereModel(grid; dynamics, microphysics=OneMomentCloudMicrophysics(FT), scalar_advection,
                                timestepper=:AcousticRungeKutta3)
        set!(model; ρ=model.dynamics.reference_state.density, θ=300, qᵗ=0.005, qᶜˡ=0,
             qʳ=z -> ifelse(z > Nz * Δz / 2, FT(1e-3), FT(0)))
        Oceananigans.TimeSteppers.time_discretization(model.advection.ρqʳ).Δt[] = Δt

        ts = model.timestepper
        for name in keys(ts.U⁰)
            parent(ts.U⁰[name]) .= parent(Oceananigans.prognostic_fields(model)[name])
            parent(ts.Gⁿ[name]) .= 0
        end
        Breeze.TimeSteppers.cache_advecting_state!(model)

        ρᵈ = continuity_density(model.dynamics)
        qᵈ = column(ρᵈ) ./ column(total_density(model.dynamics)) # unchanged by the loop
        compression = CenterField(grid)
        set!(compression, z -> 1 + ε * cospi(z / (Nz * Δz)))
        interior(ρᵈ) .*= interior(compression)
        fill_halo_regions!(ρᵈ)

        μ = model.microphysical_fields
        ρθ = model.formulation.potential_temperature_density
        ρqʳ⁰ = column(μ.ρqʳ)
        ρθ⁰ = column(ρθ)
        Breeze.TimeSteppers.scalar_substep!(model, Δt, Δt, Breeze.RoundToNearest())
        Breeze.TimeSteppers.acoustic_stage_implicit_solves!(model, Δt)
        Δρqʳ = column(μ.ρqʳ) .- ρqʳ⁰
        Δρθ = column(ρθ) .- ρθ⁰
        @test maximum(abs.(Δρqʳ)) > 0

        # The mass that fell through each face, integrated down from the top, carries the content of the
        # cell above it, and the dry mass fraction converts the change of θ into that of ρᵈ θ. Neither
        # depends on how far the loop compressed the cells.
        F = zeros(FT, Nz + 1)
        for k in Nz:-1:1
            F[k] = F[k+1] + Δz * Δρqʳ[k]
        end
        temperature = Breeze.AtmosphereModels.content_temperature(model.formulation, model.temperature)
        content(k) = @allowscalar Breeze.AtmosphereModels.condensate_content(
            1, 1, k, grid, model.formulation, model.dynamics, model.thermodynamic_constants, model.microphysics, μ,
            specific_prognostic_moisture(model), temperature)
        c = [content(k) for k in 1:Nz]
        Δρθ_expected = expected_sedimentation_tendency(Nz, Δz, ones(FT, Nz + 1), F, [cₖ.χ[1] for cₖ in c],
                                                       [cₖ.h[1] for cₖ in c], [cₖ.∂φ∂h for cₖ in c];
                                                       density_ratio = qᵈ)
        @test maximum(abs, Δρθ .- Δρθ_expected) < FT(1e-4) * maximum(abs, Δρθ_expected)
    end
end

@testset "The SSP RK3 stage solves ρθ after moving the implicitly sedimented content [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    Nz = 8
    Δz = FT(20)
    grid = RectilinearGrid(default_arch; size=Nz, z=(0, Nz * Δz), topology=(Flat, Flat, Bounded))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)
    microphysics = OneMomentCloudMicrophysics(FT)
    adaptive() = WENO(FT; order=5, time_discretization=AdaptiveVerticallyImplicitDiscretization(FT; cfl=0.5))
    model = AtmosphereModel(grid; dynamics, microphysics, scalar_advection = (; ρθ = adaptive(), ρqʳ = adaptive()))

    # A rain shaft falling through a resolved downdraft at Courant number one, so half of ρθ's
    # transport is implicit and most of the rain's motion is. The pressure projection would
    # remove the downdraft from a column, so one stage is run on its own, as the time stepper
    # runs it, from the tendencies built for it.
    Δt = FT(10)
    set!(model; θ=300, qᵛ=0.005, qʳ=z -> ifelse(z > Nz * Δz / 2, FT(1e-3), FT(0)),
         w=z -> ifelse(0 < z < Nz * Δz, FT(-2), FT(0)), enforce_mass_conservation=false)
    model.clock.last_Δt = Δt # what `update_advection_timestep!` hands the adaptive schemes
    update_state!(model; compute_tendencies=true)
    μ = model.microphysical_fields
    @test @allowscalar model.velocities.w[1, 1, 4] ≈ -2
    @test @allowscalar μ.wʳ[1, 1, Nz] < -Δz / Δt # the fall alone exceeds the explicit CFL

    ρθ = model.formulation.potential_temperature_density
    ρθ⁰ = CenterField(grid)
    set!(ρθ⁰, ρθ)
    Gρθ = model.timestepper.Gⁿ.ρθ
    Breeze.TimeSteppers.ssp_rk3_substep!(model, Δt, one(FT))
    ρθ¹ = Array(interior(ρθ, 1, 1, :))

    # Replay the stage's operations on ρθ, reading the rain the stage solved: the explicit
    # update, the content of the implicitly sedimented mass, then ρθ's own solve ...
    solve_ρθ!() = implicit_step!(ρθ, model.timestepper.implicit_solver, model.closure, model.closure_fields,
                                 closure_scalar_index(model, :ρθ), model.clock, fields(model), Δt,
                                 implicit_step_scheme(model.advection.ρθ),
                                 implicit_advection_velocities(model.dynamics, model.velocities, :ρθ, model.microphysics, μ),
                                 implicit_advection_density(model.dynamics, model.formulation, :ρθ))
    interior(ρθ) .= interior(ρθ⁰) .+ Δt .* interior(Gρθ)
    ρθ_explicit = Array(interior(ρθ, 1, 1, :))
    Breeze.AtmosphereModels.implicit_sedimentation_step!(model, Δt, model.velocities)
    content_moved = maximum(abs.(Array(interior(ρθ, 1, 1, :)) .- ρθ_explicit))
    @test content_moved > 0
    solve_ρθ!()
    @test Array(interior(ρθ, 1, 1, :)) ≈ ρθ¹

    # ... whereas solving first leaves the moved content out of the transport the solve applied.
    interior(ρθ) .= interior(ρθ⁰) .+ Δt .* interior(Gρθ)
    solve_ρθ!()
    Breeze.AtmosphereModels.implicit_sedimentation_step!(model, Δt, model.velocities)
    @test maximum(abs.(Array(interior(ρθ, 1, 1, :)) .- ρθ¹)) > content_moved / 10
end

@testset "The acoustic stage forms the sedimentation content from the tracers' transport velocity [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    Nz = 8
    Δz = FT(20)
    grid = RectilinearGrid(default_arch; size=Nz, z=(0, Nz * Δz), topology=(Flat, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    microphysics = OneMomentCloudMicrophysics(FT)
    adaptive() = WENO(FT; order=5, time_discretization=AdaptiveVerticallyImplicitDiscretization(FT; cfl=0.5))
    model = AtmosphereModel(grid; dynamics, microphysics, scalar_advection = (; ρθ = adaptive(), ρqʳ = adaptive()))
    @test model.timestepper isa Breeze.TimeSteppers.AcousticRungeKutta3

    Δt = FT(10)
    set!(model; ρ=model.dynamics.reference_state.density, θ=300, qᵗ=0.005, qᶜˡ=0,
         qʳ=z -> ifelse(z > Nz * Δz / 2, FT(1e-3), FT(0)))
    update_state!(model)
    μ = model.microphysical_fields
    for name in (:ρθ, :ρqʳ)
        Oceananigans.TimeSteppers.time_discretization(model.advection[name]).Δt[] = Δt
    end
    @test @allowscalar μ.wʳ[1, 1, Nz] < -Δz / Δt # the fall alone exceeds the explicit CFL

    # On the acoustic core the thermodynamic variable advects with the RK predictor velocity, the
    # tracers with the frozen acoustic-mean velocity. Here the two differ: a predictor downdraft
    # at Courant number one, whose explicit fraction the adaptive scheme clips to the rain's own
    # speed so that sedimentation fluxes formed with it cancel, and a transport downdraft at half
    # the explicit limit, which leaves the tendency half of the explicit sedimentation flux.
    set!(model.velocities.w, z -> ifelse(0 < z < Nz * Δz, FT(-2), FT(0)))
    w̄ = model.timestepper.substepper.time_averaged_velocities.w
    set!(w̄, z -> ifelse(0 < z < Nz * Δz, FT(-0.5), FT(0)))
    Breeze.TimeSteppers.cache_transport_velocity!(model)

    # The explicit sedimentation part of a tendency: the tendency with the rain falling minus the
    # tendency with it suspended, everything else the same. `compute_tendencies!` reads the
    # sedimentation velocities without refreshing them, so zeroing `wʳ` suspends the rain.
    Gρθ = model.timestepper.Gⁿ.ρθ
    Gρqʳ = model.timestepper.Gⁿ.ρqʳ
    column(f) = Array(interior(f, 1, 1, :))
    wʳ = copy(parent(μ.wʳ))
    function sedimentation_part(tendency)
        falling = tendency()
        set!(μ.wʳ, 0)
        suspended = tendency()
        copyto!(parent(μ.wʳ), wʳ)
        return falling .- suspended
    end

    # The acoustic stage builds both tendencies in `update_state!`'s `compute_tendencies!`: ρθ's
    # advected by the predictor velocity, its sedimentation term and ρqʳ's by the transport velocity.
    function slow_ρθ_tendency()
        Breeze.AtmosphereModels.compute_tendencies!(model)
        return column(Gρθ)
    end

    function rain_tendency()
        Breeze.AtmosphereModels.compute_tendencies!(model)
        return column(Gρqʳ)
    end

    Sθ = sedimentation_part(slow_ρθ_tendency)
    Sq = sedimentation_part(rain_tendency)
    @test maximum(abs.(Sθ)) > 0

    # The sedimentation mass flux the rain tendency applies through each face, integrated down
    # from the top, through which nothing enters, ...
    F = zeros(FT, Nz + 1)
    for k in Nz:-1:1
        F[k] = F[k+1] + Δz * Sq[k]
    end
    @test minimum(F) < 0

    # ... falls everywhere, so it carries the content of the cell above each face, and the
    # cell's dry mass fraction converts the change of θ into that of ρᵈ θ (see
    # `expected_sedimentation_tendency`). The content ρθ's tendency moves is this, formed with
    # the tracers' velocity, ...
    constants = model.thermodynamic_constants
    content(k) = @allowscalar Breeze.AtmosphereModels.condensate_content(
        1, 1, k, grid, model.formulation, model.dynamics, constants, model.microphysics, μ,
        specific_prognostic_moisture(model), model.temperature)
    c = [content(k) for k in 1:Nz]
    χ = [cₖ.χ[1] for cₖ in c]
    h = [cₖ.h[1] for cₖ in c]
    β = [cₖ.∂φ∂h for cₖ in c]
    qᵈ = column(continuity_density(model.dynamics)) ./ column(total_density(model.dynamics))
    Sθ_expected = expected_sedimentation_tendency(Nz, Δz, ones(FT, Nz + 1), F, χ, h, β; density_ratio = qᵈ)
    tolerance = sqrt(eps(FT)) * maximum(abs.(Sθ_expected))
    @test Sθ ≈ Sθ_expected

    # ... and not with the predictor's, at which the explicit fractions of the combined and the
    # transport velocity are clipped to the same speed and the fluxes cancel, so a transport
    # velocity equal to the predictor moves no content at all.
    set!(w̄, model.velocities.w)
    Breeze.TimeSteppers.cache_transport_velocity!(model)
    Sθ_predictor = sedimentation_part(slow_ρθ_tendency)
    @test maximum(abs.(Sθ_predictor)) <= tolerance
end

@testset "Bottom precipitation flux uses transport velocities [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, microphysics)

    set!(model; θ=300, qᵗ=0.020, qᶜˡ=0, qʳ=0.001)

    transport_w = set!(ZFaceField(grid), FT(-1))
    mock_model = MockSurfaceFluxTransportModel(model.grid,
                                               model.dynamics,
                                               model.velocities,
                                               model.microphysical_fields,
                                               model.advection,
                                               model.sedimentation,
                                               transport_w)

    spf = bottom_precipitation_flux(mock_model, microphysics)
    compute!(spf)

    wᵗ = @allowscalar transport_w[1, 1, 1]
    wʳ = @allowscalar model.microphysical_fields.wʳ[1, 1, 1]
    qʳ = @allowscalar model.microphysical_fields.qʳ[1, 1, 1]
    ρ_face = @allowscalar ℑzᵃᵃᶠ(1, 1, 1, grid, total_density(model.dynamics))

    expected_flux = -ρ_face * (wᵗ + wʳ) * qʳ
    sedimentation_only_flux = -ρ_face * wʳ * qʳ

    @test !isapprox(expected_flux, sedimentation_only_flux)
    @test @allowscalar spf[1, 1] ≈ expected_flux
end

# Consolidated simulation-based tests (reduced simulation times)
@testset "Rain accumulation from autoconversion [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 1), y=(0, 1), z=(0, 1000),
                           topology=(Periodic, Periodic, Bounded))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    set!(model; θ=300, qᵗ=FT(0.050))

    # Reduced simulation time (from 5τ + 30τ = 35τ to just 10τ total)
    τ = inv(microphysics.cloud_formation.liquid.rate)
    simulation = Simulation(model; Δt=τ/5, stop_time=10τ, verbose=false)
    run!(simulation)

    # Cloud liquid should have formed
    qᶜˡ_equilibrium = maximum(model.microphysical_fields.qᶜˡ)
    @test qᶜˡ_equilibrium > FT(0.001)

    # Rain should exist somewhere in the domain
    qʳ_max = maximum(model.microphysical_fields.qʳ)
    @test qʳ_max > FT(1e-10)
end

@testset "ImpenetrableBoundaryCondition prevents rain from exiting domain [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 1), y=(0, 1), z=(0, 1000),
                           topology=(Periodic, Periodic, Bounded))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = OneMomentCloudMicrophysics(; precipitation_boundary_condition=ImpenetrableBoundaryCondition())
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    set!(model; θ=300, qᵗ=FT(0.050))

    # Reduced simulation time (from 10τ to 5τ)
    τ = inv(microphysics.cloud_formation.liquid.rate)
    simulation = Simulation(model; Δt=τ/10, stop_time=5τ, verbose=false)
    run!(simulation)

    # Terminal velocity should be zero at impenetrable bottom
    wʳ_bottom = @allowscalar model.microphysical_fields.wʳ[1, 1, 1]
    @test wʳ_bottom == 0
end

@testset "Mixed-phase non-equilibrium time-stepping [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=260)
    dynamics = AnelasticDynamics(reference_state)

    cloud_formation = NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT))
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
    model = AtmosphereModel(grid; dynamics, microphysics)

    prog_fields = Breeze.AtmosphereModels.prognostic_field_names(microphysics)
    @test :ρqᶜˡ in prog_fields
    @test :ρqᶜⁱ in prog_fields
    @test :ρqʳ in prog_fields
    @test :ρqˢⁿ in prog_fields

    set!(model; θ=260, qᵗ=0.010)
    @test haskey(model.microphysical_fields, :ρqᶜⁱ)
    @test haskey(model.microphysical_fields, :qᶜⁱ)

    test_kernel_functions_inferred(model)

    time_step!(model, 1)
    @test model.clock.iteration == 1
end

@testset "OneMomentCloudMicrophysics show methods [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    μ_ne = OneMomentCloudMicrophysics()
    str_ne = sprint(show, μ_ne)
    @test contains(str_ne, "BulkMicrophysics")
    @test contains(str_ne, "cloud_formation")
end

@testset "sedimentation_velocity, condensate_liquid_fraction, and microphysical_velocities [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, microphysics)
    set!(model; θ=300, qᵗ=0.015, qʳ=0.001)

    μ = model.microphysical_fields

    # sedimentation_velocity returns vertical velocity component fields
    w_rain = sedimentation_velocity(microphysics, μ, Val(:ρqʳ))
    @test w_rain !== nothing
    @test w_rain === μ.wʳ

    # WPNE1M has cloud liquid sedimentation
    w_cloud = sedimentation_velocity(microphysics, μ, Val(:ρqᶜˡ))
    @test w_cloud !== nothing
    @test w_cloud === μ.wᶜˡ

    # Thermodynamic phase of each condensate mass
    @test condensate_liquid_fraction(microphysics, Val(:ρqʳ)) == 1
    @test condensate_liquid_fraction(microphysics, Val(:ρqᶜˡ)) == 1

    # microphysical_velocities wraps sedimentation_velocity in a velocity tuple
    vel_rain = microphysical_velocities(microphysics, μ, Val(:ρqʳ))
    @test vel_rain !== nothing
    @test haskey(vel_rain, :w)

    vel_cloud = microphysical_velocities(microphysics, μ, Val(:ρqᶜˡ))
    @test vel_cloud !== nothing
    @test haskey(vel_cloud, :w)

    # Sedimentation velocity values should be negative downward
    wʳ = @allowscalar μ.wʳ[1, 1, 2]
    @test wʳ <= 0

    # Both sedimenting masses are resolved into `model.sedimentation`, keyed by name, each with its
    # own velocity field, humidity field, phase, and the advection scheme that transports it
    sedimentation = model.sedimentation
    @test keys(sedimentation) == (:ρqᶜˡ, :ρqʳ)
    @test sedimentation.ρqʳ.velocity === μ.wʳ
    @test sedimentation.ρqʳ.specific_humidity === μ.qʳ
    @test sedimentation.ρqʳ.density === μ.ρqʳ
    @test sedimentation.ρqʳ.liquid_fraction == 1
    @test sedimentation.ρqʳ.advection === model.advection.ρqʳ
    @test sedimentation.ρqᶜˡ.velocity === μ.wᶜˡ
    @test sedimentation.ρqᶜˡ.specific_humidity === μ.qᶜˡ
    @test sedimentation.ρqᶜˡ.liquid_fraction == 1
end

@testset "Diagnosed cloud condensate does not sediment [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, extent=(100, 100, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=280)
    dynamics = AnelasticDynamics(reference_state)
    cloud_formation = SaturationAdjustment(FT; equilibrium=WarmPhaseEquilibrium())
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
    model = AtmosphereModel(grid; dynamics, microphysics)

    set!(model; θ=280, qᵗ=0.03, qʳ=0.001)
    μ = model.microphysical_fields
    @test @allowscalar(μ.qᶜˡ[1, 1, 1]) > 0

    # Under saturation adjustment only rain is prognostic and falls; the diagnosed cloud
    # liquid moves no mass and therefore is absent from `model.sedimentation`.
    sedimentation = model.sedimentation
    @test keys(sedimentation) == (:ρqʳ,)
    @test sedimentation.ρqʳ.velocity === μ.wʳ
    @test sedimentation.ρqʳ.specific_humidity === μ.qʳ
    @test sedimentation.ρqʳ.liquid_fraction == 1
end

@testset "Sedimentation transports the condensate part of ρθ and ρs [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    Nz = shared_size[3]
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 800))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    cloud_formation = SaturationAdjustment(FT; equilibrium=WarmPhaseEquilibrium())

    # Unsaturated column with a mid-column rain blob: no winds, no cloud, no closure, so
    # the only thermodynamic tendency is the sedimentation transport of the rain's content.
    rain_blob(x, y, z) = ifelse(300 < z < 500, FT(1e-3), FT(0))
    Δz = FT(100)

    for formulation in (:LiquidIcePotentialTemperature, :StaticEnergy)
        dynamics = AnelasticDynamics(reference_state)
        microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
        model = AtmosphereModel(grid; dynamics, microphysics, formulation)
        set!(model; θ=300, qᵗ=0.005, qʳ=rain_blob)
        update_state!(model)

        μ = model.microphysical_fields
        column(f) = Array(interior(f, 1, 1, :))
        qˡ = column(μ.qˡ)
        qᵛ = column(μ.qᵛ)
        pᵣ = column(model.dynamics.reference_state.pressure)
        pˢᵗ = reference_state.standard_pressure
        ρᵣ = model.dynamics.reference_state.density
        ρᵣᶠ = [(@allowscalar ℑzᵃᵃᶠ(1, 1, k, grid, ρᵣ)) for k in 1:Nz+1]

        # The sedimentation mass flux advection actually applies: with zero resolved
        # velocity and the default Centered(order=2) scheme, the flux difference at face k
        # is wʳ[k] times the face-interpolated rain humidity (only rain sediments here;
        # diagnosed cloud moves no mass and does not sediment).
        wʳ = [(@allowscalar μ.wʳ[1, 1, k]) for k in 1:Nz+1]
        qʳᶠ = [(@allowscalar ℑzᵃᵃᶠ(1, 1, k, grid, μ.qʳ)) for k in 1:Nz+1]
        Φ = wʳ .* qʳᶠ

        # The content per unit falling liquid is ∂φ/∂qˡ at fixed temperature, the enthalpy it
        # carries is the static-energy content hˡ − hᵈ, and the heating response is ∂φ/∂h (see
        # `condensate_content` and `heating_response` in setup.jl), all at the temperature the
        # tendency kernel works with: the θ kernel diagnoses it from θ and q, the s kernel reads
        # `model.temperature`.
        q = [MoistureMassFractions(qᵛ[k], qˡ[k], zero(FT)) for k in 1:Nz]
        if formulation == :LiquidIcePotentialTemperature
            θ = column(model.formulation.potential_temperature)
            T = [Breeze.Thermodynamics.temperature(LiquidIcePotentialTemperatureState(θ[k], q[k], pˢᵗ, pᵣ[k]), constants)
                 for k in 1:Nz]
            G = column(model.timestepper.Gⁿ.ρθ)
        else
            T = column(model.temperature)
            G = column(model.timestepper.Gⁿ.ρs)
        end
        χ = [condensate_content(formulation, :liquid, T[k], q[k], pᵣ[k], pˢᵗ) for k in 1:Nz]
        h = [condensate_content(:StaticEnergy, :liquid, T[k], q[k], pᵣ[k], pˢᵗ) for k in 1:Nz]
        β = [heating_response(formulation, T[k], q[k], pᵣ[k], pˢᵗ) for k in 1:Nz]

        # With no transport velocity every flux is downward: through a cell's upper face it
        # drains the cell above and delivers χ plus β times the enthalpy brought in excess of the
        # cell's own; through its lower face it drains the cell itself and delivers χ alone.
        G_expected = expected_sedimentation_tendency(Nz, Δz, ρᵣᶠ, Φ, χ, h, β)

        scale = maximum(abs.(G))
        tolerance = scale * sqrt(eps(FT))
        @test scale > 0
        @test G ≈ G_expected
        @test G[3] < 0                 # rain arriving below the blob pre-cools
        @test G[5] > 0                 # rain leaving the blob top leaves latent warming behind

        # The enthalpy is the content of s and ∂s/∂h = 1, so for s the sum is a flux form,
        # conservative with the blob away from the boundaries. ∫ρθ is not: the Jacobian ∂θˡⁱ/∂qˡ
        # differs between cells and is converted locally rather than transported.
        formulation == :StaticEnergy && @test abs(sum(G)) <= tolerance
    end

    # Rain sedimenting out of the open bottom removes its deficit, so ∫ρθ rises: the latent
    # warming from forming the rain stays in the column.
    dynamics = AnelasticDynamics(reference_state)
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
    model = AtmosphereModel(grid; dynamics, microphysics)
    low_rain(x, y, z) = ifelse(z < 200, FT(1e-3), FT(0))
    set!(model; θ=300, qᵗ=0.005, qʳ=low_rain)
    ρθ = model.formulation.potential_temperature_density
    Σρθ = sum(interior(ρθ))
    for _ in 1:5
        time_step!(model, 1)
    end
    @test sum(interior(ρθ)) > Σρθ
end

# Dynamics whose total density falls with the sedimenting condensate, so that every mass fraction
# renormalizes, wrapped around an anelastic model for the static-energy check below
struct RenormalizingDynamics{D}
    dynamics :: D
end
Breeze.AtmosphereModels.total_density(d::RenormalizingDynamics) = total_density(d.dynamics)
function Breeze.AtmosphereModels.sedimentation_composition_increment(::RenormalizingDynamics, q, phase)
    q̂ = Breeze.AtmosphereModels.unit_composition(phase, q)
    return MoistureMassFractions(q̂.vapor - q.vapor, q̂.liquid - q.liquid, q̂.ice - q.ice)
end

@testset "Compressible sedimentation lets the mixture take up the departed mass [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    Nz = shared_size[3]
    Δz = FT(100)
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, Nz * Δz))

    constants = ThermodynamicConstants()
    cloud_formation = SaturationAdjustment(FT; equilibrium=WarmPhaseEquilibrium())
    rain_blob(x, y, z) = ifelse(300 < z < 500, FT(2e-3), FT(0))

    # On the compressible core the prognostic dry density has no sedimentation source, so rain
    # leaving a cell lowers its total density and every mass fraction renormalizes: the content
    # is the derivative along q̂ˣ − q, every mass fraction renormalizing rather than dry air
    # making up the departed mass, and the divergence of the total-density-weighted content flux converts to
    # the prognostic ρᵈ φ through the cell's qᵈ = ρᵈ / ρ. Moist enough (unsaturated throughout)
    # that the dry-air derivative the anelastic core uses fails the check the kernel meets.
    # Only the θ formulation runs on the compressible core so far.
    dynamics = CompressibleDynamics(ExplicitTimeStepping(); reference_potential_temperature=300)
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
    model = AtmosphereModel(grid; dynamics, microphysics)
    set!(model; ρ=model.dynamics.reference_state.density, θ=300, qᵗ=0.012, qʳ=rain_blob)
    update_state!(model)

    μ = model.microphysical_fields
    column(f) = Array(interior(f, 1, 1, :))
    qˡ = column(μ.qˡ)
    qᵛ = column(μ.qᵛ)
    ρ = total_density(model.dynamics)
    ρᶜ = column(ρ)
    qᵈ = column(continuity_density(model.dynamics)) ./ ρᶜ
    ρᶠ = [(@allowscalar ℑzᵃᵃᶠ(1, 1, k, grid, ρ)) for k in 1:Nz+1]
    wʳ = [(@allowscalar μ.wʳ[1, 1, k]) for k in 1:Nz+1]
    qʳᶠ = [(@allowscalar ℑzᵃᵃᶠ(1, 1, k, grid, μ.qʳ)) for k in 1:Nz+1]
    Φ = wʳ .* qʳᶠ

    # The temperature the kernel works with is the inversion of θ and q at the total density.
    # The pressure p = ρ Rᵐ T is the gas-phase pressure (ρᵈ Rᵈ + ρᵛ Rᵛ) T, which condensate
    # leaving at fixed T does not change.
    q = [MoistureMassFractions(qᵛ[k], qˡ[k], zero(FT)) for k in 1:Nz]
    pˢᵗ = standard_pressure(model.dynamics)
    θ = column(model.formulation.potential_temperature)
    solver = model.formulation.temperature_solver
    T = [Breeze.Thermodynamics.temperature(LiquidIceDensityState(θ[k], q[k], pˢᵗ, ρᶜ[k], solver), constants)
         for k in 1:Nz]
    p = [ρᶜ[k] * mixture_gas_constant(q[k], constants) * T[k] for k in 1:Nz]
    G = column(model.timestepper.Gⁿ.ρθ)

    # Every flux is downward: through a cell's upper face it drains the cell above and delivers
    # the cell's content plus its heating response times the enthalpy brought in excess of the
    # cell's own, through its lower face it delivers the content alone, and the cell's qᵈ converts
    # the change of θ into that of ρᵈ θ. The transported enthalpy belongs to the phase;
    # only the local composition derivative renormalizes.
    content(; renormalize) = [condensate_content(:LiquidIcePotentialTemperature, :liquid, T[k], q[k], p[k], pˢᵗ; renormalize) for k in 1:Nz]
    enthalpy = [constants.liquid.heat_capacity * T[k] - Breeze.Thermodynamics.absolute_zero_latent_heat(constants, constants.liquid) for k in 1:Nz]
    β = [heating_response(:LiquidIcePotentialTemperature, T[k], q[k], p[k], pˢᵗ; fixed_volume=true) for k in 1:Nz]
    expected(renormalize) = expected_sedimentation_tendency(Nz, Δz, ρᶠ, Φ, content(; renormalize), enthalpy, β;
                                                            density_ratio = qᵈ)

    @test maximum(abs.(G)) > 0
    @test G ≈ expected(true)
    @test !(G ≈ expected(false))
    @test G[3] < 0 # rain arriving below the blob pre-cools
    @test G[5] > 0 # rain leaving the blob top leaves latent warming behind

    # The static-energy content along the same composition change, hˣ − h_mixture, checked
    # against the central difference through dynamics whose mass fractions renormalize
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    energy_model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state),
                                   microphysics = OneMomentCloudMicrophysics(FT; cloud_formation),
                                   formulation = :StaticEnergy)
    set!(energy_model; θ=300, qᵗ=0.012, qʳ=rain_blob)
    update_state!(energy_model)
    mixture_dynamics = RenormalizingDynamics(energy_model.dynamics)
    μₛ = energy_model.microphysical_fields
    qᵛₛ = column(μₛ.qᵛ)
    qˡₛ = column(μₛ.qˡ)
    Tₛ = column(energy_model.temperature)
    pᵣ = column(energy_model.dynamics.reference_state.pressure)
    for k in 1:Nz
        c = @allowscalar Breeze.AtmosphereModels.condensate_content(
            1, 1, k, grid, energy_model.formulation, mixture_dynamics, constants, energy_model.microphysics, μₛ,
            specific_prognostic_moisture(energy_model), energy_model.temperature)
        qₖ = MoistureMassFractions(qᵛₛ[k], qˡₛ[k], zero(FT))
        χ_expected = condensate_content(:StaticEnergy, :liquid, Tₛ[k], qₖ, pᵣ[k], pˢᵗ; renormalize=true)
        χ_dry = condensate_content(:StaticEnergy, :liquid, Tₛ[k], qₖ, pᵣ[k], pˢᵗ)
        @test isapprox(c.χ[1], χ_expected; rtol=sqrt(eps(FT)))
        @test !isapprox(c.χ[1], χ_dry; rtol=sqrt(eps(FT)))
        @test isapprox(c.χ[1], χ_expected)
        @test !isapprox(c.χ[1], χ_dry)
        @test c.∂φ∂h == 1
    end
end

@testset "A mixed-phase condensate mass carries the blended content [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    # `liquid_fraction_content` weighs the formulation's (χˡ, χⁱ) pair by a condensate's liquid
    # fraction. The content is linear in composition, so a mass leaving along f eˡ + (1 − f) eⁱ
    # carries f χˡ + (1 − f) χⁱ exactly, with the pure phases as exact endpoints.
    χ = (FT(-2500), FT(-2830))  # representative ∂s/∂qˡ and ∂s/∂qⁱ magnitudes [J/kg]

    @test liquid_fraction_content(1, χ) == χ[1]
    @test liquid_fraction_content(0, χ) == χ[2]
    for f in (FT(0.25), FT(0.5), FT(0.7))
        @test liquid_fraction_content(f, χ) ≈ f * χ[1] + (1 - f) * χ[2] rtol=eps(FT)
    end

    # Linearity is what makes a fraction exact: half-and-half is the midpoint of the two.
    @test liquid_fraction_content(FT(0.5), χ) ≈ (χ[1] + χ[2]) / 2 rtol=eps(FT)
end

@testset "Sedimentation delivers the local content plus the converted upwind enthalpy [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    Nz = shared_size[3]
    Δz = FT(100)
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, Nz * Δz))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)
    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, microphysics)
    μ = model.microphysical_fields

    # Rain with a uniform fall speed and a height-dependent humidity; the cloud condensate is
    # emptied so only rain contributes. Synthetic contents indexed by the cell identify the cell
    # each flux draws its enthalpy from and the cell that converts it.
    wʳ = FT(-2)
    set!(μ.wʳ, wʳ)
    set!(μ.qʳ, (x, y, z) -> FT(1e-3) * (1 + z / (Nz * Δz)))
    set!(μ.wᶜˡ, 0)
    set!(μ.qᶜˡ, 0)

    ρᵣ = model.dynamics.reference_state.density
    ρᵣᶠ(k) = @allowscalar ℑzᵃᵃᶠ(1, 1, k, grid, ρᵣ)
    q̄(k) = @allowscalar ℑzᵃᵃᶠ(1, 1, k, grid, μ.qʳ) # Centered(order=2) face reconstruction
    Az = FT(50 * 50)
    # The divergence of the content flux the tendency applies is minus the signed tendency.
    divergence(content, wᵗ, k) = -(@allowscalar Breeze.AtmosphereModels.sedimentation_tendency(
        1, 1, k, grid, values(model.sedimentation), wᵗ, content, model.dynamics, constants,
        model.microphysics, μ, specific_prognostic_moisture(model), model.temperature))
    transport_velocities = (FT(0), FT(1), FT(5))

    # Each flux brings the enthalpy of the cell it drains: the cell above face k (enthalpy k)
    # for a downward velocity, the cell below (enthalpy k − 1) for an upward one. With no
    # transport both fluxes are downward; a transport velocity below the fall speed leaves the
    # total velocity downward while the transport flux it replaces drained the cell below; a
    # transport velocity above the fall speed makes both fluxes draw from the cell below. With
    # the content equal to the enthalpy and a unit heating response, as for static energy, the
    # delivered content is the upwind enthalpy itself and the divergence takes the flux form.
    enthalpy_content = EnthalpyContent()
    for wᵗ_value in transport_velocities
        wᵗ = set!(ZFaceField(grid), wᵗ_value)
        W = wᵗ_value + wʳ
        h(w, k) = w > 0 ? FT(k - 1) : FT(k)
        F(k) = ρᵣᶠ(k) * Az * q̄(k) * (h(W, k) * W - h(wᵗ_value, k) * wᵗ_value)
        for k in 2:Nz-1
            expected = (F(k + 1) - F(k)) / (Az * Δz)
            @test divergence(enthalpy_content, wᵗ, k) ≈ expected
        end
    end

    # With a uniform enthalpy no sensible heat moves between cells, and every flux, in or out,
    # delivers the cell's own content: the divergence is the content of cell k times the
    # sedimentation part of the mass divergence the tracer tendency applies.
    local_content = LocalContent()
    for wᵗ_value in transport_velocities
        wᵗ = set!(ZFaceField(grid), wᵗ_value)
        W = wᵗ_value + wʳ
        M(k) = ρᵣᶠ(k) * Az * q̄(k) * (W - wᵗ_value)
        for k in 2:Nz-1
            expected = FT(k) * (M(k + 1) - M(k)) / (Az * Δz)
            @test divergence(local_content, wᵗ, k) ≈ expected
        end
    end

    # In general each flux delivers the cell's content plus its heating response times the
    # enthalpy of the cell the flux drains in excess of the cell's own.
    general_content = GeneralContent()
    for wᵗ_value in transport_velocities
        wᵗ = set!(ZFaceField(grid), wᵗ_value)
        W = wᵗ_value + wʳ
        h(w, face) = w > 0 ? FT((face - 1)^2) : FT(face^2) # enthalpy of the cell the flux through `face` drains
        for k in 2:Nz-1
            delivered(w, face) = FT(k) + (h(w, face) - FT(k^2)) / 2
            F(face) = ρᵣᶠ(face) * Az * q̄(face) * (delivered(W, face) * W - delivered(wᵗ_value, face) * wᵗ_value)
            expected = (F(k + 1) - F(k)) / (Az * Δz)
            @test divergence(general_content, wᵗ, k) ≈ expected
        end
    end
end

@testset "Both formulations agree on the temperature change sedimentation causes [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    Nz = shared_size[3]
    Δz = FT(100)
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, Nz * Δz))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)

    # A mid-column rain blob in an unsaturated column with non-equilibrium cloud formation, so
    # that both kernels work with the model's temperature (the saturation-adjusted temperature
    # leaves rain out of the liquid). Rain evaporation is part of the rain tendency but changes
    # neither θˡⁱ nor s, so the temperature change each formulation implies is diagnosed from its
    # thermodynamic tendency and the sedimentation part of the mass tendency alone, over a short
    # interval and in Float64, which keeps the nonlinear remainder and the roundoff well below
    # the tolerance. The flux form of the Jacobian ∂θˡⁱ/∂qˡ disagreed here with static energy by
    # a factor of two, and in sign in two cells.
    rain_blob(x, y, z) = ifelse(300 < z < 500, FT(1e-3), FT(0))
    Δt = 1e-3
    ΔT = Dict{Symbol, Vector{Float64}}()
    for formulation in (:LiquidIcePotentialTemperature, :StaticEnergy)
        dynamics = AnelasticDynamics(reference_state)
        microphysics = OneMomentCloudMicrophysics(FT)
        model = AtmosphereModel(grid; dynamics, microphysics, formulation)
        set!(model; θ=300, qᵛ=0.005, qʳ=rain_blob)
        update_state!(model)

        μ = model.microphysical_fields
        column(f) = Float64.(Array(interior(f, 1, 1, :)))
        ρᵣ = column(model.dynamics.reference_state.density)
        pᵣ = column(model.dynamics.reference_state.pressure)
        pˢᵗ = Float64(reference_state.standard_pressure)
        z = [Float64(znode(1, 1, k, grid, Center(), Center(), Center())) for k in 1:Nz]
        constants₆₄ = ThermodynamicConstants(Float64)

        # The sedimentation part of the rain mass tendency: the Centered(order=2) flux at the fall speed
        ρᵣᶠ = [Float64(@allowscalar ℑzᵃᵃᶠ(1, 1, k, grid, model.dynamics.reference_state.density)) for k in 1:Nz+1]
        Fʳ = [ρᵣᶠ[k] * Float64(@allowscalar μ.wʳ[1, 1, k]) * Float64(@allowscalar ℑzᵃᵃᶠ(1, 1, k, grid, μ.qʳ)) for k in 1:Nz+1]
        Δqˡ = [-Δt * (Fʳ[k+1] - Fʳ[k]) / (Float64(Δz) * ρᵣ[k]) for k in 1:Nz]

        qᵛ = column(μ.qᵛ)
        qˡ = column(μ.qˡ)
        q₀ = [MoistureMassFractions(qᵛ[k], qˡ[k], 0.0) for k in 1:Nz]
        q₁ = [MoistureMassFractions(qᵛ[k], qˡ[k] + Δqˡ[k], 0.0) for k in 1:Nz]
        if formulation == :LiquidIcePotentialTemperature
            θ = column(model.formulation.potential_temperature)
            Δθ = Δt .* column(model.timestepper.Gⁿ.ρθ) ./ ρᵣ
            T₀ = [Breeze.Thermodynamics.temperature(LiquidIcePotentialTemperatureState(θ[k], q₀[k], pˢᵗ, pᵣ[k]), constants₆₄) for k in 1:Nz]
            T₁ = [Breeze.Thermodynamics.temperature(LiquidIcePotentialTemperatureState(θ[k] + Δθ[k], q₁[k], pˢᵗ, pᵣ[k]), constants₆₄) for k in 1:Nz]
        else
            s = column(model.formulation.specific_energy)
            Δs = Δt .* column(model.timestepper.Gⁿ.ρs) ./ ρᵣ
            T₀ = [Breeze.Thermodynamics.temperature(StaticEnergyState(s[k], q₀[k], z[k], pᵣ[k]), constants₆₄) for k in 1:Nz]
            T₁ = [Breeze.Thermodynamics.temperature(StaticEnergyState(s[k] + Δs[k], q₁[k], z[k], pᵣ[k]), constants₆₄) for k in 1:Nz]
        end
        @test all(isapprox.(T₀, column(model.temperature); rtol=sqrt(eps(FT)))) # both kernels see this temperature
        ΔT[formulation] = T₁ .- T₀
    end

    ΔTθ = ΔT[:LiquidIcePotentialTemperature]
    ΔTs = ΔT[:StaticEnergy]
    scale = maximum(abs.(ΔTs))
    @test scale > 0
    @test ΔTθ ≈ ΔTs rtol=1e-3
    @test ΔTs[4] < 0 # rain from the colder cell above cools the blob's lower cell
end

@testset "Bounds-preserving WENO sedimentation heat follows the limited mass flux [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    Nz = 8
    Δz = FT(100)
    grid = RectilinearGrid(default_arch; size=Nz, z=(0, Nz * Δz), topology=(Flat, Flat, Bounded))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)
    microphysics = OneMomentCloudMicrophysics()
    scalar_advection = (; ρqʳ = WENO(FT; order=5, bounds=(0, 1)))
    model = AtmosphereModel(grid; dynamics, microphysics, scalar_advection)
    μ = model.microphysical_fields

    # A rain shaft with a sharp base and a dry gap, falling at a uniform speed: WENO
    # reconstructs nonzero face values in the dry cells at the base and in the gap, where the
    # limiter then pins them to the cell's zero. A uniform content isolates the mass fluxes
    # from the donor rule.
    set!(μ.wʳ, FT(-2))
    set!(μ.qʳ, z -> ifelse(z > Nz * Δz / 2 && !(5Δz < z < 6Δz), FT(1e-3), FT(0)))
    set!(μ.wᶜˡ, 0)
    set!(μ.qᶜˡ, 0)
    χ = FT(-2.5e6)
    uniform_content = UniformContent(χ)

    wᵗ = ZFaceField(grid)
    ρᵣ = model.dynamics.reference_state.density
    U = (; u = ZeroField(), v = ZeroField(), w = μ.wʳ)

    # The sedimenting rain carries the model's materialized bounds-preserving scheme; the
    # unlimited twin is the same WENO materialized the way the model does it.
    limited = values(model.sedimentation)
    rain = model.sedimentation.ρqʳ
    @test rain.advection isa WENO
    @test rain.advection.bounds.minimum_value == 0
    @test rain.advection.bounds.maximum_value == 1
    unlimited_scheme = adapt_advection_order(materialize_advection(WENO(FT; order=5), grid), grid)

    # The bounds-preserving limiter is cached on the scheme and refreshed from the specific field
    # by `update_state!` before the tendencies; the rain profile was written directly above, so
    # refresh it here the way `update_advection!` does.
    Oceananigans.Advection.update_bounds_preserving_limiter!(rain.advection, grid, μ.qʳ, nothing, nothing)
    @test any(θ -> θ < 1, Array(interior(rain.advection.bounds.reconstruction_limiter, 1, 1, :)))
    unlimited = (Breeze.AtmosphereModels.SedimentingCondensate(rain.velocity, rain.specific_humidity, rain.density,
                                                              rain.liquid_fraction, unlimited_scheme),)

    heat(condensates, k) = -(@allowscalar Breeze.AtmosphereModels.sedimentation_tendency(
        1, 1, k, grid, condensates, wᵗ, uniform_content, model.dynamics, model.thermodynamic_constants,
        model.microphysics, μ, specific_prognostic_moisture(model), model.temperature))
    mass(advection, k) = @allowscalar Breeze.AtmosphereModels.div_ρUc(1, 1, k, grid, advection, ρᵣ, U, μ.qʳ)
    column_of(f) = [f(k) for k in 1:Nz]
    limited_heat = column_of(k -> heat(limited, k))

    # Down the column, the heat divergence is χ times the mass divergence the tracer tendency
    # applies with its limited reconstructions...
    @test limited_heat ≈ χ .* column_of(k -> mass(rain.advection, k))

    # ... and the limiter does act: the unlimited WENO fluxes, which the coupling used to
    # take, move heat somewhere the limited mass flux does not.
    @test !(limited_heat ≈ column_of(k -> heat(unlimited, k)))
end

@testset "Mixed-phase sedimenting condensates and snow bottom flux [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=250)
    dynamics = AnelasticDynamics(reference_state)
    cloud_formation = SaturationAdjustment(FT; equilibrium=MixedPhaseEquilibrium(FT))
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
    model = AtmosphereModel(grid; dynamics, microphysics)

    set!(model; θ=250, qᵗ=0.01, qʳ=0.0005, qˢⁿ=0.0005)
    μ = model.microphysical_fields
    qᶜⁱ = @allowscalar ℑzᵃᵃᶠ(1, 1, 1, grid, μ.qᶜⁱ)
    qʳ = @allowscalar ℑzᵃᵃᶠ(1, 1, 1, grid, μ.qʳ)
    qˢⁿ = @allowscalar ℑzᵃᵃᶠ(1, 1, 1, grid, μ.qˢⁿ)
    wʳ = @allowscalar μ.wʳ[1, 1, 1]
    wˢⁿ = @allowscalar μ.wˢⁿ[1, 1, 1]

    # Rain and snow sediment, with liquid and ice phase; the diagnosed cloud liquid and cloud
    # ice move no mass and appear in neither
    sedimentation = model.sedimentation
    @test keys(sedimentation) == (:ρqʳ, :ρqˢⁿ)
    @test sedimentation.ρqʳ.velocity === μ.wʳ && sedimentation.ρqʳ.specific_humidity === μ.qʳ
    @test sedimentation.ρqʳ.liquid_fraction == 1
    @test sedimentation.ρqˢⁿ.velocity === μ.wˢⁿ && sedimentation.ρqˢⁿ.specific_humidity === μ.qˢⁿ
    @test sedimentation.ρqˢⁿ.liquid_fraction == 0
    @test qᶜⁱ > 0
    @test wˢⁿ < 0

    flux = bottom_precipitation_flux(model)
    compute!(flux)
    ρ_face = @allowscalar ℑzᵃᵃᶠ(1, 1, 1, grid, total_density(model.dynamics))
    @test @allowscalar flux[1, 1] ≈ -ρ_face * (wʳ * qʳ + wˢⁿ * qˢⁿ)

    # Computing the rain also computes the snow that it leaves out of the whole flux
    rain = compute!(bottom_precipitation_flux(model, :liquid))
    snow = compute!(bottom_precipitation_flux(model, :ice))
    @test @allowscalar rain[1, 1] ≈ -ρ_face * wʳ * qʳ
    @test @allowscalar snow[1, 1] ≈ -ρ_face * wˢⁿ * qˢⁿ
end

@testset "Mixed-phase non-equilibrium snow field materialization [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=260)
    dynamics = AnelasticDynamics(reference_state)

    cloud_formation = NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT))
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
    model = AtmosphereModel(grid; dynamics, microphysics)

    # Snow terminal velocity field should exist
    @test haskey(model.microphysical_fields, :wˢⁿ)

    # Snow sedimentation velocity dispatch
    μ = model.microphysical_fields
    vel_snow = microphysical_velocities(microphysics, μ, Val(:ρqˢⁿ))
    @test vel_snow !== nothing
    @test haskey(vel_snow, :w)

    # Other tracers still have correct dispatch
    vel_rain = microphysical_velocities(microphysics, μ, Val(:ρqʳ))
    @test vel_rain !== nothing

    # Cloud condensate velocity fields should exist
    @test haskey(model.microphysical_fields, :wᶜˡ)
    @test haskey(model.microphysical_fields, :wᶜⁱ)

    # Cloud liquid sedimentation velocity dispatch
    vel_cloud = microphysical_velocities(microphysics, μ, Val(:ρqᶜˡ))
    @test vel_cloud !== nothing
    @test haskey(vel_cloud, :w)

    # Cloud ice sedimentation velocity dispatch
    vel_ice = microphysical_velocities(microphysics, μ, Val(:ρqᶜⁱ))
    @test vel_ice !== nothing
    @test haskey(vel_ice, :w)
end

@testset "MPNE1M snow processes time-stepping [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 1), y=(0, 1), z=(0, 1000),
                           topology=(Periodic, Periodic, Bounded))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=260)
    dynamics = AnelasticDynamics(reference_state)

    cloud_formation = NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT))
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    # Cold, supersaturated conditions → cloud ice should form via deposition
    set!(model; θ=260, qᵗ=FT(0.010))

    # Run for a few relaxation timescales
    τ = FT(1) / microphysics.cloud_formation.ice.rate
    simulation = Simulation(model; Δt=τ/5, stop_time=10τ, verbose=false)
    run!(simulation)

    # Cloud ice should have formed from deposition
    qᶜⁱ_max = maximum(model.microphysical_fields.qᶜⁱ)
    @test qᶜⁱ_max > FT(1e-6)

    # Snow should have formed from ice autoconversion
    qˢⁿ_max = maximum(model.microphysical_fields.qˢⁿ)
    @test qˢⁿ_max > FT(0)

    # Model should complete without errors (all tendencies computed)
    @test model.clock.iteration > 0
end

@testset "MPNE1M freezes cloud liquid and blocks condensation below T_hom [$(FT)]" for FT in test_float_types()
    Ext = BreezeCloudMicrophysicsExt
    TD = Breeze.Thermodynamics
    constants = ThermodynamicConstants(FT)
    cloud_formation = NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT))
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
    parameters = microphysics.categories.parameters
    τʰᵒᵐ = parameters.process_params.cloud_liquid_freezing.τ_hom
    τⁿᵘᵐ = microphysics.categories.τⁿᵘᵐ
    p = FT(25000)
    qᶜˡ = FT(1e-3)

    function air(T, qᵛ)
        q = TD.MoistureMassFractions(qᵛ, qᶜˡ, zero(FT))
        𝒰⁰ = TD.LiquidIcePotentialTemperatureState(zero(FT), q, FT(1e5), p)
        return TD.with_temperature(𝒰⁰, T, constants)
    end

    function liquid_saturated_air(T, s)
        qᵛ⁺ = zero(FT)
        for _ in 1:20
            qᵛ⁺ = TD.saturation_specific_humidity(T, TD.density(air(T, qᵛ⁺), constants), constants, TD.PlanarLiquidSurface())
        end
        return air(T, s * qᵛ⁺)
    end

    ℳ = Ext.MixedPhaseOneMomentState(qᶜˡ, zero(FT), zero(FT), zero(FT), zero(FT))

    function specific_tendencies(T, s)
        𝒰 = liquid_saturated_air(FT(T), FT(s))
        ρ = TD.density(𝒰, constants)
        G = Ext.mpne1m_tendencies(microphysics, ρ, ℳ, 𝒰, constants)
        return map(g -> g / ρ, G)
    end

    # Homogeneous freezing at 220 K: liquid drains at qᶜˡ / τʰᵒᵐ, bounded by the budget,
    # and condensation is blocked even in liquid-supersaturated air.
    for s in (1, 1.2)
        G = specific_tendencies(220, s)
        freezing = -(G.ρqᶜˡ + G.ρqʳ)   # liquid sink not going to rain
        expected = min(qᶜˡ / τʰᵒᵐ, qᶜˡ / τⁿᵘᵐ)
        @test -G.ρqᶜˡ ≤ qᶜˡ / τⁿᵘᵐ * (1 + sqrt(eps(FT)))
        @test freezing ≈ expected rtol = FT(1e-2)
        @test G.ρqᶜⁱ ≥ freezing         # ice gains the frozen liquid (plus deposition)
        @test G.ρqᶜⁱ + G.ρqᵛ ≈ freezing rtol = sqrt(eps(FT))
        @test sum(G) ≈ 0 atol = sqrt(eps(FT)) * abs(G.ρqᶜˡ)
    end
    @test specific_tendencies(220, 1.2).ρqᶜˡ ≈ specific_tendencies(220, 1).ρqᶜˡ

    # Bigg immersion freezing between T_hom and the melting point: a positive, slower rate
    G = specific_tendencies(250, 1)
    @test 0 < -(G.ρqᶜˡ + G.ρqʳ) < qᶜˡ / τʰᵒᵐ

    # No freezing above the melting point; condensation proceeds in supersaturated air
    for s in (1, 1.2)
        G = specific_tendencies(275, s)
        @test G.ρqᶜⁱ == 0
        @test sum(G) ≈ 0 atol = sqrt(eps(FT)) * abs(G.ρqᶜˡ)
    end
    @test specific_tendencies(275, 1.2).ρqᶜˡ > 0
end

@testset "MPNE1M freezing keeps cloud liquid non-negative for Δt ≫ τ_hom [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=215)
    dynamics = AnelasticDynamics(reference_state)

    cloud_formation = NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT))
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation,
                                              precipitation_boundary_condition = ImpenetrableBoundaryCondition())
    model = AtmosphereModel(grid; dynamics, microphysics)

    set!(model; θ=215, qᵗ=2e-3, qᶜˡ=1e-3)
    moisture = Breeze.AtmosphereModels.moisture_prognostic_name(microphysics)
    names = (moisture, :ρqᶜˡ, :ρqᶜⁱ, :ρqʳ, :ρqˢⁿ)
    all_fields = merge(Oceananigans.fields(model), model.microphysical_fields)
    total_water() = sum(name -> sum(getproperty(all_fields, name)), names)
    W⁰ = total_water()
    ice⁰ = sum(model.microphysical_fields.ρqᶜⁱ)

    for _ in 1:3
        time_step!(model, 30)
    end

    @test minimum(model.microphysical_fields.ρqᶜˡ) ≥ 0
    @test maximum(model.microphysical_fields.qᶜˡ) < FT(1e-4)
    frozen = sum(model.microphysical_fields.ρqᶜⁱ) + sum(model.microphysical_fields.ρqˢⁿ) - ice⁰
    @test frozen > FT(0.9) * sum(reference_state.density) * FT(1e-3)
    @test total_water() ≈ W⁰ rtol = sqrt(eps(FT))
end

@testset "Saturation-adjustment 1M tendencies conserve water without transport" begin
    FT = Float64
    AM = Breeze.AtmosphereModels
    TD = Breeze.Thermodynamics
    constants = ThermodynamicConstants(FT)
    ρ, p, T = FT(1), FT(1e5), FT(280)
    qᵛ⁺ = TD.saturation_specific_humidity(T, ρ, constants, TD.PlanarLiquidSurface())

    #         qᵛ     qᶜˡ     qʳ
    cases = ((qᵛ⁺,   2e-3,   0),     # autoconversion
             (qᵛ⁺,   2e-3,   1e-4),  # accretion
             (qᵛ⁺/2, 0,      1e-4),  # rain evaporation
             (qᵛ⁺,   0,     -1e-5))  # negative-rain relaxation

    for equilibrium in (WarmPhaseEquilibrium(), MixedPhaseEquilibrium(FT)), (qᵛ, qᶜˡ, qʳ) in cases
        microphysics = OneMomentCloudMicrophysics(FT; cloud_formation=SaturationAdjustment(FT; equilibrium))
        ℳ = equilibrium isa WarmPhaseEquilibrium ?
            BreezeCloudMicrophysicsExt.WarmPhaseOneMomentState(FT(qᶜˡ), FT(qʳ), zero(FT)) :
            BreezeCloudMicrophysicsExt.MixedPhaseOneMomentState(FT(qᶜˡ), zero(FT), FT(qʳ), zero(FT), zero(FT))
        q = AM.moisture_fractions(microphysics, ℳ, qᵛ + qᶜˡ)
        𝒰 = TD.LiquidIcePotentialTemperatureState(T, q, p, p)

        names = (AM.moisture_prognostic_name(microphysics), AM.prognostic_field_names(microphysics)...)
        S = NamedTuple{names}(map(n -> AM.microphysical_tendency(microphysics, Val(n), ρ, ℳ, 𝒰, constants), names))

        @test S.ρqʳ != 0
        @test sum(S) ≈ 0 atol=sqrt(eps(FT)) * abs(S.ρqʳ)
    end
end

#####
##### Formerly `number_concentration.jl`
#####

using Test
using Breeze
using CloudMicrophysics
using CloudMicrophysics.Microphysics1M: get_n0, lambda_inverse
using CloudMicrophysics.Parameters: CloudLiquid, CloudIce
using GPUArraysCore: @allowscalar
using Oceananigans

using .BreezeCloudMicrophysicsExt: OneMomentCloudMicrophysics, TwoMomentCloudMicrophysics

#####
##### Number concentration diagnostic
#####

@testset "NumberConcentration: one-moment rain [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    qʳ_value = FT(1e-3)
    set!(model; θ=300, qᵗ=FT(0.020), qᶜˡ=FT(0), qʳ=qʳ_value)

    op = number_concentration(model, :rain)
    @test op isa Oceananigans.AbstractOperations.KernelFunctionOperation

    ρnʳ = Field(op)
    compute!(ρnʳ)
    @test all(isfinite.(interior(ρnʳ)))

    # Compare with n0 · λ⁻¹ computed directly from the scheme's DSD.
    rain = microphysics.categories.parameters.precip.rain
    ρ = @allowscalar reference_state.density[1, 1, 1]
    q = qʳ_value
    n0 = get_n0(rain.pdf, q, ρ)
    λ⁻¹ = lambda_inverse(rain.pdf, rain.mass, q, ρ)
    expected = n0 * λ⁻¹

    @test @allowscalar isapprox(ρnʳ[1, 1, 1], expected, rtol=100eps(FT))

    # number_concentration_field convenience wrapper.
    ρnʳ_field = number_concentration_field(model, :rain)
    @test ρnʳ_field isa Field
    compute!(ρnʳ_field)
    @test @allowscalar isapprox(ρnʳ_field[1, 1, 1], expected, rtol=100eps(FT))
end

@testset "NumberConcentration: one-moment rain is zero in empty cells [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 800))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    # Rain in the bottom cell, a slightly negative content in the third, and nothing in the others.
    qʳ_value = FT(1e-3)
    set!(model; θ=300, qᵗ=FT(0.020), qʳ=(x, y, z) -> z < 100 ? qʳ_value : zero(FT))
    @allowscalar model.microphysical_fields.ρqʳ[1, 1, 3] = -FT(1e-6)

    ρnʳ = Field(number_concentration(model, :rain))
    compute!(ρnʳ)

    rain = microphysics.categories.parameters.precip.rain
    ρ = @allowscalar reference_state.density[1, 1, 1]
    expected = get_n0(rain.pdf, qʳ_value, ρ) * lambda_inverse(rain.pdf, rain.mass, qʳ_value, ρ)

    @test @allowscalar isapprox(ρnʳ[1, 1, 1], expected, rtol=100eps(FT))
    @test @allowscalar ρnʳ[1, 1, 2] == 0
    @test @allowscalar ρnʳ[1, 1, 3] == 0
end

@testset "NumberConcentration: one-moment snow (mixed phase) [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=260)
    dynamics = AnelasticDynamics(reference_state)

    cloud_formation = NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT))
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation)
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    qˢⁿ_value = FT(5e-4)
    set!(model; θ=260, qᵗ=FT(0.005), qˢⁿ=qˢⁿ_value)

    op = number_concentration(model, :snow)
    @test op isa Oceananigans.AbstractOperations.KernelFunctionOperation

    ρnˢⁿ = Field(op)
    compute!(ρnˢⁿ)
    @test all(isfinite.(interior(ρnˢⁿ)))

    # Snow's n₀ depends on (q, ρ), so the closed-form rain expression cannot
    # substitute. Compare against CloudMicrophysics directly.
    snow = microphysics.categories.parameters.precip.snow
    ρ = @allowscalar reference_state.density[1, 1, 1]
    q = qˢⁿ_value
    n0 = get_n0(snow.pdf, q, ρ)
    λ⁻¹ = lambda_inverse(snow.pdf, snow.mass, q, ρ)
    expected = n0 * λ⁻¹

    @test @allowscalar isapprox(ρnˢⁿ[1, 1, 1], expected, rtol=100eps(FT))
end

@testset "NumberConcentration: unsupported species returns nothing [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    # Warm-phase 1-mom carries rain but not snow, hail, or graupel.
    microphysics = OneMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    @test number_concentration(model, :hail) === nothing
    @test number_concentration(model, :graupel) === nothing
    @test number_concentration(model, :snow) === nothing
    @test number_concentration_field(model, :hail) === nothing
end

@testset "NumberConcentration: two-moment returns prognostic field [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = TwoMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    set!(model; θ=300, qᵗ=FT(0.015))

    @test number_concentration(model, :rain) === model.microphysical_fields.ρnʳ
    @test number_concentration(model, :cloud_liquid) === model.microphysical_fields.ρnᶜˡ
    @test number_concentration(model, :snow) === nothing
end

@testset "NumberConcentration: SaturationAdjustment errors [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 100))

    microphysics = SaturationAdjustment()
    model = AtmosphereModel(grid; microphysics)

    @test_throws ErrorException number_concentration(model, :rain)
    @test_throws ErrorException number_concentration_field(model, :rain)
end

#####
##### Formerly `cloud_microphysics_1M_mixed_phase_positivity.jl`
#####

using Breeze
using CloudMicrophysics
using CloudMicrophysics.Parameters: CloudIce, CloudLiquid, Microphysics1MParams
import ClimaParams
using Oceananigans
using Test

using Breeze.Thermodynamics:
    MoistureMassFractions,
    LiquidIcePotentialTemperatureState,
    density,
    with_temperature

using Breeze.AtmosphereModels: microphysical_tendency
using Breeze.Thermodynamics: temperature

using .BreezeCloudMicrophysicsExt: OneMomentCloudMicrophysics, MixedPhaseOneMomentState,
                                   mp1m_tendencies, mpne1m_tendencies, mixed_phase_precipitation_rates,
                                   donor_limiter, one_moment_cloud_microphysics_categories

# Default numerical limiter timescale of the one-moment categories
const τⁿᵘᵐ = 10

function mixed_phase_state(FT, constants; T, qᵛ, qᶜˡ, qᶜⁱ, qʳ, qˢⁿ, p = 90000)
    q = MoistureMassFractions(FT(qᵛ), FT(qᶜˡ + qʳ), FT(qᶜⁱ + qˢⁿ))
    𝒰 = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), q, FT(1e5), FT(p)), FT(T), constants)
    ρ = density(𝒰, constants)
    ℳ = MixedPhaseOneMomentState(FT(qᶜˡ), FT(qᶜⁱ), FT(qʳ), FT(qˢⁿ), zero(FT))
    return ρ, ℳ, 𝒰
end

saturation_adjustment_1M(FT) =
    OneMomentCloudMicrophysics(FT; cloud_formation = SaturationAdjustment(FT; equilibrium = MixedPhaseEquilibrium(FT)))

non_equilibrium_1M(FT) =
    OneMomentCloudMicrophysics(FT; cloud_formation = NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT)))

@testset "Saturation-adjustment mixed-phase 1M makes snow [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    microphysics = saturation_adjustment_1M(FT)
    ρ, ℳ, 𝒰 = mixed_phase_state(FT, constants; T = 258, qᵛ = 1.5e-3, qᶜˡ = 0, qᶜⁱ = 1e-3, qʳ = 0, qˢⁿ = 1e-4)

    G = mp1m_tendencies(microphysics, ρ, ℳ, 𝒰, constants)
    @test G.ρqˢⁿ > 0
    @test microphysical_tendency(microphysics, Val(:ρqˢⁿ), ρ, ℳ, 𝒰, constants) == G.ρqˢⁿ
    @test microphysical_tendency(microphysics, Val(:ρqʳ), ρ, ℳ, 𝒰, constants) == G.ρqʳ
    @test microphysical_tendency(microphysics, Val(:ρqᵉ), ρ, ℳ, 𝒰, constants) == G.ρqᵉ

    # Above freezing, snow melts into rain
    ρ, ℳ, 𝒰 = mixed_phase_state(FT, constants; T = 280, qᵛ = 6e-3, qᶜˡ = 0, qᶜⁱ = 0, qʳ = 1e-5, qˢⁿ = 1e-3)
    G = mp1m_tendencies(microphysics, ρ, ℳ, 𝒰, constants)
    @test G.ρqˢⁿ < 0
    @test G.ρqʳ > 0
end

@testset "Mixed-phase 1M conserves water and stays non-negative over Δt = τⁿᵘᵐ [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    sa = saturation_adjustment_1M(FT)
    ne = non_equilibrium_1M(FT)
    Δt = FT(τⁿᵘᵐ)

    for T in 250:4:286, qᶜˡ in (0, 1e-3), qᶜⁱ in (0, 1e-3), qʳ in (0, 1e-6, 1e-4, 1e-3), qˢⁿ in (0, 1e-4, 8e-3), qᵛ in (2e-3, 6e-3)
        ρ, ℳ, 𝒰 = mixed_phase_state(FT, constants; T, qᵛ, qᶜˡ, qᶜⁱ, qʳ, qˢⁿ)

        G = mp1m_tendencies(sa, ρ, ℳ, 𝒰, constants)
        scale = max(abs(G.ρqᵉ), abs(G.ρqʳ), abs(G.ρqˢⁿ), floatmin(FT))
        @test abs(G.ρqᵉ + G.ρqʳ + G.ρqˢⁿ) ≤ 10eps(FT) * scale
        @test ρ * FT(qʳ)  + Δt * G.ρqʳ  ≥ -10eps(FT) * ρ * FT(qʳ + qˢⁿ + qᶜˡ + qᶜⁱ + qᵛ)
        @test ρ * FT(qˢⁿ) + Δt * G.ρqˢⁿ ≥ -10eps(FT) * ρ * FT(qʳ + qˢⁿ + qᶜˡ + qᶜⁱ + qᵛ)

        G = mpne1m_tendencies(ne, ρ, ℳ, 𝒰, constants)
        Σ = G.ρqᵛ + G.ρqᶜˡ + G.ρqᶜⁱ + G.ρqʳ + G.ρqˢⁿ
        scale = max(maximum(abs, values(G)), floatmin(FT))
        @test abs(Σ) ≤ 10eps(FT) * scale
        total = ρ * FT(qʳ + qˢⁿ + qᶜˡ + qᶜⁱ + qᵛ)
        for (name, content) in ((:ρqᶜˡ, qᶜˡ), (:ρqᶜⁱ, qᶜⁱ), (:ρqʳ, qʳ), (:ρqˢⁿ, qˢⁿ))
            @test ρ * FT(content) + Δt * G[name] ≥ -10eps(FT) * total
        end
    end
end

@testset "Donor limiter caps rain–snow collection [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    Δt = FT(τⁿᵘᵐ)

    # Abundant snow just below freezing: rain is collected on a sub-second timescale.
    ρ, ℳ, 𝒰 = mixed_phase_state(FT, constants; T = 270, qᵛ = 3.5e-3, qᶜˡ = 0, qᶜⁱ = 0, qʳ = 1e-4, qˢⁿ = 8e-3)
    for microphysics in (saturation_adjustment_1M(FT), non_equilibrium_1M(FT))
        rates = mixed_phase_precipitation_rates(microphysics, ρ, ρ, ℳ, 𝒰.moisture_mass_fractions,
                                                temperature(𝒰, constants),
                                                microphysics.categories.freezing_temperature, constants)
        @test Δt * rates.Sʳˢⁿ > ℳ.qʳ   # the unlimited rate would overdraw rain within one step
        G = microphysics isa BreezeCloudMicrophysicsExt.MP1M ? mp1m_tendencies(microphysics, ρ, ℳ, 𝒰, constants) :
                                                               mpne1m_tendencies(microphysics, ρ, ℳ, 𝒰, constants)
        @test ρ * ℳ.qʳ + Δt * G.ρqʳ ≥ -10eps(FT) * ρ * ℳ.qˢⁿ
        @test G.ρqˢⁿ > 0
    end

    @test donor_limiter(FT(1e-3), FT(1e-6), FT(τⁿᵘᵐ)) == 1                       # demand fits: untouched
    @test donor_limiter(FT(1e-4), FT(1e-4), FT(τⁿᵘᵐ)) ≈ FT(1e-4) / (τⁿᵘᵐ * FT(1e-4))
    @test donor_limiter(FT(-1e-6), FT(1e-4), FT(τⁿᵘᵐ)) == 0                      # empty donor gives nothing
    @test donor_limiter(zero(FT), zero(FT), FT(τⁿᵘᵐ)) == 1
end

@testset "Donor limiter preserves trace process rates [$FT]" for FT in all_float_types()
    τ = FT(τⁿᵘᵐ)
    for (q, ΣS) in ((1e-3, 2e-4), (1e-9, 2e-10), (1e-20, 2e-21))
        @test @inferred(donor_limiter(FT(q), FT(ΣS), τ)) ≈ FT(0.5)
        @test @inferred(donor_limiter(FT(q), FT(ΣS / 4), τ)) === one(FT)
        @test @inferred(donor_limiter(zero(FT), FT(ΣS), τ)) === zero(FT)
    end

    for q in (zero(FT), FT(1e-9), FT(-1e-9))
        @test @inferred(donor_limiter(q, zero(FT), τ)) === one(FT)
    end
end

@testset "Trace rain is collected at the donor-limited rate [$FT]" for FT in all_float_types()
    constants = ThermodynamicConstants(FT)
    # Isolate rain-to-snow collection with empty clouds and no vapor exchanges.
    parameters = Microphysics1MParams(FT; rain_condensation_evaporation=nothing, snow_deposition_sublimation=nothing)
    categories = BreezeCloudMicrophysicsExt.one_moment_cloud_microphysics_categories(FT; parameters)
    no_formation = ConstantRateCondensateFormation(zero(FT))
    cloud_formations = (saturation_adjustment_1M(FT).cloud_formation,
                        NonEquilibriumCloudFormation(no_formation, no_formation))
    ρ, ℳ, 𝒰 = mixed_phase_state(FT, constants; T = 270, qᵛ = 3.5e-3, qᶜˡ = 0, qᶜⁱ = 0, qʳ = 1e-9, qˢⁿ = 8e-3)

    for (tendencies, cloud_formation) in zip((mp1m_tendencies, mpne1m_tendencies), cloud_formations)
        microphysics = OneMomentCloudMicrophysics(FT; categories, cloud_formation)
        rates = mixed_phase_precipitation_rates(microphysics, ρ, ρ, ℳ, 𝒰.moisture_mass_fractions,
                                                temperature(𝒰, constants), categories.freezing_temperature, constants)
        @test τⁿᵘᵐ * rates.Sʳˢⁿ > ℳ.qʳ
        G = @inferred tendencies(microphysics, ρ, ℳ, 𝒰, constants)
        collected = ρ * ℳ.qʳ / τⁿᵘᵐ
        @test -G.ρqʳ ≈ collected
        @test G.ρqˢⁿ ≈ collected
        @test abs(sum(values(G))) ≤ 10eps(FT) * collected
    end
end

@testset "Mixed-phase 1M with disabled vapor exchanges [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    parameters = Microphysics1MParams(FT; rain_condensation_evaporation=nothing, snow_deposition_sublimation=nothing)
    categories = BreezeCloudMicrophysicsExt.one_moment_cloud_microphysics_categories(FT; parameters)
    ρ, ℳ, 𝒰 = mixed_phase_state(FT, constants; T = 270, qᵛ = 3.5e-3, qᶜˡ = 0, qᶜⁱ = 0, qʳ = 1e-4, qˢⁿ = 8e-3)

    for q in (zero(FT), FT(1e-3), FT(-1e-6))
        @test @inferred(donor_limiter(q, 0, categories.τⁿᵘᵐ)) === one(FT)
    end

    for (tendencies, cloud_formation) in ((mp1m_tendencies, saturation_adjustment_1M(FT).cloud_formation),
                                        (mpne1m_tendencies, non_equilibrium_1M(FT).cloud_formation))
        microphysics = OneMomentCloudMicrophysics(FT; categories, cloud_formation)
        G = @inferred tendencies(microphysics, ρ, ℳ, 𝒰, constants)
        @test all(value -> value isa FT && isfinite(value), values(G))
        @test G.ρqʳ < 0
        @test G.ρqˢⁿ > 0
        @test abs(sum(values(G))) ≤ 10eps(FT) * maximum(abs, values(G))
    end
end

@testset "Warm snow collection respects heat and donor budgets [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    # Isolate cloud-liquid collection by snow and its associated melting.
    override_file = Dict("cloud_liquid_snow_collision_efficiency" => Dict("value" => FT(1)))
    parameters = Microphysics1MParams(ClimaParams.create_toml_dict(FT; override_file);
                                      rain_autoconversion = nothing, rain_condensation_evaporation = nothing,
                                      snow_deposition_sublimation = nothing, snow_melt = nothing)
    categories = BreezeCloudMicrophysicsExt.one_moment_cloud_microphysics_categories(FT; parameters)
    no_formation = ConstantRateCondensateFormation(zero(FT))
    cloud_formations = (saturation_adjustment_1M(FT).cloud_formation,
                        NonEquilibriumCloudFormation(no_formation, no_formation))

    for (tendencies, cloud_formation) in zip((mp1m_tendencies, mpne1m_tendencies), cloud_formations)
        microphysics = OneMomentCloudMicrophysics(FT; categories, cloud_formation)
        # Exercise each donor limit, including cloud limitation that frees the snow budget.
        for (T, qᶜˡ, qˢⁿ) in ((280, 1e-3, 3e-2), (300, 1e-1, 1e-5), (300, 1e-1, 3e-2), (300, 2e-1, 3e-2))
            ρ, ℳ, 𝒰 = mixed_phase_state(FT, constants; T, qᵛ = 6e-3, qᶜˡ, qᶜⁱ = 0, qʳ = 0, qˢⁿ)
            T = temperature(𝒰, constants)
            Tᶠ = categories.freezing_temperature
            rates = mixed_phase_precipitation_rates(microphysics, ρ, ρ, ℳ, 𝒰.moisture_mass_fractions, T, Tᶠ, constants)
            G = @inferred tendencies(microphysics, ρ, ℳ, 𝒰, constants)
            collected = ρ * min(rates.Sᵃᶜᶜˡˢⁿ, ℳ.qᶜˡ / τⁿᵘᵐ)
            ℒf = Breeze.Thermodynamics.ice_latent_heat(T, constants) - Breeze.Thermodynamics.liquid_latent_heat(T, constants)
            # Sensible heat from the collected liquid can melt at most α times its mass.
            α = constants.liquid.heat_capacity * (T - Tᶠ) / ℒf
            melted = min(α * collected, ρ * ℳ.qˢⁿ / τⁿᵘᵐ)
            @test -G.ρqˢⁿ ≈ melted
            @test G.ρqʳ ≈ collected + melted
            @test abs(sum(values(G))) ≤ 10eps(FT) * maximum(abs, values(G))
            if cloud_formation isa SaturationAdjustment
                @test -G.ρqᵉ ≈ collected
            else
                @test -G.ρqᶜˡ ≈ collected
                @test iszero(G.ρqᵛ)
            end
        end
    end
end

@testset "Mixed-phase 1M models make snow and keep rain non-negative [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size = shared_size, x = (0, 1_000), y = (0, 1_000), z = (0, 1_000))
    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure = 101325, potential_temperature = 255)
    dynamics = AnelasticDynamics(reference_state)

    for microphysics in (saturation_adjustment_1M(FT), non_equilibrium_1M(FT))
        model = AtmosphereModel(grid; dynamics, microphysics)
        set!(model; θ = 255, qᵗ = 0.004)
        for _ in 1:30
            time_step!(model, 10)
        end
        ρqˢⁿ = Array(interior(model.microphysical_fields.ρqˢⁿ))
        ρqʳ = Array(interior(model.microphysical_fields.ρqʳ))
        @test all(isfinite, ρqˢⁿ)
        @test maximum(ρqˢⁿ) > 0
        @test minimum(ρqʳ) ≥ -sqrt(eps(FT))
    end
end

@testset "One-moment limiter timescale τⁿᵘᵐ [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)

    # The default is 10 s, stored in the float type of the categories
    @test one_moment_cloud_microphysics_categories(FT).τⁿᵘᵐ === FT(10)
    @test saturation_adjustment_1M(FT).categories.τⁿᵘᵐ === FT(10)
    @test one_moment_cloud_microphysics_categories(FT; τⁿᵘᵐ = 120).τⁿᵘᵐ === FT(120)

    # Isolate rain-to-snow collection, which is donor-limited at qʳ / τⁿᵘᵐ
    parameters = Microphysics1MParams(FT; rain_condensation_evaporation=nothing, snow_deposition_sublimation=nothing)
    no_formation = ConstantRateCondensateFormation(zero(FT))
    cloud_formations = (saturation_adjustment_1M(FT).cloud_formation,
                        NonEquilibriumCloudFormation(no_formation, no_formation))
    ρ, ℳ, 𝒰 = mixed_phase_state(FT, constants; T = 270, qᵛ = 3.5e-3, qᶜˡ = 0, qᶜⁱ = 0, qʳ = 1e-9, qˢⁿ = 8e-3)

    for (tendencies, cloud_formation) in zip((mp1m_tendencies, mpne1m_tendencies), cloud_formations)
        default = OneMomentCloudMicrophysics(FT; cloud_formation,
                                             categories = one_moment_cloud_microphysics_categories(FT; parameters))
        explicit = OneMomentCloudMicrophysics(FT; cloud_formation,
                                              categories = one_moment_cloud_microphysics_categories(FT; parameters, τⁿᵘᵐ = 10))
        @test tendencies(default, ρ, ℳ, 𝒰, constants) === tendencies(explicit, ρ, ℳ, 𝒰, constants)

        for τ in (60, 600)
            slow = OneMomentCloudMicrophysics(FT; cloud_formation,
                                              categories = one_moment_cloud_microphysics_categories(FT; parameters, τⁿᵘᵐ = τ))
            G = @inferred tendencies(slow, ρ, ℳ, 𝒰, constants)
            collected = ρ * ℳ.qʳ / τ
            @test -G.ρqʳ ≈ collected
            @test G.ρqˢⁿ ≈ collected
            # A step as long as τⁿᵘᵐ drains rain exactly to zero, never below
            @test ρ * ℳ.qʳ + FT(τ) * G.ρqʳ ≥ -10eps(FT) * ρ * ℳ.qʳ
        end
    end

    # Negative rain relaxes back toward zero over τⁿᵘᵐ
    ρ, ℳ, 𝒰 = mixed_phase_state(FT, constants; T = 270, qᵛ = 3.5e-3, qᶜˡ = 0, qᶜⁱ = 0, qʳ = -1e-6, qˢⁿ = 0)
    for τ in (10, 120)
        microphysics = OneMomentCloudMicrophysics(FT; cloud_formation = cloud_formations[1],
                                                  categories = one_moment_cloud_microphysics_categories(FT; τⁿᵘᵐ = τ))
        @test mp1m_tendencies(microphysics, ρ, ℳ, 𝒰, constants).ρqʳ ≈ -ρ * ℳ.qʳ / τ
    end

    # Large time steps keep rain non-negative when τⁿᵘᵐ ≥ Δt. Coarse layers keep the rain
    # sedimentation CFL (≈ 4 m/s × Δt / Δz) below one, so negative rain cannot come from transport.
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size = (2, 2, 2), x = (0, 1_000), y = (0, 1_000), z = (0, 2_000))
    reference_state = ReferenceState(grid, ThermodynamicConstants(), base_pressure = 101325, potential_temperature = 255)
    dynamics = AnelasticDynamics(reference_state)
    Δt = 120
    categories = one_moment_cloud_microphysics_categories(FT; τⁿᵘᵐ = Δt)
    microphysics = OneMomentCloudMicrophysics(FT; categories,
                                              cloud_formation = SaturationAdjustment(FT; equilibrium = MixedPhaseEquilibrium(FT)))
    model = AtmosphereModel(grid; dynamics, microphysics)
    set!(model; θ = 255, qᵗ = 0.004)
    for _ in 1:10
        time_step!(model, Δt)
    end
    ρqˢⁿ = Array(interior(model.microphysical_fields.ρqˢⁿ))
    ρqʳ = Array(interior(model.microphysical_fields.ρqʳ))
    @test all(isfinite, ρqˢⁿ)
    @test maximum(ρqˢⁿ) > 0
    @test minimum(ρqʳ) ≥ -sqrt(eps(FT))
end

#####
##### Formerly `set_to_mean_precipitating_microphysics.jl`
#####

using Breeze
using Breeze.AtmosphereModels: set_to_mean!, liquid_mass_fraction, ice_mass_fraction
using Breeze.Microphysics: NonEquilibriumCloudFormation
using CloudMicrophysics
using CloudMicrophysics.Parameters: CloudLiquid, CloudIce
using Oceananigans
using Test

using .BreezeCloudMicrophysicsExt: OneMomentCloudMicrophysics, TwoMomentCloudMicrophysics

# set_to_mean! averages the liquid and ice mass fractions of the model into the reference state,
# so every microphysics scheme must provide them, including the precipitating ones.

function horizontal_mean_profile(mass_fraction)
    field = Field(mass_fraction)
    compute!(field)
    return dropdims(sum(Array(interior(field)), dims=(1, 2)), dims=(1, 2)) ./ (size(field, 1) * size(field, 2))
end

reference_profile(field) = Array(interior(field))[1, 1, :]

@testset "set_to_mean! with precipitating microphysics [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=shared_size, x=(0, 1000), y=(0, 1000), z=(0, 1000))
    constants = ThermodynamicConstants(FT)

    # Rain varies horizontally so that the reference must hold its horizontal mean
    qʳ(x, y, z) = 1e-3 * x / 1000

    cases = (
        ("one-moment, warm phase, non-equilibrium", OneMomentCloudMicrophysics(FT),
         (; qᶜˡ=1e-3, qʳ)),
        ("one-moment, warm phase, saturation adjustment",
         OneMomentCloudMicrophysics(FT; cloud_formation=SaturationAdjustment(FT; equilibrium=WarmPhaseEquilibrium())),
         (; qʳ)),
        ("one-moment, mixed phase, non-equilibrium",
         OneMomentCloudMicrophysics(FT; cloud_formation=NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT))),
         (; qᶜˡ=1e-3, qʳ, qᶜⁱ=2e-4, qˢⁿ=3e-4)),
        ("one-moment, mixed phase, saturation adjustment",
         OneMomentCloudMicrophysics(FT; cloud_formation=SaturationAdjustment(FT; equilibrium=MixedPhaseEquilibrium(FT))),
         (; qʳ, qˢⁿ=3e-4)),
        ("two-moment", TwoMomentCloudMicrophysics(FT),
         (; qᶜˡ=1e-3, nᶜˡ=1e8, qʳ, nʳ=1e5)),
        ("P3", PredictedParticlePropertiesMicrophysics(FT),
         (; qᶜˡ=1e-3, qʳ, qⁱ=2e-4, qʷⁱ=5e-5)),
    )

    for (name, microphysics, condensate) in cases
        @testset "$name" begin
            reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300,
                                             liquid_mass_fraction=0, ice_mass_fraction=0)
            model = AtmosphereModel(grid; dynamics=AnelasticDynamics(reference_state), microphysics,
                                    thermodynamic_constants=constants)
            set!(model; θ=300, qᵗ=0.015, condensate...)

            # Without rescaling, set_to_mean! changes ρᵣ under fixed ρq, so the means are taken before
            q̄ˡ = horizontal_mean_profile(liquid_mass_fraction(model))
            qⁱ = ice_mass_fraction(model)
            q̄ⁱ = isnothing(qⁱ) ? zero(q̄ˡ) : horizontal_mean_profile(qⁱ)

            set_to_mean!(reference_state, model)

            @test all(q̄ˡ .> 0)
            @test reference_profile(reference_state.liquid_mass_fraction) ≈ q̄ˡ
            @test isnothing(qⁱ) || all(q̄ⁱ .> 0)
            @test reference_profile(reference_state.ice_mass_fraction) ≈ q̄ⁱ
        end
    end
end

#####
##### Formerly `cloud_microphysics_1M_warm_ice_deposition.jl`
#####

using Breeze
using CloudMicrophysics
using CloudMicrophysics.Parameters: CloudIce, CloudLiquid
import CloudMicrophysics.MicrophysicsNonEq as CMNonEq
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.ThermodynamicsInterface as TDI
import ClimaParams
using Oceananigans
using Test

using Breeze.Thermodynamics:
    MoistureMassFractions,
    LiquidIcePotentialTemperatureState,
    PlanarIceSurface,
    density,
    saturation_specific_humidity,
    with_temperature

using .BreezeCloudMicrophysicsExt: OneMomentCloudMicrophysics

# 1M parameters with the ClimaParams parameters named in `overrides` set to the given values
function microphysics_1m_parameters(FT, overrides; options...)
    override_file = Dict(string(name) => Dict("value" => value) for (name, value) in pairs(overrides))
    return CMP.Microphysics1MParams(ClimaParams.create_toml_dict(FT; override_file); options...)
end

@testset "MPNE1M suppresses warm cloud-ice growth [$(FT)]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    microphysics = OneMomentCloudMicrophysics(FT;
                                              cloud_formation = NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT)))

    T = FT(276)
    qᵛ = FT(0.007)
    qᶜˡ = FT(0)
    qᶜⁱ = FT(0)
    qʳ = FT(0)
    qˢⁿ = FT(0)

    q = MoistureMassFractions(qᵛ, qᶜˡ + qʳ, qᶜⁱ + qˢⁿ)
    𝒰 = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), q, FT(1e5), FT(101325)), T, constants)
    ρ = density(𝒰, constants)

    qᵛ⁺ⁱ = saturation_specific_humidity(T, ρ, constants, PlanarIceSurface())
    @test qᵛ > qᵛ⁺ⁱ

    ℳ = BreezeCloudMicrophysicsExt.MixedPhaseOneMomentState(qᶜˡ, qᶜⁱ, qʳ, qˢⁿ, zero(FT))
    G = BreezeCloudMicrophysicsExt.mpne1m_tendencies(microphysics, ρ, ℳ, 𝒰, constants)

    tps = TDI.TD.Parameters.ThermodynamicsParameters(FT)
    mp = CMP.Microphysics1MParams(FT)
    microphysical_state = (; q_tot=qᵛ + qᶜˡ + qᶜⁱ + qʳ + qˢⁿ, q_lcl=qᶜˡ, q_icl=qᶜⁱ, q_rai=qʳ, q_sno=qˢⁿ)
    thermodynamic_state = (; ρ, T)

    # With no condensate, vapor deposition is the only source of cloud ice
    reference = CMNonEq.conv_q_vap_to_q_icl(mp.processes.cloud_ice_formation, mp, tps,
                                            microphysical_state, thermodynamic_state)

    @test reference == zero(FT)
    @test G.ρqᶜⁱ / ρ == zero(FT)
end

@testset "CloudMicrophysics 1M process options [$(FT)]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    disabled_options = (;
        cloud_liquid_formation = nothing,
        cloud_ice_formation = nothing,
        cloud_ice_melt = nothing,
        rain_autoconversion = nothing,
        snow_autoconversion = nothing,
        rain_condensation_evaporation = nothing,
        snow_deposition_sublimation = nothing,
        snow_melt = nothing,
        cloud_liquid_rain_accretion = nothing,
        cloud_liquid_snow_accretion = nothing,
        cloud_ice_rain_accretion = nothing,
        cloud_ice_snow_accretion = nothing,
        rain_snow_accretion = nothing,
    )

    evaluate_tendencies = function (parameters, T, qᵛ, qᶜˡ, qᶜⁱ, qʳ, qˢⁿ;
                                    freezing_temperature = FT(273.15))
        categories = BreezeCloudMicrophysicsExt.one_moment_cloud_microphysics_categories(
            FT;
            parameters,
            freezing_temperature,
        )
        cloud_formation = NonEquilibriumCloudFormation(nothing, CloudIce(FT))
        microphysics = OneMomentCloudMicrophysics(FT; categories, cloud_formation)
        q = MoistureMassFractions(qᵛ, qᶜˡ + qʳ, qᶜⁱ + qˢⁿ)
        𝒰 = with_temperature(
            LiquidIcePotentialTemperatureState(zero(FT), q, FT(1e5), FT(101325)),
            T,
            constants,
        )
        ρ = density(𝒰, constants)
        ℳ = BreezeCloudMicrophysicsExt.MixedPhaseOneMomentState(qᶜˡ, qᶜⁱ, qʳ, qˢⁿ, zero(FT))
        tendencies = @inferred BreezeCloudMicrophysicsExt.mpne1m_tendencies(
            microphysics,
            ρ,
            ℳ,
            𝒰,
            constants,
        )
        return tendencies, microphysics
    end

    disabled_microphysics = CMP.Microphysics1MParams(FT; disabled_options...)

    # Supersaturation-dependent ice autoconversion transfers cloud ice to snow.
    options = merge(disabled_options, (; snow_autoconversion = CMP.WithSupersaturation()))
    parameters = microphysics_1m_parameters(FT, (; ice_snow_threshold_radius = FT(25e-6)); options...)
    tendencies, = evaluate_tendencies(parameters, FT(250), FT(0.01), FT(0), FT(1e-4), FT(0), FT(0))
    @test tendencies.ρqᶜⁱ < 0
    @test tendencies.ρqˢⁿ > 0
    @test tendencies.ρqᶜⁱ ≈ -tendencies.ρqˢⁿ

    # SublimationOnly suppresses supersaturated snow deposition.
    options = merge(disabled_options, (; snow_deposition_sublimation = CMP.SublimationOnly()))
    parameters = CMP.Microphysics1MParams(FT; options...)
    tendencies, = evaluate_tendencies(parameters, FT(250), FT(0.01), FT(0), FT(0), FT(0), FT(1e-4))
    @test all(iszero, tendencies)

    options = merge(disabled_options, (; snow_deposition_sublimation = CMP.DepositionAndSublimation()))
    parameters = CMP.Microphysics1MParams(FT; options...)
    tendencies, = evaluate_tendencies(parameters, FT(250), FT(0.01), FT(0), FT(0), FT(0), FT(1e-4))
    @test tendencies.ρqᵛ < 0
    @test tendencies.ρqˢⁿ > 0

    # Numerical repair remains active when physical cloud formation is disabled.
    tendencies, = evaluate_tendencies(
        disabled_microphysics,
        FT(250),
        FT(0.001),
        FT(-1e-4),
        FT(0),
        FT(1e-4),
        FT(0),
    )
    @test tendencies.ρqᶜˡ > 0
    @test tendencies.ρqʳ < 0
    @test sum(tendencies) ≈ zero(FT) atol=eps(FT)

    tendencies, = evaluate_tendencies(
        disabled_microphysics,
        FT(250),
        FT(0.001),
        FT(0),
        FT(-1e-4),
        FT(0),
        FT(1e-4),
    )
    @test tendencies.ρqᵛ < 0
    @test tendencies.ρqᶜⁱ > 0
    @test sum(tendencies) ≈ zero(FT) atol=eps(FT)

    tendencies, = evaluate_tendencies(
        disabled_microphysics,
        FT(250),
        FT(0.001),
        FT(0),
        FT(1e-4),
        FT(0),
        FT(-1e-4),
    )
    @test tendencies.ρqᵛ < 0
    @test tendencies.ρqˢⁿ > 0
    @test sum(tendencies) ≈ zero(FT) atol=eps(FT)

    # TemperatureDependent formation uses the Frostenberg deposition timescale.
    options = merge(disabled_options, (; cloud_ice_formation = CMP.TemperatureDependent()))
    overrides = (; sublimation_deposition_timescale = FT(10),
                 Frostenberg2023_standard_deviation = FT(1),
                 Frostenberg2023_b_coefficient = FT(1))
    parameters = microphysics_1m_parameters(FT, overrides; options...)
    tendencies, microphysics = evaluate_tendencies(
        parameters,
        FT(250),
        FT(0.01),
        FT(0),
        FT(1e-4),
        FT(0),
        FT(0),
    )
    @test microphysics.cloud_formation.ice isa BreezeCloudMicrophysicsExt.TemperatureDependentIceFormation
    @test tendencies.ρqᵛ < 0
    @test tendencies.ρqᶜⁱ > 0

    # CloudIceMelt transfers cloud ice to liquid and honors the category freezing temperature.
    options = merge(disabled_options, (; cloud_ice_melt = CMP.CloudIceMelt()))
    parameters = CMP.Microphysics1MParams(FT; options...)
    tendencies, = evaluate_tendencies(parameters, FT(280), FT(0.001), FT(0), FT(1e-4), FT(0), FT(0))
    @test tendencies.ρqᶜˡ > 0
    @test tendencies.ρqᶜⁱ < 0
    @test tendencies.ρqᶜˡ ≈ -tendencies.ρqᶜⁱ

    tendencies, = evaluate_tendencies(
        parameters,
        FT(280),
        FT(0.001),
        FT(0),
        FT(1e-4),
        FT(0),
        FT(0);
        freezing_temperature = FT(285),
    )
    @test all(iszero, tendencies)
end

# Kessler rain autoconversion parameters whose timescale and threshold depend on the vertical velocity:
# a 10× faster conversion and a halved threshold in convective conditions.
# ClimaParams sets the convective values and the ratios of the quiescent to the convective values.
function convective_rain_autoconversion(FT)
    acnv = CMP.Microphysics1MParams(FT).process_params.rain_autoconversion
    overrides = (; rain_autoconversion_timescale = acnv.τ_slow / 10,
                 rain_autoconversion_timescale_stratiform_scale = FT(10),
                 cloud_liquid_water_specific_humidity_autoconversion_threshold = acnv.q_threshold_slow / 2,
                 cloud_liquid_water_specific_humidity_autoconversion_threshold_stratiform_scale = FT(2))
    return microphysics_1m_parameters(FT, overrides)
end

@testset "Rain autoconversion depends on the vertical velocity [$(FT)]" for FT in test_float_types()
    default = CMP.Microphysics1MParams(FT)
    @test default.process_params.rain_autoconversion isa CMP.KesslerAcnv
    convective = convective_rain_autoconversion(FT)
    w₀ = convective.process_params.rain_autoconversion.w_0
    qᶜˡ = FT(1e-3)

    autoconversion(parameters, w) = BreezeCloudMicrophysicsExt.liquid_autoconversion(parameters, qᶜˡ, FT(w))

    # Default parameters: slow and fast values are equal, so the rate does not depend on w
    @test autoconversion(default, 0) > 0
    @test autoconversion(default, 10) == autoconversion(default, 0)
    @test autoconversion(default, -10) == autoconversion(default, 0)

    # Velocity-dependent parameters: quiescent rate at rest and in downdrafts, faster in updrafts
    # (CloudMicrophysics blends with w₊ = max(w, 0))
    @test autoconversion(convective, 0) == autoconversion(default, 0)
    @test autoconversion(convective, w₀) > autoconversion(convective, 0)
    @test autoconversion(convective, 10w₀) > autoconversion(convective, w₀)
    @test autoconversion(convective, -w₀) == autoconversion(convective, 0)
end

function autoconversion_test_model(::Type{FT}, cloud_formation, parameters) where FT
    grid = RectilinearGrid(default_arch, FT; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 1000),
                           topology=(Periodic, Periodic, Bounded))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=290)
    categories = BreezeCloudMicrophysicsExt.one_moment_cloud_microphysics_categories(FT; parameters)
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation, categories)
    return AtmosphereModel(grid; dynamics=AnelasticDynamics(reference_state), microphysics)
end

# Uniform cloud liquid and no rain. Without rain there is no rain advection, sedimentation,
# accretion, or evaporation, so the rain tendency is the autoconversion alone.
function set_cloudy_state!(model; kw...)
    if haskey(model.microphysical_fields, :ρqᶜˡ)
        # Set qᶜˡ together with qᵗ so that qᵗ is the total water whatever the prior state
        set!(model; θ=290, qᵗ=0.012, qᶜˡ=1e-3, kw...)
    else # saturation adjustment: supersaturate to make cloud liquid
        set!(model; θ=290, qᵗ=0.02, kw...)
    end
    return model
end

# Rain tendency and precipitation rate in the cells whose bounding w-faces are both interior.
function rain_tendency(model)
    Breeze.AtmosphereModels.compute_tendencies!(model)
    precipitation = compute!(precipitation_rate(model, :liquid))
    ks = 2:model.grid.Nz-1
    return (tendency = Array(interior(model.timestepper.Gⁿ.ρqʳ))[:, :, ks],
            precipitation = Array(interior(precipitation))[:, :, ks])
end

function rain_tendency_with_vertical_velocity(model, w)
    set_cloudy_state!(model)
    # Prescribe w directly, bypassing the pressure projection in `set!`
    interior(model.velocities.w, :, :, 2:model.grid.Nz) .= w
    return rain_tendency(model)
end

@testset "Rain autoconversion in AtmosphereModel follows the vertical velocity [$(FT)]" for FT in test_float_types()
    default = CMP.Microphysics1MParams(FT)
    convective = convective_rain_autoconversion(FT)
    w = 5 * convective.process_params.rain_autoconversion.w_0

    for (name, cloud_formation) in (("warm non-equilibrium", NonEquilibriumCloudFormation(CloudLiquid(FT), nothing)),
                                    ("mixed-phase non-equilibrium", NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT))),
                                    ("warm saturation adjustment", SaturationAdjustment(FT; equilibrium=WarmPhaseEquilibrium())))
        @testset "$name" begin
            model = autoconversion_test_model(FT, cloud_formation, convective)
            at_rest = rain_tendency_with_vertical_velocity(model, 0)
            moving = rain_tendency_with_vertical_velocity(model, w)
            @test all(at_rest.tendency .> 0)
            @test all(moving.tendency .> at_rest.tendency)
            @test all(moving.precipitation .> at_rest.precipitation)

            # Default parameters: no dependence on w
            model = autoconversion_test_model(FT, cloud_formation, default)
            @test rain_tendency_with_vertical_velocity(model, w) == rain_tendency_with_vertical_velocity(model, 0)
        end
    end
end

function compressible_autoconversion_model(grid, cloud_formation, parameters, time_discretization)
    FT = eltype(grid)
    categories = BreezeCloudMicrophysicsExt.one_moment_cloud_microphysics_categories(FT; parameters)
    microphysics = OneMomentCloudMicrophysics(FT; cloud_formation, categories)
    dynamics = CompressibleDynamics(time_discretization; reference_potential_temperature=290)
    return AtmosphereModel(grid; dynamics, microphysics)
end

# The transport velocity differs from the physical velocity on terrain-following grids, where it
# is the contravariant w̃ = w - (∂z/∂x) u, and under `AcousticRungeKutta3`, where it is the
# acoustic time average. Autoconversion must follow the physical vertical velocity of the state.
@testset "Rain autoconversion follows the physical vertical velocity [$(FT)]" for FT in test_float_types()
    convective = convective_rain_autoconversion(FT)
    w₀ = convective.process_params.rain_autoconversion.w_0

    # The warm scheme uses the default microphysics kernel, the mixed-phase scheme the fused MPNE1M kernel
    cloud_formations = (NonEquilibriumCloudFormation(CloudLiquid(FT), nothing),
                        NonEquilibriumCloudFormation(CloudLiquid(FT), CloudIce(FT)))

    @testset "Level flow over terrain" for cloud_formation in cloud_formations
        Nz = 4
        z = TerrainFollowingVerticalDiscretization(collect(range(0, 2000, length=Nz+1)))
        grid = RectilinearGrid(default_arch, FT; size=(8, Nz), halo=(5, 5), x=(-5000, 5000), z,
                               topology=(Periodic, Flat, Bounded))
        materialize_terrain!(grid, x -> 500 * exp(-x^2 / 1500^2))

        model = compressible_autoconversion_model(grid, cloud_formation, convective, ExplicitTimeStepping())
        ρ = model.dynamics.reference_state.density
        set_cloudy_state!(model; ρ, u=0, w=0)
        at_rest = rain_tendency(model)

        # Above the ground, level flow has no vertical velocity but a nonzero w̃ = -(∂z/∂x) u
        set_cloudy_state!(model; ρ, u=20, w=0)
        w̃ = Array(interior(model.dynamics.contravariant_vertical_velocity))
        @test maximum(abs, w̃[:, :, 2:Nz]) > w₀
        @test rain_tendency(model) == at_rest
    end

    @testset "AcousticRungeKutta3 time-averaged velocity" for cloud_formation in cloud_formations
        grid = RectilinearGrid(default_arch, FT; size=shared_size, x=(0, 100), y=(0, 100), z=(0, 1000),
                               topology=(Periodic, Periodic, Bounded))
        model = compressible_autoconversion_model(grid, cloud_formation, convective, SplitExplicitTimeDiscretization())
        @test model.timestepper isa AcousticRungeKutta3

        set_cloudy_state!(model; ρ=model.dynamics.reference_state.density)
        at_rest = rain_tendency(model)

        # An acoustic-mean vertical velocity that disagrees with the state does not change autoconversion...
        fill!(model.timestepper.substepper.time_averaged_velocities.w, 5w₀)
        @test rain_tendency(model) == at_rest

        # ...but the vertical velocity of the state does
        interior(model.velocities.w, :, :, 2:model.grid.Nz) .= 5w₀
        moving = rain_tendency(model)
        @test all(moving.tendency .> at_rest.tendency)
        @test all(moving.precipitation .> at_rest.precipitation)
    end
end
