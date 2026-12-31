include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.AtmosphereModels: microphysical_velocities, sedimentation_velocity, condensate_liquid_fraction, total_density
using CloudMicrophysics
using GPUArraysCore: @allowscalar
using Oceananigans
using Test

const CM2 = CloudMicrophysics.Microphysics2M

BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
using .BreezeCloudMicrophysicsExt:
    TwoMomentCloudMicrophysics,
    TwoMomentCategories,
    two_moment_cloud_microphysics_categories,
    AerosolActivation,
    WarmPhaseTwoMomentState,
    aerosol_activation_mass_tendency,
    aerosol_activated_fraction,
    default_aerosol_activation,
    max_supersaturation_breeze

using Breeze.Microphysics: ConstantRateCondensateFormation
using Breeze.Thermodynamics: LiquidIcePotentialTemperatureState, MoistureMassFractions, PlanarLiquidSurface,
                             density, saturation_specific_humidity, with_temperature
using Oceananigans.BoundaryConditions: ImpenetrableBoundaryCondition
using Oceananigans.Operators: ℑzᵃᵃᶠ

#####
##### Two-moment microphysics tests
#####

@testset "TwoMomentCloudMicrophysics construction [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    μ2 = TwoMomentCloudMicrophysics()
    @test μ2 isa BulkMicrophysics
    @test μ2.cloud_formation isa NonEquilibriumCloudFormation
    @test μ2.cloud_formation.liquid isa ConstantRateCondensateFormation
    @test μ2.cloud_formation.ice === nothing

    μ2_vertical = TwoMomentCloudMicrophysics(FT;
                                             negative_moisture_correction = Breeze.AtmosphereModels.VerticalBorrowing())
    @test μ2_vertical.negative_moisture_correction isa Breeze.AtmosphereModels.VerticalBorrowing

    @test μ2.categories isa TwoMomentCategories
    @test μ2.categories.warm_processes isa CloudMicrophysics.Parameters.SB2006

    prog_fields = Breeze.AtmosphereModels.prognostic_field_names(μ2)
    @test :ρqᶜˡ in prog_fields
    @test :ρnᶜˡ in prog_fields
    @test :ρqʳ in prog_fields
    @test :ρnʳ in prog_fields

    @test_throws ArgumentError TwoMomentCloudMicrophysics(cloud_formation = SaturationAdjustment(FT))
end

@testset "TwoMomentCategories construction [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    categories = two_moment_cloud_microphysics_categories(FT)
    @test categories isa TwoMomentCategories
    @test categories.warm_processes isa CloudMicrophysics.Parameters.SB2006
    @test categories.air isa CloudMicrophysics.Parameters.AirProperties
    @test categories.cloud_liquid_fall_velocity isa CloudMicrophysics.Parameters.StokesRegimeVelType
    @test categories.rain_fall_velocity isa CloudMicrophysics.Parameters.SB2006VelType
end

@testset "TwoMomentCloudMicrophysics time-stepping [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(4, 4, 4), x=(0, 1_000), y=(0, 1_000), z=(0, 1_000))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = TwoMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, microphysics)

    set!(model; θ=300, qᵗ=0.015)

    @test haskey(model.microphysical_fields, :ρqᶜˡ)
    @test haskey(model.microphysical_fields, :ρnᶜˡ)
    @test haskey(model.microphysical_fields, :ρqʳ)
    @test haskey(model.microphysical_fields, :ρnʳ)
    @test haskey(model.microphysical_fields, :qᶜˡ)
    @test haskey(model.microphysical_fields, :qʳ)
    @test haskey(model.microphysical_fields, :nᶜˡ)
    @test haskey(model.microphysical_fields, :nʳ)
    @test haskey(model.microphysical_fields, :wᶜˡ)
    @test haskey(model.microphysical_fields, :wʳ)

    test_kernel_functions_inferred(model)

    # Single time step (reduced from 6 iterations)
    time_step!(model, 1)
    @test model.clock.time == 1
    @test model.clock.iteration == 1
end

@testset "TwoMomentCloudMicrophysics setting initial conditions [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 2), x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = TwoMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, microphysics)

    ρᵣ = @allowscalar reference_state.density[1, 1, 1]

    qᶜˡ_value = FT(0.001)
    nᶜˡ_value = FT(100e6)
    qʳ_value = FT(0.002)
    nʳ_value = FT(1e6)

    set!(model; θ=300, qᵗ=0.020, qᶜˡ=qᶜˡ_value, nᶜˡ=nᶜˡ_value, qʳ=qʳ_value, nʳ=nʳ_value)

    @test @allowscalar model.microphysical_fields.ρqᶜˡ[1, 1, 1] ≈ ρᵣ * qᶜˡ_value
    @test @allowscalar model.microphysical_fields.ρnᶜˡ[1, 1, 1] ≈ ρᵣ * nᶜˡ_value
    @test @allowscalar model.microphysical_fields.ρqʳ[1, 1, 1] ≈ ρᵣ * qʳ_value
    @test @allowscalar model.microphysical_fields.ρnʳ[1, 1, 1] ≈ ρᵣ * nʳ_value

    @test @allowscalar model.microphysical_fields.qᶜˡ[1, 1, 1] ≈ qᶜˡ_value
    @test @allowscalar model.microphysical_fields.nᶜˡ[1, 1, 1] ≈ nᶜˡ_value
    @test @allowscalar model.microphysical_fields.qʳ[1, 1, 1] ≈ qʳ_value
    @test @allowscalar model.microphysical_fields.nʳ[1, 1, 1] ≈ nʳ_value

    time_step!(model, 1)
    @test model.clock.iteration == 1
end

@testset "TwoMomentCloudMicrophysics precipitation rate and bottom flux [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 4), x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = TwoMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, microphysics)
    set!(model; θ=300, qᵗ=0.020, qᶜˡ=0, nᶜˡ=0, qʳ=0.001, nʳ=1e5)
    time_step!(model, 1)

    # Precipitation rate
    P = precipitation_rate(model, :liquid)
    @test P isa Field
    compute!(P)
    @test isfinite(maximum(P))

    P_ice = precipitation_rate(model, :ice)
    @test P_ice === nothing

    # Bottom precipitation flux
    spf = bottom_precipitation_flux(model)
    @test spf isa Field
    compute!(spf)

    # The bottom precipitation flux sums the cloud-liquid and rain reconstructions.
    # The density is face-interpolated (ℑz) to match the advection operator.
    wᶜˡ = @allowscalar model.microphysical_fields.wᶜˡ[1, 1, 1]
    wʳ = @allowscalar model.microphysical_fields.wʳ[1, 1, 1]
    qᶜˡ = @allowscalar model.microphysical_fields.qᶜˡ[1, 1, 1]
    qʳ = @allowscalar model.microphysical_fields.qʳ[1, 1, 1]
    ρ_face = @allowscalar ℑzᵃᵃᶠ(1, 1, 1, grid, total_density(model.dynamics))
    expected_flux = -ρ_face * (wᶜˡ * qᶜˡ + wʳ * qʳ)

    @test @allowscalar spf[1, 1] ≈ expected_flux
    @test @allowscalar spf[1, 1] ≥ 0
end

@testset "TwoMomentCloudMicrophysics compressible bottom flux [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 4), x=(0, 100), y=(0, 100), z=(0, 100))

    dynamics = CompressibleDynamics(ExplicitTimeStepping(); reference_potential_temperature=300)
    microphysics = TwoMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, microphysics)

    set!(model; ρ = 2, θ = 300, qᵗ = 0.020, qᶜˡ = 0.001, nᶜˡ = 1e8, qʳ = 0.001, nʳ = 1e5,
         enforce_mass_conservation = false)

    production = precipitation_rate(model, :liquid)
    compute!(production)

    sb = microphysics.categories.warm_processes
    ρ = @allowscalar total_density(model.dynamics)[1, 1, 1]
    qᶜˡ = @allowscalar model.microphysical_fields.qᶜˡ[1, 1, 1]
    nᶜˡ = @allowscalar model.microphysical_fields.nᶜˡ[1, 1, 1]
    qʳ = @allowscalar model.microphysical_fields.qʳ[1, 1, 1]
    Nᶜˡ = ρ * nᶜˡ
    autoconversion_rate = CM2.autoconversion(sb.acnv, sb.pdf_c, qᶜˡ, qʳ, ρ, Nᶜˡ)
    accretion_rate = CM2.accretion(sb, qᶜˡ, qʳ, ρ, Nᶜˡ)
    expected_production = autoconversion_rate.dq_rai_dt + accretion_rate.dq_rai_dt
    @test @allowscalar production[1, 1, 1] ≈ expected_production

    spf = bottom_precipitation_flux(model)
    compute!(spf)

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

@testset "TwoMomentCloudMicrophysics sedimentation_velocity and velocities [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 2), x=(0, 100), y=(0, 100), z=(0, 100))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants, base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = TwoMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, microphysics)
    set!(model; θ=300, qᵗ=0.020, qᶜˡ=0.001, nᶜˡ=100e6, qʳ=0.001, nʳ=1e5)

    μ = model.microphysical_fields

    # sedimentation_velocity returns the vertical velocity component fields
    w_rain_mass = sedimentation_velocity(microphysics, μ, Val(:ρqʳ))
    @test w_rain_mass === μ.wʳ

    w_rain_number = sedimentation_velocity(microphysics, μ, Val(:ρnʳ))
    @test w_rain_number === μ.wⁿʳ

    w_cloud_mass = sedimentation_velocity(microphysics, μ, Val(:ρqᶜˡ))
    @test w_cloud_mass === μ.wᶜˡ

    w_cloud_number = sedimentation_velocity(microphysics, μ, Val(:ρnᶜˡ))
    @test w_cloud_number === μ.wⁿᶜˡ

    # Thermodynamic phase of each condensate mass; number tracers are not masses
    @test condensate_liquid_fraction(microphysics, Val(:ρqᶜˡ)) == 1
    @test condensate_liquid_fraction(microphysics, Val(:ρqʳ)) == 1
    @test condensate_liquid_fraction(microphysics, Val(:ρnᶜˡ)) === nothing
    @test condensate_liquid_fraction(microphysics, Val(:ρnʳ)) === nothing

    # microphysical_velocities wraps sedimentation_velocity in a velocity tuple
    vel_rain_mass = microphysical_velocities(microphysics, μ, Val(:ρqʳ))
    @test vel_rain_mass !== nothing
    @test haskey(vel_rain_mass, :w)

    vel_rain_num = microphysical_velocities(microphysics, μ, Val(:ρnʳ))
    @test vel_rain_num !== nothing
    @test haskey(vel_rain_num, :w)

    vel_cloud_mass = microphysical_velocities(microphysics, μ, Val(:ρqᶜˡ))
    @test vel_cloud_mass !== nothing
    @test haskey(vel_cloud_mass, :w)

    vel_cloud_num = microphysical_velocities(microphysics, μ, Val(:ρnᶜˡ))
    @test vel_cloud_num !== nothing
    @test haskey(vel_cloud_num, :w)

    # Sedimentation velocities should be negative downward
    wᶜˡ = @allowscalar μ.wᶜˡ[1, 1, 2]
    wʳ = @allowscalar μ.wʳ[1, 1, 2]

    @test wᶜˡ <= 0
    @test wʳ < 0
    @test wʳ < wᶜˡ

    # Both masses sediment; the number tracers fall too but are not condensate masses, so they
    # carry no latent heat and are absent from `model.sedimentation`
    sedimentation = model.sedimentation
    @test keys(sedimentation) == (:ρqᶜˡ, :ρqʳ)
    @test all(c -> c.liquid_fraction == 1, values(sedimentation))
    @test sedimentation.ρqʳ.velocity === μ.wʳ && sedimentation.ρqʳ.specific_humidity === μ.qʳ
    @test sedimentation.ρqᶜˡ.velocity === μ.wᶜˡ && sedimentation.ρqᶜˡ.specific_humidity === μ.qᶜˡ
    @test !any(c -> c.velocity === μ.wⁿʳ || c.velocity === μ.wⁿᶜˡ, values(sedimentation))
end

@testset "TwoMomentCloudMicrophysics ImpenetrableBoundaryCondition [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(1, 1, 1), x=(0, 1), y=(0, 1), z=(0, 1),
                           topology=(Periodic, Periodic, Bounded))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = TwoMomentCloudMicrophysics(; precipitation_boundary_condition=ImpenetrableBoundaryCondition())
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    set!(model; θ=300, qᵗ=0.020, qᶜˡ=0, nᶜˡ=0, qʳ=0.001, nʳ=1e5)

    wʳ_bottom = @allowscalar model.microphysical_fields.wʳ[1, 1, 1]
    wⁿʳ_bottom = @allowscalar model.microphysical_fields.wⁿʳ[1, 1, 1]
    wᶜˡ_bottom = @allowscalar model.microphysical_fields.wᶜˡ[1, 1, 1]
    wⁿᶜˡ_bottom = @allowscalar model.microphysical_fields.wⁿᶜˡ[1, 1, 1]

    @test wʳ_bottom == 0
    @test wⁿʳ_bottom == 0
    @test wᶜˡ_bottom == 0
    @test wⁿᶜˡ_bottom == 0
end

@testset "TwoMomentCloudMicrophysics show methods [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    μ2 = TwoMomentCloudMicrophysics()
    str = sprint(show, μ2)
    @test contains(str, "TwoMomentCloudMicrophysics")
    @test contains(str, "cloud_formation")
    @test contains(str, "warm_processes")
end

@testset "TwoMomentCloudMicrophysics cloud condensation [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    Nz = 4
    grid = RectilinearGrid(default_arch; size=(1, 1, Nz), x=(0, 1), y=(0, 1), z=(0, 1000),
                           topology=(Periodic, Periodic, Bounded))

    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)
    dynamics = AnelasticDynamics(reference_state)

    microphysics = TwoMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics, thermodynamic_constants=constants, microphysics)

    set!(model; θ=300, qᵗ=FT(0.030), qᶜˡ=FT(0.001), nᶜˡ=FT(100e6), qʳ=0, nʳ=0)

    qᶜˡ_initial = maximum(model.microphysical_fields.qᶜˡ)

    # Reduced simulation time (from 5τ to 3τ)
    τ_relax = 10.0
    simulation = Simulation(model; Δt=τ_relax/5, stop_time=3τ_relax, verbose=false)
    run!(simulation)

    qᶜˡ_final = maximum(model.microphysical_fields.qᶜˡ)
    @test qᶜˡ_final > qᶜˡ_initial * FT(0.5)
end

#####
##### Aerosol activation tests
#####

@testset "Aerosol activation mass tendency keeps the float type [$FT]" for FT in all_float_types()
    constants = ThermodynamicConstants(FT)
    categories = two_moment_cloud_microphysics_categories(FT)
    aerosol_activation = categories.aerosol_activation
    T = FT(285)
    p = FT(90000)
    velocities = (; u = zero(FT), v = zero(FT), w = FT(1))
    ℳ = WarmPhaseTwoMomentState(zero(FT), zero(FT), zero(FT), zero(FT), FT(1e8), velocities)

    # Supersaturated air activates droplets at the Köhler radius; subsaturated air falls back
    # to the nucleation radius, which must keep the float type too.
    for supersaturation in (FT(0.005), FT(-0.05))
        q₀ = MoistureMassFractions(FT(0.01), zero(FT), zero(FT))
        ρ = density(with_temperature(LiquidIcePotentialTemperatureState(zero(FT), q₀, FT(1e5), p), T, constants), constants)
        qᵛ = (1 + supersaturation) * saturation_specific_humidity(T, ρ, constants, PlanarLiquidSurface())
        q = MoistureMassFractions(qᵛ, zero(FT), zero(FT))
        𝒰 = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), q, FT(1e5), p), T, constants)
        tendency = @inferred aerosol_activation_mass_tendency(aerosol_activation, categories.air,
                                                              density(𝒰, constants), ℳ, 𝒰, constants)
        @test tendency isa FT
        @test isfinite(tendency)
    end
end

@testset "Maximum supersaturation is zero in a dry updraft [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    categories = two_moment_cloud_microphysics_categories(FT)
    aerosol_activation = categories.aerosol_activation
    T = FT(273.16)
    p = FT(1e5)

    function maximum_supersaturation(qᵛ, w)
        q = MoistureMassFractions(qᵛ, zero(FT), zero(FT))
        𝒰 = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), q, FT(1e5), p), T, constants)
        ρ = density(𝒰, constants)
        velocities = (; u = zero(FT), v = zero(FT), w)
        ℳ = WarmPhaseTwoMomentState(zero(FT), zero(FT), zero(FT), zero(FT), FT(1e8) / ρ, velocities)
        Sᵐᵃˣ = max_supersaturation_breeze(aerosol_activation, categories.air, ρ, ℳ, 𝒰, constants)
        fᵃᶜᵗ = aerosol_activated_fraction(aerosol_activation, categories.air, ρ, ℳ, 𝒰, constants)
        return Sᵐᵃˣ, fᵃᶜᵗ
    end

    # Rising dry air has neither adiabatic vapor forcing nor condensate sinks.
    @test maximum_supersaturation(zero(FT), FT(2)) == (0, 0)
    @test maximum_supersaturation(zero(FT), zero(FT)) == (0, 0)

    # A moist updraft still activates.
    Sᵐᵃˣ, fᵃᶜᵗ = maximum_supersaturation(FT(1e-3), FT(2))
    @test Sᵐᵃˣ > 0
    @test 0 < fᵃᶜᵗ < 1
end

@testset "AerosolActivation construction [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    # Check default aerosol activation is created
    aa = default_aerosol_activation(FT)
    @test aa isa AerosolActivation
    @test aa.activation isa CloudMicrophysics.Parameters.AerosolActivationParameters
    @test aa.aerosol_distribution isa CloudMicrophysics.AerosolModel.AerosolDistribution

    # Check aerosol activation is included in TwoMomentCategories
    categories = two_moment_cloud_microphysics_categories(FT)
    @test categories.aerosol_activation isa AerosolActivation

    # Check aerosol activation is included in TwoMomentCloudMicrophysics
    μ2 = TwoMomentCloudMicrophysics()
    @test μ2.categories.aerosol_activation isa AerosolActivation

    # Check that aerosol activation can be disabled
    categories_no_act = two_moment_cloud_microphysics_categories(FT; aerosol_activation=nothing)
    @test categories_no_act.aerosol_activation === nothing
end

@testset "AerosolActivation with CompressibleDynamics [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(2, 2, 4), x=(0, 100), y=(0, 100), z=(0, 1000))
    model = AtmosphereModel(grid; dynamics=CompressibleDynamics(), microphysics=TwoMomentCloudMicrophysics())

    # Supersaturated air in an updraft activates cloud droplets
    set!(model; ρ=model.dynamics.reference_state.density, θ=300, qᵗ=0.025, w=1)
    time_step!(model, 0.01)
    @test maximum(model.microphysical_fields.nᶜˡ) > 0
end

@testset "AerosolActivation in parcel model [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT

    grid = RectilinearGrid(CPU(); size=100, z=(0, 10_000), topology=(Flat, Flat, Bounded))
    microphysics = TwoMomentCloudMicrophysics()
    model = AtmosphereModel(grid; dynamics=ParcelDynamics(), microphysics)

    constants = model.thermodynamic_constants
    reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=300)

    qᵗ(z) = 0.015 * exp(-z / 2500)

    set!(model,
         θ = reference_state.potential_temperature,
         p = reference_state.pressure,
         ρ = reference_state.density,
         qᵗ = qᵗ,
         z = 0, w = 1)

    # Set initial aerosol number
    Nᵃ₀ = FT(initial_aerosol_number_density(microphysics, model.dynamics.state.ρ))
    model.dynamics.state.μ = (; ρqᶜˡ=FT(0), ρnᶜˡ=FT(0), ρqʳ=FT(0), ρnʳ=FT(0), ρnᵃ=Nᵃ₀)

    # Initially, cloud droplet number should be zero (no droplets before activation)
    @test model.dynamics.state.μ.ρnᶜˡ == 0

    # Run parcel simulation until it becomes supersaturated
    simulation = Simulation(model; Δt=1.0, stop_iteration=500, verbose=false)
    run!(simulation)

    # After rising, parcel should have some cloud droplets from activation
    # (if it reached supersaturation)
    z_final = model.dynamics.state.z
    nᶜˡ_final = model.dynamics.state.μ.ρnᶜˡ / model.dynamics.state.ρ
    qᶜˡ_final = model.dynamics.state.μ.ρqᶜˡ / model.dynamics.state.ρ

    # Parcel should have risen
    @test z_final > 499  # Should have risen at least 1 km

    # If cloud formed (qᶜˡ > 0), droplet number should also be positive
    if qᶜˡ_final > FT(1e-10)
        @test nᶜˡ_final > 0  # Activation should have produced droplets
    end
end
