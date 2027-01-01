include(joinpath(@__DIR__, "setup.jl"))

#####
##### The `condensation` option of P3, the supersaturation statistics interface, the phase
##### relaxation rate ωᶜ, the subgrid supersaturation correlation Γ in P3's cloud condensation and
##### evaporation, and the P3 process-rate diagnostics. They share one file so that the P3 models
##### they build share one compilation.
#####

using Breeze
using Breeze.AtmosphereModels: AtmosphereModels, PrescribedStatistics,
                               PrescribedMixtureStatistics, supersaturation_statistics, phase_relaxation_rate,
                               instantaneous_phase_relaxation
using Breeze.Microphysics.PredictedParticleProperties: PredictedParticleProperties, GridMeanCondensation,
                                                       SubgridCondensation, P3MicrophysicalState, CloudDroplets,
                                                       compute_p3_process_rates, p3_state_tendencies,
                                                       p3_phase_relaxation_rates, diagnose_cloud_size_distribution,
                                                       subgrid_vapor_excess_correlation, air_transport_properties
using Breeze.Thermodynamics: ThermodynamicConstants, MoistureMassFractions, LiquidIcePotentialTemperatureState,
                             with_temperature, saturation_specific_humidity, PlanarLiquidSurface, density

using Breeze.AtmosphereModels: total_density, prognostic_field_names
using Breeze.Microphysics.PredictedParticleProperties: AerosolActivation, AerosolMode,
                                                       p3_grid_process_inputs, limit_vapor_rates,
                                                       cloud_condensation_correlation,
                                                       subgrid_supersaturation_fields,
                                                       subgrid_supersaturation_statistics,
                                                       P3ProcessRates
using Enzyme: Enzyme
using GPUArraysCore: @allowscalar
using Oceananigans
using Oceananigans.Fields: interior, location
using Test

const PPP = PredictedParticleProperties

gaussian(μ, σ) = (; μ, σ, skewness = zero(σ), f⁺ = one(σ) / 2)

# ⟨max(0, x)⟩ - μ for x ~ N(μ, σ²) by the trapezoidal rule
function quadrature_correlation(μ, σ; n = 200_001)
    x = range(μ - 12σ, μ + 12σ; length = n)
    p = @. exp(-((x - μ) / σ)^2 / 2) / (σ * sqrt(2π))
    f = @. max(0, x) * p
    return step(x) * (sum(f) - (first(f) + last(f)) / 2) - μ
end

@testset "Subgrid vapor excess correlation Γ [$FT]" for FT in test_float_types()
    for μ in FT.((-3e-4, -1e-5, 0, 1e-5, 3e-4)), σ in FT.((1e-6, 1e-5, 1e-4, 5e-4))
        Γ = subgrid_vapor_excess_correlation(gaussian(μ, σ), μ)
        @test Γ isa FT
        @test Γ ≥ 0
        FT === Float64 && @test Γ ≈ quadrature_correlation(μ, σ) rtol=1e-6 atol=1e-14
    end

    # σ → 0: Γ → max(0, -μ), so μ + Γ → max(0, μ)
    for μ in FT.((-3e-4, 2e-4))
        @test subgrid_vapor_excess_correlation(gaussian(μ, zero(FT)), μ) ≈ max(0, -μ)
        @test isfinite(subgrid_vapor_excess_correlation(gaussian(μ, zero(FT)), μ))
    end

    # Plumes: one plume is the single Gaussian, coincident plumes are too, and the plume means
    # enter only as offsets about the grid mean
    μ, σ = FT(-1e-4), FT(2e-4)
    single = subgrid_vapor_excess_correlation(gaussian(μ, σ), μ)
    @test subgrid_vapor_excess_correlation((; a = (one(FT),), μ = (FT(1e-3),), σ = (σ,)), μ) ≈ single
    @test subgrid_vapor_excess_correlation((; a = FT.((0.3, 0.7)), μ = FT.((1e-3, 1e-3)), σ = (σ, σ)), μ) ≈ single
    plumes = (; a = FT.((0.3, 0.7)), μ = FT.((6e-4, -2e-4)), σ = FT.((1e-4, 2e-4)))
    Γᵖ = subgrid_vapor_excess_correlation(plumes, μ)
    @test Γᵖ > 0
    shifted = (; plumes.a, μ = plumes.μ .+ FT(1e-3), plumes.σ)
    @test subgrid_vapor_excess_correlation(shifted, μ) ≈ Γᵖ
end

@testset "Supersaturation statistics interface" begin
    s = supersaturation_statistics(PrescribedStatistics(1f-4), 1, 1, 1, nothing, nothing, nothing, nothing)
    @test s === (; μ = 0f0, σ = 1f-4, skewness = 0f0, f⁺ = 0.5f0)
    plumes = PrescribedMixtureStatistics((0.3, 0.7), (6e-4, -2e-4), (1e-4, 2e-4))
    @test supersaturation_statistics(plumes, 1, 1, 1, nothing, nothing, nothing, nothing) ===
          (; a = (0.3, 0.7), μ = (6e-4, -2e-4), σ = (1e-4, 2e-4))
    @test isbits(SubgridCondensation(PrescribedStatistics(1e-4)))
end

@testset "P3 condensation keyword" begin
    @test P3Microphysics(Float64).condensation === GridMeanCondensation()
    subgrid = SubgridCondensation(PrescribedStatistics(1e-4))
    @test P3Microphysics(Float64; condensation = subgrid).condensation === subgrid

    @test_throws ArgumentError P3Microphysics(Float64; condensation = :subgrid)
end

# One P3 cell at temperature T and 900 hPa
function condensation_cell_state(qᵛ, qᶜˡ, constants; T = 285.0)
    FT = typeof(qᵛ)
    q = MoistureMassFractions(qᵛ, qᶜˡ, zero(FT))
    return with_temperature(LiquidIcePotentialTemperatureState(zero(FT), q, FT(1e5), FT(9e4)), FT(T), constants)
end

function condensation_cell_saturation(qᶜˡ, constants; T = 285.0)
    FT = typeof(qᶜˡ)
    𝒰 = condensation_cell_state(FT(1e-2), qᶜˡ, constants; T)
    return saturation_specific_humidity(FT(T), density(𝒰, constants), constants, PlanarLiquidSurface())
end

cell_microphysics(qᶜˡ, nᶜˡ) = P3MicrophysicalState(qᶜˡ, nᶜˡ, ntuple(_ -> zero(qᶜˡ), 10)...)

function condensation_cell_rates(p3, qᵛ, qᶜˡ, constants; statistics = nothing)
    FT = typeof(qᵛ)
    ρ = one(FT)
    𝒰 = condensation_cell_state(qᵛ, qᶜˡ, constants)
    ℳ = cell_microphysics(qᶜˡ, FT(2e8))
    return compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, nothing, temperature(𝒰, constants),
                                    zero(FT), zero(FT), statistics)
end

using Breeze.Thermodynamics: temperature

@testset "P3 SubgridCondensation rates [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    grid_mean = P3Microphysics(FT)
    p3 = P3Microphysics(FT; condensation = SubgridCondensation(PrescribedStatistics(zero(FT))))

    # σ → 0 recovers the grid-mean rate: condensation in cloud, evaporation of cloud, and
    # condensation onto the seed mass of a cloud-free supersaturated cell
    for (excess, qᶜˡ) in ((2e-4, 2e-4), (-1e-5, 3e-4), (2e-4, 0.0), (-2e-4, 0.0))
        qᵛ = condensation_cell_saturation(FT(qᶜˡ), constants) + FT(excess)
        reference = condensation_cell_rates(grid_mean, qᵛ, FT(qᶜˡ), constants)
        for σ in (zero(FT), FT(1e-9))
            rates = condensation_cell_rates(p3, qᵛ, FT(qᶜˡ), constants; statistics = gaussian(zero(FT), σ))
            @test rates.condensation ≈ reference.condensation rtol=sqrt(eps(FT)) atol=eps(FT)
            @test rates.ccn_activation_mass ≈ reference.ccn_activation_mass rtol=sqrt(eps(FT)) atol=eps(FT)
        end
    end

    # A subgrid spread condenses in a subsaturated cloud-free cell, where the grid mean does not,
    # and condenses more (evaporates less) in cloud; other processes are unchanged
    qᵛ = condensation_cell_saturation(FT(2e-4), constants) - FT(1e-4)
    reference = condensation_cell_rates(grid_mean, qᵛ, FT(2e-4), constants)
    spread = condensation_cell_rates(p3, qᵛ, FT(2e-4), constants; statistics = gaussian(zero(FT), FT(3e-4)))
    @test spread.condensation > reference.condensation
    @test spread.rain_evaporation === reference.rain_evaporation
    @test spread.autoconversion === reference.autoconversion
    dry = condensation_cell_saturation(zero(FT), constants) - FT(1e-4)
    @test condensation_cell_rates(grid_mean, dry, zero(FT), constants).ccn_activation_mass == 0
    @test condensation_cell_rates(p3, dry, zero(FT), constants; statistics = gaussian(zero(FT), FT(3e-4))).ccn_activation_mass > 0

    # Two plumes
    plumes = (; a = FT.((0.3, 0.7)), μ = FT.((3e-4, -1e-4)), σ = FT.((5e-5, 1e-4)))
    plume_rates = condensation_cell_rates(p3, qᵛ, FT(2e-4), constants; statistics = plumes)
    @test plume_rates.condensation isa FT
    @test plume_rates.condensation > reference.condensation
end

@testset "SubgridCondensation relaxes cloud liquid to the distribution's condensate [$FT]" for FT in test_float_types()
    # Statistics of the total-water saturation excess s ~ N(s̄, σ²), cloud liquid shaped as λ s⁺ / ξˡ:
    # the exact cell-mean rate is ωˡ (1 - λ) ⟨s⁺⟩, zero at the equilibrium condensate (λ = 1)
    constants = ThermodynamicConstants(FT)
    condensation = SubgridCondensation(PrescribedStatistics(zero(FT)))
    T = FT(290)
    qᵛ⁺ˡ = FT(1.2e-2)
    q = MoistureMassFractions(qᵛ⁺ˡ, zero(FT), zero(FT))
    ξˡ = PPP.p3_liquid_psychrometric_correction(qᵛ⁺ˡ, q, T, constants)
    @test 2 < ξˡ < 4
    σ = FT(4e-4)
    for s̄ in FT.((-5e-4, 0, 3e-4)), λ in FT.((0, 0.5, 1, 1.5))
        positive_excess = s̄ + quadrature_correlation(Float64(s̄), Float64(σ))
        qᶜˡ = λ * FT(positive_excess) / ξˡ
        qᵛ = qᵛ⁺ˡ + s̄ - ξˡ * qᶜˡ
        Γ = PPP.cloud_condensation_correlation(condensation, gaussian(zero(FT), σ), qᵛ, qᵛ⁺ˡ, qᶜˡ,
                                               q, T, FT(9e4), one(FT), constants)
        @test qᵛ - qᵛ⁺ˡ + Γ ≈ (1 - λ) * positive_excess atol = sqrt(eps(FT)) * σ
    end
end

@testset "P3 SubgridCondensation conserves water and energy" begin
    constants = ThermodynamicConstants(Float64)
    p3 = P3Microphysics(Float64; condensation = SubgridCondensation(PrescribedStatistics(3e-4)))
    for (excess, qᶜˡ) in ((2e-4, 2e-4), (-1e-4, 3e-4), (-1e-4, 0.0))
        qᵛ = condensation_cell_saturation(qᶜˡ, constants) + excess
        𝒰 = condensation_cell_state(qᵛ, qᶜˡ, constants)
        ρ = 1.1
        result = PPP.p3_tendency_compute(p3, ρ, cell_microphysics(qᶜˡ, 2e8), 𝒰, constants,
                                         PPP.p3_process_properties(p3, ρ, cell_microphysics(qᶜˡ, 2e8)),
                                         temperature(𝒰, constants), 0.0, 0.0,
                                         gaussian(0.0, 3e-4))
        water = result.tendency_ρqᵛ + result.tendency_ρqᶜˡ + result.tendency_ρqʳ + result.tendency_ρqⁱ + result.tendency_ρqʷⁱ
        @test abs(result.tendency_ρqᶜˡ) > 0
        @test abs(water) ≤ 1e-12 * abs(result.tendency_ρqᶜˡ)
        # The liquid-ice potential temperature is conserved under phase change: P3 adds no tendency to it
        @test PPP.p3_tendency_component(result, Val(:ρθ)) == 0
    end
end

@testset "Phase relaxation rate ωᶜ [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    @test phase_relaxation_rate(1, 1, 1, RectilinearGrid(CPU(), FT; size = 1, z = (0, 1), topology = (Flat, Flat, Bounded)),
                                nothing, nothing, nothing, constants) === zero(FT)
    sa = SaturationAdjustment(FT)
    grid = RectilinearGrid(CPU(), FT; size = 1, z = (0, 1), topology = (Flat, Flat, Bounded))
    @test phase_relaxation_rate(1, 1, 1, grid, sa, nothing, nothing, constants) === FT(Inf)
    @test instantaneous_phase_relaxation(sa)
    @test !instantaneous_phase_relaxation(nothing)

    # N = 100 cm⁻³ droplets of about 10 µm radius: ωᶜ = 4π Dᵛ N r̄ / ξˡ, a time scale of seconds
    N = FT(1e8)
    p3 = P3Microphysics(FT; cloud = CloudDroplets(FT; number_concentration = N))
    ρ = one(FT)
    qᶜˡ = N * 4 * FT(π) / 3 * FT(1e-5)^3 * 1000 / ρ
    qᵛ = condensation_cell_saturation(qᶜˡ, constants)
    𝒰 = condensation_cell_state(qᵛ, qᶜˡ, constants)
    ℳ = cell_microphysics(qᶜˡ, N / ρ)
    ω = p3_phase_relaxation_rates(p3, ρ, ℳ, 𝒰, constants)
    @test ω.ωᶜ isa FT
    @test ω.ωⁱ == 0
    @test ω.ωᶜ == ω.ωˡ
    @test 1 < 1 / ω.ωᶜ < 30

    # The formula
    dsd = diagnose_cloud_size_distribution(p3, qᶜˡ, N / ρ, ρ)
    r̄ = (dsd.μᶜˡ + 1) / (2 * dsd.λᶜˡ)
    T = temperature(𝒰, constants)
    Dᵛ = air_transport_properties(T, Breeze.Thermodynamics.air_pressure(𝒰, constants), constants).Dᵛ
    ℒˡ = Breeze.Thermodynamics.liquid_latent_heat(T, constants)
    Rᵛ = Breeze.Thermodynamics.vapor_gas_constant(constants)
    ξˡ = 1 + ℒˡ^2 * qᵛ / (Rᵛ * T^2 * constants.dry_air.heat_capacity)
    @test 2 < 1e6 * r̄ < 20
    @test ω.ωˡ ≈ 4 * FT(π) * Dᵛ * dsd.Nᶜˡ * r̄ / ξˡ rtol = 1e-3  # ξˡ here is evaluated at qᵛ ≈ qᵛ⁺ˡ

    # Without condensate, ωᶜ = 0
    @test p3_phase_relaxation_rates(p3, ρ, cell_microphysics(zero(FT), N / ρ), 𝒰, constants).ωᶜ == 0

    # Ice adds a deposition rate below freezing
    cold = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), MoistureMassFractions(FT(2e-3), zero(FT), FT(1e-4)),
                                                               FT(1e5), FT(6e4)), FT(250), constants)
    iced = P3MicrophysicalState(zero(FT), N / ρ, zero(FT), zero(FT), FT(1e-4), FT(1e5), zero(FT), zero(FT),
                                zero(FT), zero(FT), zero(FT), zero(FT))
    ω_ice = p3_phase_relaxation_rates(p3, ρ, iced, cold, constants)
    @test ω_ice.ωⁱ > 0
    @test ω_ice.ωᶜ == ω_ice.ωˡ + ω_ice.ωⁱ
end

@testset "P3 SubgridCondensation in a column model [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch, FT; size = 16, z = (0, 1600), topology = (Flat, Flat, Bounded))

    function column_model(condensation)
        model = AtmosphereModel(grid; microphysics = P3Microphysics(FT; condensation))
        set!(model; θ = 290, qᵗ = z -> ifelse(z < 800, 12e-3, 4e-3), w = 0)
        return model
    end

    grid_mean = column_model(GridMeanCondensation())
    subgrid = column_model(SubgridCondensation(PrescribedStatistics(FT(5e-4))))
    plumes = column_model(SubgridCondensation(PrescribedMixtureStatistics(FT.((0.2, 0.8)), FT.((4e-4, -1e-4)), FT.((1e-4, 2e-4)))))

    # The statistics reach the process-rate diagnostics
    @test MicrophysicalProcessRate(subgrid, :condensation).kernel_function.condensation_fields isa Tuple

    for model in (grid_mean, subgrid, plumes), _ in 1:10
        time_step!(model, 2)
    end
    liquid(model) = @allowscalar Array(interior(model.microphysical_fields.ρqᶜˡ))
    @test all(isfinite, liquid(subgrid))
    @test all(isfinite, liquid(plumes))
    @test sum(liquid(subgrid)) > sum(liquid(grid_mean))

    # The grid-level phase relaxation rate
    k = 1
    𝒰 = @allowscalar Breeze.AtmosphereModels.diagnose_thermodynamic_state(1, 1, k, grid, subgrid.formulation, subgrid.dynamics,
                                                                           MoistureMassFractions(FT(1e-2)))
    ωᶜ = @allowscalar phase_relaxation_rate(1, 1, k, grid, subgrid.microphysics, subgrid.microphysical_fields, 𝒰,
                                             subgrid.thermodynamic_constants)
    @test ωᶜ isa FT
    @test ωᶜ ≥ 0
end

#####
##### The subgrid supersaturation correlation Γ in P3's cloud condensation and evaporation
#####

# A test-only source of statistics: a Gaussian whose spread is `σ` times (1 + w), read on the grid
struct VelocityScaledStatistics{FT}
    σ :: FT
end

@inline function AtmosphereModels.supersaturation_statistics(statistics::VelocityScaledStatistics, i, j, k, grid,
                                                             closure, closure_fields, model_fields)
    FT = eltype(grid)
    σ = @inbounds statistics.σ * (1 + model_fields.velocities.w[i, j, k])
    return (; μ = zero(FT), σ = convert(FT, σ), skewness = zero(FT), f⁺ = one(FT) / 2)
end

gaussian(σ) = (; μ = zero(σ), σ, skewness = zero(σ), f⁺ = one(σ) / 2)

# One P3 cell at temperature T and 900 hPa, with vapor qᵛ, cloud liquid qᶜˡ and rain qʳ
function cell_state(qᵛ, qᶜˡ, constants; T = 285.0, qʳ = 0.0)
    q = MoistureMassFractions(qᵛ, qᶜˡ + qʳ, 0.0)
    return with_temperature(LiquidIcePotentialTemperatureState(0.0, q, 1e5, 9e4), T, constants)
end

# The saturation vapor mass fraction P3 evaluates in that cell (at the density of the state)
function cell_saturation(qᵛ, qᶜˡ, constants; T = 285.0, qʳ = 0.0)
    𝒰 = cell_state(qᵛ, qᶜˡ, constants; T, qʳ)
    return saturation_specific_humidity(T, density(𝒰, constants), constants, PlanarLiquidSurface())
end

function cell_rates(p3, qᵛ, qᶜˡ, constants; T = 285.0, qʳ = 0.0, statistics = nothing)
    ρ = 1.0
    𝒰 = cell_state(qᵛ, qᶜˡ, constants; T, qʳ)
    ℳ = P3MicrophysicalState(qᶜˡ, 2e8, qʳ, ifelse(qʳ > 0, 1e4, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, nothing, T, 0.0, 0.0, statistics)
end

const subgrid_p3 = P3Microphysics(Float64; condensation = SubgridCondensation(PrescribedStatistics(0.0)))

subgrid_rates(σ, qᵛ, qᶜˡ, constants; p3 = subgrid_p3, kw...) =
    cell_rates(p3, qᵛ, qᶜˡ, constants; statistics = gaussian(σ), kw...)

@testset "P3 subgrid supersaturation: defaults" begin
    p3 = P3Microphysics(Float64)
    @test p3.condensation === GridMeanCondensation()
    @test subgrid_supersaturation_statistics(1, 1, 1, nothing, GridMeanCondensation(), nothing) === nothing
    @test subgrid_supersaturation_fields(GridMeanCondensation(), nothing) === nothing
    @test cloud_condensation_correlation(GridMeanCondensation(), gaussian(1e-3), 1e-2, 1.1e-2, 0.0,
                                         nothing, 285.0, 9e4, 1.1, nothing) === nothing
    @test PPP.cloud_vapor_excess(nothing, -0.0) === -0.0
    @test PPP.cloud_vapor_excess(1e-4, -3e-4) ≈ -2e-4

    # The ten-argument constructor of the scheme condenses at the grid mean
    rebuilt = PredictedParticlePropertiesMicrophysics(ntuple(n -> getfield(p3, n), Val(10))...)
    @test rebuilt.condensation === GridMeanCondensation()
    @test typeof(rebuilt) === typeof(p3)

    # With grid-mean condensation the statistics are ignored: the rates are plain P3's, bitwise
    constants = ThermodynamicConstants(Float64)
    qᵛ⁺ = cell_saturation(9.5e-3, 0.0, constants)
    for (qᵛ, qᶜˡ, qʳ) in ((qᵛ⁺ - 5e-4, 1e-4, 0.0), (qᵛ⁺ + 2e-4, 1e-4, 1e-5), (qᵛ⁺ - 5e-4, 0.0, 1e-5), (qᵛ⁺ + 2e-4, 0.0, 0.0))
        plain = cell_rates(p3, qᵛ, qᶜˡ, constants; qʳ)
        @test cell_rates(p3, qᵛ, qᶜˡ, constants; qʳ, statistics = nothing) === plain
        @test cell_rates(p3, qᵛ, qᶜˡ, constants; qʳ, statistics = gaussian(2e-3)) === plain
    end
end

@testset "P3 subgrid supersaturation: cloud condensation and evaporation" begin
    constants = ThermodynamicConstants(Float64)
    T = 285.0
    qᵛ⁺ = cell_saturation(9.5e-3, 0.0, constants; T)
    p3 = P3Microphysics(Float64)

    # A subsaturated cell with cloud liquid and rain: plain P3 evaporates both
    qᵛ, qᶜˡ, qʳ = qᵛ⁺ - 3e-4, 2e-4, 5e-5
    plain = cell_rates(p3, qᵛ, qᶜˡ, constants; T, qʳ)
    @test plain.condensation < 0
    @test plain.rain_evaporation > 0

    # A spread wide enough that the cell-mean positive saturation excess exceeds what the cloud
    # liquid holds: cloud liquid condenses in the subsaturated cell, and every process that is not
    # the vapor exchange of cloud liquid keeps its grid-mean rate
    subgrid = subgrid_rates(3e-3, qᵛ, qᶜˡ, constants; T, qʳ)
    @test subgrid.condensation > 0
    for name in (:rain_evaporation, :rain_condensation, :autoconversion, :accretion, :cloud_self_collection,
                 :rain_self_collection, :deposition)
        @test getproperty(subgrid, name) === getproperty(plain, name)
    end

    # A wider spread condenses faster; a narrow one still evaporates
    @test subgrid_rates(6e-3, qᵛ, qᶜˡ, constants; T, qʳ).condensation > subgrid.condensation
    @test subgrid_rates(1e-5, qᵛ, qᶜˡ, constants; T, qʳ).condensation < 0

    # Condensation is capped by the vapor excess that cloud liquid sees, (qᵛ - qᵛ⁺ˡ + Γ) / ξ
    τ = p3.process_rates.sink_limiting_timescale
    qᵛ⁺ˡ = cell_saturation(qᵛ, qᶜˡ, constants; T, qʳ)
    for σ in (3e-3, 6e-3, 2e-2)
        rates = subgrid_rates(σ, qᵛ, qᶜˡ, constants; T, qʳ)
        Γ = cloud_condensation_correlation(subgrid_p3.condensation, gaussian(σ), qᵛ, qᵛ⁺ˡ, qᶜˡ,
                                           MoistureMassFractions(qᵛ, qᶜˡ + qʳ, 0.0), T, 9e4, 1.0, constants)
        excess = qᵛ - qᵛ⁺ˡ + Γ
        @test 0 < (rates.condensation + rates.ccn_activation_mass) * τ ≤ excess * (1 + 1e-12)
    end

    # No cloud liquid: the seed mass of prescribed-number droplets starts condensation in the
    # subsaturated cell; aerosol activation, which predicts the number, stays grid-mean
    @test cell_rates(p3, qᵛ, 0.0, constants; T).ccn_activation_mass == 0
    @test subgrid_rates(3e-3, qᵛ, 0.0, constants; T).ccn_activation_mass > 0
    aerosol = AerosolActivation(AerosolMode(Float64))
    activated_p3 = P3Microphysics(Float64; aerosol, condensation = SubgridCondensation(PrescribedStatistics(0.0)))
    activated = subgrid_rates(3e-3, qᵛ, 0.0, constants; T, p3 = activated_p3)
    @test activated.ccn_activation_mass == 0
    @test activated.ccn_activation_number == 0
end

#####
##### Cloud starts from the subgrid distribution over the stage
#####

# A mean-subsaturated cell without cloud liquid whose subgrid distribution is saturated in part:
# the droplets' relaxation rate is zero, so the seed of activation is what starts cloud. The
# implicit relaxation over the stage must seed it as the explicit rates do, and the seeded droplets
# grow within the same stage.
@testset "P3 subgrid supersaturation: cloud starts in a subsaturated cell without cloud [$processes]" for
        processes in (PPP.CloudCondensationOnly(), PPP.AllProcesses())
    constants = ThermodynamicConstants(Float64)
    T = 285.0
    qᵛ⁺ = cell_saturation(9.5e-3, 0.0, constants; T)
    qᵛ = qᵛ⁺ - 3e-4
    qᵛ⁺ˡ = cell_saturation(qᵛ, 0.0, constants; T)
    @test qᵛ < qᵛ⁺ˡ
    σ = 3e-3
    p3 = P3Microphysics(Float64; condensation = SubgridCondensation(PrescribedStatistics(σ); processes))
    plain = P3Microphysics(Float64)
    seed = p3.cloud.number_concentration * PPP.activated_droplet_mass(p3.process_rates, Float64)
    ρ = 1.0
    𝒰 = cell_state(qᵛ, 0.0, constants; T)
    ℳ = P3MicrophysicalState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    rates(p3, stage) = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, nothing, T, 0.0, 0.0, gaussian(σ), stage)

    @test rates(p3, nothing).ccn_activation_mass > 0  # the explicit rates
    for Δt in (1.0, 10.0, 1e3, 1e5)
        stage = PPP.LiquidRelaxationStage(Δt, 0.0, 0.0, true)
        @test rates(plain, stage).ccn_activation_mass == 0  # the grid mean is subsaturated
        implicit = rates(p3, stage)
        @test 0 < Δt * implicit.ccn_activation_mass ≤ seed * (1 + 1e-12)
        @test implicit.condensation > 0  # the seeded droplets grow within the stage
        @test Δt * (implicit.condensation + implicit.ccn_activation_mass) ≤ qᵛ
    end
end

@testset "P3 subgrid supersaturation: cloud forms in a subsaturated column without cloud [$processes]" for
        processes in (PPP.CloudCondensationOnly(), PPP.AllProcesses())
    grid = RectilinearGrid(default_arch, Float64; size = 32, z = (0, 3200), topology = (Flat, Flat, Bounded))
    reference_state = ReferenceState(grid; base_pressure = 101500, potential_temperature = 290)
    function liquid_after_steps(condensation)
        model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state),
                                microphysics = P3Microphysics(Float64; condensation))
        set!(model; θ = z -> 290 + 2e-3 * z + 2 * (1 + tanh((z - 1500) / 150)),
                    qᵗ = z -> 8e-3 - 1e-6 * z - 2e-3 * (1 + tanh((z - 1500) / 150)))
        liquid() = @allowscalar Array(interior(model.microphysical_fields.ρqᶜˡ))
        @test all(iszero, liquid())
        for _ in 1:20
            time_step!(model, 10)
        end
        return liquid()
    end
    # The grid mean stays subsaturated: grid-mean P3 forms no cloud, subgrid condensation does
    @test all(iszero, liquid_after_steps(GridMeanCondensation()))
    subgrid = liquid_after_steps(SubgridCondensation(PrescribedStatistics(2e-3); processes))
    @test all(isfinite, subgrid)
    @test all(≥(0), subgrid)
    @test maximum(subgrid) > 1e-5
end

@testset "P3 subgrid supersaturation: vapor caps" begin
    constants = ThermodynamicConstants(Float64)
    T, P = 285.0, 9e4
    qᵛ⁺ = saturation_specific_humidity(T, 1.1, constants, PlanarLiquidSurface())
    qᵛ = qᵛ⁺ - 3e-4
    Δt = 10.0
    limit(condensation, ccn, rain_condensation, rain_evaporation, Γ...) =
        limit_vapor_rates(condensation, ccn, 0.0, rain_condensation, rain_evaporation, 0.0, 0.0, 0.0, 0.0, 0.0,
                          qᵛ, qᵛ⁺, T, P, qᵛ, constants, Δt, 273.15, 0.0, 0.0, Γ...)

    # `nothing` is the grid-mean limiter, bitwise
    @test limit(1e-5, 1e-6, 0.0, 2e-6, nothing) === limit(1e-5, 1e-6, 0.0, 2e-6)

    # Grid mean: no condensation in a subsaturated cell. With Γ: condensation up to the cloud's cap,
    # shared with the seed mass, and rain evaporation capped by the grid-mean deficit as before
    plain = limit(1e-3, 1e-4, 1e-4, 1e-3)
    @test plain.condensation == 0 && plain.ccn_activation_mass == 0 && plain.rain_condensation == 0
    subgrid = limit(1e-3, 1e-4, 1e-4, 1e-3, 5e-4)
    @test subgrid.condensation > 0 && subgrid.ccn_activation_mass > 0
    @test subgrid.condensation / subgrid.ccn_activation_mass ≈ 10
    @test subgrid.rain_condensation == 0
    @test subgrid.rain_evaporation === plain.rain_evaporation

    # Cloud evaporation is capped by the deficit that cloud liquid sees
    @test limit(-1e-3, 0.0, 0.0, 0.0, 5e-4).condensation == 0
    @test limit(-1e-3, 0.0, 0.0, 0.0, 1e-4).condensation ≈ limit(-1e-3, 0.0, 0.0, 0.0).condensation * 2 / 3
end

# Runtime activity: on Julia 1.11 Enzyme cannot prove statically that the rebuilt scheme's constant storage is inactive
reverse_gradient(f, x) = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.set_strong_zero(Enzyme.Reverse)), Enzyme.Const(f),
                                         Enzyme.Active, Enzyme.Active(x))[1][1]
central_difference(f, x, h) = (f(x * (1 + h)) - f(x * (1 - h))) / (2x * h)

@testset "P3 subgrid supersaturation: Enzyme against finite differences" begin
    constants = ThermodynamicConstants(Float64)
    T = 285.0
    qᵛ⁺ = cell_saturation(9.5e-3, 0.0, constants; T)
    # The correlation is not capped in these cells, so the rates depend on it
    for (qᵛ, qᶜˡ, σ₀) in ((qᵛ⁺ - 3e-4, 2e-4, 1e-4), (qᵛ⁺ - 3e-4, 2e-4, 4e-4), (qᵛ⁺ + 1e-4, 2e-4, 2e-4))
        in_spread = σ -> subgrid_rates(σ, qᵛ, qᶜˡ, constants; T).condensation
        in_vapor = q -> subgrid_rates(σ₀, q, qᶜˡ, constants; T).condensation
        for (f, x) in ((in_spread, σ₀), (in_vapor, qᵛ))
            ad = reverse_gradient(f, x)
            fd = central_difference(f, x, 1e-6)
            @test isfinite(ad)
            @test ad != 0
            @test ad ≈ fd rtol=1e-4
        end
    end
end

@testset "P3 subgrid supersaturation: model [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch, FT; size = (2, 2, 8), x = (0, 200), y = (0, 200), z = (0, 800))

    function column_model(condensation)
        model = AtmosphereModel(grid; microphysics = P3Microphysics(FT; condensation))
        cloud(x, y, z) = ifelse(z > 400, FT(2e-4), zero(FT))
        updraft(x, y, z) = sinpi(z / 800) / 2
        set!(model; θ = 285, qᵛ = 0.005, qᶜˡ = cloud, qʳ = 1e-5, nʳ = 1e4, w = updraft,
             enforce_mass_conservation = false)
        return model
    end

    plain = column_model(GridMeanCondensation())
    subgrid = column_model(SubgridCondensation(VelocityScaledStatistics(FT(8e-3))))
    Nz = size(grid, 3)

    # The process-rate diagnostics carry the fields of the condensation option, and evaluate the
    # same rates as the tendency kernel
    column(operation) = @allowscalar Array(interior(compute!(Field(operation))))[1, 1, :]
    plain_condensation = MicrophysicalProcessRate(plain, :condensation)
    subgrid_condensation = MicrophysicalProcessRate(subgrid, :condensation)
    @test plain_condensation.kernel_function.condensation_fields === nothing
    @test subgrid_condensation.kernel_function.condensation_fields[3].velocities.w === subgrid.velocities.w

    Sᵖ = column(plain_condensation)
    Sˢ = column(subgrid_condensation)
    @test all(Sᵖ[Nz÷2+2:Nz] .< 0)  # the subsaturated cloud evaporates
    @test all(Sˢ[Nz÷2+2:Nz] .> 0)  # the spread exceeds the mean deficit: it condenses
    @test column(MicrophysicalProcessRate(subgrid, :rain_evaporation)) == column(MicrophysicalProcessRate(plain, :rain_evaporation))

    μ = subgrid.microphysical_fields
    ρ = total_density(subgrid.dynamics)
    constants = subgrid.thermodynamic_constants
    p3 = subgrid.microphysics
    fields = subgrid_supersaturation_fields(p3.condensation, subgrid)
    for k in (2, Nz - 1)
        rates = @allowscalar begin
            inputs = p3_grid_process_inputs(1, 1, k, grid, p3, μ, subgrid.formulation, subgrid.dynamics,
                                            constants, ρ, subgrid.velocities)
            statistics = subgrid_supersaturation_statistics(1, 1, k, grid, p3.condensation, fields)
            compute_p3_process_rates(p3, inputs.ρ, inputs.ℳ, inputs.𝒰, constants, inputs.properties,
                                     inputs.surface_temperature, inputs.temperature_tendency,
                                     inputs.pressure_tendency, statistics)
        end
        @test Sˢ[k] ≈ rates.condensation
    end

    # Time stepping: subgrid condensation holds cloud liquid that grid-mean P3 evaporates
    for model in (plain, subgrid)
        for _ in 1:5
            time_step!(model, 1)
        end
    end
    liquid(model) = @allowscalar Array(interior(model.microphysical_fields.ρqᶜˡ))
    @test all(isfinite, liquid(subgrid))
    @test sum(liquid(subgrid)) > sum(liquid(plain))
end

#####
##### A statistics source that supplies its own Γ: a uniform distribution of the saturation excess
#####

# The saturation excess s is uniform on [s̄ - h, s̄ + h]: ⟨s⁺⟩ = (s̄ + h)² / 4h inside the spread,
# so Γ = ⟨s⁺⟩ - s̄ = (h - s̄)² / 4h there, max(0, -s̄) outside.
struct UniformStatistics{FT} <: AtmosphereModels.AbstractSupersaturationStatistics
    h :: FT
end

@inline function AtmosphereModels.supersaturation_statistics(statistics::UniformStatistics, i, j, k, grid,
                                                             closure, closure_fields, model_fields)
    h = statistics.h
    return (; μ = zero(h), σ = h / sqrt(3 * one(h)), skewness = zero(h), f⁺ = one(h) / 2)
end

@inline function PPP.vapor_excess_correlation(statistics::UniformStatistics, distribution, cell)
    s̄ = cell.saturation_excess
    h = convert(typeof(s̄), statistics.h)
    inside = (h - s̄)^2 / (4h)
    return ifelse(abs(s̄) < h, inside, max(zero(s̄), -s̄))
end

uniform_p3(h) = P3Microphysics(Float64; condensation = SubgridCondensation(UniformStatistics(h)))

function uniform_rates(h, qᵛ, qᶜˡ, constants; kw...)
    statistics = AtmosphereModels.supersaturation_statistics(UniformStatistics(h), 1, 1, 1, nothing, nothing, nothing, nothing)
    return cell_rates(uniform_p3(h), qᵛ, qᶜˡ, constants; statistics, kw...)
end

@testset "P3 subgrid supersaturation: a statistics source supplies Γ" begin
    constants = ThermodynamicConstants(Float64)
    T, p, ρ = 285.0, 9e4, 1.0
    qᵛ⁺ = cell_saturation(9.5e-3, 0.0, constants; T)
    qᵛ, qᶜˡ = qᵛ⁺ - 3e-4, 2e-4
    q = MoistureMassFractions(qᵛ, qᶜˡ, 0.0)
    qᵛ⁺ˡ = cell_saturation(qᵛ, qᶜˡ, constants; T)
    ξˡ = PPP.p3_liquid_psychrometric_correction(qᵛ⁺ˡ, q, T, constants)
    s̄ = qᵛ - qᵛ⁺ˡ + ξˡ * qᶜˡ

    # The Gaussian default is the truncation about s̄, bitwise
    for σ in (0.0, 1e-4, 3e-3)
        g = gaussian(σ)
        @test cloud_condensation_correlation(SubgridCondensation(PrescribedStatistics(σ)), g, qᵛ, qᵛ⁺ˡ, qᶜˡ, q, T, p, ρ, constants) ===
              PPP.subgrid_vapor_excess_correlation(g, s̄)
    end

    # The supplied Γ reaches the condensation rate
    h = 3e-3
    distribution = AtmosphereModels.supersaturation_statistics(UniformStatistics(h), 1, 1, 1, nothing, nothing, nothing, nothing)
    Γᵘ = cloud_condensation_correlation(SubgridCondensation(UniformStatistics(h)), distribution, qᵛ, qᵛ⁺ˡ, qᶜˡ, q, T, p, ρ, constants)
    @test Γᵘ ≈ (h - s̄)^2 / 4h
    @test Γᵘ != PPP.subgrid_vapor_excess_correlation(distribution, s̄)
    uniform = uniform_rates(h, qᵛ, qᶜˡ, constants; T)
    same_spread = subgrid_rates(distribution.σ, qᵛ, qᶜˡ, constants; T)
    plain = cell_rates(P3Microphysics(Float64), qᵛ, qᶜˡ, constants; T)
    @test uniform.condensation != same_spread.condensation
    @test uniform.condensation > plain.condensation
    @test uniform.rain_evaporation === plain.rain_evaporation
    # A narrow spread is the grid mean, s̄ outside the spread
    @test uniform_rates(1e-6, qᵛ, qᶜˡ, constants; T).condensation < 0

    # Enzyme differentiates through the supplied Γ (the scheme is rebuilt around the statistics
    # without reading the lookup tables)
    base = uniform_p3(h)
    function in_width(x)
        p3 = PredictedParticlePropertiesMicrophysics(ntuple(n -> getfield(base, n), Val(10))...,
                                                     SubgridCondensation(UniformStatistics(x)))
        statistics = AtmosphereModels.supersaturation_statistics(UniformStatistics(x), 1, 1, 1, nothing, nothing, nothing, nothing)
        return cell_rates(p3, qᵛ, qᶜˡ, constants; T, statistics).condensation
    end
    ad = reverse_gradient(in_width, h)
    fd = central_difference(in_width, h, 1e-6)
    @test isfinite(ad) && ad != 0
    @test ad ≈ fd rtol = 1e-4
end

@testset "P3 subgrid supersaturation: the implicit relaxation targets the supplied Γ" begin
    constants = ThermodynamicConstants(Float64)
    T = 285.0
    qᵛ⁺ = cell_saturation(9.5e-3, 0.0, constants; T)
    qᵛ, qᶜˡ = qᵛ⁺ - 3e-4, 2e-4
    qᵛ⁺ˡ = cell_saturation(qᵛ, qᶜˡ, constants; T)
    h = 3e-3
    p3 = uniform_p3(h)
    distribution = AtmosphereModels.supersaturation_statistics(UniformStatistics(h), 1, 1, 1, nothing, nothing, nothing, nothing)
    ρ = 1.0
    𝒰 = cell_state(qᵛ, qᶜˡ, constants; T)
    ℳ = P3MicrophysicalState(qᶜˡ, 2e8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    Δt = 1e4  # ωˡ Δt ≫ 1: one stage reaches the target
    stage = PPP.LiquidRelaxationStage(Δt, qᶜˡ, 2e8, true)
    rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, nothing, T, 0.0, 0.0, distribution, stage)
    q = 𝒰.moisture_mass_fractions
    Γ = cloud_condensation_correlation(p3.condensation, distribution, qᵛ, qᵛ⁺ˡ, qᶜˡ, q, T, 9e4, ρ, constants)
    # Γ is formed about the saturation excess with the psychrometric correction of the subgrid distribution, which
    # divides the latent heating by the mixture heat capacity: s̄ + Γ = ⟨s⁺⟩
    ξˡ = PPP.p3_liquid_psychrometric_correction(qᵛ⁺ˡ, q, T, constants)
    s̄ = qᵛ - qᵛ⁺ˡ + ξˡ * qᶜˡ
    positive_excess = (s̄ + h)^2 / (4h)
    @test s̄ + Γ ≈ positive_excess
    # The implicit relaxation forms its target with the psychrometric correction of the coupled rates, which divides
    # by the heat capacity of dry air
    ξᶜ = PPP.liquid_psychrometric_correction(constants, PPP.vaporization_latent_heat(constants, T), qᵛ⁺ˡ, T)
    target = PPP.liquid_equilibrium_condensate(Γ, qᵛ - qᵛ⁺ˡ + ξᶜ * qᶜˡ, ξᶜ)
    @test qᶜˡ + Δt * (rates.condensation + rates.ccn_activation_mass) ≈ target rtol = 1e-3
    # That target is (⟨s⁺⟩ + (ξᶜ - ξˡ) qᶜˡ) / ξᶜ: it departs from the equilibrium condensate ⟨s⁺⟩ / ξˡ of the
    # distribution by the relative difference of the two corrections times |ξˡ qᶜˡ / ⟨s⁺⟩ - 1|
    @test ξᶜ != ξˡ
    @test target ≈ positive_excess / ξˡ rtol = abs(ξᶜ - ξˡ) / ξᶜ * abs(ξˡ * qᶜˡ / positive_excess - 1) * (1 + 1e-6)
end

#####
##### The fixed condensation timescale
#####

@testset "P3 cloud relaxation: fixed condensation timescale" begin
    constants = ThermodynamicConstants(Float64)
    T = 285.0
    @test P3Microphysics(Float64).cloud_relaxation === PPP.DiffusionalGrowthRelaxation()
    @test_throws ArgumentError P3Microphysics(Float64; cloud_relaxation = 5.0)
    rebuilt = PredictedParticlePropertiesMicrophysics(ntuple(n -> getfield(subgrid_p3, n), Val(11))...)
    @test rebuilt.cloud_relaxation === PPP.DiffusionalGrowthRelaxation()

    τ = 7.0
    cloud = PPP.CloudDroplets(Float64; condensation_timescale = τ)
    fixed = P3Microphysics(Float64; cloud, cloud_relaxation = PPP.CondensationTimescaleRelaxation())
    physical = P3Microphysics(Float64; cloud)

    qᵛ⁺ = cell_saturation(9.5e-3, 0.0, constants; T)
    for (qᵛ, qᶜˡ) in ((qᵛ⁺ + 1e-4, 2e-4), (qᵛ⁺ - 1e-4, 2e-4), (qᵛ⁺ + 1e-4, 0.0))
        𝒰 = cell_state(qᵛ, qᶜˡ, constants; T)
        ℳ = P3MicrophysicalState(qᶜˡ, 2e8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        ω = PPP.p3_phase_relaxation_rates(fixed, 1.0, ℳ, 𝒰, constants)
        @test ω.ωˡ === 1 / τ
        @test ω.ωᶜ === 1 / τ
        @test PPP.p3_phase_relaxation_rates(physical, 1.0, ℳ, 𝒰, constants).ωˡ != 1 / τ
    end

    # The condensation rate relaxes the vapor excess at 1/τ (no rain or ice; a short sink-limiting
    # time, over which the coupled solver's transient response is the relaxation rate itself)
    short = PPP.ProcessRate(Float64; sink_limiting_timescale = 1e-3)
    fixed = P3Microphysics(Float64; cloud, process_rates = short, cloud_relaxation = PPP.CondensationTimescaleRelaxation())
    qᵛ, qᶜˡ = qᵛ⁺ + 1e-5, 2e-4
    qᵛ⁺ˡ = cell_saturation(qᵛ, qᶜˡ, constants; T)
    rates = cell_rates(fixed, qᵛ, qᶜˡ, constants; T)
    @test rates.condensation ≈ (qᵛ - qᵛ⁺ˡ) / τ rtol = 1e-3
    # Without cloud liquid the fixed rate still condenses supersaturated vapor
    @test cell_rates(fixed, qᵛ, 0.0, constants; T).condensation > 0
end

#####
##### P3 process-rate diagnostics
#####

function p3_process_rate_test_model(FT)
    grid = RectilinearGrid(default_arch, FT; size = (2, 2, 8), x = (0, 200), y = (0, 200), z = (0, 800))
    microphysics = P3Microphysics(FT; cloud = CloudDroplets(FT; number_concentration = 75e6))
    model = AtmosphereModel(grid; microphysics)

    # A cloud layer in the upper half of a subsaturated domain, rain throughout, and an
    # updraft that vanishes at the impenetrable top and bottom.
    cloud(x, y, z) = ifelse(z > 400, FT(1e-3), zero(FT))
    updraft(x, y, z) = sinpi(z / 800) / 2
    set!(model; θ = 285, qᵛ = 0.005, qᶜˡ = cloud, qʳ = 1e-4, nʳ = 1e5, w = updraft,
         enforce_mass_conservation = false)

    return model
end

@testset "P3 process-rate diagnostics [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    model = p3_process_rate_test_model(FT)
    grid = model.grid
    Nz = size(grid, 3)

    autoconversion = MicrophysicalProcessRate(model, :autoconversion)
    accretion = MicrophysicalProcessRate(model, :accretion)
    condensation = MicrophysicalProcessRate(model, :condensation)
    rain_evaporation = MicrophysicalProcessRate(model, :rain_evaporation)

    for op in (autoconversion, accretion, condensation, rain_evaporation)
        @test op isa Oceananigans.AbstractOperations.KernelFunctionOperation
        @test location(op) == (Center, Center, Center)
    end

    @testset "Kernel function holds only the fields it reads" begin
        kernel = autoconversion.kernel_function
        names = (prognostic_field_names(model.microphysics)..., :qᵛ, :surface_temperature)
        @test keys(kernel.microphysical_fields) == names
        @test all(name -> kernel.microphysical_fields[name] === model.microphysical_fields[name], names)
        @test kernel.velocities === (; w = model.velocities.w)
    end

    @test_throws ArgumentError MicrophysicalProcessRate(model, :not_a_process)
    @test_throws ArgumentError MicrophysicalProcessRate(AtmosphereModel(grid), :autoconversion)

    Sᵃᶜⁿᵛ = Field(autoconversion)
    Sᵃᶜᶜ = Field(accretion)
    Sᶜᵒⁿᵈ = Field(condensation)
    Sᵉᵛᵃᵖ = Field(rain_evaporation)
    foreach(compute!, (Sᵃᶜⁿᵛ, Sᵃᶜᶜ, Sᶜᵒⁿᵈ, Sᵉᵛᵃᵖ))

    @testset "Rates match compute_p3_process_rates" begin
        μ = model.microphysical_fields
        ρ = total_density(model.dynamics)
        constants = model.thermodynamic_constants
        for k in (2, Nz - 1)
            rates = @allowscalar begin
                inputs = p3_grid_process_inputs(1, 1, k, grid, model.microphysics, μ,
                                                model.formulation, model.dynamics, constants,
                                                ρ, model.velocities)
                compute_p3_process_rates(model.microphysics, inputs.ρ, inputs.ℳ, inputs.𝒰, constants,
                                         inputs.properties, inputs.surface_temperature,
                                         inputs.temperature_tendency, inputs.pressure_tendency)
            end
            @test rates isa P3ProcessRates{FT}
            @test @allowscalar(Sᵃᶜⁿᵛ[1, 1, k]) ≈ rates.autoconversion
            @test @allowscalar(Sᵃᶜᶜ[1, 1, k]) ≈ rates.accretion
            @test @allowscalar(Sᶜᵒⁿᵈ[1, 1, k]) ≈ rates.condensation
            @test @allowscalar(Sᵉᵛᵃᵖ[1, 1, k]) ≈ rates.rain_evaporation
        end
    end

    @testset "Physical sanity" begin
        cloudy = (Nz÷2 + 1):Nz
        clear = 1:(Nz÷2)
        Sᵃᶜⁿᵛ_data = Array(interior(Sᵃᶜⁿᵛ))
        Sᵃᶜᶜ_data = Array(interior(Sᵃᶜᶜ))
        @test eltype(Sᵃᶜⁿᵛ_data) == FT
        @test all(isfinite, Sᵃᶜⁿᵛ_data)
        @test all(Sᵃᶜⁿᵛ_data .≥ 0)
        @test all(Sᵃᶜⁿᵛ_data[:, :, clear] .== 0)
        @test all(Sᵃᶜⁿᵛ_data[:, :, cloudy] .> 0)
        @test all(Sᵃᶜᶜ_data[:, :, clear] .== 0)
        @test all(Sᵃᶜᶜ_data[:, :, cloudy] .> 0)
        @test all(Array(interior(Sᵉᵛᵃᵖ)) .≥ 0)
    end

    @testset "Precipitation production rate" begin
        P = precipitation_rate(model, :liquid)
        compute!(P)
        @test Array(interior(P)) ≈ Array(interior(Sᵃᶜⁿᵛ)) .+ Array(interior(Sᵃᶜᶜ))
        @test precipitation_rate(model, :ice) === nothing
    end

    @testset "Slices, integrals, and output" begin
        k = Nz - 1
        slice = Field(autoconversion; indices = (:, :, k))
        compute!(slice)
        @test size(slice) == (2, 2, 1)
        @test Array(interior(slice)) ≈ Array(interior(Sᵃᶜⁿᵛ, :, :, k:k))

        ρ = total_density(model.dynamics)
        column_autoconversion = Field(Integral(ρ * autoconversion, dims = 3))
        compute!(column_autoconversion)
        ρ_data = Array(interior(ρ))
        Δz = 800 / Nz
        expected = sum(ρ_data .* Array(interior(Sᵃᶜⁿᵛ)), dims = 3) .* Δz
        @test Array(interior(column_autoconversion)) ≈ expected
        @test all(Array(interior(column_autoconversion)) .> 0)

        filename = tempname() * ".jld2"
        simulation = Simulation(model; Δt = 1e-3, stop_iteration = 1, verbose = false)
        outputs = (; autoconversion = slice, column_autoconversion)
        simulation.output_writers[:rates] = JLD2Writer(model, outputs; filename,
                                                       schedule = IterationInterval(1),
                                                       overwrite_files = true)
        run!(simulation)
        autoconversion_timeseries = FieldTimeSeries(filename, "autoconversion")
        @test length(autoconversion_timeseries.times) == 2
        @test all(isfinite, Array(interior(autoconversion_timeseries[end])))
        rm(filename; force = true)
    end
end

@testset "Precipitation flux profile [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    model = p3_process_rate_test_model(FT)
    Nz = size(model.grid, 3)

    rain_flux = precipitation_flux(model; condensates = (:ρqʳ,))
    @test location(rain_flux) == (Center, Center, Face)

    total_flux = Field(precipitation_flux(model))
    compute!(total_flux)
    rain_flux = Field(rain_flux)
    compute!(rain_flux)

    rain_flux_data = Array(interior(rain_flux))
    total_flux_data = Array(interior(total_flux))
    @test size(rain_flux_data, 3) == Nz + 1
    @test all(rain_flux_data[:, :, 1:Nz] .> 0)
    @test all(rain_flux_data[:, :, Nz+1] .== 0)
    @test all(total_flux_data .≥ rain_flux_data)

    # At the impenetrable bottom the sedimentation flux is the full bottom precipitation flux.
    bottom_flux = bottom_precipitation_flux(model)
    compute!(bottom_flux)
    @test total_flux_data[:, :, 1] ≈ Array(interior(bottom_flux))[:, :, 1]

    # Rain flux ≈ ρ qʳ |wʳ| for this uniform rain field: compare against the upwind estimate.
    k = 3
    ρqʳ = @allowscalar model.microphysical_fields.ρqʳ[1, 1, k]
    wʳ = @allowscalar model.microphysical_fields.wʳ[1, 1, k]
    @test @allowscalar(rain_flux[1, 1, k]) ≈ -ρqʳ * wʳ rtol = 0.05
end

# Rime splintering shuts off over a warm surface. The splintering diagnostic must see the surface
# temperature of the state it is evaluated at, including right after `set!`, before any tendency.
@testset "Splintering diagnostic follows the surface temperature after set! [$FT]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch, FT; size = 2, z = (0, 200), topology = (Flat, Flat, Bounded))
    model = AtmosphereModel(grid; microphysics = P3Microphysics(FT))
    splintering = Field(MicrophysicalProcessRate(model, :splintering_number))

    # Rimed ice and supercooled liquid aloft, within the Hallett-Mossop temperature range
    T_aloft = FT(268.15)
    T_warm_surface(z) = ifelse(z < 100, FT(290), T_aloft)
    T_cool_surface(z) = ifelse(z < 100, FT(275), T_aloft)
    condensate = (; qᵛ = 0.0025, qᶜˡ = 1e-4, qʳ = 2e-4, nʳ = 1e5, qⁱ = 5e-4, nⁱ = 1e4,
                  qᶠ = 4e-4, bᶠ = 4e-4 / 450)

    for (T, active) in ((T_cool_surface, true), (T_warm_surface, false), (T_cool_surface, true))
        set!(model; T, condensate..., enforce_mass_conservation = false)
        surface_temperature = @allowscalar model.microphysical_fields.surface_temperature[1, 1, 1]
        @test surface_temperature == @allowscalar model.temperature[1, 1, 1]
        compute!(splintering)
        rate = @allowscalar splintering[1, 1, 2]
        @test active ? rate > 0 : rate == 0
    end
end
