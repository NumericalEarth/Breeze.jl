include(joinpath(@__DIR__, "setup.jl"))

#####
##### P3 with the subgrid distribution of the closure (`SubgridCondensation`, `AllProcesses`): the grid-mean limit,
##### conservation and positivity
#####

using Breeze
using Breeze.TurbulenceClosures
using Breeze.AtmosphereModels: PrescribedStatistics
using Breeze.Microphysics.PredictedParticleProperties: PredictedParticleProperties, AerosolActivation, AerosolMode,
                                                       SubgridCondensation, CloudCondensationOnly, AllProcesses,
                                                       MixingEvaporationBalance, P3MicrophysicalState, LiquidRelaxationStage,
                                                       compute_p3_process_rates, subgrid_process_distribution
using Breeze.TurbulenceClosures: SpecificValue, compute_stability_and_diffusivities!, face_condensate_flux_fraction,
                                 face_eddy_time, latent_stratification, saturated_response_sharesᶜᶜᶠ
using Breeze.Thermodynamics: ThermodynamicConstants, MoistureMassFractions, LiquidIcePotentialTemperatureState,
                             with_temperature, saturation_specific_humidity, PlanarLiquidSurface, density
using Oceananigans
using Oceananigans.BoundaryConditions: ImpenetrableBoundaryCondition
using Oceananigans.Grids: znodes
using Oceananigans.TimeSteppers: update_state!
using Test

const PPP = PredictedParticleProperties

gaussian(σ) = (; μ = zero(σ), σ, skewness = zero(σ), f⁺ = one(σ) / 2)
mixture(a, μ₁, μ₂, σ₁, σ₂; ωᵐ = 0.0) = (; a = (a, 1 - a), μ = (μ₁, μ₂), σ = (σ₁, σ₂), f⁺ = a, ωᵐ)

function cell_state(qᵛ, qᶜˡ, qʳ, constants; T = 285.0, qⁱ = 0.0)
    q = MoistureMassFractions(qᵛ, qᶜˡ + qʳ, qⁱ)
    return with_temperature(LiquidIcePotentialTemperatureState(0.0, q, 1e5, 9e4), T, constants)
end

cell_saturation(qᵛ, constants; T = 285.0) =
    saturation_specific_humidity(T, density(cell_state(qᵛ, 0.0, 0.0, constants; T), constants), constants, PlanarLiquidSurface())

function cell_rates(p3, qᵛ, qᶜˡ, constants; T = 285.0, qʳ = 0.0, qⁱ = 0.0, nⁱ = 0.0, statistics = nothing, stage = nothing,
                    nᶜˡ = 2e8)
    𝒰 = cell_state(qᵛ, qᶜˡ, qʳ, constants; T, qⁱ)
    ℳ = P3MicrophysicalState(qᶜˡ, nᶜˡ, qʳ, ifelse(qʳ > 0, 1e4, 0.0), qⁱ, nⁱ, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return compute_p3_process_rates(p3, 1.0, ℳ, 𝒰, constants, nothing, T, 0.0, 0.0, statistics, stage)
end

subgrid_p3(processes) = P3Microphysics(Float64; condensation = SubgridCondensation(PrescribedStatistics(0.0); processes))
only_condensation = subgrid_p3(CloudCondensationOnly())
all_processes = subgrid_p3(AllProcesses())

@testset "P3 subgrid microphysics: construction" begin
    @test SubgridCondensation(PrescribedStatistics(1e-4)).processes === CloudCondensationOnly()
    @test AllProcesses().liquid_placement === MixingEvaporationBalance()
    @test_throws ArgumentError SubgridCondensation(PrescribedStatistics(1e-4); processes = :all)
    @test subgrid_process_distribution(only_condensation.condensation, gaussian(1e-3), 1e-2, 1e-2, 1e-4) === nothing

    # ℂᵐ is a coefficient of the closure's distribution, and sets the mixing rate it stores
    closure = SimplifiedHigherOrderClosure()
    @test closure_parameters(closure).ℂᵐ == 1
    @test with_parameters(closure; ℂᵐ = 3).subgrid_distribution.ℂᵐ == 3
end

@testset "P3 subgrid microphysics: zero spread recovers the grid-mean rates bitwise" begin
    constants = ThermodynamicConstants(Float64)
    for T in (285.0, 250.0)
        qᵛ⁺ = cell_saturation(9.5e-3, constants; T)
        for (excess, qᶜˡ, qʳ) in ((-5e-4, 1e-4, 0.0), (2e-4, 1e-3, 1e-4), (-5e-4, 0.0, 1e-5), (2e-4, 0.0, 0.0), (1e-5, 2e-3, 2e-4))
            qᵛ = qᵛ⁺ + excess * qᵛ⁺ / 1e-2
            for stage in (nothing, LiquidRelaxationStage(30.0, qᶜˡ, 2e8, true))
                reference = cell_rates(only_condensation, qᵛ, qᶜˡ, constants; T, qʳ, statistics = gaussian(0.0), stage)
                @test cell_rates(all_processes, qᵛ, qᶜˡ, constants; T, qʳ, statistics = gaussian(0.0), stage) === reference
            end
        end
    end
end

@testset "P3 subgrid microphysics: zero spread recovers the grid-mean implicit ice deposition" begin
    # Dry ice relaxed implicitly over an active stage: a distribution without spread takes the grid-mean rate
    constants = ThermodynamicConstants(Float64)
    T = 250.0
    qᵛ⁺ = cell_saturation(1e-3, constants; T)
    for (excess, qᶜˡ) in ((-0.05, 0.0), (-0.02, 1e-4), (0.01, 2e-4)), Δt in (10.0, 60.0, 300.0)
        qᵛ = qᵛ⁺ * (1 + excess)
        stage = LiquidRelaxationStage(Δt, qᶜˡ, 2e8, true)
        reference = cell_rates(only_condensation, qᵛ, qᶜˡ, constants; T, qⁱ = 1e-5, nⁱ = 1e4, statistics = gaussian(0.0), stage)
        rates = cell_rates(all_processes, qᵛ, qᶜˡ, constants; T, qⁱ = 1e-5, nⁱ = 1e4, statistics = gaussian(0.0), stage)
        @test reference.deposition > 0
        @test rates.deposition === reference.deposition
        @test rates === reference
    end
end

@testset "P3 subgrid microphysics: rates" begin
    constants = ThermodynamicConstants(Float64)
    qᵛ⁺ = cell_saturation(9.5e-3, constants)

    # The vapor exchange of rain is unchanged by the placement
    qᵛ, qᶜˡ, qʳ = qᵛ⁺ - 2e-4, 6e-4, 1e-4
    statistics = mixture(0.1, 1.5e-3, -1.7e-4, 3e-4, 2e-4)
    only = cell_rates(only_condensation, qᵛ, qᶜˡ, constants; qʳ, statistics)
    rates = cell_rates(all_processes, qᵛ, qᶜˡ, constants; qʳ, statistics)
    @test isfinite(rates.autoconversion) && isfinite(rates.accretion) && isfinite(rates.condensation)
    @test rates.autoconversion != only.autoconversion
    # Where mixing is fast against the droplets' evaporation, it moves liquid into the subsaturated
    # part, which changes the condensation (both of its parts, of either sign)
    mixed = cell_rates(all_processes, qᵛ, 1e-4, constants; qʳ, statistics = merge(statistics, (; ωᵐ = 0.5)))
    unmixed = cell_rates(all_processes, qᵛ, 1e-4, constants; qʳ, statistics)
    @test mixed.condensation != unmixed.condensation

    # Activation with aerosol: none in a subsaturated cell without a saturated tail, some with one
    aerosol = AerosolActivation(AerosolMode())
    p3 = P3Microphysics(Float64; aerosol, condensation = SubgridCondensation(PrescribedStatistics(0.0); processes = AllProcesses()))
    @test cell_rates(p3, qᵛ⁺ - 5e-4, 0.0, constants; statistics = gaussian(1e-6), nᶜˡ = 0.0).ccn_activation_number == 0
    @test cell_rates(p3, qᵛ⁺ - 5e-4, 0.0, constants; statistics = gaussian(1e-3), nᶜˡ = 0.0).ccn_activation_number > 0

    # Ice nucleation at 250 K, below the nucleation threshold on the grid mean: only the tail nucleates.
    # (The cell is supersaturated over ice, so the grid-mean cap on the vapor sinks of ice allows it.)
    T = 250.0
    qᵛ⁺ˡ = cell_saturation(1e-3, constants; T)
    qᵛ⁺ⁱ = PPP.p3_ice_saturation_specific_humidity(T, density(cell_state(1e-3, 0.0, 0.0, constants; T), constants),
                                                   constants, all_processes.process_rates.freezing_temperature, qᵛ⁺ˡ)
    qᵛ = 1.02 * qᵛ⁺ⁱ
    @test cell_rates(only_condensation, qᵛ, 0.0, constants; T, statistics = gaussian(qᵛ⁺ⁱ / 10)).nucleation_number == 0
    @test cell_rates(all_processes, qᵛ, 0.0, constants; T, statistics = gaussian(1e-9)).nucleation_number == 0
    @test cell_rates(all_processes, qᵛ, 0.0, constants; T, statistics = gaussian(qᵛ⁺ⁱ / 10)).nucleation_number > 0
end

@testset "P3 integration: aerosol conditioning with subgrid placement" begin
    constants = ThermodynamicConstants(Float64)
    aerosol = AerosolActivation(AerosolMode())
    qᵛ⁺ = cell_saturation(9.5e-3, constants)
    for sink in (PPP.UniformActivationSink(), PPP.ProportionalActivationSink())
        grid_mean = P3Microphysics(; aerosol, activation_vapor_sink = sink,
                                    condensation = SubgridCondensation(PrescribedStatistics(0.0)))
        subgrid = P3Microphysics(; aerosol, activation_vapor_sink = sink,
                                  condensation = SubgridCondensation(PrescribedStatistics(0.0); processes = AllProcesses()))
        for Δt in (1.0, 30.0, 300.0), qᶜˡ in (0.0, 1e-4), excess in (-5e-4, 2e-4)
            qᵛ = qᵛ⁺ + excess
            stage = LiquidRelaxationStage(Δt, qᶜˡ, 0.0, true)
            reference = cell_rates(grid_mean, qᵛ, qᶜˡ, constants; stage, statistics = gaussian(0.0), nᶜˡ = 0.0)
            resolved = cell_rates(subgrid, qᵛ, qᶜˡ, constants; stage, statistics = gaussian(0.0), nᶜˡ = 0.0)
            @test resolved === reference
            rates = cell_rates(subgrid, qᵛ, qᶜˡ, constants; stage, statistics = gaussian(1e-3), nᶜˡ = 0.0)
            ℳ = P3MicrophysicalState(qᶜˡ, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            properties = PPP.p3_process_properties(subgrid, 1.0, ℳ)
            result = PPP.p3_tendencies(subgrid, 1.0, ℳ, properties, rates)
            tendencies = (result.tendency_ρqᵛ, result.tendency_ρqᶜˡ, result.tendency_ρqʳ,
                          result.tendency_ρqⁱ, result.tendency_ρqʷⁱ)
            @test all(isfinite, tendencies)
            @test abs(sum(tendencies)) ≤ 10eps() * (sum(abs, tendencies) + eps())
            @test qᵛ + Δt * result.tendency_ρqᵛ ≥ -10eps()
            @test qᶜˡ + Δt * rates.condensation ≥ -10eps()
            @test rates.ccn_activation_number ≥ 0
        end
    end
end

@testset "P3 subgrid microphysics: droplets activated in the saturated tail grow" begin
    constants = ThermodynamicConstants(Float64)
    aerosol = AerosolActivation(AerosolMode())
    condensation = SubgridCondensation(PrescribedStatistics(0.0); processes = AllProcesses())
    p3 = P3Microphysics(Float64; aerosol, condensation)
    sink(; kw...) = P3Microphysics(Float64; aerosol, kw...).conditioning.activation_vapor_sink
    @test sink(; condensation) isa PPP.UniformActivationSink
    @test sink(; condensation, activation_vapor_sink = PPP.ProportionalActivationSink()) isa PPP.ProportionalActivationSink
    @test sink(; condensation = SubgridCondensation(PrescribedStatistics(0.0))) isa PPP.ProportionalActivationSink
    @test sink() isa PPP.ProportionalActivationSink

    # No cloud yet, and a distribution that is saturated in part: the seeds grow where the grid mean is subsaturated,
    # and the condensation is continuous where the grid mean crosses saturation
    qᵛ⁺ = cell_saturation(9.5e-3, constants)
    condensed(excess, Δt) = Δt * cell_rates(p3, qᵛ⁺ + excess, 0.0, constants; statistics = gaussian(1e-3), nᶜˡ = 0.0,
                                            stage = LiquidRelaxationStage(Δt, 0.0, 0.0, true)).condensation
    for Δt in (2.0, 30.0)
        @test condensed(-1e-4, Δt) > 1e-6
        crossing = [condensed(excess, Δt) for excess in -5e-6:1e-7:5e-6]
        @test maximum(abs, diff(crossing)) < maximum(crossing) / 20
        @test condensed(-1e-4, Δt) < condensed(0.0, Δt) < condensed(1e-4, Δt)
    end
end

@testset "P3 subgrid microphysics: water is conserved and θ is untouched" begin
    constants = ThermodynamicConstants(Float64)
    qᵛ⁺ = cell_saturation(9.5e-3, constants)
    for statistics in (mixture(0.1, 1.5e-3, -1.7e-4, 3e-4, 2e-4), mixture(0.1, 1.5e-3, -1.7e-4, 3e-4, 2e-4; ωᵐ = 1e-2))
        for (excess, qᶜˡ, qʳ) in ((-2e-4, 6e-4, 1e-4), (2e-4, 0.0, 1e-5), (-5e-4, 1e-4, 0.0))
            qᵛ = qᵛ⁺ + excess
            for stage in (nothing, LiquidRelaxationStage(30.0, qᶜˡ, 2e8, true))
                rates = cell_rates(all_processes, qᵛ, qᶜˡ, constants; qʳ, statistics, stage)
                ℳ = P3MicrophysicalState(qᶜˡ, 2e8, qʳ, ifelse(qʳ > 0, 1e4, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                properties = PPP.p3_process_properties(all_processes, 1.0, ℳ)
                result = PPP.p3_tendencies(all_processes, 1.0, ℳ, properties, rates)
                water = result.tendency_ρqᵛ + result.tendency_ρqᶜˡ + result.tendency_ρqʳ + result.tendency_ρqⁱ + result.tendency_ρqʷⁱ
                scale = abs(result.tendency_ρqᵛ) + abs(result.tendency_ρqʳ) + eps()
                @test abs(water) ≤ 10 * eps() * scale
                @test PPP.p3_tendency_component(result, Val(:ρθ)) == 0
            end
        end
    end
end

@testset "P3 subgrid microphysics: a column with the closure's distribution and mixing rate" begin
    grid = RectilinearGrid(CPU(); size=16, z=(0, 1600), topology=(Flat, Flat, Bounded))
    reference_state = ReferenceState(grid, ThermodynamicConstants(); base_pressure=101325, potential_temperature=290)
    condensation = SubgridCondensation(TurbulenceClosureStatistics(); processes = AllProcesses())
    microphysics = PredictedParticlePropertiesMicrophysics(; condensation)
    for ℂᵐ in (1, 4)
        closure = with_parameters(SimplifiedHigherOrderClosure(); ℂᵐ)
        model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), microphysics, closure)
        set!(model; θ = z -> ifelse(z < 800, 290.0, 290.0 + 8 * (1 - exp(-(z - 800) / 100))),
                    qᵗ = z -> ifelse(z < 800, 10e-3, 4e-3), u = z -> 5 * z / 1600, ρe = z -> 1.2 * 0.3 * exp(-z / 800))
        update_state!(model)
        cloud = model.closure_fields.subgrid_cloud.cloud
        ωᵐ = Array(interior(cloud.ωᵐ, 1, 1, :))
        @test all(ωᵐ .≥ 0) && any(ωᵐ .> 0)
        for _ in 1:3
            time_step!(model, 10)
        end
        @test all(isfinite, Array(interior(model.microphysical_fields.ρqᶜˡ)))
    end
end

column_values(f) = Array(interior(f))[1, 1, :]

function cold_column(; ice = true, FT = Float64)
    grid = RectilinearGrid(CPU(), FT; size = 40, z = (0, 2000), topology = (Flat, Flat, Bounded))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants; base_pressure = 102000, potential_temperature = 265)
    condensation = SubgridCondensation(TurbulenceClosureStatistics(); processes = AllProcesses())
    microphysics = PredictedParticlePropertiesMicrophysics(FT; thermodynamic_constants = constants, condensation,
                                                           negative_moisture_correction = nothing,
                                                           precipitation_boundary_condition = ImpenetrableBoundaryCondition())
    closure = SimplifiedHigherOrderClosure(FT)
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), thermodynamic_constants = constants,
                            microphysics, closure)
    # The initial sounding of ISDAC (Ovchinnikov et al. 2014) below 1 km
    θˡ(z) = z < 400 ? 265 + 0.004 * (z - 400) : z < 825 ? 265.0 : 266 + (z - 825)^0.3
    qᵗ(z) = 1e-3 * (z < 400 ? 1.5 - 0.00075 * (z - 400) : z < 825 ? 1.5 : 1.2)
    set!(model; θ = θˡ, qᵗ, ρe = z -> z < 825 ? 0.12 : 1e-4)
    if ice
        set!(model.microphysical_fields.ρqⁱ, z -> 400 < z < 825 ? 1.3e-5 : 0.0)
        set!(model.microphysical_fields.ρnⁱ, z -> 400 < z < 825 ? 1.3e3 : 0.0)
    end
    return model
end

total_water(model) = (μ = model.microphysical_fields; ρ = column_values(model.dynamics.reference_state.density);
    Δz = diff(znodes(model.grid, Face()));
    sum((column_values(model.moisture_density) .+ column_values(μ.ρqᶜˡ) .+ column_values(μ.ρqʳ) .+
         column_values(μ.ρqⁱ) .+ column_values(μ.ρqʷⁱ)) .* Δz))

# The share of the ice in the saturated response of each face, over the eddy time of the latent correction: that of the
# mixing length and the static stability before the correction, which `compute_stability_and_diffusivities!` restores
function ice_response_share(model)
    (; grid, closure, closure_fields, velocities) = model
    cl = closure_fields.subgrid_cloud.cloud
    # The evaluation of the closure fields reads the specific TKE
    ρe = SpecificValue(model.tracers.ρe, Breeze.AtmosphereModels.total_density(model.dynamics))
    tracers = merge(Oceananigans.TurbulenceClosures.buoyancy_tracers(model), (; ρe))
    compute_stability_and_diffusivities!(closure_fields, closure, model, tracers, :xyz)
    return map(2:size(grid, 3)) do k
        aʷ = face_condensate_flux_fraction(latent_stratification(closure.static_stability), 1, 1, k, cl)
        tₑ = face_eddy_time(1, 1, k, grid, closure, closure_fields, velocities, tracers.ρe)
        saturated_response_sharesᶜᶜᶠ(Val(false), tₑ, aʷ, 1, 1, k, grid, (; model.microphysics), cl)[2]
    end
end

@testset "P3 subgrid ice: a mixed-phase column with the closure's distribution" begin
    model = cold_column()
    W₀ = total_water(model)
    simulation = Simulation(model; Δt = 10, stop_iteration = 30)
    run!(simulation)
    cl = model.closure_fields.subgrid_cloud.cloud
    @test all(isfinite, column_values(cl.ΔN²ᴸ))
    # The statistics carry the excess over ice, below the excess over liquid in the cold cloud
    condensation = model.microphysics.condensation
    fields = PPP.subgrid_supersaturation_fields(condensation, model)
    stats = PPP.subgrid_supersaturation_statistics(1, 1, 30, model.grid, condensation, fields)
    @test all(stats.μⁱ .> stats.μ)
    @test all(abs.(stats.𝕏ⁱ) .≤ 1 + 1e-12)
    # The second moments of the ice and of the departure of the cloud liquid: realizable and finite
    qⁱ′sⁱ′ = column_values(cl.qⁱ′sⁱ′)
    @test all(isfinite, qⁱ′sⁱ′) && all(column_values(cl.qᵈ′²) .≥ 0)
    @test maximum(abs, qⁱ′sⁱ′) > 0
    # The water of the closed column is conserved
    @test total_water(model) ≈ W₀ rtol = 1e-10
    # The latent conversion the TKE receives at the centers is that of the faces (ice term included)
    grid = model.grid
    ρ = column_values(model.dynamics.reference_state.density)
    zᶜ = znodes(grid, Center()); zᶠ = znodes(grid, Face())
    Nz = size(grid, 3)
    ρᶠ = [(ρ[k] + ρ[k-1]) / 2 for k in 2:Nz]
    Kᶜ = column_values(model.closure_fields.Kᶜ)
    faces = sum(ρᶠ .* diff(zᶜ) .* Kᶜ[2:Nz] .* column_values(cl.ΔN²ᴸ)[2:Nz])
    centers = sum(ρ .* diff(zᶠ) .* column_values(cl.Bᴸ))
    @test centers ≈ faces rtol = 1e-10
    # Last, because it replaces closure fields
    ηⁱ = ice_response_share(model)
    @test maximum(ηⁱ) > 0
    @test all(0 .<= ηⁱ .<= 1)
end

@testset "P3 subgrid ice: the growth under weak relaxation [$FT]" for FT in (Float64, Float32)
    # Over ε τ ≪ 1 the driver D builds up linearly, so that the mean excess is V + τ D / 2; with ε τ below `eps`
    # the difference 1 - (1 - exp(-ε τ)) / (ε τ) would round to zero and lose the driver
    τ = FT(10)
    εⁱ = eps(FT) / 1000
    for ε in (εⁱ, FT(1e-4) * eps(FT))
        ice = min(εⁱ, ε)
        @test PPP.local_ice_growth(ice, one(FT), one(FT), ε, τ, one(FT), zero(FT), zero(FT)) ≈ ice * τ / 2
    end
end

@testset "P3 subgrid microphysics: the equilibrium condensate at the cloud the stage ends with [$FT]" for FT in (Float64, Float32)
    # The cloud the stage ends with, q = q₀ + w q★(q), with q★ the equilibrium condensate of the placement at q
    constants = ThermodynamicConstants(FT)
    p3 = P3Microphysics(FT; condensation = SubgridCondensation(PrescribedStatistics(zero(FT)); processes = AllProcesses()))
    T = FT(288)
    𝒰 = with_temperature(LiquidIcePotentialTemperatureState(zero(FT), MoistureMassFractions(FT(1e-2), zero(FT), zero(FT)),
                                                            FT(1e5), FT(9e4)), T, constants)
    ρ = density(𝒰, constants)
    qᵛ⁺ˡ = saturation_specific_humidity(T, ρ, constants, PlanarLiquidSurface())
    transport = PPP.air_transport_properties(T, FT(9e4), constants)
    nᶜˡ = FT(1e8)
    statistics(a, μ, σ₁, σ₂, ωᵐ) = (; a = FT.((a, 1 - a)), μ = FT.((μ, -a * μ / (1 - a))), σ = FT.((σ₁, σ₂)), f⁺ = FT(a),
                                     ωᵐ = FT(ωᵐ))
    worst = zero(FT)
    for stats in (statistics(0.1, 1.5e-3, 3e-4, 2e-4, 0), statistics(0.05, 5e-4, 1e-4, 5e-5, 1e-2),
                  statistics(0.2, 1.5e-3, 3e-4, 5e-5, 1e-3)),
        excess in (-1e-3, -2e-4, 2e-4), qᶜˡ in (1e-5, 2e-4, 1e-3), w in (0.1, 0.5, 0.97, 0.999), c̃ in (0.0, 2e-4, 2e-3)

        qᵛ = qᵛ⁺ˡ + FT(excess)
        q = MoistureMassFractions(qᵛ, FT(qᶜˡ), zero(FT))
        cloud = PPP.diagnose_cloud_size_distribution(p3, FT(qᶜˡ), nᶜˡ, ρ)
        d = subgrid_process_distribution(p3.condensation, stats, qᵛ, qᵛ⁺ˡ, FT(qᶜˡ), q, T, constants, p3, ρ, transport, cloud)
        Γ = PPP.placed_condensation_correlation(d, zero(FT))
        saturation_excess = qᵛ - qᵛ⁺ˡ + d.ξˡ * FT(c̃)
        q★(x) = PPP.placed_equilibrium_condensate(d, x, Γ, saturation_excess, d.ξˡ, p3, ρ, transport, nᶜˡ)

        # At the cloud of the distribution, the placement is that of the distribution
        placement = PPP.placement_with_cloud_liquid(d, FT(qᶜˡ), p3, ρ, transport, nᶜˡ)
        @test placement.χ == d.χ && placement.λ == d.λ && placement.subsaturated_share == d.subsaturated_share

        q₀ = FT(c̃) * (1 - FT(w))
        # Bisected to round-off; the default count is within 1 % of it
        solution = PPP.end_of_stage_cloud_equilibrium(d, Γ, saturation_excess, d.ξˡ, q₀, FT(w), p3, ρ, transport, nᶜˡ, 64)
        q⁺ = solution.cloud_liquid
        default = PPP.end_of_stage_cloud_equilibrium(d, Γ, saturation_excess, d.ξˡ, q₀, FT(w), p3, ρ, transport, nᶜˡ)
        @test default.cloud_liquid ≈ q⁺ rtol = 1e-2 atol = 1e-9
        @test abs(default.cloud_liquid - q₀ - FT(w) * default.equilibrium) ≤ 4 * eps(FT) * max(q₀, q⁺, FT(w) * q★(q₀))
        @test q₀ ≤ q⁺ ≤ q₀ + FT(w) * q★(q₀)
        # A clear stage start (q₀ = 0) can end without cloud or with this one, of 8 × 10⁻⁵ or 9 × 10⁻⁵ kg/kg: q★ jumps at
        # P3's smallest cloud mass. The solve comes from above and must find the cloud
        stats.ωᵐ == FT(1e-3) && excess == -2e-4 && qᶜˡ == 1e-5 && w ≥ 0.5 && c̃ == 0 && @test q⁺ > FT(7e-5)
        # From slightly negative cloud, q★ is that of no cloud up to zero: a target above zero is not left below it
        q₀⁻ = -FT(5e-8)
        if q₀⁻ + FT(w) * q★(q₀⁻) > 0
            q⁻ = PPP.end_of_stage_cloud_equilibrium(d, Γ, saturation_excess, d.ξˡ, q₀⁻, FT(w), p3, ρ, transport, nᶜˡ).cloud_liquid
            @test q⁻ ≥ 4 * eps(FT) * q₀⁻
        end
        # The relaxation ends at the cloud whose equilibrium condensate it relaxes toward
        @test abs(q⁺ - q₀ - FT(w) * solution.equilibrium) ≤ 4 * eps(FT) * max(q₀, q⁺, FT(w) * q★(q₀))
        # and that is the equilibrium condensate at q⁺, to round-off, where q★ is continuous (above P3's smallest
        # cloud mass, below which the droplets' relaxation rate and with it the placement jump)
        # (or, where q★ is steep, to a bracket of the round-off of q⁺)
        if q⁺ > 200 * p3.minimum_mass_fraction
            residual = abs(q⁺ - q₀ - FT(w) * q★(q⁺)) / max(q⁺, FT(w) * q★(q⁺))
            worst = max(worst, residual)
            @test residual ≤ 4 * eps(FT) || solution.bracket ≤ 2 * eps(FT) * q⁺
        end
    end
    @info "End-of-stage cloud [$FT]: largest |q⁺ - q₀ - w q★(q⁺)| / q⁺ above 2e-12 kg/kg of $(worst / eps(FT)) eps (steep q★ converges to a bracket of 2 eps instead)"
end

# A shallow cloud layer on the BOMEX sounding (Siebesma et al. 2003, moistened by 1.5 g/kg around 900 m), with
# the TKE closure's distribution and its surface fluxes. Its cloud adjusts to the placed equilibrium over the first
# steps; with the placement evaluated at the cloud the stage starts from, each stage of a long step jumped to a
# lagged target and the first 30 minutes held about 12 % more cloud at Δt = 300 s than at Δt = 10 s.
function cloud_layer_column(; FT = Float64)
    grid = RectilinearGrid(CPU(), FT; size = 40, z = (0, 3000), topology = (Flat, Flat, Bounded))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants; base_pressure = 101500, potential_temperature = 299.1)
    boundary_conditions = (; ρθ = FieldBoundaryConditions(bottom = FluxBoundaryCondition(1.16 * 8e-3)),
                             ρqᵗ = FieldBoundaryConditions(bottom = FluxBoundaryCondition(1.16 * 5.2e-5)))
    condensation = SubgridCondensation(TurbulenceClosureStatistics(); processes = AllProcesses())
    microphysics = PredictedParticlePropertiesMicrophysics(FT; thermodynamic_constants = constants, condensation)
    closure = TKEBasedTurbulenceClosure(FT; subgrid_distribution = DoubleGaussian(FT), stability_functions = ColumnStabilityDamping())
    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), thermodynamic_constants = constants,
                            microphysics, closure, boundary_conditions)
    θˡ(z) = z < 520 ? 298.7 : z < 1480 ? 298.7 + (z - 520) * 3.7 / 960 :
            z < 2000 ? 302.4 + (z - 1480) * 5.8 / 520 : 308.2 + (z - 2000) * 3.65 / 1000
    qᵗ(z) = 1e-3 * (z < 520 ? 17 - 0.7z / 520 : z < 1480 ? 16.3 - 5.6 * (z - 520) / 960 :
            z < 2000 ? 10.7 - 6.5 * (z - 1480) / 520 : 4.2 - 1.2 * (z - 2000) / 1000) + 1.5e-3 * exp(-((z - 900) / 400)^2)
    set!(model; θ = θˡ, qᵗ, u = z -> z < 700 ? -8.75 : -8.75 + 1.8e-3 * (z - 700), ρe = z -> 1.1 * max(0, 1 - z / 2000) + 1e-4)
    return model
end

liquid_water_path(model) = (ρ = column_values(model.dynamics.reference_state.density);
    1000 * sum(ρ .* column_values(model.microphysical_fields.qᶜˡ) .* diff(znodes(model.grid, Face()))))

@testset "P3 subgrid microphysics: the cloud of a column at long and short time steps" begin
    # The liquid water path every 5 minutes over the first 30
    function liquid_water_paths(Δt)
        model = cloud_layer_column()
        paths = Float64[]
        for n in 1:round(Int, 1800 / Δt)
            time_step!(model, Δt)
            n * Δt % 300 == 0 && push!(paths, liquid_water_path(model))
        end
        return paths
    end
    long = liquid_water_paths(300)
    short = liquid_water_paths(10)
    @info "Liquid water path every 5 minutes (g/m²): Δt = 300 s $(round.(long, sigdigits = 3)), Δt = 10 s $(round.(short, sigdigits = 3))"
    @test all(isfinite, long) && minimum(short) > 1
    @test abs(sum(long) - sum(short)) ≤ sum(short) / 20
end
