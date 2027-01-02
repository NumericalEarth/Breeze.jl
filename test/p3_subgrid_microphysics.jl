include(joinpath(@__DIR__, "setup.jl"))

#####
##### P3 with the subgrid distribution of the closure (`SubgridCondensation`, `AllProcesses`): the grid-mean limit,
##### conservation and positivity
#####

using Breeze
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

@testset "P3 subgrid microphysics: seeded cloud grows on either side of a saturated grid mean" begin
    # Droplets activate in the saturated part of the cell where the grid mean is subsaturated, and grow there
    constants = ThermodynamicConstants(Float64)
    qᵛ⁺ = cell_saturation(9.5e-3, constants)
    condensation = SubgridCondensation(PrescribedStatistics(0.0); processes = AllProcesses())
    stage = LiquidRelaxationStage(5.0, 0.0, 0.0, true)
    for activation_vapor_sink in (PPP.ProportionalActivationSink(), PPP.UniformActivationSink())
        p3 = P3Microphysics(Float64; aerosol = AerosolActivation(AerosolMode()), condensation, activation_vapor_sink)
        rates(S) = cell_rates(p3, (1 + S) * qᵛ⁺, 0.0, constants; statistics = gaussian(qᵛ⁺ / 100), nᶜˡ = 0.0, stage)
        below, above = rates(-2e-4), rates(2e-4)
        @test below.ccn_activation_number > 0
        @test below.condensation > 0
        @test above.condensation > 0
        # The shares of the excess that slow cloud and activation (`liquid_relaxation_decay_factors`) are those of the
        # excess that cloud liquid sees, which does not change sign where the grid mean saturates
        @test below.condensation ≈ above.condensation rtol = 0.1
        @test below.ccn_activation_number ≈ above.ccn_activation_number rtol = 0.1
    end
end

# The step of `f` that is left in [a, b] after bisection toward the half with the larger step: a finite step of `f`
# survives it, a steep slope does not
function surviving_step(f, a, b; iterations = 40)
    fa, fb = f(a), f(b)
    for _ in 1:iterations
        m = (a + b) / 2
        (m == a) | (m == b) && break
        fm = f(m)
        if abs(fm - fa) >= abs(fb - fm)
            b, fb = m, fm
        else
            a, fa = m, fm
        end
    end
    return abs(fb - fa)
end

@testset "P3 subgrid microphysics: the implicit liquid rates have no step in the grid-mean excess" begin
    # Cloud condensation, activation and the vapor exchange of rain in a sweep of the grid-mean saturation ratio
    # through saturation, with and without cloud and rain: the largest step between neighbors of the sweep does
    # not survive bisection. With the shares of the shared decay measured against the grid-mean excess, condensation
    # and activation changed by a finite factor where the grid mean saturates.
    constants = ThermodynamicConstants(Float64)
    qᵛ⁺ = cell_saturation(9.5e-3, constants)
    condensation = SubgridCondensation(PrescribedStatistics(0.0); processes = AllProcesses())
    p3 = P3Microphysics(Float64; aerosol = AerosolActivation(AerosolMode()), condensation)
    @test p3.conditioning.activation_vapor_sink isa PPP.ProportionalActivationSink
    quantities = (r -> r.condensation, r -> r.ccn_activation_number, r -> r.rain_condensation - r.rain_evaporation)
    for width in (1e-3, 1e-2, 3e-2), Δt in (1.0, 5.0, 30.0)
        for (qᶜˡ, nᶜˡ, qʳ) in ((0.0, 0.0, 0.0), (1e-4, 2e7, 0.0), (0.0, 0.0, 1e-4), (1e-4, 2e7, 1e-4))
            stage = LiquidRelaxationStage(Δt, qᶜˡ, nᶜˡ, true)
            rates(S) = cell_rates(p3, (1 + S) * qᵛ⁺, qᶜˡ, constants; qʳ, statistics = gaussian(width * qᵛ⁺), nᶜˡ, stage)
            sweep = range(-2 * width, 2 * width, 201)
            sampled = map(rates, sweep)
            @test all(r -> qᶜˡ + Δt * (r.condensation + r.ccn_activation_mass) >= 0, sampled)
            for quantity in quantities
                series = map(quantity, sampled)
                scale = maximum(abs, series)
                scale > 0 || continue
                i = argmax(abs.(diff(series)))
                @test surviving_step(S -> quantity(rates(S)), sweep[i], sweep[i+1]) < 1e-6 * scale
            end
        end
    end
end

@testset "P3 subgrid microphysics: the shared decay of the liquid relaxation" begin
    proportional, uniform = PPP.ProportionalActivationSink(), PPP.UniformActivationSink()
    decays(sink, Δt, εᶜˡ, εʳ, ωᵃ, xᶜˡ, x, xᵃ, p) = PPP.liquid_relaxation_decay_factors(sink, Δt, εᶜˡ, εʳ, ωᵃ, xᶜˡ, x, xᵃ, p)
    for Δt in (1.0, 5.0, 30.0, 1e4), εᶜˡ in (0.0, 0.3, 50.0), εʳ in (0.0, 1e-2, 2.0), ω in (0.05, 1.0), c̃ in (0.0, 1e-5, 1e-3)
        # Cloud that grows and droplets that activate on the excess p that cloud liquid sees, at any grid-mean excess x
        p = 1e-4
        for x in p .* (-3, -0.3, -1e-9, 0, 1e-9, 0.3, 1, 2), xᵃ in p .* (0, 1e-3, 0.5, 1)
            ωᵃ = ifelse(xᵃ > 0, ω, 0.0)
            D = decays(proportional, Δt, εᶜˡ, εʳ, ωᵃ, p, x, xᵃ, p)
            # Every channel is slowed by its whole coefficient, and no channel by more than every coefficient (to round-off)
            U = decays(uniform, Δt, εᶜˡ, εʳ, ωᵃ, p, x, xᵃ, p)
            @test 1 + Δt * εᶜˡ <= D.cloud <= U.cloud * (1 + 4 * eps())
            @test 1 + Δt * εʳ <= D.rain <= U.rain * (1 + 4 * eps())
            @test 1 + Δt * ωᵃ <= D.activation <= U.activation * (1 + 4 * eps())
            cloud, rain, activation = εᶜˡ * p / D.cloud, εʳ * x / D.rain, ωᵃ * xᵃ / D.activation
            # Together cloud and activation take less than the excess that cloud liquid sees, and with rain that
            # condenses less than the larger of the two excesses; rain stays on its side of saturation
            @test Δt * (cloud + activation) < p
            @test Δt * (cloud + activation + max(0, rain)) < max(p, x)
            @test Δt * abs(rain) <= abs(x) && rain * x >= 0
            # The decays of cloud and activation do not depend on the grid-mean excess: no step where it changes sign
            @test D.cloud == decays(proportional, Δt, εᶜˡ, εʳ, ωᵃ, p, -x, xᵃ, p).cloud
            @test D.activation == decays(proportional, Δt, εᶜˡ, εʳ, ωᵃ, p, -x, xᵃ, p).activation
            # A channel that does not act does not slow the others
            @test xᵃ > 0 || (D.cloud == 1 + Δt * (εᶜˡ + εʳ) && D.rain <= 1 + Δt * (εʳ + εᶜˡ))
            resting = decays(proportional, Δt, εᶜˡ, εʳ, ωᵃ, 0.0, x, xᵃ, p)
            @test resting.rain <= 1 + Δt * (εʳ + ωᵃ) && resting.activation == 1 + Δt * (ωᵃ + εʳ)
            # As the seed mass still to activate vanishes, the decays tend to those without activation
            trace = decays(proportional, Δt, εᶜˡ, εʳ, ω, p, x, 1e-12 * p, p)
            @test trace.cloud ≈ 1 + Δt * (εᶜˡ + εʳ) rtol = 2e-12 * Δt * ω + 4 * eps()
            quiet = decays(proportional, Δt, εᶜˡ, εʳ, 0.0, p, x, 0.0, p)
            @test abs(x) < 1e-6 * p || isapprox(trace.rain, quiet.rain; rtol = 1e-4)
        end
        # Cloud that evaporates, on the deficit p that it sees or on the water it holds, with rain on the grid mean
        for p in (-1e-6, -1e-4, -1e-2), x in p .* (0.3, 1, 3)
            xᶜˡ = max(p, -c̃)
            D = decays(proportional, Δt, εᶜˡ, εʳ, 0.0, xᶜˡ, x, 0.0, p)
            cloud, rain = εᶜˡ * xᶜˡ / D.cloud, εʳ * x / D.rain
            @test c̃ + Δt * cloud >= 0
            @test c̃ == 0 || c̃ + Δt * cloud > 0
            @test Δt * abs(cloud) <= abs(p)
            @test xᶜˡ < x || Δt * abs(cloud + rain) < abs(x)
        end
        # Without a subgrid distribution cloud liquid sees the grid-mean excess: the decays of one reference
        for x in (-2e-4, -1e-7, 1e-7, 3e-4), xᵃ in (0.0, 1e-9, 1e-5, 1e-3)
            xᶜˡ = max(x, -c̃)
            ωᵃ = ifelse((xᵃ > 0) & (x > 0), ω, 0.0)
            D = decays(proportional, Δt, εᶜˡ, εʳ, ωᵃ, xᶜˡ, x, xᵃ, x)
            sᶜˡ, sᵃ = clamp(xᶜˡ / x, 0, 1), clamp(xᵃ / x, 0, 1)
            @test D === (; cloud = 1 + Δt * (εᶜˡ + εʳ + ωᵃ * sᵃ), rain = 1 + Δt * (εʳ + εᶜˡ * sᶜˡ + ωᵃ * sᵃ),
                         activation = 1 + Δt * (ωᵃ + εᶜˡ * sᶜˡ + εʳ))
        end
    end
    @test PPP.in_cloud_vapor_excess(nothing, 1.5e-4, 1.8) === 1.5e-4
    @test PPP.in_cloud_vapor_excess(9e-5, -1.5e-4, 1.8) ≈ (9e-5 - 1.8 * 1.5e-4) / 1.8
end

@testset "P3 subgrid microphysics: the implicit liquid rates of a narrow distribution are those of the grid mean" begin
    constants = ThermodynamicConstants(Float64)
    qᵛ⁺ = cell_saturation(9.5e-3, constants)
    aerosol = AerosolActivation(AerosolMode())
    condensation = SubgridCondensation(PrescribedStatistics(0.0); processes = AllProcesses())
    for activation_vapor_sink in (PPP.ProportionalActivationSink(), PPP.UniformActivationSink())
        grid_mean = P3Microphysics(Float64; aerosol, activation_vapor_sink)
        p3 = P3Microphysics(Float64; aerosol, condensation, activation_vapor_sink)
        for S in (-1e-2, -2e-3, 2e-3, 1e-2), Δt in (1.0, 5.0, 30.0), (qᶜˡ, nᶜˡ, qʳ) in ((0.0, 0.0, 0.0), (1e-4, 2e7, 1e-4))
            stage = LiquidRelaxationStage(Δt, qᶜˡ, nᶜˡ, true)
            reference = cell_rates(grid_mean, (1 + S) * qᵛ⁺, qᶜˡ, constants; qʳ, nᶜˡ, stage)
            for (width, rtol) in ((1e-5, 1e-2), (1e-7, 1e-4))
                rates = cell_rates(p3, (1 + S) * qᵛ⁺, qᶜˡ, constants; qʳ, statistics = gaussian(width * qᵛ⁺), nᶜˡ, stage)
                for name in (:condensation, :ccn_activation_number, :ccn_activation_mass, :rain_condensation, :rain_evaporation)
                    @test getproperty(rates, name) ≈ getproperty(reference, name) rtol = rtol atol = 1e-20
                end
            end
        end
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
        saturated_response_sharesᶜᶜᶠ(Val(false), tₑ, aʷ, 1, 1, k, grid, nothing, cl)[2]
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
    stats = Breeze.AtmosphereModels.supersaturation_statistics(TurbulenceClosureStatistics(), 1, 1, 30, model.grid,
                                                              model.closure, model.closure_fields, nothing)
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
        solution = PPP.end_of_stage_cloud_equilibrium(d, Γ, saturation_excess, d.ξˡ, q₀, FT(w), p3, ρ, transport, nᶜˡ)
        q⁺ = solution.cloud_liquid
        @test q₀ ≤ q⁺ ≤ q₀ + FT(w) * q★(q₀)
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
