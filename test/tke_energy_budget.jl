include(joinpath(@__DIR__, "setup.jl"))

#####
##### The energy budget of TKEBasedTurbulenceClosure with a subgrid distribution: per stage of SSPRungeKutta3 and of
##### MultirateInfinitesimalStep, the TKE receives the energy the closure's fluxes take from the mean state
#####

using Breeze
using Breeze.TurbulenceClosures
using Breeze.Thermodynamics: MoistureMassFractions, temperature_from_potential_temperature,
                             mixture_gas_constant, mixture_heat_capacity

using Oceananigans
using Oceananigans.BoundaryConditions: ImpenetrableBoundaryCondition
using Oceananigans.Fields: ZeroField
using Oceananigans.Grids: znodes
using Test
using Base.ScopedValues: with

# The models of this file store the terms of the stage energy budget
budgeted(f) = with(f, Breeze.TurbulenceClosures.stage_energy_budget => true)

budget_column(f) = Array(interior(f))[1, 1, :]
budget_column(f::ZeroField, Nz) = zeros(Nz)
budget_column(f, Nz) = budget_column(f)

shoc_components(c) = (mixing_length = c.mixing_length, stability_functions = c.stability_functions,
                      static_stability = c.static_stability, subgrid_distribution = c.subgrid_distribution)

# A time scale of the moments for stability functions without a return-to-isotropy time scale
struct EddyTurnoverTimeScale end
Breeze.TurbulenceClosures.convert_eltype(::Type{FT}, time_scale::EddyTurnoverTimeScale) where FT = time_scale
Breeze.TurbulenceClosures.moment_time_scaleᶜᶜᶠ(i, j, k, grid, ::EddyTurnoverTimeScale, closure, velocities,
                                               closure_fields, e, ℓ, u) = ℓ / u
Breeze.TurbulenceClosures.third_moment_time_scale(::EddyTurnoverTimeScale, τ, ℓ, u, N²) = τ

# A distribution that stores the water it distributes
Breeze.TurbulenceClosures.stored_water_fields(grid, ::DoubleGaussian{EddyTurnoverTimeScale}) =
    (CenterField(grid), CenterField(grid))

# SHOC, SHOC with the whole shear production given to the TKE, and a distribution with the default mixing length and
# stability functions, whose closure stores the squared shear and the water that it distributes
closure_paths = (shoc = shoc_components(SimplifiedHigherOrderClosure()),
                 shoc_whole_shear = shoc_components(SimplifiedHigherOrderClosure(stability_functions = ColumnStabilityDamping(; ℂᴾ = 1))),
                 rational = (; subgrid_distribution = DoubleGaussian(; time_scale = EddyTurnoverTimeScale())))

function moist_tke_column(; rain = false, surface_fluxes = false, Nz = 40, H = 2400, path = :distribution, FT = Float64,
                          e₀ = z -> 0.6 * exp(-z / 500), timestepper = :SSPRungeKutta3, timestepper_kwargs = NamedTuple(),
                          closure_keywords = NamedTuple())
    grid = RectilinearGrid(CPU(), FT; size=Nz, z=(0, H), topology=(Flat, Flat, Bounded))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants; base_pressure=101500, potential_temperature=299)
    microphysics = PredictedParticlePropertiesMicrophysics(FT; thermodynamic_constants = constants,
                                                           negative_moisture_correction = nothing,
                                                           precipitation_boundary_condition = ImpenetrableBoundaryCondition())
    closure = TKEBasedTurbulenceClosure(FT; minimum_tke = 4e-4, closure_paths[path]..., closure_keywords...)
    boundary_conditions = surface_fluxes ?
        (ρθ = FieldBoundaryConditions(bottom = FluxBoundaryCondition(1.17 * 8e-3)),
         ρqᵗ = FieldBoundaryConditions(bottom = FluxBoundaryCondition(1.17 * 5.2e-5)),
         ρu = FieldBoundaryConditions(bottom = FluxBoundaryCondition(1.17 * 0.08)),
         ρv = FieldBoundaryConditions(bottom = FluxBoundaryCondition(-1.17 * 0.02))) : NamedTuple()
    model = budgeted() do
        AtmosphereModel(grid; dynamics=AnelasticDynamics(reference_state), thermodynamic_constants=constants, microphysics, closure,
                        boundary_conditions, timestepper, timestepper_kwargs)
    end

    θ₀(z) = z < 520 ? 298.7 : z < 1480 ? 298.7 + (z - 520) * 3.7 / 960 : 302.4 + (z - 1480) * 5.8 / 520
    qᵗ₀(z) = 1e-3 * (z < 520 ? 17.0 - z * 0.7 / 520 : z < 1480 ? 16.3 - (z - 520) * 5.6 / 960 : max(4.2, 10.7 - (z - 1480) * 6.5 / 520))
    q₀(z) = qᵗ₀(z) + (500 < z < 1100 ? 2.5e-3 : 0.0)
    set!(model; θ=θ₀, qᵗ=q₀, u = z -> z < 700 ? -8.75 : -8.75 + (z - 700) * 1.8e-3, ρe = e₀)
    if rain
        set!(model.microphysical_fields.ρqʳ, z -> 300 < z < 1200 ? 2.2e-4 : 0.0)
        set!(model.microphysical_fields.ρnʳ, z -> 300 < z < 1200 ? 2.2e4 : 0.0)
    end
    return model
end

# The densities of vapor, liquid and ice of the P3 columns
p3_water_densities(model, μ = model.microphysical_fields) =
    (model.moisture_density, budget_column(μ.ρqᶜˡ) .+ budget_column(μ.ρqʳ) .+ budget_column(μ.ρqʷⁱ), μ.ρqⁱ)

function closure_energy_conversions(model; water_densities = p3_water_densities(model))
    grid = model.grid
    Nz = size(grid, 3)
    constants = model.thermodynamic_constants
    reference_state = model.dynamics.reference_state
    g = constants.gravitational_acceleration
    pˢᵗ = reference_state.standard_pressure
    ρ = budget_column(reference_state.density)
    p = budget_column(reference_state.pressure)
    Tᵣ = budget_column(reference_state.temperature)
    qᵣ = [MoistureMassFractions(budget_column(reference_state.vapor_mass_fraction, Nz)[k],
                                budget_column(reference_state.liquid_mass_fraction, Nz)[k],
                                budget_column(reference_state.ice_mass_fraction, Nz)[k]) for k in 1:Nz]
    zᶜ = znodes(grid, Center()); zᶠ = znodes(grid, Face())
    Δzᶜ = diff(zᶠ); Δzᶠ = diff(zᶜ)
    ρᶠ = [(ρ[k] + ρ[k-1]) / 2 for k in 2:Nz]

    buoyancy(θ, qᵛ, qˡ, qⁱ, k) = (q = MoistureMassFractions(qᵛ, qˡ, qⁱ);
        T = temperature_from_potential_temperature(θ, p[k], pˢᵗ, constants, q);
        g * (1 - mixture_gas_constant(qᵣ[k], constants) * Tᵣ[k] / (mixture_gas_constant(q, constants) * T)))

    cf = model.closure_fields
    cloud = cf.subgrid_cloud.cloud
    θ = budget_column(model.formulation.potential_temperature_density) ./ ρ
    qᵛ, qˡ, qⁱ = map(ρq -> (ρq isa AbstractVector ? ρq : budget_column(ρq)) ./ ρ, water_densities)
    u = budget_column(model.velocities.u); v = budget_column(model.velocities.v)
    Kᶜ = budget_column(cf.Kᶜ); Kᵘ = budget_column(cf.Kᵘ)
    e = budget_column(model.tracers.ρe) ./ ρ

    φ = hcat(θ, qᵛ, qˡ, qⁱ)
    h = (1e-4, 1e-7, 1e-7, 1e-7)
    β = zeros(Nz, 4)
    for k in 1:Nz, s in 1:4
        x⁺ = collect(φ[k, :]); x⁻ = collect(φ[k, :])
        x⁺[s] += h[s]; x⁻[s] -= h[s]
        β[k, s] = (buoyancy(x⁺..., k) - buoyancy(x⁻..., k)) / 2h[s]
    end
    Bᶠ = [-Kᶜ[f] * sum((β[f, s] + β[f-1, s]) / 2 * (φ[f, s] - φ[f-1, s]) for s in 1:4) / Δzᶠ[f-1] for f in 2:Nz]
    Pᶠ = [Kᵘ[f] * ((u[f] - u[f-1])^2 + (v[f] - v[f-1])^2) / Δzᶠ[f-1]^2 for f in 2:Nz]

    B = budget_column(cloud.B)
    floor = sqrt(floatmin(Float64))
    ωᴮ = -min.(0, B) ./ max.(e, floor)
    ε = (-budget_column(cf.Lᵉ) .- ωᴮ) .* e

    return (mean_kinetic_energy_loss = sum(ρᶠ .* Δzᶠ .* Pᶠ),
            shear_production = sum(ρ .* Δzᶜ .* budget_column(cloud.P)),
            buoyancy_conversion = sum(ρᶠ .* Δzᶠ .* Bᶠ),
            buoyancy_production = sum(ρ .* Δzᶜ .* (B .- budget_column(cloud.Bᴸ))),
            latent_production = sum(ρ .* Δzᶜ .* budget_column(cloud.Bᴸ)),
            latent_conversion = sum(ρᶠ .* Δzᶠ .* Kᶜ[2:Nz] .* budget_column(cloud.ΔN²ᴸ)[2:Nz]),
            dissipation = sum(ρ .* Δzᶜ .* ε),
            β = β, stored_β = mapreduce(budget_column, hcat, (cloud.b_θ, cloud.b_qᵛ, cloud.b_qˡ, cloud.b_qⁱ)))
end

@testset "The stored stratification of the applied fluxes follows the state" begin
    model = moist_tke_column(path = :shoc, surface_fluxes = true)
    cloud = model.closure_fields.subgrid_cloud.cloud
    evaluated(k) = Breeze.TurbulenceClosures.evaluated_applied_stratificationᶜᶜᶠ(1, 1, k, model.grid,
                       Breeze.TurbulenceClosures.applied_flux_state(model), cloud)
    stratification() = [evaluated(k) for k in 2:size(model.grid, 3)]
    first_state = stratification()
    @test budget_column(cloud.N²ᵇ)[2:end-1] == first_state

    # An evaluation of the closure fields stores that of a new state, and so do the implicit solves for the state they
    # produced
    set!(model; θ = z -> 299 + 0.004z)
    new_state = stratification()
    @test !(new_state ≈ first_state)
    @test budget_column(cloud.N²ᵇ)[2:end-1] == new_state

    ρθ = parent(model.formulation.potential_temperature_density)
    ρθ .*= reshape(range(1, 1.01, length = length(ρθ)), size(ρθ))
    solved_state = stratification()
    @test !(solved_state ≈ new_state)
    Breeze.AtmosphereModels.closure_after_implicit_solves!(model.closure_fields, model.closure, model, 10.0,
                                                           model.timestepper.Gⁿ)
    @test budget_column(cloud.N²ᵇ)[2:end-1] == solved_state
end

@testset "The stored θʷ and qʷ of an evaluation of the closure fields follow the state" begin
    model = moist_tke_column(path = :rational, surface_fluxes = true)
    cloud = model.closure_fields.subgrid_cloud.cloud
    distributed_water(state) = Breeze.TurbulenceClosures.distributed_water(state, model.grid)
    formed_water() = map(f -> [f[1, 1, k] for k in 1:size(model.grid, 3)],
                         Tuple(distributed_water(Breeze.TurbulenceClosures.applied_flux_state(model)))[1:2])
    first_state = formed_water()
    @test map(budget_column, cloud.stored_water) == first_state
    set!(model; θ = z -> 299 + 0.004z, qᵗ = z -> 0.012 * exp(-z / 2000))
    @test all(.!(formed_water() .≈ first_state))
    @test map(budget_column, cloud.stored_water) == formed_water()

    # An evaluation reads the stored values
    water = distributed_water(Breeze.TurbulenceClosures.evaluated_state(model, cloud))
    @test (water.θ, water.qᵗ) === cloud.stored_water
end

@testset "TKE conversions of the applied fluxes (rain = $rain, $path)" for rain in (false, true), path in (:shoc, :rational)
    model = moist_tke_column(; rain, path)
    Oceananigans.TimeSteppers.update_state!(model)
    for n in 1:5
        time_step!(model, 10)
        Oceananigans.TimeSteppers.update_state!(model)
        c = closure_energy_conversions(model)
        scale = c.mean_kinetic_energy_loss + abs(c.buoyancy_conversion) + c.dissipation
        @test c.shear_production ≈ c.mean_kinetic_energy_loss rtol=1e-12
        @test c.buoyancy_production ≈ c.buoyancy_conversion rtol=1e-7 atol=1e-7 * scale
        @test c.stored_β ≈ c.β rtol=1e-6
        @test c.latent_production ≈ c.latent_conversion rtol=1e-12 atol=1e-14 * scale
    end
end

# `ρ` is the density of the stage's solves and conversions: the reference density of anelastic dynamics, the total
# density at the start of the stage of compressible dynamics
function stage_energy_budget(model, Δt; ρe = budget_column(model.tracers.ρe),
                             ρ = budget_column(model.dynamics.reference_state.density))
    grid = model.grid
    Nz = size(grid, 3)
    cf = model.closure_fields
    cloud = cf.subgrid_cloud.cloud
    pre = cf.subgrid_cloud.presolve
    budget = cf.subgrid_cloud.budget
    μ = model.microphysical_fields
    zᶜ = znodes(grid, Center()); zᶠ = znodes(grid, Face())
    Δzᶜ = diff(zᶠ); Δzᶠ = diff(zᶜ)

    KE(ρu, ρv) = sum(Δzᶜ .* (ρu .^ 2 .+ ρv .^ 2) ./ (2ρ))
    ΔKE = KE(budget_column(model.momentum.ρu), budget_column(model.momentum.ρv)) -
          KE(budget_column(pre.ρu), budget_column(pre.ρv))

    β = hcat(budget_column(budget.stage_b_θ), budget_column(budget.stage_b_qᵛ), budget_column(budget.stage_b_qˡ),
             budget_column(budget.stage_b_qⁱ))
    Z = zeros(Nz, 4)
    for s in 1:4
        Z[1, s] = β[1, s] * (zᶜ[1] - zᶠ[1])
        for k in 2:Nz
            Z[k, s] = Z[k-1, s] + (β[k, s] + β[k-1, s]) / 2 * Δzᶠ[k-1]
        end
    end
    ρφ(fields) = hcat(budget_column(fields.ρθ), budget_column(fields.ρqᵛ),
                      budget_column(fields.ρqᶜˡ) .+ budget_column(fields.ρqʳ) .+ budget_column(fields.ρqʷⁱ),
                      budget_column(fields.ρqⁱ))
    after = ρφ(merge(Oceananigans.prognostic_fields(model), (; ρθ = model.formulation.potential_temperature_density)))
    after[:, 1] .-= budget_column(cloud.after_solves_heating) # the solves' change, without what θˡⁱ receives after them
    before = ρφ(pre)
    Δhᵈ = -sum(Δzᶜ .* sum(Z .* (after .- before), dims=2))
    Δhᵈ_rounding = eps(eltype(Z)) * sum(Δzᶜ .* sum(abs.(Z .* after) .+ abs.(Z .* before), dims=2))

    Δρe = sum(Δzᶜ .* (ρe .- budget_column(pre.ρe)))
    given_explicitly = Δt * sum(ρ .* Δzᶜ .* budget_column(budget.given))
    Pᵖ = budget_column(budget.Pᵖ)
    Bᵖ = budget_column(budget.Bᵖ)
    converted = Δt * sum(ρ .* Δzᶜ .* (Pᵖ .+ Bᵖ .+ budget_column(budget.stage_surface)))
    dissipated = Δt * sum(ρ .* Δzᶜ .* budget_column(budget.ε))
    shortfall = sum(Δzᶜ .* budget_column(budget.shortfall)) # paid by the internal energy instead of the TKE
    solved = Δt * sum(ρ .* Δzᶜ .* (Pᵖ .+ Bᵖ))
    given_rate = sum(ρ .* Δzᶜ .* budget_column(budget.given))
    stage_state_rate = sum(ρ .* Δzᶜ .* budget_column(budget.stage_surface))
    shear = Δt * sum(ρ .* Δzᶜ .* Pᵖ)
    buoyancy = Δt * sum(ρ .* Δzᶜ .* Bᵖ)

    return (; ΔKE, Δhᵈ, Δhᵈ_rounding, Δρe, given_explicitly, converted, dissipated, shortfall, solved, given_rate,
            stage_state_rate, shear, buoyancy)
end

@testset "TKE energy budget across the implicit solves (rain = $rain, surface fluxes = $surface_fluxes, $path)" for
        rain in (false, true), surface_fluxes in (false, true), path in (:shoc_whole_shear, :shoc)
    model = moist_tke_column(; rain, surface_fluxes, path)
    Δt = 10
    Δtₛ = model.timestepper.α³ * Δt
    for n in 1:15
        time_step!(model, Δt)
        b = stage_energy_budget(model, Δtₛ)
        scale = abs(b.ΔKE) + abs(b.Δhᵈ) + abs(b.dissipated)
        @test -b.ΔKE ≈ b.shear rtol=1e-8 atol=1e-12 * scale
        @test -b.Δhᵈ ≈ b.buoyancy rtol=(rain ? 1e-5 : 1e-7) atol=1e-11 * scale
        @test b.Δρe + b.given_explicitly ≈ b.converted - b.dissipated + b.shortfall rtol=1e-9 atol=1e-11 * scale
    end
end

struct StageRecorder{F}
    callsite :: Oceananigans.UpdateStateCallsite
    record :: F
end

StageRecorder(record) = StageRecorder(Oceananigans.UpdateStateCallsite(), record)
(recorder::StageRecorder)(model) = recorder.record(model)

@testset "TKE energy budget of the whole step ($path)" for path in (:shoc_whole_shear,)
    model = moist_tke_column(; path)
    Δt = 10
    α = (model.timestepper.α¹, model.timestepper.α², model.timestepper.α³)
    w = (α[2] * α[3], α[3], 1)
    ρ = budget_column(model.dynamics.reference_state.density)
    Δzᶜ = diff(znodes(model.grid, Face()))
    KE(ρu, ρv) = sum(Δzᶜ .* (ρu .^ 2 .+ ρv .^ 2) ./ (2ρ))
    combination_deficit(ρu⁰, ρv⁰, ρu, ρv, α) = α * (1 - α) * sum(Δzᶜ .* ((ρu .- ρu⁰) .^ 2 .+ (ρv .- ρv⁰) .^ 2) ./ (2ρ))
    time_step!(model, Δt) # the first step's preparation runs `update_state!` once more
    for n in 1:10
        ρu⁰ = budget_column(model.momentum.ρu); ρv⁰ = budget_column(model.momentum.ρv)
        KE⁰ = KE(ρu⁰, ρv⁰)
        TKE⁰ = sum(Δzᶜ .* budget_column(model.tracers.ρe))
        stages = []
        recorder = StageRecorder(model -> begin
            m = length(stages) + 1
            budget = stage_energy_budget(model, α[m] * Δt; ρe = budget_column(model.tracers.ρe) .* ρ)
            push!(stages, merge(budget, (ρu = budget_column(model.momentum.ρu), ρv = budget_column(model.momentum.ρv))))
        end)
        time_step!(model, Δt; callbacks = [recorder])
        @test length(stages) == 3

        ΔKE = KE(budget_column(model.momentum.ρu), budget_column(model.momentum.ρv)) - KE⁰
        ΔTKE = sum(Δzᶜ .* budget_column(model.tracers.ρe)) - TKE⁰
        D = (0.0, combination_deficit(ρu⁰, ρv⁰, stages[1].ρu, stages[1].ρv, α[2]),
                  combination_deficit(ρu⁰, ρv⁰, stages[2].ρu, stages[2].ρv, α[3]))
        scale = abs(ΔKE) + sum(abs(s.Δhᵈ) + abs(s.dissipated) for s in stages)

        for (m, s) in enumerate(stages)
            sscale = abs(s.ΔKE) + abs(s.Δhᵈ) + abs(s.dissipated)
            @test -s.ΔKE ≈ s.shear rtol=1e-8 atol=1e-12 * sscale
            @test -s.Δhᵈ ≈ s.buoyancy rtol=1e-7 atol=max(1e-11 * sscale, s.Δhᵈ_rounding)
            @test s.Δρe + s.given_explicitly ≈ s.converted - s.dissipated + s.shortfall rtol=1e-9 atol=1e-11 * sscale
        end
        @test D[3] > 0

        shear = sum(w[m] * stages[m].shear for m in 1:3)
        deficit = sum(w[m] * D[m] for m in 1:3)
        # The TKE receives the shear conversions of the solves. The combination of the stages takes the deficit too, which
        # is an error of the time step and no source of TKE
        @test -ΔKE ≈ shear + deficit rtol=1e-8 atol=1e-12 * scale
        received = sum(w[m] * (stages[m].converted - stages[m].dissipated + stages[m].shortfall) for m in 1:3)
        @test ΔTKE ≈ received rtol=1e-8 atol=1e-11 * scale
    end
end

multirate_state_weights(tableau, i) = (w = [tableau.α[i, j] + tableau.γ[i, j] for j in 1:i-1]; vcat(1 - sum(w), w))

function multirate_step_weights(tableau)
    s = length(tableau.d)
    ω = zeros(s)
    ω[s] = 1
    for j in s-1:-1:1
        ω[j] = sum(ω[i] * (tableau.α[i, j] + tableau.γ[i, j]) for i in j+1:s)
    end
    return ω
end

@testset "TKE energy budget of the whole multirate infinitesimal step ($coefficients, $path, $FT, surface fluxes = $surface_fluxes)" for
        coefficients in (:ConvexLinearMIS6, :SSPMIS43), path in (:shoc_whole_shear,), FT in (Float64, Float32), surface_fluxes in (false, true)
    model = moist_tke_column(; path, FT, surface_fluxes, timestepper = :MultirateInfinitesimalStep,
                             timestepper_kwargs = (; coefficients))
    @test model.timestepper isa MultirateInfinitesimalStep
    @test isnothing(model.timestepper.substepper)
    Δt = 10
    tableau = Breeze.TimeSteppers.multirate_infinitesimal_step_tableau(coefficients) # in Float64
    (; β, d) = tableau
    s = length(d)
    ω = multirate_step_weights(tableau)
    @test sum(ω .* d) ≈ 1
    stored = model.closure_fields.subgrid_cloud.stages
    ρ = Float64.(budget_column(model.dynamics.reference_state.density))
    Δzᶜ = diff(znodes(model.grid, Face()))
    KE(ρu, ρv) = sum(Δzᶜ .* (ρu .^ 2 .+ ρv .^ 2) ./ (2ρ))
    column(f) = Float64.(budget_column(f))
    ϵ = eps(FT)
    tight = FT == Float64
    time_step!(model, Δt) # the first step's preparation runs `update_state!` once more
    for n in 1:10
        states = [(ρu = column(model.momentum.ρu), ρv = column(model.momentum.ρv))]
        KE⁰ = KE(states[1].ρu, states[1].ρv)
        TKE⁰ = sum(Δzᶜ .* column(model.tracers.ρe))
        stages = []
        recorder = StageRecorder(model -> begin
            i = length(stages) + 1
            ρe = budget_column(model.tracers.ρe) .* budget_column(model.dynamics.reference_state.density)
            budget = stage_energy_budget(model, d[i] * Δt; ρe)
            exchange = d[i] * Δt * sum(ρ .* Δzᶜ .* column(stored.recombined_exchange))
            push!(stages, merge(budget, (; exchange)))
            push!(states, (ρu = column(model.momentum.ρu), ρv = column(model.momentum.ρv)))
        end)
        time_step!(model, Δt; callbacks = [recorder])
        @test length(stages) == s

        ΔKE = KE(column(model.momentum.ρu), column(model.momentum.ρv)) - KE⁰
        ΔTKE = sum(Δzᶜ .* column(model.tracers.ρe)) - TKE⁰
        D = map(1:s) do i
            w = multirate_state_weights(tableau, i)
            sum(w[p] * w[q] * sum(Δzᶜ .* ((states[p].ρu .- states[q].ρu) .^ 2 .+ (states[p].ρv .- states[q].ρv) .^ 2) ./ (2ρ))
                for p in 1:i for q in p+1:i; init = 0.0)
        end
        scale = abs(ΔKE) + sum(abs(b.Δhᵈ) + abs(b.dissipated) for b in stages)
        roundoff_KE = 8ϵ * KE⁰
        Nz = size(model.grid, 3)
        roundoff_TKE = (7 * (s + 1) + Nz) * ϵ * (TKE⁰ + sum(abs(b.Δρe) + abs(b.solved) + abs(b.exchange) + abs(b.dissipated) +
                                        abs(b.shortfall) for b in stages))

        for (i, b) in enumerate(stages)
            sscale = abs(b.ΔKE) + abs(b.Δhᵈ) + abs(b.dissipated)
            @test -b.ΔKE ≈ b.shear rtol=1e-8 atol=(tight ? 1e-12 * sscale : roundoff_KE)
            tight && @test -b.Δhᵈ ≈ b.buoyancy rtol=1e-7 atol=max(1e-11 * sscale, b.Δhᵈ_rounding)
            @test b.Δρe ≈ b.solved + b.exchange - b.dissipated + b.shortfall rtol=1e-9 atol=(tight ? 1e-11 * sscale : roundoff_TKE)
            recombined = Δt * sum(β[i, j] * (stages[j].stage_state_rate - stages[j].given_rate) for j in 1:i)
            @test b.exchange ≈ recombined rtol=(tight ? 1e-10 : 1e-4) atol=(tight ? 1e-13 * scale : roundoff_TKE)
        end

        received = sum(ω[i] * (stages[i].Δρe + Δt * sum(β[i, j] * stages[j].given_rate for j in 1:i)) for i in 1:s)
        @test ΔTKE ≈ received rtol=1e-8 atol=(tight ? 1e-11 * scale : roundoff_TKE)
        accounted = sum(ω[i] * (stages[i].solved + Δt * sum(β[i, j] * stages[j].stage_state_rate for j in 1:i) -
                                stages[i].dissipated + stages[i].shortfall) for i in 1:s)
        @test ΔTKE ≈ accounted rtol=1e-8 atol=(tight ? 1e-11 * scale : roundoff_TKE)

        if !surface_fluxes
            @test -ΔKE ≈ sum(ω[i] * (stages[i].shear + D[i]) for i in 1:s) rtol=1e-8 atol=(tight ? 1e-12 * scale : roundoff_KE)
            coefficients === :SSPMIS43 && @test D[2] < 0
        end
    end
end

@testset "SimplifiedHigherOrderClosure: the shear production not given to the TKE heats the air" begin
    shoc = moist_tke_column(; path = :shoc, surface_fluxes = true)
    whole = moist_tke_column(; path = :shoc, surface_fluxes = true,
                             closure_keywords = (; stability_functions = ColumnStabilityDamping(; ℂᴾ = 1)))
    for model in (shoc, whole)
        Oceananigans.TimeSteppers.update_state!(model)
        map(G -> fill!(parent(G), 0), model.timestepper.Gⁿ)
        Breeze.AtmosphereModels.compute_closure_tendencies!(model.timestepper.Gⁿ, model.closure_fields, model.closure, model)
    end
    cloud = shoc.closure_fields.subgrid_cloud.cloud
    ρ = budget_column(shoc.dynamics.reference_state.density)
    P = budget_column(cloud.P)
    ĉᵖΠ = budget_column(cloud.ĉᵖΠ)
    Gᵉ(model) = budget_column(model.timestepper.Gⁿ.ρe)
    Gᶿ(model) = budget_column(model.timestepper.Gⁿ.ρθ)
    @test budget_column(shoc.tracers.ρe) == budget_column(whole.tracers.ρe)
    @test maximum(abs, P) > 0
    scale = maximum(abs, ρ .* P)
    # The TKE is solved first, so the stage tendency carries the whole shear production
    @test Gᵉ(whole) .- Gᵉ(shoc) ≈ 0.9 .* ρ .* P rtol=1e-10 atol=1e-12 * scale
    @test ĉᵖΠ .* (Gᶿ(shoc) .- Gᶿ(whole)) ≈ 0.9 .* ρ .* P rtol=1e-10 atol=1e-12 * scale
end

#####
##### The compressible split-explicit steppers: the TKE solved first, with the closure's hooks around the solves
#####

# The moist column of `moist_tke_column` on a 3-D grid with compressible dynamics, horizontally uniform, over the
# discrete reference state (neutral, θ = 300 K), with a sheared wind, a moist layer and a TKE
function compressible_moist_tke_column(; timestepper, path = :shoc_whole_shear, Nz = 24, H = 2400, FT = Float64,
                                       closure = TKEBasedTurbulenceClosure(FT; minimum_tke = 4e-4, closure_paths[path]...))
    grid = RectilinearGrid(CPU(), FT; size = (2, 2, Nz), x = (0, 200), y = (0, 200), z = (0, H),
                           topology = (Periodic, Periodic, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); base_pressure = 1e5, standard_pressure = 1e5,
                                    reference_potential_temperature = 300)
    microphysics = PredictedParticlePropertiesMicrophysics(FT; negative_moisture_correction = nothing,
                                                           precipitation_boundary_condition = ImpenetrableBoundaryCondition())
    model = budgeted(() -> AtmosphereModel(grid; dynamics, microphysics, closure, timestepper))
    reference = model.dynamics.reference_state
    Rᵈ = Breeze.dry_air_gas_constant(model.thermodynamic_constants)
    parent(model.dynamics.dry_density) .= parent(reference.density)
    ρθ = Breeze.AtmosphereModels.thermodynamic_density(model.formulation)
    parent(ρθ) .= parent(reference.pressure) ./ (Rᵈ .* parent(reference.exner_function))
    ρ = interior(model.dynamics.dry_density)
    z = reshape(collect(znodes(grid, Center())), 1, 1, :)
    interior(model.moisture_density) .= ρ .* ifelse.(500 .< z .< 1100, FT(0.012), FT(0.006))
    interior(model.momentum.ρu) .= ρ .* (-8.75 .+ 1.8e-3 .* max.(z .- 700, 0))
    interior(Oceananigans.prognostic_fields(model).ρe) .= ρ .* 0.6 .* exp.(-z ./ 500)
    Oceananigans.BoundaryConditions.fill_halo_regions!(Oceananigans.prognostic_fields(model))
    Oceananigans.TimeSteppers.update_state!(model)
    return model
end

# The stages of a step as a multirate infinitesimal step: its tableau, or that of Wicker–Skamarock RK3 (every stage
# from Uⁿ, with the tendency of the stage before it)
step_tableau(ts::MultirateInfinitesimalStep) = ts.tableau
step_tableau(ts::AcousticRungeKutta3) = (; d = [ts.β₁, ts.β₂, ts.β₃], β = [ts.β₁ 0 0; 0 ts.β₂ 0; 0 0 ts.β₃])

@testset "TKE energy budget per stage of the compressible $timestepper (TKE solved first)" for
        timestepper in (:MultirateInfinitesimalStep, :AcousticRungeKutta3)
    model = compressible_moist_tke_column(; timestepper)
    Δt = 2
    (; d, β) = step_tableau(model.timestepper)
    s = length(d)
    # The stages of `AcousticRungeKutta3` read nothing of each other
    stored = model.closure_fields.subgrid_cloud.stages
    earlier_stages = model.timestepper isa MultirateInfinitesimalStep ? s - 1 : 0
    @test length(stored.exchange) == earlier_stages
    Δzᶜ = diff(znodes(model.grid, Face()))
    density() = budget_column(Breeze.AtmosphereModels.total_density(model.dynamics))
    time_step!(model, Δt) # the first step's preparation runs `update_state!` once more
    for n in 1:2
        ρ = density()   # the density of the solves of the first stage
        stages = []
        recorder = StageRecorder(model -> begin
            i = length(stages) + 1
            # At the callsite the scalars are specific (as in the single-column multirate test): ρe = e ρ
            b = stage_energy_budget(model, d[i] * Δt; ρe = budget_column(model.tracers.ρe) .* density(), ρ)
            exchange = d[i] * Δt * sum(ρ .* Δzᶜ .* budget_column(stored.recombined_exchange))
            push!(stages, merge(b, (; exchange)))
            ρ = density()
        end)
        time_step!(model, Δt; callbacks = [recorder])
        @test length(stages) == s
        cloud = model.closure_fields.subgrid_cloud.cloud
        @test all(==(d[s] * Δt), Array(interior(cloud.stage_time_step)))   # the hooks ran, with the stage's interval
        fields = Oceananigans.prognostic_fields(model)
        @test all(name -> all(isfinite, interior(fields[name])), keys(fields))
        # Vapor and cloud liquid take the closure's diffusivity in the scalars' solves, which run in 3-D too
        diffusivities = model.closure_fields.tupled_tracer_diffusivities
        @test diffusivities.ρqᵛ === model.closure_fields.Kᶜ && maximum(interior(model.closure_fields.Kᶜ)) > 0
        for (i, b) in enumerate(stages)
            sscale = abs(b.Δρe) + abs(b.solved) + abs(b.dissipated) + abs(b.exchange)
            @test b.Δρe ≈ b.solved + b.exchange - b.dissipated + b.shortfall rtol=1e-9 atol=1e-11 * sscale
            recombined = Δt * sum(β[i, j] * (stages[j].stage_state_rate - stages[j].given_rate) for j in 1:i)
            @test b.exchange ≈ recombined rtol=1e-8 atol=1e-13 * sscale
        end
    end
end

# Horizontal eddies without vertical shear in a closed box give the closure nothing, however fast they change: the TKE
# only dissipates, into the internal energy. What a time stepper takes from the kinetic energy of the eddies grows with
# the time step, and must not reach the TKE of any closure with a subgrid distribution
@testset "Resolved motion is no source of TKE ($timestepper, $path, Δt = $Δt)" for
        timestepper in (:SSPRungeKutta3, :MultirateInfinitesimalStep), path in (:shoc, :rational), Δt in (2, 8)

    L = 8e3
    grid = RectilinearGrid(default_arch, Float64; size = (8, 8, 8), halo = (5, 5, 5), x = (0, L), y = (0, L), z = (0, 800),
                           topology = (Periodic, Periodic, Bounded))
    dynamics = timestepper === :SSPRungeKutta3 ? AnelasticDynamics(ReferenceState(grid; potential_temperature = 300)) :
               CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300)
    closure = TKEBasedTurbulenceClosure(Float64; closure_paths[path]...)
    model = AtmosphereModel(grid; dynamics, timestepper, closure, coriolis = FPlane(f = 1e-2))
    density = timestepper === :SSPRungeKutta3 ? NamedTuple() : (; ρ = model.dynamics.reference_state.density)
    k = 2π / L
    set!(model; density..., θ = 300, ρe = 0.1, u = (x, y, z) -> 10 + 5 * sin(k * y), v = (x, y, z) -> 5 * sin(k * x))

    total(ρφ) = sum(Array(interior(ρφ)))
    ρθ = model.formulation.potential_temperature_density
    ĉᵖΠ = Array(interior(model.closure_fields.subgrid_cloud.cloud.ĉᵖΠ))
    internal_energy() = sum(ĉᵖΠ .* Array(interior(ρθ)))
    E₀ = internal_energy()
    K₀ = total(model.tracers.ρe)
    foreach(_ -> time_step!(model, Δt), 1:(80 ÷ Δt))

    dissipated = K₀ - total(model.tracers.ρe)
    @test dissipated > 0
    @test internal_energy() - E₀ ≈ dissipated rtol = 1e-2
end

@testset "Closure fields built without a number of stages store none" begin
    grid = RectilinearGrid(default_arch; size=4, z=(0, 400), topology=(Flat, Flat, Bounded))
    fields = Oceananigans.TurbulenceClosures.build_closure_fields(grid, Clock(grid), (:ρqᵛ, :ρe), (;),
                                                                  SimplifiedHigherOrderClosure())
    @test isnothing(fields.subgrid_cloud.stages)
    @test_throws ArgumentError Breeze.TurbulenceClosures.stored_stages(fields)
end

#####
##### The dissipation heats the air on the vertically implicit path
#####

# A dry-enough column without surface fluxes stays unsaturated: its diffusive fluxes conserve ∫ρθ, so the only
# changes of ∫ρθ in a stage are the dissipative heating Δt ρ ε / ĉᵖΠ of the stage and the energy the TKE did
# not pay. A stage starts from the states of the earlier stages with the weights of its recombination.
stage_state_weights(ts::MultirateInfinitesimalStep, i) = multirate_state_weights(ts.tableau, i)
stage_state_weights(ts, i) = (α = (ts.α¹, ts.α², ts.α³)[i]; i == 1 ? [1.0] : vcat(1 - α, zeros(i - 2), α))
stage_interval(ts::MultirateInfinitesimalStep, i) = ts.tableau.d[i]
stage_interval(ts, i) = (ts.α¹, ts.α², ts.α³)[i]

@testset "TKE dissipation heats the air ($timestepper)" for timestepper in (:SSPRungeKutta3, :MultirateInfinitesimalStep)
    model = moist_tke_column(; path = :shoc_whole_shear, timestepper)
    set!(model; qᵗ = 1e-3)
    Δt = 10
    ρ = budget_column(model.dynamics.reference_state.density)
    Δzᶜ = diff(znodes(model.grid, Face()))
    ρθ_integral() = sum(Δzᶜ .* budget_column(model.formulation.potential_temperature_density))
    time_step!(model, Δt) # the first step's preparation runs `update_state!` once more
    for n in 1:3
        integrals = [ρθ_integral()]
        heatings = Float64[]
        recorder = StageRecorder(model -> begin
            i = length(heatings) + 1
            cloud = model.closure_fields.subgrid_cloud.cloud
            ε = budget_column(model.closure_fields.subgrid_cloud.budget.ε)
            dissipative = stage_interval(model.timestepper, i) * Δt * sum(ρ .* Δzᶜ .* ε ./ budget_column(cloud.ĉᵖΠ))
            push!(heatings, dissipative + sum(Δzᶜ .* budget_column(cloud.after_solves_heating)))
            push!(integrals, ρθ_integral())
        end)
        time_step!(model, Δt; callbacks = [recorder])
        @test all(==(0), budget_column(model.microphysical_fields.ρqᶜˡ))
        for i in eachindex(heatings)
            w = stage_state_weights(model.timestepper, i)
            @test heatings[i] > 1e-10 * integrals[1] # far above the tolerance below
            @test integrals[i+1] - sum(w .* integrals[1:i]) ≈ heatings[i] atol=1e-12 * integrals[1]
        end
    end
end

#####
##### A mixed-phase column: cloud liquid and ice of the saturation adjustment under SHOC's distribution
#####

@testset "SHOC with mixed-phase saturation adjustment" begin
    FT = Float64
    grid = RectilinearGrid(CPU(), FT; size = 32, z = (0, 1600), topology = (Flat, Flat, Bounded))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants; base_pressure = 70000, potential_temperature = 277)
    equilibrium = MixedPhaseEquilibrium(FT)
    closure = TKEBasedTurbulenceClosure(FT; minimum_tke = 4e-4, closure_paths.shoc...)
    model = budgeted() do
        AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state), thermodynamic_constants = constants,
                        microphysics = SaturationAdjustment(FT; equilibrium), closure)
    end
    set!(model; θ = z -> 277 + 1e-3 * z, qᵗ = z -> 400 < z < 1000 ? 1.5e-3 : 3e-4,
                u = z -> 2e-3 * z, ρe = z -> 0.6 * exp(-z / 500))

    Δzᶜ = diff(znodes(grid, Face()))
    total_water() = sum(Δzᶜ .* budget_column(model.moisture_density))
    μ = model.microphysical_fields
    ρ = budget_column(reference_state.density)
    W₀ = total_water()

    for n in 1:5
        time_step!(model, 10)
        Oceananigans.TimeSteppers.update_state!(model)
        qˡ = budget_column(μ.qˡ); qⁱ = budget_column(μ.qⁱ)
        T = budget_column(model.temperature)
        cloudy = findall(qˡ .+ qⁱ .> 1e-6)
        @test !isempty(cloudy)
        λ = [Breeze.Thermodynamics.equilibrated_surface(equilibrium, T[k]).liquid_fraction for k in cloudy]
        @test all(0 .< λ .< 1)
        @test qˡ[cloudy] ./ (qˡ[cloudy] .+ qⁱ[cloudy]) ≈ λ rtol=1e-3
        @test maximum(budget_column(model.closure_fields.subgrid_cloud.cloud.aᶜ)) > 0

        # The TKE receives what the closure's fluxes of this mixed-phase state take from the mean state
        c = closure_energy_conversions(model; water_densities = (ρ .* budget_column(μ.qᵛ), ρ .* qˡ, ρ .* qⁱ))
        scale = c.mean_kinetic_energy_loss + abs(c.buoyancy_conversion) + c.dissipation
        @test c.shear_production ≈ c.mean_kinetic_energy_loss rtol=1e-12
        @test c.buoyancy_production ≈ c.buoyancy_conversion rtol=1e-6 atol=1e-7 * scale
        @test c.stored_β ≈ c.β rtol=1e-6
        @test abs(c.latent_conversion) > 0
        @test c.latent_production ≈ c.latent_conversion rtol=1e-12 atol=1e-14 * scale
    end
    @test total_water() ≈ W₀ rtol=1e-12
end
