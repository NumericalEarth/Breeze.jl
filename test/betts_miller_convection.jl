include(joinpath(@__DIR__, "setup.jl"))

#####
##### The simplified Betts-Miller convection of TKEBasedTurbulenceClosure: a single-column radiative-convective
##### equilibrium that convects stably, and the budgets of the convective adjustment, closed to round-off
#####

using Breeze
using Breeze.TurbulenceClosures: betts_miller_convection!, convection_state, convective_environment, lifted_parcel,
                                  liquid_saturation_specific_humidity
using Breeze.Thermodynamics: liquid_latent_heat, absolute_zero_latent_heat, condensate_latent_energy, total_specific_moisture

using Oceananigans
using Oceananigans.Grids: znodes
using Oceananigans.Units: day, hour
using Test

function rce_column(; Nz = 40, H = 20000, convection = BettsMillerConvection())
    grid = RectilinearGrid(CPU(); size=Nz, z=(0, H), topology=(Flat, Flat, Bounded))
    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants; base_pressure=101500, potential_temperature=300)
    microphysics = SaturationAdjustment(; equilibrium = MixedPhaseEquilibrium())
    closure = TKEBasedTurbulenceClosure(; convection)
    cooling(z, t) = z < 12000 ? -1.5 / day : 0.0 # radiative cooling, K s⁻¹
    E = 4e-5   # surface evaporation, kg m⁻² s⁻¹
    boundary_conditions = (ρE = FieldBoundaryConditions(bottom = FluxBoundaryCondition(15.0)),
                           ρqᵗ = FieldBoundaryConditions(bottom = FluxBoundaryCondition(E)))
    model = AtmosphereModel(grid; dynamics=AnelasticDynamics(reference_state), thermodynamic_constants=constants,
                            microphysics, closure, boundary_conditions, forcing = (; E = TemperatureForcing(cooling)))
    # A conditionally unstable tropical sounding: 1 K colder than the pseudoadiabat of the surface air up to the
    # tropopause, with 85% relative humidity
    z = znodes(grid, Center())
    p = Array(interior(reference_state.pressure))[1, 1, :]
    T₁, q₁ = 299.0, 0.017
    ℒ = liquid_latent_heat(T₁, constants)
    h = constants.dry_air.heat_capacity * T₁ + constants.gravitational_acceleration * z[1] + ℒ * q₁
    T = zeros(Nz); qᵗ = zeros(Nz)
    T[1], qᵗ[1] = T₁, q₁
    qᵖ = q₁
    for k in 2:Nz
        Tᵖ, qᵖ = lifted_parcel(h, qᵖ, z[k], p[k], ℒ, constants)
        T[k] = max(Tᵖ - 1, 195.0)
        qᵗ[k] = max(0.85 * liquid_saturation_specific_humidity(T[k], p[k], constants), 1e-6)
    end
    level(zᵢ) = clamp(round(Int, (zᵢ - z[1]) / (z[2] - z[1])) + 1, 1, Nz)
    set!(model; T = zᵢ -> T[level(zᵢ)], qᵗ = zᵢ -> qᵗ[level(zᵢ)], ρe = 1e-3)
    return model, E
end

# The column water ∑ ρ qᵗ Δz and moist enthalpy ∑ ρ (H + ℒˡ₀ qᵗ) Δz, H = cᵖᵐ T - ℒˡ₀ qˡ - ℒⁱ₀ qⁱ = ĉᵖ Π θˡⁱ, of the
# model's own prognostics
function column_budgets(model)
    state, _ = convection_state(model)
    constants = model.thermodynamic_constants
    ℒˡ₀ = absolute_zero_latent_heat(constants, constants.liquid)
    W = 0.0
    M = 0.0
    for k in 1:size(model.grid, 3)
        e = convective_environment(1, 1, k, model.grid, state)
        qᵗ = total_specific_moisture(e.q)
        W += e.m * qᵗ
        M += e.m * (e.cᵖᵐ * e.T - condensate_latent_energy(e.q, constants) + ℒˡ₀ * qᵗ)
    end
    return W, M
end

@testset "BettsMillerConvection" begin
    @testset "Construction" begin
        @test TKEBasedTurbulenceClosure().convection === nothing
        @test SimplifiedHigherOrderClosure().convection === nothing
        closure = TKEBasedTurbulenceClosure(; convection = BettsMillerConvection(time_scale = 3600))
        @test closure.convection isa BettsMillerConvection
        @test closure.convection.time_scale == 3600
        @test with_parameters(closure; ℂˢ = 0.7).convection === closure.convection
        @test_throws ArgumentError TKEBasedTurbulenceClosure(; mass_flux = 1)
        @test_throws ArgumentError BettsMillerConvection(precipitation_efficiency = 1.5)
        @test_throws ArgumentError BettsMillerConvection(time_scale = 0)
    end

    @testset "Single-column radiative-convective equilibrium" begin
        model, E = rce_column()
        W₀, _ = column_budgets(model)
        precipitation = model.closure_fields.convection.accumulated_precipitation
        Δt = 300.0
        convected = false
        for n in 1:(10day ÷ Δt)
            time_step!(model, Δt)
            convected |= model.closure_fields.convection.top_level[1, 1, 1] > 0
        end
        θ = interior(model.formulation.potential_temperature)
        qᵗ = interior(model.moisture_density)
        @test all(isfinite, θ)
        @test all(isfinite, qᵗ)
        @test all(qᵗ .>= 0)
        @test 250 < minimum(θ) && maximum(θ) < 600
        @test convected
        P = precipitation[1, 1, 1]
        @test P > 0
        # Water: the column gains the surface evaporation and loses the convective precipitation, to round-off
        # (saturation adjustment does not precipitate and the diffusion of the closure conserves the column)
        W, _ = column_budgets(model)
        t = model.clock.time
        residual = W - W₀ - E * t + P
        @info "RCE water budget" W₀ W P E * t residual relative = residual / (E * t)
        @test abs(residual) < 1e-10 * W₀

        # The moist enthalpy and the water of single convective adjustments of the equilibrated column, with
        # all the precipitation raining out and with half of it detrained at the top
        equilibrated = map(f -> copy(parent(f)), Oceananigans.prognostic_fields(model))
        for ε in (1.0, 0.5)
            foreach((f, f₀) -> parent(f) .= f₀, Oceananigans.prognostic_fields(model), equilibrated)
            Oceananigans.TimeSteppers.update_state!(model)
            fields = model.closure_fields.convection
            convection = BettsMillerConvection(precipitation_efficiency = ε)
            W₁, M₁ = column_budgets(model)
            P₁ = fields.accumulated_precipitation[1, 1, 1]
            betts_miller_convection!(fields, convection, model, Δt)
            # Saturation adjustment diagnoses the vapor and condensate the budgets read from the new state
            Oceananigans.TimeSteppers.update_state!(model)
            W₂, M₂ = column_budgets(model)
            ΔP = fields.accumulated_precipitation[1, 1, 1] - P₁
            @info "Convective adjustment budgets" ε ΔP W₂ - W₁ + ΔP (M₂ - M₁) / M₁
            @test ΔP > 0
            @test abs(W₂ - W₁ + ΔP) < 1e-12 * W₁
            @test abs(M₂ - M₁) < 1e-12 * M₁
        end
    end
end
