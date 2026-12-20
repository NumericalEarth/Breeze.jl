include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using GPUArraysCore: @allowscalar
using Oceananigans
using Test

using Breeze.Thermodynamics:
    MoistureMassFractions,
    LiquidIcePotentialTemperatureState,
    LiquidIceDensityState,
    StaticEnergyState,
    exner_function,
    density,
    with_moisture,
    with_temperature,
    saturation_specific_humidity,
    mixture_heat_capacity,
    PlanarMixedPhaseSurface

using Breeze.MoistAirBuoyancies: compute_boussinesq_adjustment_temperature
using Breeze.Microphysics: compute_temperature, adjust_thermodynamic_state

using Breeze: adjustment_saturation_specific_humidity

solver_tol(::Type{Float64}) = 1e-6
solver_tol(::Type{Float32}) = 1e-3
test_tol(FT::Type{Float64}) = 10 * sqrt(solver_tol(FT))
test_tol(FT::Type{Float32}) = sqrt(solver_tol(FT))

test_thermodynamics = (:StaticEnergy, :LiquidIcePotentialTemperature)

using Breeze.Thermodynamics: saturation_vapor_pressure, saturation_vapor_pressure_log_slope,
                             saturation_vapor_pressure_liquid_fraction_log_slope, PlanarLiquidSurface, PlanarIceSurface

# The saturation vapor pressure may be the Clausius-Clapeyron formula, Tetens' formula or the Flatau polynomial: the
# adjustment must converge to the saturation of the formulation of its constants, and the slope the microphysics
# linearizes with must be the derivative of that formulation.
saturation_formulations(FT) = (ThermodynamicConstants(FT),
                               ThermodynamicConstants(FT; saturation_vapor_pressure = Breeze.Thermodynamics.TetensFormula(FT)),
                               ThermodynamicConstants(FT; saturation_vapor_pressure = Breeze.Thermodynamics.FlatauPolynomial(FT)))

@testset "Saturation adjustment converges to the saturation of each formulation [$FT]" for FT in test_float_types()
    pˢᵗ = FT(1e5)
    rtol = FT === Float32 ? FT(3e-4) : FT(1e-5)
    cases = ((WarmPhaseEquilibrium(), 300, 1, 0.03),
             (WarmPhaseEquilibrium(), 285, 1.1, 0.012),
             (MixedPhaseEquilibrium(FT), 290, 0.8, 0.006),
             (MixedPhaseEquilibrium(FT), 262, 0.8, 0.004))
    saturations = map(saturation_formulations(FT)) do constants
        map(cases) do (equilibrium, θ, ρ, qᵗ)
            adjustment = SaturationAdjustment(FT; equilibrium, solver = SecantSolver(FT))
            𝒰₀ = LiquidIceDensityState(FT(θ), MoistureMassFractions(FT(qᵗ)), pˢᵗ, FT(ρ), Breeze.NewtonSolver(FT), VaporEquivalentExponent())
            𝒰₁ = adjust_thermodynamic_state(𝒰₀, adjustment, constants)
            T = Breeze.Thermodynamics.temperature(𝒰₁, constants)
            q = 𝒰₁.moisture_mass_fractions
            qᵛ⁺ = saturation_specific_humidity(T, FT(ρ), constants, equilibrium)
            @test q.vapor + q.liquid + q.ice ≈ FT(qᵗ) rtol=5eps(FT)
            @test q.liquid + q.ice > 0
            @test q.vapor ≈ qᵛ⁺ rtol=rtol
            qᵛ⁺
        end
    end
    # The formulations differ, so each adjustment has its own saturation
    @test all(saturations[2] .!= saturations[1]) && all(saturations[3] .!= saturations[1])
end

@testset "The slope of the saturation vapor pressure is the derivative of each formulation [$FT]" for FT in test_float_types()
    rtol = FT === Float32 ? 2e-3 : 1e-7
    for constants in saturation_formulations(FT), T in (255, 273, 290),
        surface in (PlanarLiquidSurface(), PlanarIceSurface(), PlanarMixedPhaseSurface(FT(0.3)))
        ln_pᵛ⁺(T) = log(Float64(saturation_vapor_pressure(FT(T), constants, surface)))
        ΔT = FT === Float32 ? 0.5 : 1e-3
        centered = (ln_pᵛ⁺(T + ΔT) - ln_pᵛ⁺(T - ΔT)) / 2ΔT
        slope = @inferred saturation_vapor_pressure_log_slope(FT(T), constants, surface)
        @test slope isa FT
        @test slope ≈ centered rtol=rtol
    end
    # ∂ ln pᵛ⁺ / ∂λ of a mixed-phase surface
    for constants in saturation_formulations(FT), T in (255, 268)
        ln_pᵛ⁺(λ) = log(Float64(saturation_vapor_pressure(FT(T), constants, PlanarMixedPhaseSurface(FT(λ)))))
        Δλ = FT === Float32 ? 0.05 : 1e-5
        centered = (ln_pᵛ⁺(0.3 + Δλ) - ln_pᵛ⁺(0.3 - Δλ)) / 2Δλ
        @test saturation_vapor_pressure_liquid_fraction_log_slope(FT(T), constants, PlanarMixedPhaseSurface(FT(0.3))) ≈ centered rtol=10rtol
    end
end

@testset "Density-based saturation uses the selected temperature inversion [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    pˢᵗ = FT(1e5)
    rtol = FT === Float32 ? FT(3e-4) : FT(1e-5)
    solvers = temperature_solver_variants(FT)
    cases = ((WarmPhaseEquilibrium(), 300, 1, 0.03),
             (WarmPhaseEquilibrium(), 300, 0.23, 0.039),
             (MixedPhaseEquilibrium(FT), 290, 0.8, 0.006),
             (MixedPhaseEquilibrium(FT), 250, 0.8, 0.003),
             (WarmPhaseEquilibrium(), 320, 1, 0.001))

    # The cold, liquid-rich case is the hardest: with a converged inversion the θ residual reaches
    # equilibrium in six secant steps, where a temperature residual leaves it 0.6% undersaturated;
    # the non-iterated inversion needs eight.
    for κ̂ in (VaporEquivalentExponent(), DryExponent()), solver in solvers,
        adjustment_solver in (SecantSolver(FT), FixedIterations(8)),
        (equilibrium, θ, ρ, qᵗ) in cases
        adjustment = SaturationAdjustment(FT; equilibrium, solver=adjustment_solver)
        𝒰₀ = LiquidIceDensityState(FT(θ), MoistureMassFractions(FT(qᵗ)), pˢᵗ, FT(ρ), solver, κ̂)
        𝒰₁ = @inferred adjust_thermodynamic_state(𝒰₀, adjustment, constants)
        T = Breeze.Thermodynamics.temperature(𝒰₁, constants)
        q = 𝒰₁.moisture_mass_fractions
        qᵛ⁺ = saturation_specific_humidity(T, FT(ρ), constants, equilibrium)

        @test 𝒰₁.potential_temperature == 𝒰₀.potential_temperature
        @test 𝒰₁.density == 𝒰₀.density
        @test q.vapor + q.liquid + q.ice ≈ FT(qᵗ) rtol=5eps(FT)
        @test q.vapor ≈ min(FT(qᵗ), qᵛ⁺) rtol=rtol
        if qᵗ > 0.001
            @test q.liquid + q.ice > 0
        else
            @test q.liquid + q.ice == 0
        end
    end
end

# Self-consistency holds for any inversion, so also bound the distance to the converged
# equilibrium. Stopped inversions overshoot the root at second order and leave slightly less
# condensate, about 1% for 5 g/kg; the former isobaric shift L left 20-45% more.
@testset "Density-based saturation with stopped inversions stays near the converged equilibrium [$FT]" for FT in test_float_types()
    constants = ThermodynamicConstants(FT)
    pˢᵗ = FT(1e5)
    θtol = FT === Float32 ? FT(3e-5) : FT(1e-6)
    δT = FT === Float32 ? FT(3e-3) : FT(1e-3)
    δq = FT(1e-5)
    solvers = (nothing, FixedIterations(0), FixedIterations(1), NewtonSolver(FT; maxiter=1))
    cases = ((WarmPhaseEquilibrium(), 300, 1, 0.03),
             (WarmPhaseEquilibrium(), 300, 1.1, 0.025),
             (WarmPhaseEquilibrium(), 290, 0.8, 0.012),
             (MixedPhaseEquilibrium(FT), 290, 0.8, 0.006),
             (MixedPhaseEquilibrium(FT), 250, 0.8, 0.003))

    for κ̂ in (VaporEquivalentExponent(), DryExponent()), (equilibrium, θ, ρ, qᵗ) in cases
        adjustment = SaturationAdjustment(FT; equilibrium)
        state(solver) = LiquidIceDensityState(FT(θ), MoistureMassFractions(FT(qᵗ)), pˢᵗ, FT(ρ), solver, κ̂)
        condensate(𝒰) = 𝒰.moisture_mass_fractions.liquid + 𝒰.moisture_mass_fractions.ice

        # The converged equilibrium satisfies the definition of θˡⁱ at its temperature.
        𝒰★ = adjust_thermodynamic_state(state(NewtonSolver(FT)), adjustment, constants)
        T★ = Breeze.Thermodynamics.temperature(𝒰★, constants)
        @test with_temperature(𝒰★, T★, constants).potential_temperature ≈ FT(θ) rtol=θtol
        @test condensate(𝒰★) > 0

        for solver in solvers
            𝒰 = adjust_thermodynamic_state(state(solver), adjustment, constants)
            T = Breeze.Thermodynamics.temperature(𝒰, constants)
            @test -δT < T - T★ < FT(0.3)
            @test FT(0.98) * condensate(𝒰★) - δq < condensate(𝒰) < condensate(𝒰★) + δq
        end
    end
end

@testset "Warm-phase saturation adjustment [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(1, 1, 1), x=(0, 1), y=(0, 1), z=(0, 1))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=288)

    atol = test_tol(FT)
    microphysics = SaturationAdjustment(FT; solver=SecantSolver(FT; abstol=solver_tol(FT)), equilibrium=WarmPhaseEquilibrium())

    pᵣ = @allowscalar first(reference_state.pressure)
    g = constants.gravitational_acceleration
    z = zero(FT)

    # Test 1: absolute zero
    q₀ = MoistureMassFractions{FT} |> zero
    𝒰₀ = StaticEnergyState(zero(FT), q₀, z, pᵣ)
    @test compute_temperature(𝒰₀, microphysics, constants) == 0

    # Test 2: unsaturated conditions
    T₁ = FT(300)
    ρ₁ = density(T₁, pᵣ, q₀, constants)
    qᵛ⁺ = saturation_specific_humidity(T₁, ρ₁, constants, constants.liquid)
    qᵗ = qᵛ⁺ / 2

    q₁ = MoistureMassFractions(qᵗ)
    cᵖᵐ = mixture_heat_capacity(q₁, constants)
    s₁ = cᵖᵐ * T₁ + g * z
    𝒰₁ = StaticEnergyState(s₁, q₁, z, pᵣ)

    @test compute_temperature(𝒰₁, microphysics, constants) ≈ T₁ atol=atol
    @test compute_temperature(𝒰₁, nothing, constants) ≈ T₁ atol=atol

    @testset "AtmosphereModel with $formulation thermodynamics [$FT]" for formulation in test_thermodynamics
        dynamics = AnelasticDynamics(reference_state)
        model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics, formulation, microphysics)
        ρᵣ = @allowscalar first(reference_state.density)

        # Reduced parameter sweep: 3×3 = 9 per formulation (was 5×7 = 35)
        for T₂ in 280:20:320, qᵗ₂ in 1e-2:2e-2:5e-2
            @testset let T₂=T₂, qᵗ₂=qᵗ₂
                T₂ = convert(FT, T₂)
                qᵗ₂ = convert(FT, qᵗ₂)
                qᵛ⁺₂ = adjustment_saturation_specific_humidity(T₂, pᵣ, qᵗ₂, constants, microphysics.equilibrium)
                @test qᵛ⁺₂ isa FT

                if qᵗ₂ > qᵛ⁺₂ # saturated conditions
                    qˡ₂ = qᵗ₂ - qᵛ⁺₂
                    q₂ = MoistureMassFractions(qᵛ⁺₂, qˡ₂)
                    cᵖᵐ = mixture_heat_capacity(q₂, constants)
                    ℒˡ₀ = Breeze.Thermodynamics.absolute_zero_latent_heat(constants, constants.liquid)
                    s₂ = cᵖᵐ * T₂ + g * z - ℒˡ₀ * qˡ₂

                    𝒰₂ = StaticEnergyState(s₂, q₂, z, pᵣ)
                    T★ = compute_temperature(𝒰₂, microphysics, constants)
                    @test T★ ≈ T₂ atol=atol

                    set!(model, ρs = ρᵣ * s₂, qᵗ = qᵗ₂)
                    T★ = @allowscalar first(model.temperature)
                    qᵛ = @allowscalar first(model.microphysical_fields.qᵛ)
                    qˡ = @allowscalar first(model.microphysical_fields.qˡ)

                    @test T★ ≈ T₂ atol=atol
                    @test qᵛ ≈ qᵛ⁺₂ atol=atol
                    @test qˡ ≈ qˡ₂ atol=atol
                end
            end
        end
    end
end

function test_liquid_fraction(T, Tᶠ, Tʰ)
    T′ = clamp(T, Tʰ, Tᶠ)
    return (T′ - Tʰ) / (Tᶠ - Tʰ)
end

@testset "Mixed-phase saturation adjustment (AtmosphereModel) [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(1, 1, 1), x=(0, 1), y=(0, 1), z=(0, 1))

    constants = ThermodynamicConstants(FT)
    ℒˡ₀ = Breeze.Thermodynamics.absolute_zero_latent_heat(constants, constants.liquid)
    ℒⁱ₀ = Breeze.Thermodynamics.absolute_zero_latent_heat(constants, constants.ice)
    g = constants.gravitational_acceleration
    z = zero(FT)

    reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=288)
    pᵣ = @allowscalar first(reference_state.pressure)
    ρᵣ = @allowscalar first(reference_state.density)

    atol = test_tol(FT)
    Tʰ = FT(233.15)
    Tᶠ = FT(273.15)

    equilibrium = MixedPhaseEquilibrium(FT; freezing_temperature=Tᶠ, homogeneous_ice_nucleation_temperature=Tʰ)
    microphysics = SaturationAdjustment(FT; solver=SecantSolver(FT; abstol=solver_tol(FT)), equilibrium)

    # Test only one formulation to reduce test count (StaticEnergy is representative)
    formulation = :StaticEnergy
    dynamics = AnelasticDynamics(reference_state)
    model = AtmosphereModel(grid; thermodynamic_constants=constants, dynamics, formulation, microphysics)

    # Test constructor
    @test microphysics isa SaturationAdjustment
    @test microphysics.equilibrium isa MixedPhaseEquilibrium{FT}

    @testset "equilibrated_surface" begin
        surface_above_freezing = Breeze.Microphysics.equilibrated_surface(equilibrium, FT(300))
        @test surface_above_freezing isa PlanarMixedPhaseSurface{FT}
        @test surface_above_freezing.liquid_fraction == 1

        surface_below_homogeneous = Breeze.Microphysics.equilibrated_surface(equilibrium, FT(200))
        @test surface_below_homogeneous.liquid_fraction == 0

        T_mid = FT(253.15)
        surface_midway = Breeze.Microphysics.equilibrated_surface(equilibrium, T_mid)
        λ_expected = test_liquid_fraction(T_mid, Tᶠ, Tʰ)
        @test surface_midway.liquid_fraction ≈ λ_expected
    end

    @testset "Temperatures above freezing (warm phase equivalence)" begin
        T_warm = FT(300)
        qᵗ = FT(0.02)
        qᵛ⁺ = equilibrium_saturation_specific_humidity(T_warm, pᵣ, qᵗ, constants, equilibrium)

        if qᵗ > qᵛ⁺
            qˡ = qᵗ - qᵛ⁺
            q = MoistureMassFractions(qᵛ⁺, qˡ)
            cᵖᵐ = mixture_heat_capacity(q, constants)
            s = cᵖᵐ * T_warm + g * z - ℒˡ₀ * qˡ

            𝒰 = StaticEnergyState(s, q, z, pᵣ)
            T★ = compute_temperature(𝒰, microphysics, constants)
            @test T★ ≈ T_warm atol=atol

            set!(model, ρs = ρᵣ * s, qᵗ = qᵗ)
            T★ = @allowscalar first(model.temperature)
            qᵛm = @allowscalar first(model.microphysical_fields.qᵛ)
            qˡm = @allowscalar first(model.microphysical_fields.qˡ)
            qⁱm = @allowscalar first(model.microphysical_fields.qⁱ)

            @test T★ ≈ T_warm atol=atol
            @test qᵛm ≈ qᵛ⁺ atol=atol
            @test qˡm ≈ qˡ atol=atol
            @test qⁱm ≈ zero(FT) atol=atol
        end
    end

    @testset "Temperatures below homogeneous ice nucleation (all ice)" begin
        T_cold = FT(220)
        qᵗ = FT(0.01)
        qᵛ⁺ = equilibrium_saturation_specific_humidity(T_cold, pᵣ, qᵗ, constants, equilibrium)

        if qᵗ > qᵛ⁺
            qⁱ = qᵗ - qᵛ⁺
            q = MoistureMassFractions(qᵛ⁺, zero(FT), qⁱ)
            cᵖᵐ = mixture_heat_capacity(q, constants)
            s = cᵖᵐ * T_cold + g * z - ℒⁱ₀ * qⁱ

            𝒰 = StaticEnergyState(s, q, z, pᵣ)
            T★ = compute_temperature(𝒰, microphysics, constants)
            @test T★ ≈ T_cold atol=atol

            set!(model, ρs = ρᵣ * s, qᵗ = qᵗ)
            T★ = @allowscalar first(model.temperature)
            qᵛm = @allowscalar first(model.microphysical_fields.qᵛ)
            qˡm = @allowscalar first(model.microphysical_fields.qˡ)
            qⁱm = @allowscalar first(model.microphysical_fields.qⁱ)

            @test T★ ≈ T_cold atol=atol
            @test qᵛm ≈ qᵛ⁺ atol=atol
            @test qˡm ≈ zero(FT) atol=atol
            @test qⁱm ≈ qⁱ atol=atol
        end
    end

    @testset "Mixed-phase range temperatures" begin
        # Test one temperature in the mixed phase range
        T = FT(253.15)
        λ = test_liquid_fraction(T, Tᶠ, Tʰ)
        qᵗ = FT(0.015)
        qᵛ⁺ = equilibrium_saturation_specific_humidity(T, pᵣ, qᵗ, constants, equilibrium)

        if qᵗ > qᵛ⁺
            q_condensate = qᵗ - qᵛ⁺
            qˡ = λ * q_condensate
            qⁱ = (1 - λ) * q_condensate
            q = MoistureMassFractions(qᵛ⁺, qˡ, qⁱ)

            @test q.vapor + q.liquid + q.ice ≈ qᵗ

            cᵖᵐ = mixture_heat_capacity(q, constants)
            s = cᵖᵐ * T + g * z - ℒˡ₀ * qˡ - ℒⁱ₀ * qⁱ

            𝒰_unadjusted = StaticEnergyState(s, MoistureMassFractions(qᵗ), z, pᵣ)
            T★ = compute_temperature(𝒰_unadjusted, microphysics, constants)
            @test T★ ≈ T atol=atol

            set!(model, ρs = ρᵣ * s, qᵗ = qᵗ)
            T★ = @allowscalar first(model.temperature)
            qᵛm = @allowscalar first(model.microphysical_fields.qᵛ)
            qˡm = @allowscalar first(model.microphysical_fields.qˡ)
            qⁱm = @allowscalar first(model.microphysical_fields.qⁱ)

            @test T★ ≈ T atol=atol
            @test qᵛm ≈ qᵛ⁺ atol=atol
            @test qˡm ≈ qˡ atol=atol
            @test qⁱm ≈ qⁱ atol=atol
        end
    end
end

@testset "Non-precipitating BulkMicrophysics time-stepping [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(1, 1, 4), x=(0, 1), y=(0, 1), z=(0, 1000))
    reference_state = ReferenceState(grid, ThermodynamicConstants(FT); base_pressure=101325, potential_temperature=300)

    models = map((BulkMicrophysics(FT), SaturationAdjustment(FT))) do microphysics
        model = AtmosphereModel(grid; dynamics=AnelasticDynamics(reference_state), microphysics)
        set!(model; θ=300, qᵗ=0.025)
        time_step!(model, 1)
        model
    end

    qˡ = Array(interior(models[1].microphysical_fields.qˡ))
    @test maximum(qˡ) > 0
    @test qˡ == Array(interior(models[2].microphysical_fields.qˡ))
    @test Array(interior(models[1].temperature)) == Array(interior(models[2].temperature))
end

@testset "Saturation adjustment NaN robustness [$(FT)]" for FT in test_float_types()
    # Regression test: adjust_thermodynamic_state must never return NaN.
    # The secant iteration can stagnate (r₂ ≈ r₁) in Float32, producing ΔTΔr = Inf,
    # then T₂ = ±Inf, then NaN on the next iteration. We test a highly supersaturated
    # state that stresses the solver (qᵗ well above saturation).
    Oceananigans.defaults.FloatType = FT
    constants = ThermodynamicConstants(FT)
    g = constants.gravitational_acceleration
    z = zero(FT)

    grid = RectilinearGrid(default_arch; size=(1, 1, 1), x=(0, 1), y=(0, 1), z=(0, 1))
    reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=288)
    pᵣ = @allowscalar first(reference_state.pressure)

    equilibrium = WarmPhaseEquilibrium()
    microphysics = SaturationAdjustment(FT; solver=SecantSolver(FT; abstol=1e-3, maxiter=10), equilibrium)

    # Highly supersaturated: qᵗ = 0.05 at T = 300 K (saturation is ~0.022)
    T_ref = FT(300)
    qᵗ = FT(0.05)
    q = MoistureMassFractions(qᵗ)
    cᵖᵐ = mixture_heat_capacity(q, constants)
    s = cᵖᵐ * T_ref + g * z  # energy without condensate correction (all-vapor initial)
    𝒰₀ = StaticEnergyState(s, q, z, pᵣ)

    𝒰₁ = adjust_thermodynamic_state(𝒰₀, microphysics, constants)
    T★ = compute_temperature(𝒰₁, nothing, constants)

    @test isfinite(T★)
    @test 𝒰₁.moisture_mass_fractions.liquid > 0   # condensate formed
    @test isfinite(𝒰₁.moisture_mass_fractions.liquid)
end

@testset "Saturation adjustment (MoistAirBuoyancies)" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    grid = RectilinearGrid(default_arch; size=(1, 1, 1), x=(0, 1), y=(0, 1), z=(0, 1))
    constants = ThermodynamicConstants(FT)
    reference_state = ReferenceState(grid, constants; base_pressure=101325, potential_temperature=288)
    atol = test_tol(FT)

    pᵣ = @allowscalar reference_state.pressure[1, 1, 1]
    p₀ = reference_state.base_pressure
    z = FT(0.5)

    # Case 0: Absolute zero potential temperature
    θ₀ = zero(FT)
    q₀ = MoistureMassFractions{FT} |> zero
    𝒰₀ = LiquidIcePotentialTemperatureState(θ₀, q₀, p₀, pᵣ)
    T₀ = compute_boussinesq_adjustment_temperature(𝒰₀, constants)
    @test T₀ == 0

    # Case 1: Unsaturated, dry
    θ₁ = FT(300)
    qᵗ₁ = zero(FT)
    q₁ = MoistureMassFractions(qᵗ₁)
    𝒰₁ = LiquidIcePotentialTemperatureState(θ₁, q₁, p₀, pᵣ)
    Π₁ = exner_function(𝒰₁, constants)
    T_dry₁ = Π₁ * θ₁

    T₁ = compute_boussinesq_adjustment_temperature(𝒰₁, constants)
    @test isapprox(T₁, T_dry₁; atol=atol)

    # Case 2: Unsaturated, humid
    θ₂ = FT(300)
    q₂ = MoistureMassFractions{FT} |> zero
    𝒰₂ = LiquidIcePotentialTemperatureState(θ₂, q₂, p₀, pᵣ)
    Π₂ = exner_function(𝒰₂, constants)
    T_dry₂ = Π₂ * θ₂

    ρ₂ = density(T_dry₂, pᵣ, q₂, constants)
    qᵛ⁺₂ = saturation_specific_humidity(T_dry₂, ρ₂, constants, constants.liquid)
    qᵗ₂ = qᵛ⁺₂ / 2
    q₂ = MoistureMassFractions(qᵗ₂)
    𝒰₂ = with_moisture(𝒰₂, q₂)

    T₂ = compute_boussinesq_adjustment_temperature(𝒰₂, constants)
    Π₂ = exner_function(𝒰₂, constants)
    T_dry₂ = Π₂ * θ₂
    @test isapprox(T₂, T_dry₂; atol=atol)

    # Case 3: Saturated
    T₃ = θ̃ = FT(300)
    qᵗ = FT(0.025)
    q̃ = MoistureMassFractions(qᵗ)
    𝒰 = LiquidIcePotentialTemperatureState(θ̃, q̃, p₀, pᵣ)
    qᵛ⁺ = equilibrium_saturation_specific_humidity(T₃, pᵣ, qᵗ, constants, constants.liquid)
    @test qᵗ > qᵛ⁺

    qˡ = qᵗ - qᵛ⁺
    q₃ = MoistureMassFractions(qᵛ⁺, qˡ)
    𝒰₃ = with_moisture(𝒰, q₃)
    Π₃ = exner_function(𝒰₃, constants)
    cᵖᵐ = mixture_heat_capacity(q₃, constants)
    ĉᵖ = Breeze.Thermodynamics.vapor_equivalent_heat_capacity(q₃, constants)
    ℒˡ₀ = Breeze.Thermodynamics.absolute_zero_latent_heat(constants, constants.liquid)
    θ₃ = (cᵖᵐ * T₃ - ℒˡ₀ * qˡ) / (ĉᵖ * Π₃)
    𝒰₃ = LiquidIcePotentialTemperatureState(θ₃, q₃, p₀, pᵣ)

    T₃_solve = compute_boussinesq_adjustment_temperature(𝒰₃, constants)
    @test isapprox(T₃_solve, T₃; atol=atol)
end

using Breeze.Thermodynamics: FlatauPolynomial, PlanarLiquidSurface, PlanarIceSurface, PlanarMixedPhaseSurface,
                             saturation_vapor_pressure, saturation_vapor_pressure_log_slope
@testset "Flatau log slope below the polynomial range" for FT in (Float32, Float64)
    constants = ThermodynamicConstants(FT; saturation_vapor_pressure=FlatauPolynomial(FT))
    for surface in (PlanarLiquidSurface(), PlanarIceSurface(), PlanarMixedPhaseSurface(FT(0.3))), T in FT.((150, 180, 192))
        δ = FT === Float32 ? FT(0.25) : FT(0.001)
        logp(t) = log(Float64(saturation_vapor_pressure(t, constants, surface)))
        slope = @inferred saturation_vapor_pressure_log_slope(T, constants, surface)
        @test slope isa FT
        @test slope > 0
        @test slope ≈ (logp(T+δ) - logp(T-δ)) / (2δ) rtol=(FT === Float32 ? 2e-4 : 1e-7)
    end
end
