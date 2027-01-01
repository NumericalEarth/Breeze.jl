include(joinpath(@__DIR__, "setup.jl"))

using Test

using Breeze
using Breeze.AtmosphereModels: AtmosphereModels, StageStart
using Breeze.Microphysics.PredictedParticleProperties: AerosolActivation, AerosolMode,
                                                       PredictedParticlePropertiesMicrophysics

using Breeze.Thermodynamics: ThermodynamicConstants, MoistureMassFractions, LiquidIcePotentialTemperatureState,
                             PlanarIceSurface, saturation_specific_humidity, density, temperature,
                             with_temperature
using Breeze.Microphysics.PredictedParticleProperties: P3MicrophysicalState, compute_p3_process_rates

using Oceananigans: Bounded, CenterField, Flat, RectilinearGrid, WENO, interior, prognostic_fields, set!,
                     time_step!
using Oceananigans.Utils: AdaptiveVerticallyImplicitDiscretization

const PPP = Breeze.Microphysics.PredictedParticleProperties

#####
##### The relaxation of a number into its size bounds
#####

@testset "Relaxation of a number into its size bounds [$FT]" for FT in test_float_types()
    τ = FT(10)
    lower, upper = FT(2), FT(5)
    field = fill(zero(FT), 1, 1, 1)
    relaxation(c̃, Δt; explicit = zero(FT)) =
        PPP.bounded_number_relaxation(c̃, lower, upper, explicit, τ, StageStart(field, field, false, Δt))

    @testset "Δt = $Δt s" for Δt in FT.((1, 10, 300, 1e6))
        # Zero within the bounds, and at them
        @test all(iszero, relaxation.(FT.((2, 2.5, 3, 4.5, 5)), Δt))

        # Continuous across the bounds, with a slope no larger than one: no switch
        for bound in (lower, upper), δ in FT.((1e-1, 1e-3, 1e-5))
            roundoff = 4 * eps(bound)
            @test abs(relaxation(bound + δ, Δt) - relaxation(bound - δ, Δt)) * Δt ≤ δ + roundoff
        end

        # Outside them the number ends between where it was and the bound, for any Δt
        for c̃ in FT.((-3, 0, 1, 7, 100))
            c⁺ = c̃ + Δt * relaxation(c̃, Δt)
            bound = clamp(c̃, lower, upper)
            @test min(c̃, bound) ≤ c⁺ ≤ max(c̃, bound)
            @test c⁺ ≈ (c̃ + Δt / τ * bound) / (1 + Δt / τ)
        end

        # The explicit relaxation that the rates carry is taken back
        @test relaxation(FT(7), Δt; explicit = FT(0.3)) ≈ relaxation(FT(7), Δt) - FT(0.3)
    end

    # Before the first time step the stage interval is not known, and the explicit relaxation stands
    @test iszero(relaxation(FT(7), FT(Inf); explicit = FT(0.3)))
end

#####
##### The numbers are slaved to their masses
#####
##### The size bounds are proportional to the mass, so without mass they close on zero and the
##### number decays to zero, over one stage to τ / (τ + Δt) of what it was. Nothing else bounds a
##### number without mass: advection and open boundaries carry number into air without rain,
##### where, left to transport, it has been seen to reach 2 × 10¹⁷ m⁻³, at which single-precision
##### WENO fluxes overflow. A number within the size bounds of its mass is not changed.
#####

@testset "P3 numbers are slaved to their masses [$FT]" for FT in (Float32, Float64)
    aerosol = AerosolActivation(AerosolMode(); prognostic = true)
    p3 = PredictedParticlePropertiesMicrophysics(FT; aerosol, negative_moisture_correction = nothing)
    constants = ThermodynamicConstants(FT)
    τ = FT(p3.process_rates.sink_limiting_timescale)
    z = zero(FT)
    names = (:ρqᵛ, :ρqᶜˡ, :ρqʳ, :ρnʳ, :ρqⁱ, :ρnⁱ, :ρqᶠ, :ρbᶠ, :ρqʷⁱ, :ρnᶜˡ, :ρnᵃ)
    one_cell(values) = NamedTuple{names}(map(v -> fill(v, 1, 1, 1), values))
    species = (:rain, :ice, :cloud)
    each(value) = NamedTuple{species}((value, value, value))

    # Air at 0.8 bar and 265 K, saturated over ice: nothing nucleates, activates, deposits or sublimates
    T, p = FT(265), FT(8e4)
    thermodynamic_state(qᵛ) = with_temperature(
        LiquidIcePotentialTemperatureState(z, MoistureMassFractions(qᵛ, z, z), FT(1e5), p), T, constants)
    qᵛ = FT(1e-3)
    for _ in 1:10
        qᵛ = saturation_specific_humidity(T, density(thermodynamic_state(qᵛ), constants), constants, PlanarIceSurface())
    end
    𝒰 = thermodynamic_state(qᵛ)
    ρ = density(𝒰, constants)
    ρqˢ = ρ * FT(p3.minimum_mass_fraction)

    # The number tendencies of rain, ice and cloud droplets over a stage that starts with the
    # number densities `ρn` and the mass densities `ρq`, with the number sources `S` among the
    # other tendencies; the relaxations among them, and the explicit relaxations they replace.
    function number_tendencies(ρn, ρq, S, Δt)
        q = map(c -> max(0, c) / ρ, ρq)
        ℳ = P3MicrophysicalState(q.cloud, ρn.cloud / ρ, q.rain, ρn.rain / ρ, q.ice, ρn.ice / ρ, z, z, z, z, z, z)
        properties = PPP.p3_process_properties(p3, ρ, ℳ)
        fields = one_cell((ρ * qᵛ, ρq.cloud, ρq.rain, ρn.rain, ρq.ice, ρn.ice, z, z, z, ρn.cloud, z))
        G = one_cell((z, z, z, S.rain, z, S.ice, z, z, z, S.cloud, z))
        stage = StageStart(fields, fields, false, Δt)
        rates = compute_p3_process_rates(p3, ρ, ℳ, 𝒰, constants, properties, temperature(𝒰, constants), z, z,
                                         nothing, PPP.GridLiquidRelaxationStage(1, 1, 1, G, stage))
        φ = PPP.p3_sink_fractions(1, 1, 1, G, stage, p3, ρ, ℳ, properties, rates)
        limited = PPP.patankar_limited_rates(rates, φ)
        result = PPP.p3_tendencies(p3, ρ, ℳ, properties, limited)
        relaxations = PPP.p3_number_relaxations(1, 1, 1, G, stage, p3, ρ, ℳ, properties, limited, result)
        processes = (rain = result.tendency_ρnʳ, ice = result.tendency_ρnⁱ, cloud = result.tendency_ρnᶜˡ)
        relaxation = (rain = relaxations.rain, ice = relaxations.ice, cloud = relaxations.cloud)
        explicit = (rain = ρ * limited.rain_number_correction,
                    ice = ρ * (limited.ice_number_correction - limited.ice_number_limit),
                    cloud = ρ * limited.cloud_number_correction)
        return (; total = map(+, processes, relaxation, S), relaxation, explicit)
    end

    no_source = each(z)
    ρn = (rain = ρ * FT(1e3), ice = ρ * FT(1e4), cloud = ρ * FT(1e7))

    @testset "Without mass, Δt = $Δt s" for Δt in FT.((1, 6, 120, 1e4))
        # No mass, and less than none: the number decays toward zero by backward Euler at the
        # rate 1 / τ, so it is never negative, and the explicit relaxation of the rates, which
        # overshoots through zero for Δt > τ, is taken back. The tendencies are rounded at the
        # number the stage starts from, which sets the tolerance.
        roundoff(name) = 1000 * eps(FT) * ρn[name]
        for ρq in (z, -FT(1e-9), -ρqˢ)
            G = number_tendencies(ρn, each(ρq), no_source, Δt)
            @test G.explicit.rain < 0
            @test G.explicit.ice < 0
            for name in species
                ρn⁺ = ρn[name] + Δt * G.total[name]
                @test ρn⁺ ≈ ρn[name] * τ / (τ + Δt) atol = roundoff(name)
                @test 0 ≤ ρn⁺ < ρn[name]
            end
        end

        # A trace of mass below the threshold of the process rates: toward the little its upper bound holds
        G = number_tendencies(ρn, each(ρqˢ / 2), no_source, Δt)
        for name in species
            ρn⁺ = ρn[name] + Δt * G.total[name]
            @test ρn[name] * τ / (τ + Δt) - roundoff(name) ≤ ρn⁺ < ρn[name]
        end
    end

    # The same numbers within the size bounds of real mass: the relaxation does nothing, and only
    # takes the explicit one back.
    for Δt in FT.((1, 6))
        G = number_tendencies(ρn, (rain = FT(1e-4), ice = FT(1e-4), cloud = FT(1e-4)), no_source, Δt)
        for name in species
            @test G.relaxation[name] == -G.explicit[name]
        end
    end

    # With a little mass they are far more than it can carry, and are relaxed toward its bounds
    G = number_tendencies(ρn, (rain = FT(1e-9), ice = FT(1e-12), cloud = FT(1e-12)), no_source, FT(1))
    for name in species
        @test G.relaxation[name] + G.explicit[name] < 0
    end

    # Far more number than a single-precision flux can carry, without mass: it decays monotonically
    # to nothing, and with a steady source (transport that keeps bringing number in) to S τ.
    Δt = FT(6)
    @testset "mass density $ρq, with source: $with_source" for ρq in (z, -ρqˢ), with_source in (false, true)
        S = with_source ? (rain = FT(1e6), ice = FT(1e4), cloud = FT(1e8)) : no_source
        ρn = each(FT(1e17))
        history = [ρn]
        for _ in 1:150
            G = number_tendencies(ρn, each(ρq), S, Δt)
            ρn = map((c, g) -> c + Δt * g, ρn, G.total)
            push!(history, ρn)
        end

        for name in species
            series = [h[name] for h in history]
            @test all(isfinite, series)
            @test all(≥(0), series)
            @test all(series[n+1] ≤ series[n] * (1 + 10 * eps(FT)) for n in 1:150)
            @test series[2] ≈ (FT(1e17) + Δt * S[name]) * τ / (τ + Δt)
            if with_source
                @test series[end] ≈ S[name] * τ rtol = 1e-4
            else
                @test series[end] < 1e-6
            end
        end
    end
end

#####
##### Perturbation growth in a mixed-phase column
#####
##### Cloud droplets (with a prognostic number), rain and ice form within a few time steps of a
##### saturated column that is below freezing aloft, at a time step much longer than
##### `sink_limiting_timescale`. Two runs whose initial states differ by one part in 10¹² have to
##### stay close. A relaxation of the numbers that is switched on where the state the rates are
##### evaluated at is out of its size bounds sets them apart by order one within two time steps.
#####

function mixed_phase_column(; perturbation = 0, surface_total_water = 15e-3)
    grid = RectilinearGrid(default_arch; size = 40, z = (0, 10000), topology = (Flat, Flat, Bounded))
    constants = ThermodynamicConstants()
    reference_state = ReferenceState(grid, constants; base_pressure = 101500, potential_temperature = 292)
    microphysics = PredictedParticlePropertiesMicrophysics(; thermodynamic_constants = constants,
                                                           aerosol = AerosolActivation(AerosolMode()))

    # Sedimentation is advanced implicitly where it is fast, and keeps the fields non-negative
    names = unique((AtmosphereModels.moisture_prognostic_name(microphysics),
                    AtmosphereModels.prognostic_field_names(microphysics)...))
    non_negative_advection() = WENO(order = 5, bounds = (0.0, Inf),
                                    time_discretization = AdaptiveVerticallyImplicitDiscretization(cfl = 1/4))
    scalar_advection = NamedTuple{Tuple(names)}(map(_ -> non_negative_advection(), names))

    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference_state),
                            thermodynamic_constants = constants, microphysics, scalar_advection)

    # The perturbation changes sign every few cells
    wiggle(z) = 1 + perturbation * sin(z / 97)
    θ = CenterField(grid)
    qᵗ = CenterField(grid)
    set!(θ, z -> (292 + 3.5e-3 * z) * wiggle(z))
    set!(qᵗ, z -> surface_total_water * exp(-z / 2800) * wiggle(z))
    set!(model; θ, qᵗ)

    return model
end

@testset "Perturbation growth in a mixed-phase P3 column" begin
    Δt = 120
    reference = mixed_phase_column()
    perturbed = mixed_phase_column(perturbation = 1e-12)
    names = (:ρθ, :ρqᵛ, :ρqᶜˡ, :ρnᶜˡ, :ρqʳ, :ρnʳ, :ρqⁱ, :ρnⁱ, :ρqᶠ, :ρbᶠ)

    column(model, name) = vec(Array(interior(prognostic_fields(model)[name])))

    # The largest difference of each field, relative to the largest value of the field
    function relative_difference(name)
        a, b = column(reference, name), column(perturbed, name)
        scale = max(maximum(abs, a), maximum(abs, b))
        return scale > 0 ? maximum(abs, a .- b) / scale : zero(scale)
    end

    growth = zeros(length(names))

    for _ in 1:15
        time_step!(reference, Δt)
        time_step!(perturbed, Δt)
        growth .= max.(growth, map(relative_difference, names))
    end

    # The column is mixed-phase, and every number is exercised
    for name in (:ρqᶜˡ, :ρnᶜˡ, :ρqʳ, :ρnʳ, :ρqⁱ, :ρnⁱ)
        @test maximum(column(reference, name)) > 0
    end

    # 10⁻¹² grows to no more than 10⁻⁸ over 15 time steps (it reaches a few 10⁻⁹ in the rain and
    # cloud numbers, which are new within the first step, and stays at 10⁻¹² in ρθ)
    @testset "$name" for (name, g) in zip(names, growth)
        @test g < 1e-8
    end
end

#####
##### Number without mass in a column
#####
##### The same column, too dry for any condensate, with far more of every number than a
##### single-precision flux can carry: each decays to nothing.
#####

@testset "Number without mass in a dry P3 column decays to zero" begin
    model = mixed_phase_column(surface_total_water = 1e-6)
    fields = prognostic_fields(model)
    numbers = (:ρnʳ, :ρnⁱ, :ρnᶜˡ)

    for name in numbers
        fill!(parent(fields[name]), 1e17)
    end

    time_step!(model, 6)
    after_one_step = map(name -> maximum(Array(interior(fields[name]))), numbers)

    for _ in 2:150
        time_step!(model, 6)
    end

    for (name, first_maximum) in zip(numbers, after_one_step)
        column = vec(Array(interior(fields[name])))
        @test all(isfinite, column)
        @test first_maximum < 1e17
        @test minimum(column) ≥ 0
        @test maximum(column) < 1e-3
    end

    # No condensate formed, and nothing else was disturbed
    for name in (:ρqᶜˡ, :ρqʳ, :ρqⁱ)
        @test maximum(abs, Array(interior(fields[name]))) == 0
    end
    @test all(isfinite, Array(interior(fields.ρθ)))
end
