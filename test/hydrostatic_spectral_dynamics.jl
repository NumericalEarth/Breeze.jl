include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.HydrostaticEquations: spectral_column_grid
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization, PressureLevelGrid
using Oceananigans
using Oceananigans.TimeSteppers: time_step!
using SpeedyWeather: SpeedyWeather
using CloudMicrophysics: CloudMicrophysics
using Test

# One grid for the whole file: kernels compile once. T31 on the octahedral Gaussian grid, 8 layers
# uniform in σ. On the CPU: SpeedyWeather's GPU transforms need cuFFT, which the test environment
# does not load.
const FT = Oceananigans.defaults.FloatType
const σ_faces = range(1, 0, length = 9)

grid = spectral_column_grid(CPU(), FT; truncation = 31, σ_faces)
N, _, Nz = size(grid)
area = [grid.Azᶜᶜᵃ[i, 1] for i in 1:N]

@testset "Column grid of the spectral core" begin
    # 3168 columns: the octahedral Gaussian grid of T31 with quadratic alias removal
    @test (N, Nz) == (3168, 8)
    # The columns tile the sphere
    @test sum(area) ≈ 4π * grid.radius^2 rtol = 1e-12
    @test all(-90 .< [grid.φᶜᶜᵃ[i, 1] for i in 1:N] .< 90)
    @test_throws ArgumentError spectral_column_grid(CPU(), FT; truncation = 31, σ_faces = [0, 1])
end

# The columns are a `Flat` dimension with many cells: the reductions of a field over all its dimensions
# cover every column
@testset "Reductions of the fields of the column grid" begin
    for field in (CenterField(grid), ZFaceField(grid), Field{Center, Center, Nothing}(grid))
        values = reshape(collect(FT, 1:length(interior(field))), size(interior(field))) .- 7
        interior(field) .= values
        @test maximum(field) == maximum(values)
        @test minimum(field) == minimum(values)
        @test sum(field) == sum(values)
        @test maximum(abs, field) == maximum(abs, values)
        @test extrema(field) == extrema(values)
    end
end

@testset "Spectral HydrostaticDynamics at rest" begin
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing, timestepper = :SSPRungeKutta3)
    @test model.dynamics isa HydrostaticDynamics
    @test !isnothing(model.dynamics.discretization)

    set!(model; θ = 300)
    pˢ = model.dynamics.surface_pressure
    mass() = sum(interior(pˢ)[:, 1, 1] .* area)
    m₀ = mass()

    for _ in 1:6
        time_step!(model, 600)
    end

    # A resting atmosphere with uniform θ and surface pressure stays at rest
    @test maximum(abs, interior(model.velocities.u)) < 1e-6
    @test maximum(abs, interior(model.velocities.v)) < 1e-6
    @test maximum(abs, interior(pˢ) .- 1e5) < 1e-3
    @test abs(mass() / m₀ - 1) < 1e-12
end

@testset "Spectral HydrostaticDynamics at rest on a pressure-level grid [$timestepper, top at $pᵗ Pa]" for timestepper in
        (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep), pᵗ in (200, 0)

    # p = pᵗ + σ (pˢ - pᵗ) with the model top at pᵗ = 200 Pa, or at p = 0 (Simmons and Burridge 1981)
    σ = collect(σ_faces)
    z = PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ), σ)
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z)
    @test pressure_grid isa PressureLevelGrid

    model = AtmosphereModel(pressure_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, timestepper)
    @test model.dynamics.top_pressure == pᵗ

    set!(model; θ = 300)
    pˢ = model.dynamics.surface_pressure
    mass() = sum((interior(pˢ)[:, 1, 1] .- pᵗ) .* area)
    m₀ = mass()
    ρθ = model.formulation.potential_temperature_density
    Δp = (σ[1:end-1] .- σ[2:end]) .* (1e5 - pᵗ)

    for _ in 1:6
        time_step!(model, 600)
    end

    @test maximum(abs, interior(model.velocities.u)) < 1e-6
    @test maximum(abs, interior(model.velocities.v)) < 1e-6
    @test maximum(abs, interior(pˢ) .- 1e5) < 1e-3
    @test abs(mass() / m₀ - 1) < 1e-12
    # θ = ρθ / ρ stays uniform, with the density of the air ρ of the pressure-level grid
    θ = interior(ρθ) ./ interior(model.dynamics.density)
    @test maximum(abs, θ .- 300) < 1e-8
end

# The fast corrections of MIS3C-exponential in flux form: the surface pressure and the potential
# temperature take the divergence of a flux, so that their integrals are kept to rounding in a flow with
# fast waves, without a fix of the global mean
@testset "MIS3C-exponential fast correction [$correction, $(nameof(typeof(test_grid.z))), top at $(test_grid.z isa PressureLevelVerticalDiscretization ? test_grid.z.pressure_coefficient[Nz+1] : 0) Pa]" for correction in (:flux, :reference),
        test_grid in (grid, spectral_column_grid(CPU(), FT; truncation = 31,
                                                 z = PressureLevelVerticalDiscretization(200 .* (1 .- collect(σ_faces)), collect(σ_faces))),
                      spectral_column_grid(CPU(), FT; truncation = 31,
                                           z = PressureLevelVerticalDiscretization(zeros(length(σ_faces)), collect(σ_faces))))

    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    default = BreezeSpeedyWeatherExt.FAST_CORRECTION[]
    BreezeSpeedyWeatherExt.FAST_CORRECTION[] = correction
    try
        model = AtmosphereModel(test_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                                coriolis = nothing, timestepper = :ExponentialMultirateInfinitesimalStep)
        pᵗ = model.dynamics.top_pressure
        λ = [test_grid.λᶜᶜᵃ[i, 1] for i in 1:N]
        φ = [test_grid.φᶜᶜᵃ[i, 1] for i in 1:N]
        # An unbalanced warm anomaly and a zonal flow: gravity waves from the first step
        θ₀ = [300 + 20 * k / Nz + 2 * cosd(φ[i])^2 * cosd(λ[i]) for i in 1:N, j in 1:1, k in 1:Nz]
        u₀ = [20 * cosd(φ[i]) for i in 1:N, j in 1:1, k in 1:Nz]
        set!(model; u = u₀, v = 0, θ = θ₀)

        pˢ = model.dynamics.surface_pressure
        mass() = sum((interior(pˢ)[:, 1, 1] .- pᵗ) .* area)
        m₀ = mass()

        for _ in 1:6
            time_step!(model, 1200)
        end

        @test maximum(abs, interior(pˢ) .- 1e5) > 1
        @test all(isfinite, interior(model.velocities.u))
        @test maximum(abs, interior(model.velocities.u)) < 60
        @test abs(mass() / m₀ - 1) < 1e-13
    finally
        BreezeSpeedyWeatherExt.FAST_CORRECTION[] = default
    end
end

# The gravity-wave matrices return the faces and the reference Exner functions they are built on, so that a
# reference θ = Tr / Π is that of the operator exactly (σ grid and pressure-level grid)
@testset "Reference Exner functions of the gravity-wave matrices [$(nameof(typeof(test_grid.z)))]" for test_grid in
        (grid, spectral_column_grid(CPU(), FT; truncation = 31,
                                    z = PressureLevelVerticalDiscretization(200 .* (1 .- collect(σ_faces)), collect(σ_faces))))

    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    κ, cᵖᵈ, pˢᵗ = 2 / 7, 1004.0, 1e5
    V = BreezeSpeedyWeatherExt.grid_gravity_wave_matrices(test_grid, nothing, 250.0; κ, cᵖᵈ, pˢᵗ)
    Π, Πᶠ = BreezeSpeedyWeatherExt.reference_exner_functions(V.σ, 1e5, pˢᵗ, κ)
    @test length(V.σ) == Nz + 1
    @test V.σ[1] == 1 && V.σ[end] == 0
    @test V.Π == Π
    @test V.Πᶠ == Πᶠ
    @test V.Δσ == V.σ[1:Nz] .- V.σ[2:Nz+1]
end

# A pressure-level grid with the model top at p = 0 and B = σ, A = 0 is the σ grid: its gravity-wave
# operator is that of the σ grid, and a flow with fast waves follows the σ grid's to the rounding
# of the different paths of the two grids
@testset "A pressure-level grid with the model top at p = 0 is the σ grid" begin
    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    zero_top_grid = spectral_column_grid(CPU(), FT; truncation = 31,
                                         z = PressureLevelVerticalDiscretization(zeros(length(σ_faces)), collect(σ_faces)))
    @test zero_top_grid isa PressureLevelGrid
    κ, cᵖᵈ, pˢᵗ = 2 / 7, 1004.0, 1e5
    V = BreezeSpeedyWeatherExt.grid_gravity_wave_matrices(grid, nothing, 250.0; κ, cᵖᵈ, pˢᵗ)
    V⁰ = BreezeSpeedyWeatherExt.grid_gravity_wave_matrices(zero_top_grid, nothing, 250.0; κ, cᵖᵈ, pˢᵗ)
    @test V⁰.σ ≈ V.σ rtol = 1e-14
    @test V⁰.M ≈ V.M rtol = 1e-12

    function short_run(test_grid)
        model = AtmosphereModel(test_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                                coriolis = nothing, timestepper = :SSPRungeKutta3)
        λ = [test_grid.λᶜᶜᵃ[i, 1] for i in 1:N]
        φ = [test_grid.φᶜᶜᵃ[i, 1] for i in 1:N]
        θ₀ = [300 + 20 * k / Nz + 2 * cosd(φ[i])^2 * cosd(λ[i]) for i in 1:N, j in 1:1, k in 1:Nz]
        u₀ = [20 * cosd(φ[i]) for i in 1:N, j in 1:1, k in 1:Nz]
        set!(model; u = u₀, v = 0, θ = θ₀)
        for _ in 1:6
            time_step!(model, 300)
        end
        return Array(interior(model.dynamics.surface_pressure)), Array(interior(model.velocities.u))
    end
    pˢ, u = short_run(grid)
    pˢ⁰, u⁰ = short_run(zero_top_grid)
    @info "σ grid against the pressure-level grid with the top at p = 0: largest differences of pˢ $(maximum(abs, pˢ⁰ .- pˢ)) Pa, of u $(maximum(abs, u⁰ .- u)) m/s; signal of pˢ $(maximum(abs, pˢ .- 1e5)) Pa"
    @test all(isfinite, pˢ⁰) && all(isfinite, u⁰)
    @test maximum(abs, pˢ⁰ .- pˢ) < 1e-6 * maximum(abs, pˢ .- 1e5) + 1e-6
    @test maximum(abs, u⁰ .- u) < 1e-8
end

# Rung T1a of the moist path: moist air at rest. The water is carried by the spectral flux form with
# the mass flux of continuity; nothing moves, so nothing may change.
@testset "Moist spectral HydrostaticDynamics at rest [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)

    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium()))

    pᵗ = 200
    σ = collect(σ_faces)
    z = PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ), σ)
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z)

    model = AtmosphereModel(pressure_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, microphysics, timestepper,
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))

    # Moist dynamics with the spectral operator, and the methods of the spectral core
    dynamics = model.dynamics
    @test dynamics.moisture isa Breeze.HydrostaticEquations.HydrostaticMoisture
    @test model isa BreezeSpeedyWeatherExt.MoistSpectralHydrostaticModel
    @test !(model isa BreezeSpeedyWeatherExt.DrySpectralHydrostaticModel)

    # Flat surface pressure, a temperature and an unsaturated total water that depend on the pressure alone
    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    T = max.(288 .* (p ./ 1e5) .^ 0.19, 210)
    set!(model; θ = T ./ Π, qᵗ = 5e-3 .* (p ./ 1e5) .^ 4)

    pˢ = dynamics.surface_pressure
    ρqᵉ = model.moisture_density
    ρqʳ = model.microphysical_fields.ρqʳ
    specific_water() = (interior(ρqᵉ) .+ interior(ρqʳ)) ./ interior(dynamics.density)
    Δp = reshape(σ[1:end-1] .- σ[2:end], 1, 1, Nz) .* (interior(pˢ) .- pᵗ)
    water() = sum(specific_water() .* Δp .* area)
    q₀ = specific_water()
    W₀ = water()
    θ = model.formulation.potential_temperature
    θᵨ = dynamics.moisture.density_potential_temperature

    # The water changes the density potential temperature of the pressure-gradient force, and none condenses
    @test maximum(abs, interior(θᵨ) ./ interior(θ) .- 1) > 1e-3
    @test maximum(abs, interior(model.microphysical_fields.qˡ)) == 0

    for _ in 1:30
        time_step!(model, 600)
    end

    @test maximum(abs, interior(model.velocities.u)) < 1e-8
    @test maximum(abs, interior(model.velocities.v)) < 1e-8
    @test maximum(abs, interior(pˢ) .- 1e5) < 1e-6
    @test maximum(abs, specific_water() ./ q₀ .- 1) < 1e-8
    @test abs(water() / W₀ - 1) < 1e-12
    # No precipitation
    @test maximum(abs, interior(ρqʳ)) == 0
    @test maximum(abs, interior(dynamics.moisture.ledger.surface_rain)) == 0
end

# Rung M2 of the moist ladder, in short: a uniform mass fraction of water in a flow with fast waves stays
# uniform, because the water takes the transport of every stage that the mass takes, its fast correction
# included. Without the correction of the water the stages dilute it.
@testset "Uniform water under MIS3C-exponential [water correction: $water_correction]" for water_correction in (true, false)
    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium()))

    pᵗ = 200
    σ = collect(σ_faces)
    z = PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ), σ)
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z)

    default = BreezeSpeedyWeatherExt.WATER_CORRECTION[]
    BreezeSpeedyWeatherExt.WATER_CORRECTION[] = water_correction
    try
        model = AtmosphereModel(pressure_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                                coriolis = nothing, microphysics, timestepper = :ExponentialMultirateInfinitesimalStep,
                                formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
        dynamics = model.dynamics

        # An unbalanced warm anomaly and a zonal flow, and a uniform unsaturated total water
        set!(model; pˢ = 1e5, θ = 300)
        p = Array(interior(dynamics.pressure))
        Π = Array(interior(dynamics.exner_function))
        λ = reshape([pressure_grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
        φ = reshape([pressure_grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
        T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
        u₀ = 20 .* cosd.(φ) .* ones(1, 1, Nz)
        q₀ = 1e-5
        set!(model; u = u₀, v = 0, θ = T ./ Π, qᵗ = q₀)

        pˢ = dynamics.surface_pressure
        ρqᵉ = model.moisture_density
        ρqʳ = model.microphysical_fields.ρqʳ
        specific_water() = (interior(ρqᵉ) .+ interior(ρqʳ)) ./ interior(dynamics.density)
        Δσ = reshape(σ[1:end-1] .- σ[2:end], 1, 1, Nz)
        water() = sum(specific_water() .* Δσ .* (interior(pˢ) .- pᵗ) .* area)
        W₀ = water()

        for _ in 1:6
            time_step!(model, 1200)
        end

        @test maximum(abs, interior(pˢ) .- 1e5) > 1
        @test maximum(abs, interior(model.microphysical_fields.qˡ)) == 0
        @test abs(water() / W₀ - 1) < 1e-12
        if water_correction
            @test maximum(abs, specific_water() ./ q₀ .- 1) < 1e-11
        else
            @test maximum(abs, specific_water() ./ q₀ .- 1) > 1e-8
        end
    finally
        BreezeSpeedyWeatherExt.WATER_CORRECTION[] = default
    end
end

# The spectral core transports whatever prognostic densities `AtmosphereModel` has built, with the mass flux
# of continuity: the water of any microphysics scheme, which carries mass, and every other density, at its
# value per unit mass. The schemes below are the zero-moment one (vapor alone), the mixed-phase one-moment
# one (vapor and cloud, rain, snow) and none (dry air); `c` is a tracer of the user.
spectral_test_microphysics(::Val{:dry}) = nothing
spectral_test_microphysics(::Val{:zero_moment}) =
    Breeze.Microphysics.InstantaneousPrecipitation(FT; equilibrium = Breeze.Microphysics.MixedPhaseEquilibrium(FT))
spectral_test_microphysics(::Val{:mixed_phase_one_moment}) =
    Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt).OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium = Breeze.Microphysics.MixedPhaseEquilibrium(FT)))

function spectral_test_model(scheme, timestepper; tracers = ())
    pᵗ = 200
    σ = collect(σ_faces)
    z = PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ), σ)
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z)
    microphysics = spectral_test_microphysics(Val(scheme))
    formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent())
    kw = isnothing(microphysics) ? (;) : (; microphysics, formulation)
    return AtmosphereModel(pressure_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                           coriolis = nothing, timestepper, tracers, kw...)
end

@testset "Water classes come from the microphysics interface" begin
    HE = Breeze.HydrostaticEquations
    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)

    dry = spectral_test_model(:dry, :SSPRungeKutta3; tracers = (:c, :d))
    @test BreezeSpeedyWeatherExt.transported_scalar_names(dry) == (:c, :d)

    zero_moment = spectral_test_model(:zero_moment, :SSPRungeKutta3; tracers = (:c,))
    @test BreezeSpeedyWeatherExt.water_mass_names(zero_moment) == (:ρqᵛ,)
    @test BreezeSpeedyWeatherExt.transported_scalar_names(zero_moment) == (:ρqᵛ, :c)
    @test HE.water_densities(zero_moment) == (zero_moment.moisture_density,)

    mixed = spectral_test_model(:mixed_phase_one_moment, :SSPRungeKutta3; tracers = (:c,))
    μ = mixed.microphysical_fields
    @test BreezeSpeedyWeatherExt.water_mass_names(mixed) == (:ρqᵉ, :ρqʳ, :ρqˢⁿ)
    @test BreezeSpeedyWeatherExt.transported_scalar_names(mixed) == (:ρqᵉ, :ρqʳ, :ρqˢⁿ, :c)
    @test HE.water_densities(mixed) == (mixed.moisture_density, μ.ρqʳ, μ.ρqˢⁿ)
    @test HE.passive_microphysical_densities(mixed) == ()
    @test HE.column_mass_densities(mixed) == (mixed.moisture_density, μ.ρqʳ, μ.ρqˢⁿ, mixed.tracers.c)
    @test HE.gravity_wave_names(mixed) == (:pˢ, :u, :v, :ρθ, :ρqᵉ, :ρqʳ, :ρqˢⁿ)
end

# Rungs T1a and M2 for every scheme, with a tracer of the user: at rest nothing changes; in a flow with
# fast waves a uniform mass fraction of water and a uniform tracer per unit mass stay uniform, and the
# masses of the air, of the water and of the tracer are kept. The microphysics of the stages is off in the
# flow (no process may change the water); the scheme still diagnoses the state.
@testset "Uniform water and tracer [$scheme, $timestepper]" for scheme in (:dry, :zero_moment, :mixed_phase_one_moment),
        timestepper in (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)

    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    HE = Breeze.HydrostaticEquations
    moist = scheme !== :dry
    pᵗ = 200
    σ = collect(σ_faces)
    Δσ = reshape(σ[1:end-1] .- σ[2:end], 1, 1, Nz)
    Δt = timestepper === :SSPRungeKutta3 ? 300 : 1200

    default = BreezeSpeedyWeatherExt.STAGE_MICROPHYSICS[]
    BreezeSpeedyWeatherExt.STAGE_MICROPHYSICS[] = :none
    try
        for flow in (false, true)
            model = spectral_test_model(scheme, timestepper; tracers = (:c,))
            dynamics = model.dynamics
            pressure_grid = model.grid
            pˢ = dynamics.surface_pressure
            ρ = dynamics.density
            c = model.tracers.c

            set!(model; pˢ = 1e5, θ = 300)
            p = Array(interior(dynamics.pressure))
            Π = Array(interior(dynamics.exner_function))
            λ = reshape([pressure_grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
            φ = reshape([pressure_grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
            T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ flow .* 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
            u₀ = flow .* 20 .* cosd.(φ) .* ones(1, 1, Nz)
            q₀ = 1e-5
            c₀ = 3
            if moist
                set!(model; u = u₀, v = 0, θ = T ./ Π, qᵗ = q₀)
            else
                set!(model; u = u₀, v = 0, θ = T ./ Π)
            end
            interior(c) .= c₀ .* interior(ρ)

            water_fields = moist ? HE.water_densities(model) : ()
            specific_water() = sum(interior(ρq) for ρq in water_fields; init = zero(interior(ρ))) ./ interior(ρ)
            layer_mass() = Δσ .* (interior(pˢ) .- pᵗ) .* area
            water() = sum(specific_water() .* layer_mass())
            tracer() = sum(interior(c) ./ interior(ρ) .* layer_mass())
            mass() = sum(layer_mass())
            W₀, C₀, M₀ = water(), tracer(), mass()

            for _ in 1:(flow ? 6 : 10)
                time_step!(model, Δt)
            end

            if flow
                @test maximum(abs, interior(pˢ) .- 1e5) > 1
            else
                @test maximum(abs, interior(model.velocities.u)) < 1e-8
                @test maximum(abs, interior(pˢ) .- 1e5) < 1e-6
            end
            @test maximum(abs, interior(c) ./ interior(ρ) ./ c₀ .- 1) < 1e-11
            @test abs(tracer() / C₀ - 1) < 1e-12
            @test abs(mass() / M₀ - 1) < 1e-12
            if moist
                @test maximum(abs, specific_water() ./ q₀ .- 1) < 1e-11
                @test abs(water() / W₀ - 1) < 1e-12
                @test maximum(abs, interior(dynamics.moisture.ledger.surface_rain)) == 0
            end
        end
    finally
        BreezeSpeedyWeatherExt.STAGE_MICROPHYSICS[] = default
    end
end

# What the dry air holds stays with it where water falls. In a cloudy flow that rains, tracers that are
# uniform per unit of dry air stay uniform: the water that falls between the layers and through the ground
# is replaced by dry air, which carries the tracers of the layer it leaves; the projection of the surface
# pressure adds or takes dry air with what it holds; and so does the fill of negative water. The mass of a
# tracer that is not uniform is kept. With the warm-phase scheme the rain falls in the column physics of
# the time step; with the mixed-phase one, rain and snow fall once per time step after the stages of MIS3C.
@testset "Uniform tracers of dry air in a flow that rains [$(nameof(typeof(equilibrium))), $timestepper]" for
        equilibrium in (WarmPhaseEquilibrium(), Breeze.Microphysics.MixedPhaseEquilibrium(FT)),
        timestepper in (:ExponentialMultirateInfinitesimalStep,)

    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    HE = Breeze.HydrostaticEquations
    microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT; cloud_formation = SaturationAdjustment(FT; equilibrium))

    pᵗ = 200
    σ = collect(σ_faces)
    z = PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ), σ)
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z)
    model = AtmosphereModel(pressure_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, microphysics, timestepper, tracers = (:c, :d, :e),
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
    dynamics = model.dynamics
    ρ = dynamics.density

    # A zonal flow with waves, and water that condenses and rains
    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    λ = reshape([pressure_grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([pressure_grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
    u = 20 .* cosd.(φ) .* ones(1, 1, Nz) .+ 3 .* sind.(3 .* λ) .* cosd.(φ) .^ 2
    set!(model; u, v = 0, θ = T ./ Π, qᵗ = 2e-2 .* (p ./ 1e5) .^ 2 .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2))

    dry_air() = interior(ρ) .- sum(interior(ρq) for ρq in HE.water_densities(model))
    Δσ = reshape(σ[1:end-1] .- σ[2:end], 1, 1, Nz)
    mass(ρc) = sum(ρc ./ interior(ρ) .* Δσ .* (interior(dynamics.surface_pressure) .- pᵗ) .* area)

    # Two tracers that are uniform per unit of dry air, and one that is not
    c₀, d₀ = 1e-3, 7
    interior(model.tracers.c) .= c₀ .* dry_air()
    interior(model.tracers.d) .= d₀ .* dry_air()
    interior(model.tracers.e) .= dry_air() .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2) .* sqrt.(p ./ 1e5)
    Oceananigans.TimeSteppers.update_state!(model)
    E₀ = mass(interior(model.tracers.e))
    D₀ = mass(dry_air())

    for _ in 1:100
        time_step!(model, 600)
    end

    # It has rained, and the water is not uniform
    @test maximum(interior(dynamics.moisture.ledger.surface_rain)) > 1
    @test maximum(abs, interior(model.tracers.c) ./ interior(ρ) ./ c₀ .- 1) > 1e-3

    # Measured: 1.2e-14 and 3e-14 (warm phase), 5.5e-13 and 3e-11 (mixed phase)
    warm = equilibrium isa WarmPhaseEquilibrium
    @test maximum(abs, interior(model.tracers.c) ./ dry_air() ./ c₀ .- 1) < (warm ? 1e-12 : 5e-12)
    @test maximum(abs, interior(model.tracers.d) ./ dry_air() ./ d₀ .- 1) < (warm ? 1e-12 : 5e-12)
    @test abs(mass(interior(model.tracers.e)) / E₀ - 1) < (warm ? 1e-12 : 1e-9)
    @test abs(mass(dry_air()) / D₀ - 1) < 1e-12
end

# The global mass fixer of the projection with a tracer of no clear sign, and SSPRK3 in a flow that rains.
# A tracer z = ρᵈ cos φ sin λ has a global mass of zero to rounding: a factor M₀ / M would be arbitrary,
# so the fixer adds M₀ - M in proportion to the dry air instead; the tracer must survive and keep its
# mass. Under SSPRK3 with mixed-phase 1M a uniform tracer per unit of dry air is NOT kept to rounding
# (pre-existing, decision 54: about 5e-6 on σ and PLVD; the exponential multirate step keeps it to 6e-15,
# see the testset above): recorded with a bound, not fixed.
function raining_tracer_run(equilibrium, timestepper, Δt, steps)
    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    HE = Breeze.HydrostaticEquations
    microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT; cloud_formation = SaturationAdjustment(FT; equilibrium))
    pᵗ = 200
    σ = collect(σ_faces)
    z = PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ), σ)
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z)
    model = AtmosphereModel(pressure_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, microphysics, timestepper, tracers = (:c, :z),
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
    dynamics = model.dynamics
    ρ = dynamics.density
    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    λ = reshape([pressure_grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([pressure_grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
    u = 20 .* cosd.(φ) .* ones(1, 1, Nz) .+ 3 .* sind.(3 .* λ) .* cosd.(φ) .^ 2
    set!(model; u, v = 0, θ = T ./ Π, qᵗ = 2e-2 .* (p ./ 1e5) .^ 2 .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2))

    dry_air() = interior(ρ) .- sum(interior(ρq) for ρq in HE.water_densities(model))
    Δσ = reshape(σ[1:end-1] .- σ[2:end], 1, 1, Nz)
    mass(ρc) = sum(ρc ./ interior(ρ) .* Δσ .* (interior(dynamics.surface_pressure) .- pᵗ) .* area)

    c₀ = 1e-3
    interior(model.tracers.c) .= c₀ .* dry_air()
    interior(model.tracers.z) .= dry_air() .* cosd.(φ) .* sind.(λ)
    Oceananigans.TimeSteppers.update_state!(model)
    Z₀ = mass(interior(model.tracers.z))
    Zabs = mass(abs.(interior(model.tracers.z)))
    amplitude₀ = maximum(abs, interior(model.tracers.z) ./ dry_air())

    for _ in 1:steps
        time_step!(model, Δt)
    end

    return (; rain = maximum(interior(dynamics.moisture.ledger.surface_rain)),
              drift = maximum(abs, interior(model.tracers.c) ./ dry_air() ./ c₀ .- 1),
              amplitude = maximum(abs, interior(model.tracers.z) ./ dry_air()) / amplitude₀,
              z_mass = abs(mass(interior(model.tracers.z)) - Z₀) / Zabs,
              Z₀ = Z₀ / Zabs)
end

@testset "Global mass fixer with a sign-indefinite tracer [$(nameof(typeof(equilibrium)))]" for
        equilibrium in (WarmPhaseEquilibrium(), Breeze.Microphysics.MixedPhaseEquilibrium(FT))
    r = raining_tracer_run(equilibrium, :ExponentialMultirateInfinitesimalStep, 600, 10)
    @test abs(r.Z₀) < 1e-12        # a global mass of zero to rounding
    @test r.rain > 0
    # A factor M₀ / M took the amplitude to 0.28 (warm) or 1.2 (mixed) after one step and to ~1e-5 after two
    @test 0.5 < r.amplitude < 1.5
    @test r.z_mass < 1e-12
    @test r.drift < 1e-12           # the uniform tracer stays uniform
end

# The device mass fixer and the device dry-air carry (the defaults, fused_mass_fixer.jl) against the host reductions
# they replace (`MASS_FIXER[] = :host`, `DRY_AIR_CARRY[] = :host`), on the same state.
#
# Mass fixer: both forms read the same cell masses. The host sums them with a Neumaier compensated sum, the device sums
# each column with the same step and combines the columns in compensated pairs; both are exact to a few eps² of Σ|m|,
# so after the final rounding the global masses agree unless they lie that close to a midpoint, when they differ by
# one ulp. The factor M₀ / M or the share (M₀ - M) / Mᵈ then differs by at most a couple of ulps, and each cell by at
# most one more rounding: a few eps of the largest |ρc|. The bound is 8 eps.
#
# Dry-air carry: the cells that lose dry air compute the same expression in both forms. The others receive
# -mean δ, whose mean is a ratio of two sums of non-negative terms: compensated on the device, pairwise on the host,
# so it differs by at most ~eps log₂(N Nz) ≈ 15 eps relative. That term is about 1e-3 of ρc here (the water change
# δ below is 1e-3 of the water), so it moves ρc by far less than eps relative, and the sum with ρc rounds to at most
# one ulp apart. The bound is 4 eps of the largest |ρc|.
@testset "Device mass fixer and dry-air carry against their host reference" begin
    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    SW = BreezeSpeedyWeatherExt
    HE = Breeze.HydrostaticEquations
    model = spectral_test_model(:mixed_phase_one_moment, :ExponentialMultirateInfinitesimalStep; tracers = (:c, :z))
    test_grid = model.grid
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    ρ = dynamics.density

    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    λ = reshape([test_grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([test_grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    set!(model; u = 0, v = 0, θ = 300, qᵗ = 1e-2 .* (p ./ 1e5) .^ 2 .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2))
    Oceananigans.TimeSteppers.update_state!(model)
    dry_air() = interior(ρ) .- sum(interior(ρq) for ρq in HE.water_densities(model))

    # c: positive, not uniform per unit of dry air (the factor M₀ / M); z: of no clear sign (the share of the dry air)
    interior(model.tracers.c) .= 1e-3 .* dry_air() .* (1 .+ cosd.(φ) .* sind.(λ) ./ 10)
    interior(model.tracers.z) .= dry_air() .* cosd.(φ) .* sind.(λ)

    densities = SW.projected_dry_air_densities(model)
    water = SW.projected_water_densities(model)
    @test length(densities) == 2
    @test !isempty(water)
    initial = map(f -> copy(parent(f)), densities)
    initial_interior = map(f -> copy(interior(f)), densities)
    reset!() = foreach((f, a) -> copyto!(parent(f), a), densities, initial)
    result() = map(f -> copy(interior(f)), densities)
    tolerance(host, bound) = bound * eps(FT) * maximum(abs, host)

    # what a projection does to the masses: c gains 1e-3 in places, z gains a positive part
    function perturb!()
        interior(model.tracers.c) .*= 1 .+ 1e-3 .* sind.(3 .* λ) .^ 2
        interior(model.tracers.z) .+= 1e-3 .* dry_air() .* cosd.(φ) .^ 2
        return nothing
    end
    reset!()
    perturb!()
    perturbed = result()

    function fixed_with(mode)
        reset!()
        default = SW.MASS_FIXER[]
        SW.MASS_FIXER[] = mode
        try
            m = zeros(FT, N, Nz)
            r = zeros(FT, N, Nz)
            before = SW.global_mass_fixer_before(test_grid, densities, m, r, water, dynamics, g)
            perturb!()
            SW.restore_global_masses!(m, r, test_grid, densities, before, water, dynamics, g)
        finally
            SW.MASS_FIXER[] = default
        end
        return result()
    end

    host = fixed_with(:host)
    device = fixed_with(:device)
    for (h, d, q) in zip(host, device, perturbed)
        @test maximum(abs, h .- q) > 0   # the fixer acted
        @test maximum(abs, d .- h) ≤ tolerance(h, 8)
    end

    # Dry-air carry: the water before the fill, and a fill that moved 1e-3 of it between the cells (both signs)
    W = sum(interior(ρq) for ρq in water)
    total⁻ = reshape(W .* (1 .+ 1e-3 .* sind.(2 .* λ) .* cosd.(φ)), N, Nz)

    function carried_with(mode)
        reset!()
        default = SW.DRY_AIR_CARRY[]
        SW.DRY_AIR_CARRY[] = mode
        try
            SW.carry_with_dry_air!(model, densities, water, total⁻, zeros(FT, N, Nz), zeros(FT, N, Nz))
        finally
            SW.DRY_AIR_CARRY[] = default
        end
        return result()
    end

    host = carried_with(:host)
    device = carried_with(:device)
    for (h, d, a) in zip(host, device, initial_interior)
        @test maximum(abs, h .- a) > 0   # the carry moved something
        @test maximum(abs, d .- h) ≤ tolerance(h, 4)
    end
    reset!()
end

@testset "Uniform tracer of dry air under SSPRK3 in a flow that rains [mixed phase]" begin
    r = raining_tracer_run(Breeze.Microphysics.MixedPhaseEquilibrium(FT), :SSPRungeKutta3, 300, 10)
    @test r.rain > 0
    @test 0.5 < r.amplitude < 1.5
    @test r.z_mass < 1e-12
    # Known limit (decision 54, review R1-2): ~7e-6 after 10 steps under SSPRK3 (σ 4.9e-6, PLVD 4.6e-6 in
    # longer runs); the exponential multirate step keeps the same tracer to ~6e-15
    @info "SSPRK3 mixed-phase uniform tracer drift" r.drift
    @test r.drift < 1e-4
end

# Implicit-explicit vertical advection of the multirate step (an internal switch of the extension, on by
# default): the part of the vertical mass flux above a Courant number of 1 is advected once per step by a
# backward Euler upwind solve. Thin layers in the middle of the column and a long time step take the
# vertical Courant number past 4. The mass of a tracer and of the dry air are kept, and a tracer that is
# uniform per unit of dry air stays so. Without a face above the limit the step is bitwise the explicit one.
function implicit_advection_test_run(; thin, Δt, steps, vertical_advection, equilibrium)
    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    HE = Breeze.HydrostaticEquations
    previous = BreezeSpeedyWeatherExt.VERTICAL_ADVECTION[]
    BreezeSpeedyWeatherExt.VERTICAL_ADVECTION[] = vertical_advection

    microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT; cloud_formation = SaturationAdjustment(FT; equilibrium))
    pᵗ = 200
    σ = FT[1, 0.85, 0.7, 0.6, 0.5 + 2thin, 0.5 + thin, 0.5, 0.5 - thin, 0.5 - 2thin, 0.4, 0.25, 0.1, 0]
    Nσ = length(σ) - 1
    z = PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ), σ)
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z)
    model = AtmosphereModel(pressure_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, microphysics, timestepper = :ExponentialMultirateInfinitesimalStep, tracers = (:c, :d, :e),
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
    dynamics = model.dynamics
    ρ = dynamics.density
    g = model.thermodynamic_constants.gravitational_acceleration

    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    λ = reshape([pressure_grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([pressure_grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
    u = 20 .* cosd.(φ) .* ones(1, 1, Nσ) .+ 3 .* sind.(3 .* λ) .* cosd.(φ) .^ 2
    set!(model; u, v = 0, θ = T ./ Π, qᵗ = 2e-2 .* (p ./ 1e5) .^ 2 .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2))

    dry_air() = interior(ρ) .- sum(interior(ρq) for ρq in HE.water_densities(model))
    Δσ = reshape(σ[1:end-1] .- σ[2:end], 1, 1, Nσ)
    layer_mass() = Δσ .* (interior(dynamics.surface_pressure) .- pᵗ) ./ g
    mass(ρc) = sum(ρc ./ interior(ρ) .* layer_mass() .* area)

    c₀, d₀ = 1e-3, 7
    interior(model.tracers.c) .= c₀ .* dry_air()
    interior(model.tracers.d) .= d₀ .* dry_air()
    interior(model.tracers.e) .= dry_air() .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2) .* sqrt.(p ./ 1e5)
    Oceananigans.TimeSteppers.update_state!(model)
    E₀ = mass(interior(model.tracers.e))
    D₀ = mass(dry_air())

    # The Courant number of the whole mass flux: the field of the model holds its explicit part
    implicit = dynamics.discretization.implicit_advection
    function courant()
        W = interior(dynamics.vertical_mass_flux)[:, :, 2:Nσ] .+ reshape(implicit.mass_flux[:, 2:Nσ], N, 1, Nσ - 1)
        m = layer_mass()
        return maximum(abs.(W) ./ min.(m[:, :, 1:Nσ-1], m[:, :, 2:Nσ])) * Δt
    end

    ν = zero(FT)
    implicit_steps = 0
    for _ in 1:steps
        time_step!(model, Δt)
        ν = max(ν, courant())
        implicit_steps += implicit.step_active[]
    end

    BreezeSpeedyWeatherExt.VERTICAL_ADVECTION[] = previous

    return (; ν, implicit_steps,
              c = maximum(abs, interior(model.tracers.c) ./ dry_air() ./ c₀ .- 1),
              d = maximum(abs, interior(model.tracers.d) ./ dry_air() ./ d₀ .- 1),
              e = abs(mass(interior(model.tracers.e)) / E₀ - 1),
              dry = abs(mass(dry_air()) / D₀ - 1),
              finite = all(isfinite, interior(model.temperature)),
              state = map(f -> Array(interior(f)), Oceananigans.prognostic_fields(model)))
end

@testset "Implicit-explicit vertical advection at a vertical Courant number of 4" begin
    # Layers of 2.5 hPa at a time step of 1800 s. Mixed phase: the stage microphysics of the warm-phase
    # scheme does not survive these layers at this time step, with or without the scheme.
    mixed = Breeze.Microphysics.MixedPhaseEquilibrium(FT)
    r = implicit_advection_test_run(thin = 2.5e-4, Δt = 1800, steps = 20, vertical_advection = :implicit_explicit, equilibrium = mixed)
    @test r.finite
    @test r.ν ≥ 4
    @test r.implicit_steps == 20
    # Measured: Courant number up to 11.1; 5.7e-15 and 5.8e-15; 2.9e-12; 0
    @test r.c < 1e-12
    @test r.d < 1e-12
    @test r.e < 1e-10
    @test r.dry < 1e-12

    # No face above the limit: the same bits with and without the scheme
    a = implicit_advection_test_run(thin = 0.02, Δt = 600, steps = 10, vertical_advection = :implicit_explicit, equilibrium = WarmPhaseEquilibrium())
    b = implicit_advection_test_run(thin = 0.02, Δt = 600, steps = 10, vertical_advection = :explicit, equilibrium = WarmPhaseEquilibrium())
    @test a.implicit_steps == 0
    @test a.ν < 1
    @test all(a.state[name] == b.state[name] for name in keys(a.state))
end

# The turbulence closure of the moist hydrostatic core on the column grid: `closure =
# TKEBasedTurbulenceClosure()` becomes the `MoistTurbulentMixing` of the model, which mixes the columns
# once per time step, after the precipitation has left. The turbulent kinetic energy is a tracer, carried by
# the spectral transport as a quantity per unit mass.
function turbulent_spectral_test_model(timestepper; tracers = (), σ = collect(σ_faces))
    pᵗ = 200
    z = PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ), σ)
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z)
    return AtmosphereModel(pressure_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                           coriolis = nothing, timestepper, tracers, closure = TKEBasedTurbulenceClosure(FT),
                           microphysics = spectral_test_microphysics(Val(:mixed_phase_one_moment)),
                           formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
end

# Enthalpy, geopotential of the mass at the ground, kinetic energy and turbulent kinetic energy, in J
function total_energy(model)
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    g = constants.gravitational_acceleration
    water = Breeze.HydrostaticEquations.hydrostatic_water_fields(model.microphysics, model.microphysical_fields)
    q = Breeze.Thermodynamics.MoistureMassFractions.(interior(water.qᵛ), interior(water.qˡ), interior(water.qⁱ))
    H = Breeze.Thermodynamics.mixture_heat_capacity.(q, Ref(constants)) .* interior(model.temperature) .-
        Breeze.Thermodynamics.condensate_latent_energy.(q, Ref(constants))
    u, v, _ = model.velocities
    e = interior(model.tracers.ρe) ./ interior(dynamics.density)
    pˢ = interior(dynamics.moisture.total_surface_pressure)
    Δp = reshape(collect(σ_faces[1:end-1] .- σ_faces[2:end]), 1, 1, Nz) .* (pˢ .- 200)
    return sum((H .+ (interior(u) .^ 2 .+ interior(v) .^ 2) ./ 2 .+ e) .* Δp ./ g .* area) +
           sum(interior(dynamics.surface_geopotential) .* pˢ ./ g .* area)
end

@testset "Turbulence closure of moist spectral HydrostaticDynamics" begin
    model = turbulent_spectral_test_model(:ExponentialMultirateInfinitesimalStep)
    # The closure is the column mixing of the model, and nothing is diffused in the stages
    @test model.closure_fields isa Breeze.HydrostaticMoistTurbulence.MoistTurbulentMixing
    @test isnothing(model.closure)
    @test :ρe in keys(model.tracers)
    # A closure is for the moist core: the mixing needs the water and the enthalpy of the column
    @test_throws ArgumentError AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                                               coriolis = nothing, closure = TKEBasedTurbulenceClosure(FT))
end

@testset "Turbulent kinetic energy at rest decays [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)

    model = turbulent_spectral_test_model(timestepper)
    dynamics = model.dynamics
    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    set!(model; u = 0, v = 0, θ = max.(288 .* (p ./ 1e5) .^ 0.19, 210) ./ Π, qᵗ = 5e-3 .* (p ./ 1e5) .^ 4)
    e₀ = 0.1
    interior(model.tracers.ρe) .= e₀ .* interior(dynamics.density)
    Oceananigans.TimeSteppers.update_state!(model)
    E₀ = total_energy(model)
    T₀ = copy(interior(model.temperature))

    Δt = timestepper == :SSPRungeKutta3 ? 300 : 600
    mean_e = [e₀]
    for _ in 1:10
        time_step!(model, Δt)
        e = interior(model.tracers.ρe) ./ interior(dynamics.density)
        # Bounded by what it starts from: no shear makes any, the stratification is stable
        @test all(isfinite, e)
        @test minimum(e) ≥ 0
        @test maximum(e) ≤ e₀
        push!(mean_e, sum(e) / length(e))
    end
    @test all(diff(mean_e) .< 0)
    @test mean_e[end] < e₀ / 10

    # Nothing moves, the dissipated energy is heat, and the energy is kept
    @test maximum(abs, interior(model.velocities.u)) < 1e-9
    @test maximum(interior(model.temperature) .- T₀) > 0
    @test abs(total_energy(model) / E₀ - 1) < 1e-12
end

# A convecting column. A conditionally unstable, nearly saturated atmosphere at rest, uniform on the
# sphere, is heated and moistened from the ground: the closure convects. The mixing is a backward Euler
# step, which removes an instability within a long time step; the buoyancy flux that feeds the turbulent
# kinetic energy is that of the step (`released_buoyancy_productionᶜᶜᶠ`), bounded by the potential energy
# that the stratification holds. With the flux of the initial state held over the step instead, e reaches
# 30 m² s⁻² after one step of 1200 s here and 250 m² s⁻² after a few, with Kᶜ of 10⁵ m² s⁻¹.
# Measured: e ≤ 1.9 m² s⁻², Kᶜ ≤ 6.3e3 m² s⁻¹.
@testset "Turbulent kinetic energy of a convecting column is bounded" begin
    Nσ = 30
    model = turbulent_spectral_test_model(:ExponentialMultirateInfinitesimalStep; σ = collect(range(1, 0, length = Nσ + 1)))
    mixing = model.closure_fields
    dynamics = model.dynamics

    saturation_humidity(T, p) = (eˢ = 610.78 * exp(17.27 * (T - 273.15) / (T - 35.85)); 0.622 * eˢ / (p - 0.378 * eˢ))
    relative_humidity(p) = p > 3e4 ? (6.5e4 < p < 9e4 ? 1.02 : 0.9) : 0.1
    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    # A lapse rate of 7.5 K km⁻¹, steeper than the moist adiabat
    T = max.(300 .* (p ./ 1e5) .^ (287 * 7.5e-3 / 9.81), 200)
    set!(model; u = 0, v = 0, θ = T ./ Π, qᵗ = relative_humidity.(p) .* saturation_humidity.(T, p))
    interior(model.tracers.ρe) .= 0.1 .* interior(dynamics.density)
    interior(mixing.surface_fluxes.vapor_flux) .= 1e-4       # 250 W m⁻² of latent heat
    interior(mixing.surface_fluxes.sensible_heat_flux) .= 50
    interior(mixing.surface_fluxes.surface_temperature) .= 302
    Oceananigans.TimeSteppers.update_state!(model)

    largest_e, largest_K, most_unstable = 0.0, 0.0, 0.0
    for _ in 1:8
        time_step!(model, 1200)
        e = interior(model.tracers.ρe) ./ interior(dynamics.density)
        largest_e = max(largest_e, maximum(e))
        largest_K = max(largest_K, maximum(interior(mixing.closure_fields.Kᶜ)))
        most_unstable = min(most_unstable, minimum(interior(mixing.closure_fields.N²)))
    end

    # It convects and rains
    @test most_unstable < -1e-5
    @test largest_e > 0.5
    @test maximum(interior(dynamics.moisture.ledger.surface_rain)) > 0.5
    # at the scale of a convective layer: w★ of a few m s⁻¹
    @test largest_e < 10
    @test largest_K < 1e4
    @test maximum(interior(model.temperature)) < 303
end

# With mixing, the closure mixes the tracers per unit of dry air, with the dry air that the
# mixing of the water moves between the layers, and the vapor of the ground adds none. Tracers that are
# uniform per unit of dry air stay uniform in a sheared cloudy flow that rains and evaporates from the
# ground; dry air, water and the mass of a tracer that is not uniform are kept, and the mixing step changes
# the energy by what its ledger says came through the ground.
@testset "Uniform tracers and budgets with turbulent mixing [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)

    HE = Breeze.HydrostaticEquations
    model = turbulent_spectral_test_model(timestepper; tracers = (:c, :d, :f))
    mixing = model.closure_fields
    dynamics = model.dynamics
    ρ = dynamics.density
    pressure_grid = model.grid
    g = model.thermodynamic_constants.gravitational_acceleration

    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    λ = reshape([pressure_grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([pressure_grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
    # A zonal flow with waves, sheared in the lowest layers: the closure mixes
    shear = reshape([min(1, sqrt(k / 3)) for k in 1:Nz], 1, 1, Nz)
    u = (20 .* cosd.(φ) .+ 3 .* sind.(3 .* λ) .* cosd.(φ) .^ 2) .* shear
    set!(model; u, v = 0, θ = T ./ Π, qᵗ = 2e-2 .* (p ./ 1e5) .^ 2 .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2))
    interior(model.tracers.ρe) .= 0.5 .* interior(ρ)

    # Exchange with the ground: vapor, heat and stress
    fluxes = mixing.surface_fluxes
    interior(fluxes.vapor_flux) .= 5e-5 .* (1 .+ cosd.(φ) .* cosd.(λ))
    interior(fluxes.sensible_heat_flux) .= 30 .* cosd.(φ)
    interior(fluxes.surface_temperature) .= 290
    interior(fluxes.x_stress) .= -0.1 .* cosd.(φ)

    water() = sum(interior(ρq) for ρq in HE.water_densities(model))
    dry_air() = interior(ρ) .- water()
    Δσ = reshape(collect(σ_faces[1:end-1] .- σ_faces[2:end]), 1, 1, Nz)
    mass(ρc) = sum(ρc ./ interior(ρ) .* Δσ .* (interior(dynamics.surface_pressure) .- 200) ./ g .* area)
    through_ground(field) = sum(interior(field) .* area)

    c₀, d₀ = 1e-3, 7
    interior(model.tracers.c) .= c₀ .* dry_air()
    interior(model.tracers.d) .= d₀ .* dry_air()
    interior(model.tracers.f) .= dry_air() .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2) .* sqrt.(p ./ 1e5)
    Oceananigans.TimeSteppers.update_state!(model)
    F₀ = mass(interior(model.tracers.f))
    D₀ = mass(dry_air())
    W₀ = mass(water())

    Δt = timestepper == :SSPRungeKutta3 ? 300 : 600
    for _ in 1:(timestepper == :SSPRungeKutta3 ? 60 : 100)
        time_step!(model, Δt)
    end

    # It has rained, vapor has come from the ground, the closure has mixed, and the water is not uniform
    rain = through_ground(dynamics.moisture.ledger.surface_rain)
    vapor = through_ground(mixing.ledger.surface_vapor)
    @test maximum(interior(dynamics.moisture.ledger.surface_rain)) > 1
    @test vapor > 0.01 * W₀
    @test maximum(interior(mixing.closure_fields.Kᶜ)) > 1
    @test maximum(abs, interior(model.tracers.c) ./ interior(ρ) ./ c₀ .- 1) > 1e-3

    # Uniform tracers over the run. The backward Euler solve of a column leaves a uniform ratio uniform
    # up to the rounding of its tridiagonal system, which the diffusion number of the faces amplifies
    # (1e-13 in a step where Kᶜ is 1e4 m² s⁻¹): 1e-11 after these steps, against 6e-13 without the
    # closure. The SSPRK3 stepper does not keep a tracer uniform where water falls, with or without the
    # closure (1e-5: the first-order mixed-phase splitting), so the ratio is tested there over the mixing step alone, below.
    if timestepper == :ExponentialMultirateInfinitesimalStep
        @test maximum(abs, interior(model.tracers.c) ./ dry_air() ./ c₀ .- 1) < 1e-10
        @test maximum(abs, interior(model.tracers.d) ./ dry_air() ./ d₀ .- 1) < 1e-10
    end
    @test abs(mass(interior(model.tracers.f)) / F₀ - 1) < 1e-9
    @test abs(mass(dry_air()) / D₀ - 1) < 1e-12
    @test abs(mass(water()) - W₀ + rain - vapor) / W₀ < 1e-11

    # The energy of the mixing step: what the ledger says came through the ground
    ledger = mixing.ledger
    # (the work of the stress is kinetic energy returned as heat in the lowest layer: no energy leaves)
    through() = through_ground(ledger.surface_energy)
    # and a tracer that is uniform per unit of dry air before the step is uniform after it
    interior(model.tracers.c) .= c₀ .* dry_air()
    interior(model.tracers.d) .= d₀ .* dry_air()
    E⁻, S⁻ = total_energy(model), through()
    HE.step_turbulent_mixing!(mixing, model)
    E⁺, S⁺ = total_energy(model), through()
    @test maximum(abs, interior(model.tracers.c) ./ dry_air() ./ c₀ .- 1) < 1e-12
    @test maximum(abs, interior(model.tracers.d) ./ dry_air() ./ d₀ .- 1) < 1e-12
    @test abs(S⁺ - S⁻) > 1e-9 * E⁻
    # Open: with vapor and stress through the ground together the step loses 4e-7 of what crosses the
    # ground (4.6e-12 of the energy; 5e-13 with vapor alone, rounding with heat or stress alone)
    @test abs(E⁺ - E⁻ - (S⁺ - S⁻)) < 1e-5 * abs(S⁺ - S⁻)
    @test abs(E⁺ - E⁻ - (S⁺ - S⁻)) < 1e-11 * E⁻
end

# Rung M5 with the mixed-phase scheme: composition is not heat. Rain and snow fall through an isothermal
# atmosphere at rest, with the sedimentation of the stages alone (no source). The water that leaves a layer
# carries its enthalpy at the temperature of the layer, and so does the dry air that takes its place between
# the layers of the coordinate: no temperature changes, nothing moves, and the surface pressure drops by
# the weight of what reached the ground.
@testset "Rain and snow fall through isothermal air without heating [$species, $timestepper]" for species in (:rain, :snow),
        timestepper in (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)

    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    default = BreezeSpeedyWeatherExt.STAGE_MICROPHYSICS[]
    BreezeSpeedyWeatherExt.STAGE_MICROPHYSICS[] = :sedimentation
    try
        model = spectral_test_model(:mixed_phase_one_moment, timestepper; tracers = (:c,))
        dynamics = model.dynamics
        constants = model.thermodynamic_constants
        g = constants.gravitational_acceleration
        pˢ = dynamics.surface_pressure
        ρ = dynamics.density
        μ = model.microphysical_fields

        # T₀ everywhere, a little vapor, and the condensate in two layers
        T₀ = 280
        qᵛ = 1e-4
        qᶠ = 1e-3
        set!(model; pˢ = 1e5, θ = 300)
        Π = Array(interior(dynamics.exner_function))
        falling = zeros(FT, N, 1, Nz)
        falling[:, :, 5:6] .= qᶠ
        qˡ = species === :rain ? falling : zero(falling)
        qⁱ = species === :snow ? falling : zero(falling)
        θ = similar(Π)
        for k in 1:Nz, i in 1:N
            q = Breeze.Thermodynamics.MoistureMassFractions(qᵛ, qˡ[i, 1, k], qⁱ[i, 1, k])
            θ[i, 1, k] = (Breeze.Thermodynamics.mixture_heat_capacity(q, constants) * T₀ -
                          Breeze.Thermodynamics.condensate_latent_energy(q, constants)) /
                         (Breeze.Thermodynamics.vapor_equivalent_heat_capacity(q, constants) * Π[i, 1, k])
        end
        set!(model; u = 0, v = 0, θ, qᵗ = qᵛ)
        interior(model.formulation.potential_temperature_density) .= θ .* interior(ρ)
        interior(model.moisture_density) .= qᵛ .* interior(ρ)
        interior(μ.ρqʳ) .= qˡ .* interior(ρ)
        interior(μ.ρqˢⁿ) .= qⁱ .* interior(ρ)
        interior(model.tracers.c) .= interior(ρ)
        Oceananigans.TimeSteppers.update_state!(model)

        T = model.temperature
        @test maximum(abs, interior(T) .- T₀) < 1e-6
        condensate() = sum((interior(μ.ρqʳ) .+ interior(μ.ρqˢⁿ)) ./ interior(ρ))
        F₀ = condensate()

        Δt = timestepper === :SSPRungeKutta3 ? 300 : 1200
        for _ in 1:(7200 ÷ Δt)
            time_step!(model, Δt)
        end

        surface_water = interior(dynamics.moisture.ledger.surface_rain)
        @test condensate() < 0.9 * F₀                      # it has fallen
        @test maximum(surface_water) > 0                   # and some of it through the ground
        # Rain crosses several layers per time step: under MIS3C, whose stages are not convex combinations
        # of forward steps, it falls once per time step, after the stages
        @test maximum(abs, interior(T) .- T₀) < 0.02
        @test maximum(abs, interior(model.velocities.u)) < 1e-3
        @test maximum(abs, interior(model.velocities.v)) < 1e-3
        @test maximum(abs, (1e5 .- interior(pˢ)) .- g .* surface_water) < 1e-6
        @test (maximum(interior(pˢ)) - minimum(interior(pˢ))) / 1e5 < 5e-5
        # The tracer follows the dry air that takes the place of the water between the layers, and keeps its
        # mass per unit area in the column where the surface pressure has dropped
        Δσ = reshape(σ_faces[1:end-1] .- σ_faces[2:end], 1, 1, Nz)
        column_tracer = sum(interior(model.tracers.c) ./ interior(ρ) .* Δσ, dims = 3) .* (interior(pˢ) .- 200) ./ (1e5 - 200)
        @test maximum(abs, column_tracer .- 1) < 1e-9
    finally
        BreezeSpeedyWeatherExt.STAGE_MICROPHYSICS[] = default
    end
end

# Implicit-explicit vertical advection on the σ grid: the scalars there are carried by the velocity through the
# coordinate surfaces, which must hold only the explicit part of the mass flux, or the implicit part is carried
# twice. Thin layers and a long time step activate it. A uniform tracer stays uniform (6e-3 after 8 steps when
# the velocity held the whole flux; the same run on a pressure-level grid gives 8e-15), and the mass of the tracer
# is kept.
@testset "Implicit-explicit vertical advection keeps a uniform tracer on the σ grid" begin
    thin = 2.5e-4
    σ_thin = FT[1, 0.85, 0.7, 0.6, 0.5 + 2thin, 0.5 + thin, 0.5, 0.5 - thin, 0.5 - 2thin, 0.4, 0.25, 0.1, 0]
    Nσ = length(σ_thin) - 1
    thin_grid = spectral_column_grid(CPU(), FT; truncation = 31, σ_faces = σ_thin)
    model = AtmosphereModel(thin_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing,
                            timestepper = :ExponentialMultirateInfinitesimalStep, tracers = (:c,))
    dynamics = model.dynamics
    ρ = dynamics.density
    pˢ = dynamics.surface_pressure
    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    λ = reshape([thin_grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([thin_grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
    u = 20 .* cosd.(φ) .* ones(1, 1, Nσ) .+ 3 .* sind.(3 .* λ) .* cosd.(φ) .^ 2
    set!(model; u, v = 0, θ = T ./ Π)
    interior(model.tracers.c) .= interior(ρ)
    Oceananigans.TimeSteppers.update_state!(model)
    Δσ = reshape(σ_thin[1:end-1] .- σ_thin[2:end], 1, 1, Nσ)
    tracer_mass() = sum(interior(model.tracers.c) ./ interior(ρ) .* Δσ .* interior(pˢ) .* area)
    C₀ = tracer_mass()

    implicit_steps = 0
    for _ in 1:8
        time_step!(model, 1800)
        implicit_steps += dynamics.discretization.implicit_advection.step_active[]
    end

    @test implicit_steps ≥ 3
    @test maximum(abs, interior(model.tracers.c) ./ interior(ρ) .- 1) < 1e-12
    @test abs(tracer_mass() / C₀ - 1) < 1e-12
end

# A tracer per unit mass that is not uniform is carried in flux form: its mass is kept, on the σ grid too
@testset "Mass of a tracer of dry air on the σ grid [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)

    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, timestepper, tracers = (:c, :d))
    ρ = model.dynamics.density
    pˢ = model.dynamics.surface_pressure
    λ = reshape([grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    σᶜ = reshape((σ_faces[1:end-1] .+ σ_faces[2:end]) ./ 2, 1, 1, Nz)
    Δσ = reshape(σ_faces[1:end-1] .- σ_faces[2:end], 1, 1, Nz)

    set!(model; pˢ = 1e5, u = 20 .* cosd.(φ) .* ones(1, 1, Nz), v = 0,
                θ = 300 .* σᶜ .^ -0.2 .+ 2 .* cosd.(φ) .^ 2 .* cosd.(λ))
    interior(model.tracers.c) .= interior(ρ)
    interior(model.tracers.d) .= (1 .+ cosd.(φ) .* sind.(λ) .* σᶜ) .* interior(ρ)

    tracer_mass(ρc) = sum(interior(ρc) ./ interior(ρ) .* Δσ .* interior(pˢ) .* area)
    C₀, D₀ = tracer_mass(model.tracers.c), tracer_mass(model.tracers.d)
    d₀ = Array(interior(model.tracers.d) ./ interior(ρ))

    Δt = timestepper === :SSPRungeKutta3 ? 300 : 1200
    for _ in 1:6
        time_step!(model, Δt)
    end

    @test maximum(abs, interior(pˢ) .- 1e5) > 1
    @test maximum(abs, interior(model.tracers.c) ./ interior(ρ) .- 1) < 1e-11
    @test abs(tracer_mass(model.tracers.c) / C₀ - 1) < 1e-12
    @test abs(tracer_mass(model.tracers.d) / D₀ - 1) < 1e-12
    @test maximum(abs, interior(model.tracers.d) ./ interior(ρ) .- d₀) > 1e-6
end

# The spectral core reads the thermodynamic formulation through the interface of the hydrostatic cores
@testset "Formulation interface of the hydrostatic cores" begin
    HE = Breeze.HydrostaticEquations
    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium()))

    pᵗ = 200
    σ = collect(σ_faces)
    z = PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ), σ)
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z)

    dry = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing, timestepper = :SSPRungeKutta3)
    model = AtmosphereModel(pressure_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, timestepper = :SSPRungeKutta3, microphysics,
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))

    @test HE.gravity_wave_names(dry) == (:pˢ, :u, :v, :ρθ)
    @test HE.gravity_wave_names(model) == (:pˢ, :u, :v, :ρθ, :ρqᵉ, :ρqʳ)
    @test HE.flux_carried_value(model.formulation) === model.formulation.potential_temperature
    @test_throws ArgumentError HE.flux_carried_value(nothing)
    @test_throws ArgumentError HE.composition_content(1, 1, 1, pressure_grid, nothing)

    # A warm column that is saturated in its lowest layers and clear above
    dynamics = model.dynamics
    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    T = max.(295 .* (p ./ 1e5) .^ 0.19, 210)
    set!(model; θ = T ./ Π, qᵗ = 2.5e-2 .* (p ./ 1e5) .^ 4)
    qˡ = interior(model.microphysical_fields.qˡ)
    @test maximum(qˡ) > 1e-3
    @test minimum(qˡ) == 0

    # θᵨ = Rᵐ T / (Rᵈ Π) from the temperature is that of the liquid-ice potential temperature
    θᵨ = dynamics.moisture.density_potential_temperature
    from_temperature = similar(θᵨ)
    HE.compute_density_potential_temperature!(from_temperature, nothing, model)
    @test maximum(abs, interior(from_temperature) ./ interior(θᵨ) .- 1) < 1e-12

    # The content of the condensate and the variable without it, in a cloudy cell and in a clear one
    constants = model.thermodynamic_constants
    arguments = (model.formulation, dynamics, constants, model.microphysics, model.microphysical_fields,
                 Breeze.AtmosphereModels.specific_prognostic_moisture(model), model.temperature)
    θ = model.formulation.potential_temperature
    cloudy = argmax(qˡ)
    clear = argmin(qˡ)
    for cell in (cloudy, clear)
        i, j, k = Tuple(cell)
        Λ = HE.composition_content(i, j, k, pressure_grid, arguments...)
        ℒˡ = Breeze.Thermodynamics.liquid_latent_heat(model.temperature[i, j, k], constants)
        @test Λ.vapor == 0
        @test Λ.liquid ≈ ℒˡ / (constants.dry_air.heat_capacity * dynamics.exner_function[i, j, k]) rtol = 0.1
    end

    # The contents of the prognostic densities of water: the moisture of the scheme carries that of cloud
    # liquid where there is cloud and none in clear air, the rain that of liquid
    Λᵉ = zeros(FT, size(pressure_grid)...)
    Λʳ = zeros(FT, size(pressure_grid)...)
    HE.compute_water_density_content!(Λᵉ, model, 1)
    HE.compute_water_density_content!(Λʳ, model, 2)
    for cell in (cloudy, clear)
        i, j, k = Tuple(cell)
        Λ = HE.composition_content(i, j, k, pressure_grid, arguments...)
        @test Λʳ[cell] == Λ.liquid
        @test Λᵉ[cell] == (cell == cloudy ? Λ.liquid : 0)
    end

    # What the filter of the projection reads: a = ∂θᵨ/∂χ of the tangent of the buoyancy, and Σ Λˣ qˣ
    a = zeros(FT, size(pressure_grid)...)
    Λq = zeros(FT, size(pressure_grid)...)
    HE.compute_filter_tangent!(a, Λq, model.formulation, model.microphysics, model)
    tangent = HE.buoyancy_tangent_fields(model)
    HE.compute_buoyancy_tangent!(tangent, model.formulation, model.microphysics, model)
    @test a == interior(tangent.a)
    ρ = interior(dynamics.density)
    @test Λq ≈ Λᵉ .* interior(model.moisture_density) ./ ρ .+ Λʳ .* interior(model.microphysical_fields.ρqʳ) ./ ρ
    @test_throws ArgumentError HE.compute_filter_tangent!(a, Λq, nothing, model.microphysics, model)

    # What the fill of negative water carries: the ratio of the tangents of the buoyancy in the water and in
    # the thermodynamic variable, which is the content of the rain less its loading
    Λᵇ = zeros(FT, size(pressure_grid)...)
    for n in 1:2
        HE.compute_water_density_buoyancy_content!(Λᵇ, model.formulation, model.microphysics, model, n)
        @test Λᵇ ≈ interior(tangent.e[n]) ./ interior(tangent.a) rtol = 1e-13
    end
    @test all(Λᵇ .< Λʳ)
    @test_throws ArgumentError HE.compute_water_density_buoyancy_content!(Λᵇ, nothing, model.microphysics, model, 1)
end

# The tangent of the buoyancy m θᵨ, which the fast operator of moist air acts on, against centered
# differences of the diagnosis of the model: the prognostic variables are perturbed one at a time, the
# state is diagnosed again by `update_state!`, and the difference of m θᵨ is compared, cell by cell, with
# the `tangent` of the unperturbed state applied to the differences of m χ, of the water m qˣ and of the
# surface pressure. Returns the largest relative error over the `checked` cells for each variable.
cloud_condensate(μ) = haskey(μ, :qᶜⁱ) ? Array(interior(μ.qᶜˡ)) .+ Array(interior(μ.qᶜⁱ)) : Array(interior(μ.qᶜˡ))

function buoyancy_tangent_errors(model, tangent, ΔA, ΔB; checked = trues(size(model.grid)...))
    HE = Breeze.HydrostaticEquations
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    water = HE.water_densities(model)
    ρχ = Breeze.AtmosphereModels.thermodynamic_density(model.formulation)
    pˢ = dynamics.surface_pressure
    a = Array(interior(tangent.a))
    e = map(eˣ -> Array(interior(eˣ)), tangent.e)
    sᵖ = Array(interior(tangent.sᵖ))

    # Every evaluation starts from the prognostic state as it is now
    prognostic = values(Oceananigans.prognostic_fields(model))
    saved = map(field -> copy(parent(field)), prognostic)
    restore!() = foreach((field, start) -> copyto!(parent(field), start), prognostic, saved)

    function diagnose()
        Oceananigans.TimeSteppers.update_state!(model)
        m = (ΔA .+ ΔB .* Array(interior(pˢ))) ./ g
        ρ = Array(interior(dynamics.density))
        return (; pˢ = Array(interior(pˢ)),
                  Θ = m .* Array(interior(dynamics.moisture.density_potential_temperature)),
                  X = m .* Array(interior(model.formulation.potential_temperature)),
                  Q = map(ρq -> m .* Array(interior(ρq)) ./ ρ, water),
                  cloud = cloud_condensate(model.microphysical_fields))
    end

    base = diagnose()
    ρ₀ = Array(interior(dynamics.density))
    fields = (ρχ, water..., pˢ)
    amplitudes = (1e-4 .* Array(interior(ρχ)), map(ρq -> 1e-5 .* ρ₀, water)..., fill(20.0, size(interior(pˢ))))

    errors = map(fields, amplitudes) do field, δ
        start = Array(interior(field))
        interior(field) .= start .+ δ
        plus = diagnose()
        restore!()
        interior(field) .= start .- δ
        minus = diagnose()
        restore!()
        ΔΘ = plus.Θ .- minus.Θ
        tangent_ΔΘ = a .* (plus.X .- minus.X) .+ sᵖ .* (plus.pˢ .- minus.pˢ)
        for (eˣ, Q⁺, Q⁻) in zip(e, plus.Q, minus.Q)
            tangent_ΔΘ .+= eˣ .* (Q⁺ .- Q⁻)
        end
        cells = checked .& ((base.cloud .> 0) .== (plus.cloud .> 0) .== (minus.cloud .> 0))
        maximum(abs.(tangent_ΔΘ .- ΔΘ)[cells] ./ abs.(ΔΘ)[cells])
    end
    diagnose()

    return errors
end

@testset "Tangent of the buoyancy, partition held [$(nameof(typeof(test_grid.z)))]" for test_grid in
        (grid, spectral_column_grid(CPU(), FT; truncation = 31,
                                    z = PressureLevelVerticalDiscretization(200 .* (1 .- collect(σ_faces)), collect(σ_faces))))

    HE = Breeze.HydrostaticEquations
    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium()))
    model = AtmosphereModel(test_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, timestepper = :SSPRungeKutta3, microphysics,
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    μ = model.microphysical_fields
    σ = collect(σ_faces)
    pᵗ = test_grid isa PressureLevelGrid ? 200 : 0
    ΔB = reshape(σ[1:end-1] .- σ[2:end], 1, 1, Nz)
    ΔA = - pᵗ .* ΔB

    # No water: the tangent is that of dry air
    set!(model; pˢ = 1e5, θ = 300)
    tangent = HE.buoyancy_tangent_fields(model)
    HE.compute_buoyancy_tangent!(tangent, model.formulation, model.microphysics, model)
    @test all(interior(tangent.a) .== 1)
    @test maximum(abs, interior(tangent.sᵖ)) < 1e-12 * 300 * maximum(ΔB) / constants.gravitational_acceleration

    # A surface pressure and a temperature that vary, clear air with vapor everywhere, rain in some of the
    # layers, and cloud in the lowest layers of the warm columns
    λ = reshape([test_grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([test_grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    set!(model; pˢ = 1e5 .+ 2000 .* sind.(φ) .* cosd.(λ), θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    T = max.(280 .* (p ./ 1e5) .^ 0.19, 210) .+ 15 .* cosd.(φ) .^ 2 .+ 3 .* cosd.(λ)
    set!(model; θ = T ./ Π, qᵗ = (4e-3 .+ 2.2e-2 .* cosd.(φ) .^ 4) .* (p ./ 1e5) .^ 3)
    interior(μ.ρqʳ)[:, :, 2:4] .= 1e-3 .* interior(dynamics.density)[:, :, 2:4] .* (1 .+ cosd.(λ)) ./ 2
    Oceananigans.TimeSteppers.update_state!(model)

    HE.compute_buoyancy_tangent!(tangent, model.formulation, model.microphysics, model, nothing)
    a = Array(interior(tangent.a))
    e = map(eˣ -> Array(interior(eˣ)), tangent.e)
    cloud = cloud_condensate(μ)
    rain = Array(interior(μ.ρqʳ))
    clear = cloud .== 0
    @test count(clear) > N * Nz ÷ 2
    @test count(.!clear) > N ÷ 20
    @test maximum(rain[clear]) > 1e-4

    # Vapor in clear air without rain: a = Rᵐ / Rᵈ and eᵛ = (Rᵛ / Rᵈ - 1) θ, the virtual effect
    Rᵈ = Breeze.Thermodynamics.dry_air_gas_constant(constants)
    Rᵛ = Breeze.Thermodynamics.vapor_gas_constant(constants)
    θ = Array(interior(model.formulation.potential_temperature))
    qᵛ = Array(interior(μ.qᵛ))
    no_condensate = clear .& (rain .== 0)
    @test maximum(abs, (a .- (1 .+ (Rᵛ / Rᵈ - 1) .* qᵛ))[no_condensate]) < 1e-12
    @test maximum(abs, (e[1] ./ θ .- (Rᵛ / Rᵈ - 1))[no_condensate]) < 1e-12

    # Condensate that arrives at the temperature of the cell takes its content Λˡ out of χ: what is left
    # of its sensitivity is the loading, a Λˡ = eˡ + θᵨ Rᵈ / Rᵐ, in clear and in cloudy cells
    arguments = (model.formulation, dynamics, constants, model.microphysics, μ,
                 Breeze.AtmosphereModels.specific_prognostic_moisture(model), model.temperature)
    θᵨ = dynamics.moisture.density_potential_temperature
    rainy = findall(rain .> 0)
    @test maximum(cloud[rainy]) > 1e-4
    @test minimum(cloud[rainy]) == 0
    for cell in (rainy[argmax(cloud[rainy])], rainy[argmin(cloud[rainy])])
        i, j, k = Tuple(cell)
        Λ = HE.composition_content(i, j, k, test_grid, arguments...)
        q = Breeze.Thermodynamics.MoistureMassFractions(qᵛ[i, j, k], μ.qˡ[i, j, k])
        Rᵐ = Breeze.Thermodynamics.mixture_gas_constant(q, constants)
        @test a[i, j, k] * Λ.liquid ≈ e[2][i, j, k] + θᵨ[i, j, k] * Rᵈ / Rᵐ rtol = 1e-10
    end

    # In clear air, with or without rain, the held partition is the partition of the model
    HE.compute_buoyancy_tangent!(tangent, model.formulation, model.microphysics, model, nothing)
    @test Array(interior(tangent.a))[clear] == a[clear]
    ε_θ, ε_moisture, ε_rain, ε_pˢ = buoyancy_tangent_errors(model, tangent, ΔA, ΔB; checked = clear)
    @test ε_θ < 2e-4
    @test ε_moisture < 2e-4
    @test ε_rain < 2e-4
    @test ε_pˢ < 2e-3
end

# In the cloudy cells of a scheme that adjusts to saturation the model diagnoses the buoyancy on the adjusted
# partition, and the tangent follows it: warm cloud on both grids, mixed-phase cloud on the pressure-level grid
@testset "Tangent of the buoyancy, adjusted partition [$phase, $(nameof(typeof(test_grid.z)))]" for (phase, test_grid) in
        ((:warm, grid),
         (:warm, spectral_column_grid(CPU(), FT; truncation = 31,
                                      z = PressureLevelVerticalDiscretization(200 .* (1 .- collect(σ_faces)), collect(σ_faces)))),
         (:mixed, spectral_column_grid(CPU(), FT; truncation = 31,
                                       z = PressureLevelVerticalDiscretization(200 .* (1 .- collect(σ_faces)), collect(σ_faces)))))

    HE = Breeze.HydrostaticEquations
    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    equilibrium = phase == :warm ? WarmPhaseEquilibrium() : Breeze.Microphysics.MixedPhaseEquilibrium(FT)
    # The differences of the diagnosis need an adjustment converged well below them
    solver = SecantSolver(FT; abstol = 1e-11, maxiter = 60)
    microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium, solver))
    model = AtmosphereModel(test_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, timestepper = :SSPRungeKutta3, microphysics,
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
    dynamics = model.dynamics
    μ = model.microphysical_fields
    σ = collect(σ_faces)
    pᵗ = test_grid isa PressureLevelGrid ? 200 : 0
    ΔB = reshape(σ[1:end-1] .- σ[2:end], 1, 1, Nz)
    ΔA = - pᵗ .* ΔB

    # Cloud in the lower layers of the warm and moist columns, rain (and snow) in some of the layers
    λ = reshape([test_grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([test_grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    set!(model; pˢ = 1e5 .+ 2000 .* sind.(φ) .* cosd.(λ), θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    Tˢ, qˢ = phase == :warm ? (280, 2.2e-2) : (255, 5e-3)
    T = max.(Tˢ .* (p ./ 1e5) .^ 0.19, 210) .+ 15 .* cosd.(φ) .^ 2 .+ 3 .* cosd.(λ)
    set!(model; θ = T ./ Π, qᵗ = (qˢ / 5 .+ qˢ .* cosd.(φ) .^ 4) .* (p ./ 1e5) .^ 3)
    interior(μ.ρqʳ)[:, :, 2:4] .= 1e-3 .* interior(dynamics.density)[:, :, 2:4] .* (1 .+ cosd.(λ)) ./ 2
    phase == :mixed && (interior(μ.ρqˢⁿ)[:, :, 1:3] .= 5e-4 .* interior(dynamics.density)[:, :, 1:3] .* (1 .+ sind.(λ)) ./ 2)
    Oceananigans.TimeSteppers.update_state!(model)

    cloud = cloud_condensate(μ)
    cloudy = cloud .> 1e-5
    clear = cloud .== 0
    @test count(cloudy) > N ÷ 20
    T = Array(interior(model.temperature))
    if phase == :mixed
        # Away from the ends of the range of temperature of the mixed phase, where its liquid fraction has a kink
        cloudy .&= (abs.(T .- 273.15) .> 1) .& (abs.(T .- 233.15) .> 1)
        @test count(cloudy .& (T .< 272) .& (T .> 234)) > N ÷ 20
        @test maximum(Array(interior(μ.qᶜⁱ))[cloudy]) > 1e-5
        @test maximum(Array(interior(μ.ρqˢⁿ))[cloudy]) > 0
    end
    @test maximum(Array(interior(μ.ρqʳ))[cloudy]) > 0

    # The tangent of the model in cloud is that of the adjusted partition, which is the default
    tangent = HE.buoyancy_tangent_fields(model)
    HE.compute_buoyancy_tangent!(tangent, model.formulation, model.microphysics, model)
    a = Array(interior(tangent.a))
    e = map(eˣ -> Array(interior(eˣ)), tangent.e)
    sᵖ = Array(interior(tangent.sᵖ))
    # and with the partition held, which is the same elsewhere (before the differences move the state)
    held = HE.buoyancy_tangent_fields(model)
    HE.compute_buoyancy_tangent!(held, model.formulation, model.microphysics, model, nothing)
    aʰ = Array(interior(held.a))
    @test aʰ[clear] == a[clear]
    @test Array(interior(held.sᵖ))[clear] == sᵖ[clear]
    @test all(map((eʰ, eˣ) -> Array(interior(eʰ))[clear] == eˣ[clear], held.e, e))

    errors = buoyancy_tangent_errors(model, tangent, ΔA, ΔB; checked = cloudy)
    @test all(<(2e-4), errors[1:end-1])
    @test errors[end] < 2e-3
    @test all(>(0), a[cloudy])

    # With the partition held the tangent is not that of the model in cloud: a buoyancy larger by about 1 / ζ
    # for the same change of the thermodynamic variable, more so in warm air
    held_errors = buoyancy_tangent_errors(model, held, ΔA, ΔB; checked = cloudy)
    @test held_errors[1] > 0.1
    ratio = aʰ[cloudy] ./ a[cloudy]
    @info "held / adjusted a in cloud" phase extrema(ratio) held_errors errors
    @test minimum(ratio) > 1
    @test maximum(ratio) < 5
    phase == :warm && @test maximum(ratio) > 2
end

# The moist filter at fixed water and the conservative fill of the water.

@testset "Neighbours of the columns of the Gaussian grid" begin
    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing, timestepper = :SSPRungeKutta3)
    neighbours = Array(model.dynamics.discretization.water_fill.neighbours)
    @test neighbours == BreezeSpeedyWeatherExt.ring_neighbours(BreezeSpeedyWeatherExt.speedy_spectral_grid(CPU(), Float64, grid.conformal_mapping, Nz).grid)
    @test size(neighbours, 1) == N
    @test eltype(neighbours) == Int32
    @test all(0 .≤ neighbours .≤ N)
    degree = [count(>(0), neighbours[c, :]) for c in 1:N]
    @test minimum(degree) ≥ 4
    @test maximum(degree) == size(neighbours, 2)
    # No column is its own neighbour, none is listed twice, and the relation is symmetric
    @test all(c ∉ neighbours[c, :] for c in 1:N)
    @test all(allunique(filter(>(0), neighbours[c, :])) for c in 1:N)
    @test all(c ∈ neighbours[n, :] for c in 1:N for n in neighbours[c, :] if n > 0)
    # The neighbours are near: within three mean spacings of the grid
    λ = [grid.λᶜᶜᵃ[i, 1] for i in 1:N]
    φ = [grid.φᶜᶜᵃ[i, 1] for i in 1:N]
    angle(c, n) = acosd(clamp(sind(φ[c]) * sind(φ[n]) + cosd(φ[c]) * cosd(φ[n]) * cosd(λ[c] - λ[n]), -1, 1))
    spacing = sqrt(4π / N) * 180 / π
    @test maximum(angle(c, n) for c in 1:N for n in neighbours[c, :] if n > 0) < 3 * spacing
end

@testset "Fill of negative water [$(nameof(typeof(test_grid.z)))]" for test_grid in
        (grid, spectral_column_grid(CPU(), FT; truncation = 31,
                                    z = PressureLevelVerticalDiscretization(200 .* (1 .- collect(σ_faces)), collect(σ_faces))))

    HE = Breeze.HydrostaticEquations
    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium()))
    model = AtmosphereModel(test_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, timestepper = :SSPRungeKutta3, microphysics,
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
    dynamics = model.dynamics
    fill = dynamics.discretization.water_fill
    neighbours = Array(fill.neighbours)
    ρθ = model.formulation.potential_temperature_density
    ρqᵉ = model.moisture_density
    ρqʳ = model.microphysical_fields.ρqʳ
    T = model.temperature
    θᵨ = dynamics.moisture.density_potential_temperature

    # A warm isothermal atmosphere with a little vapor (no cloud), and rain of 1 g/kg in the middle layers
    set!(model; pˢ = 1e5, θ = 300)
    Π = Array(interior(dynamics.exner_function))
    set!(model; θ = 290 ./ Π, qᵗ = 2e-3)
    ρ = Array(interior(dynamics.density))
    rain = zeros(FT, N, 1, Nz)
    rain[:, 1, 3:6] .= 1e-3
    start = (; ρθ = Array(interior(ρθ)), ρqᵉ = Array(interior(ρqᵉ)), ρqʳ = rain .* ρ)

    # The thickness of the layers of the pressure-level grid follows the state: the volumes are those of
    # the state that is filled
    volumes() = [area[i] * Oceananigans.Operators.Δzᶜᶜᶜ(i, 1, k, test_grid) for i in 1:N, j in 1:1, k in 1:Nz]
    mass(f, volume) = sum(Float64.(Array(interior(f))) .* volume)

    # The state with the water `ρqᵉ` and `ρqʳ`, diagnosed, then filled: what the fill has changed
    function filled(ρqᵉ′, ρqʳ′)
        interior(ρθ) .= start.ρθ
        interior(ρqᵉ) .= ρqᵉ′
        interior(ρqʳ) .= ρqʳ′
        Oceananigans.TimeSteppers.update_state!(model)
        volume = volumes()
        before = (; ρθ = Array(interior(ρθ)), ρqᵉ = Array(interior(ρqᵉ)), ρqʳ = Array(interior(ρqʳ)), T = Array(interior(T)),
                    θᵨ = Array(interior(θᵨ)), X = mass(ρθ, volume), Qᵉ = mass(ρqᵉ, volume), Qʳ = mass(ρqʳ, volume), volume)
        BreezeSpeedyWeatherExt.fill_negative_water!(model)
        after = (; ρθ = Array(interior(ρθ)), ρqᵉ = Array(interior(ρqᵉ)), ρqʳ = Array(interior(ρqʳ)),
                   X = mass(ρθ, volume), Qᵉ = mass(ρqᵉ, volume), Qʳ = mass(ρqʳ, volume))
        Oceananigans.TimeSteppers.update_state!(model)
        return before, (; after..., T = Array(interior(T)), θᵨ = Array(interior(θᵨ)))
    end

    rain_scale = 1e-3 * sum(ρ .* volumes())
    conserves(before, after) = abs(after.Qᵉ / before.Qᵉ - 1) < 1e-13 && abs(after.Qʳ - before.Qʳ) < 1e-13 * rain_scale &&
                               abs(after.X / before.X - 1) < 1e-13

    defaults = (BreezeSpeedyWeatherExt.WATER_FILL[], BreezeSpeedyWeatherExt.WATER_FILL_DIAGNOSTICS[])
    BreezeSpeedyWeatherExt.WATER_FILL_DIAGNOSTICS[] = true
    try
        # 1. Nothing is negative: nothing is done
        before, after = filled(start.ρqᵉ, start.ρqʳ)
        @test after.ρqᵉ == before.ρqᵉ
        @test after.ρqʳ == before.ρqʳ
        @test after.ρθ == before.ρθ
        @test fill.diagnostics.negative == [0, 0]
        @test fill.diagnostics.negative_cells == [0, 0]

        # 2. Negative cells with water above and below them: the column fills them. Vapor in one cell
        # out of 37 at levels 2 to 7, rain at level 4 of one column out of 11.
        ρqᵉ′ = copy(start.ρqᵉ)
        ρqʳ′ = copy(start.ρqʳ)
        for i in 1:N, k in 2:Nz-1
            (i + 5k) % 37 == 0 && (ρqᵉ′[i, 1, k] = - 0.3 * start.ρqᵉ[i, 1, k])
            i % 11 == 0 && k == 4 && (ρqʳ′[i, 1, k] = - 0.2 * start.ρqʳ[i, 1, k])
        end
        before, after = filled(ρqᵉ′, ρqʳ′)
        @test count(<(0), before.ρqᵉ) > 50
        @test count(<(0), before.ρqʳ) > 50
        @test fill.diagnostics.negative_cells == [count(<(0), before.ρqᵉ), count(<(0), before.ρqʳ)]
        @test fill.diagnostics.negative[2] ≈ - sum(min.(before.ρqʳ, 0) .* before.volume)
        @test fill.diagnostics.left_by_columns == [0, 0]
        @test fill.diagnostics.global_scalings == [0, 0]
        @test minimum(after.ρqᵉ) ≥ 0
        @test minimum(after.ρqʳ) ≥ 0
        @test conserves(before, after)
        # The cells that were negative are at zero, and nothing has changed away from them
        @test all(after.ρqᵉ[before.ρqᵉ .< 0] .== 0)
        @test all(after.ρqʳ[before.ρqʳ .< 0] .== 0)
        near(negative) = [any(negative[i, 1, max(k-1, 1):min(k+1, Nz)]) for i in 1:N, j in 1:1, k in 1:Nz]
        away = .!near(before.ρqᵉ .< 0) .& .!near(before.ρqʳ .< 0)
        @test count(away) > N
        @test after.ρqᵉ[away] == before.ρqᵉ[away]
        @test after.ρqʳ[away] == before.ρqʳ[away]
        @test after.ρθ[away] == before.ρθ[away]
        # The water that fills a cell carries what keeps the buoyancy of the cell it leaves: the fluxes are in
        # ρθ, and the density potential temperature stays where it was in the cells that gave. In those that
        # took it moves by the difference of the two tangents, a fraction of what the control below moves.
        changed = (after.ρqᵉ .!= before.ρqᵉ) .| (after.ρqʳ .!= before.ρqʳ)
        @test count(changed) > 100
        @test maximum(abs, after.ρθ[changed] .- before.ρθ[changed]) > 1e-3 * maximum(ρ)
        @test maximum(abs, after.θᵨ .- before.θᵨ) < 0.05
        gave_rain = after.ρqʳ .< before.ρqʳ
        @test count(gave_rain) > 50

        # A control, the content that keeps the temperature: vapor has none, and the cells that gave rain
        # keep their temperature. The loading has moved with the water, and the buoyancy with it.
        BreezeSpeedyWeatherExt.WATER_FILL[] = :content
        before, after = filled(ρqᵉ′, ρqʳ′)
        vapor_only = near(before.ρqᵉ .< 0) .& .!near(before.ρqʳ .< 0)
        @test after.ρθ[vapor_only] == before.ρθ[vapor_only]
        @test minimum(after.ρqʳ) ≥ 0
        @test conserves(before, after)
        @test maximum(abs, after.T[gave_rain] .- before.T[gave_rain]) < 0.02
        @test maximum(abs, after.θᵨ .- before.θᵨ) > 0.1

        # Another, no content: the rain that leaves a cell leaves its latent heat there
        BreezeSpeedyWeatherExt.WATER_FILL[] = :mass
        before, after = filled(ρqᵉ′, ρqʳ′)
        @test after.ρθ == before.ρθ
        @test minimum(after.ρqʳ) ≥ 0
        @test maximum(abs, after.T[gave_rain] .- before.T[gave_rain]) > 0.1
        BreezeSpeedyWeatherExt.WATER_FILL[] = :none
        before, after = filled(ρqᵉ′, ρqʳ′)
        @test after.ρqʳ == before.ρqʳ
        BreezeSpeedyWeatherExt.WATER_FILL[] = :buoyancy

        # 3. Columns whose rain is negative at every level it has: the columns next to them fill them
        ρqʳ′ = copy(start.ρqʳ)
        holes = 40:97:N
        ρqʳ′[holes, 1, :] .*= -0.5
        before, after = filled(start.ρqᵉ, ρqʳ′)
        @test fill.diagnostics.left_by_columns[2] ≈ fill.diagnostics.negative[2]
        @test fill.diagnostics.left_by_rings == [0, 0]
        @test fill.diagnostics.global_scalings == [0, 0]
        @test minimum(after.ρqʳ) ≥ 0
        @test all(after.ρqʳ[holes, 1, :] .== 0)
        @test conserves(before, after)
        touched = falses(N)
        for c in holes
            touched[c] = true
            touched[filter(>(0), neighbours[c, :])] .= true
        end
        @test after.ρqʳ[.!touched, 1, :] == before.ρqʳ[.!touched, 1, :]
        @test after.ρθ[.!touched, 1, :] == before.ρθ[.!touched, 1, :]
        @test all(after.ρqʳ[touched, 1, 3:6] .< before.ρqʳ[touched, 1, 3:6] .|| before.ρqʳ[touched, 1, 3:6] .< 0)
        @test maximum(abs, after.θᵨ .- before.θᵨ) < 0.05
        @test after.ρqᵉ == before.ρqᵉ

        # 4. A neighbour that is asked for more than it holds gives all it has, and what is left negative
        # then is taken from all the rain in proportion: rain in one column out of 50, negative elsewhere
        ρqʳ′ = - 0.01 .* start.ρqʳ
        ρqʳ′[1:50:N, 1, :] .= start.ρqʳ[1:50:N, 1, :]
        before, after = filled(start.ρqᵉ, ρqʳ′)
        @test before.Qʳ > 0
        @test fill.diagnostics.left_by_rings[2] > 0
        @test fill.diagnostics.global_scalings == [0, 1]
        @test minimum(after.ρqʳ) ≥ 0
        @test conserves(before, after)
        @test after.ρqᵉ == before.ρqᵉ

        # More negative rain than rain: all of it goes, and nothing is left negative
        before, after = filled(start.ρqᵉ, start.ρqʳ .* [i % 10 == 0 ? 1 : -1 for i in 1:N])
        @test before.Qʳ < 0
        @test minimum(after.ρqʳ) ≥ 0
        @test maximum(after.ρqʳ) == 0

        # 5. The fill of the batched path (every species in the same kernels, nothing read by the host) against
        # the one above, which is the one that runs when the diagnostics are measured: the columns, the
        # neighbours, the global scaling, and both species negative at once
        column_holes_ρqᵉ = copy(start.ρqᵉ)
        column_holes_ρqʳ = copy(start.ρqʳ)
        for i in 1:N, k in 2:Nz-1
            (i + 5k) % 37 == 0 && (column_holes_ρqᵉ[i, 1, k] = - 0.3 * start.ρqᵉ[i, 1, k])
            i % 11 == 0 && k == 4 && (column_holes_ρqʳ[i, 1, k] = - 0.2 * start.ρqʳ[i, 1, k])
        end
        ring_holes_ρqʳ = copy(start.ρqʳ)
        ring_holes_ρqʳ[40:97:N, 1, :] .*= -0.5
        scarce_ρqʳ = - 0.01 .* start.ρqʳ
        scarce_ρqʳ[1:50:N, 1, :] .= start.ρqʳ[1:50:N, 1, :]
        ring_holes_ρqᵉ = copy(start.ρqᵉ)
        ring_holes_ρqᵉ[15:83:N, 1, :] .*= -0.5
        cases = ((start.ρqᵉ, start.ρqʳ), (column_holes_ρqᵉ, column_holes_ρqʳ), (start.ρqᵉ, ring_holes_ρqʳ),
                 (start.ρqᵉ, scarce_ρqʳ), (ring_holes_ρqᵉ, scarce_ρqʳ),
                 (start.ρqᵉ, start.ρqʳ .* [i % 10 == 0 ? 1 : -1 for i in 1:N]))
        close(a, b, scale) = maximum(abs, a .- b) ≤ 1e-12 * scale
        water() = (; ρθ = Array(interior(ρθ)), ρqᵉ = Array(interior(ρqᵉ)), ρqʳ = Array(interior(ρqʳ)))
        # Both fills of the same diagnosed state (an update of the state of the pressure-level grid changes
        # the thickness of its layers, and the densities with it)
        function filled_by_both(ρqᵉ′, ρqʳ′)
            interior(ρθ) .= start.ρθ
            interior(ρqᵉ) .= ρqᵉ′
            interior(ρqʳ) .= ρqʳ′
            Oceananigans.TimeSteppers.update_state!(model)
            before = water()
            BreezeSpeedyWeatherExt.WATER_FILL_DIAGNOSTICS[] = true
            BreezeSpeedyWeatherExt.fill_negative_water!(model)
            reference = water()
            interior(ρθ) .= before.ρθ
            interior(ρqᵉ) .= before.ρqᵉ
            interior(ρqʳ) .= before.ρqʳ
            BreezeSpeedyWeatherExt.WATER_FILL_DIAGNOSTICS[] = false
            counted = BreezeSpeedyWeatherExt.water_fill_global_scalings(model)
            BreezeSpeedyWeatherExt.fill_negative_water!(model)
            return before, reference, water(), BreezeSpeedyWeatherExt.water_fill_global_scalings(model) .- counted
        end
        for mode in (:buoyancy, :content, :mass), (c, (ρqᵉ′, ρqʳ′)) in enumerate(cases)
            BreezeSpeedyWeatherExt.WATER_FILL[] = mode
            before, reference, batched, scalings = filled_by_both(ρqᵉ′, ρqʳ′)
            @test close(batched.ρqᵉ, reference.ρqᵉ, maximum(abs, start.ρqᵉ))
            @test close(batched.ρqʳ, reference.ρqʳ, maximum(abs, start.ρqʳ))
            @test close(batched.ρθ, reference.ρθ, maximum(abs, start.ρθ))
            @test minimum(batched.ρqᵉ) ≥ 0
            @test minimum(batched.ρqʳ) ≥ 0
            c == 1 && @test batched == before
            c == 2 && @test batched.ρqʳ != before.ρqʳ
            # The steps in which all the water of a species was scaled are counted on the device
            @test scalings == (c ≥ 4 ? [0, 1] : [0, 0])
        end
        BreezeSpeedyWeatherExt.WATER_FILL[] = :buoyancy
    finally
        BreezeSpeedyWeatherExt.WATER_FILL[], BreezeSpeedyWeatherExt.WATER_FILL_DIAGNOSTICS[] = defaults
    end
end

# The projection of moist air filters the density potential temperature at fixed water. In a sector the air
# holds twelve times the vapor of the air around it, and is colder by what gives it the same density: the
# pressure-gradient force sees no edge, and the filter must make none. A filter of the potential
# temperature itself smooths its jump and leaves that of the vapor.
@testset "The projection filters the buoyancy and leaves the water [$variable]" for variable in (:buoyancy, :thermodynamic)
    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium()))
    σ = collect(σ_faces)
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z = PressureLevelVerticalDiscretization(200 .* (1 .- σ), σ))
    model = AtmosphereModel(pressure_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, timestepper = :SSPRungeKutta3, microphysics,
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    Rᵈ = Breeze.Thermodynamics.dry_air_gas_constant(constants)
    Rᵛ = Breeze.Thermodynamics.vapor_gas_constant(constants)

    set!(model; pˢ = 1e5, θ = 300)
    Π = Array(interior(dynamics.exner_function))
    λ = [pressure_grid.λᶜᶜᵃ[i, 1] for i in 1:N]
    φ = [pressure_grid.φᶜᶜᵃ[i, 1] for i in 1:N]
    q = [90 ≤ λ[i] < 270 && abs(φ[i]) ≤ 60 && k ≤ 2 ? 12e-3 : 1e-3 for i in 1:N, j in 1:1, k in 1:Nz]
    set!(model; θ = 300 ./ (1 .+ (Rᵛ / Rᵈ - 1) .* q) ./ Π, qᵗ = q)

    θ = model.formulation.potential_temperature
    θᵨ = dynamics.moisture.density_potential_temperature
    @test maximum(abs, interior(θᵨ) .* Π .- 300) < 1e-9
    @test maximum(interior(θ, :, 1, 1)) - minimum(interior(θ, :, 1, 1)) > 1.5
    @test maximum(abs, interior(model.microphysical_fields.qˡ)) == 0
    θ₀ = Array(interior(θ))
    # The water of a layer is its density times its thickness, which on this grid follows the temperature
    thickness() = [Oceananigans.Operators.Δzᶜᶜᶜ(i, 1, k, pressure_grid) for i in 1:N, j in 1:1, k in 1:Nz]
    water₀ = (Array(interior(model.moisture_density)) .* thickness(), Array(interior(model.microphysical_fields.ρqʳ)))

    default = BreezeSpeedyWeatherExt.FILTERED_VARIABLE[]
    BreezeSpeedyWeatherExt.FILTERED_VARIABLE[] = variable
    try
        BreezeSpeedyWeatherExt.spectral_projection!(model, 1200)
    finally
        BreezeSpeedyWeatherExt.FILTERED_VARIABLE[] = default
    end
    Oceananigans.TimeSteppers.update_state!(model)

    @test Array(interior(model.moisture_density)) .* thickness() ≈ water₀[1] rtol = 1e-13
    @test Array(interior(model.microphysical_fields.ρqʳ)) == water₀[2]
    if variable == :buoyancy
        @test maximum(abs, interior(θ) .- θ₀) < 1e-7
        @test maximum(abs, interior(θᵨ) .* Π .- 300) < 1e-7
    else
        @test maximum(abs, interior(θ) .- θ₀) > 0.1
        @test maximum(abs, interior(θᵨ) .* Π .- 300) > 0.1
    end
end

# The surface pressure is projected on the truncation. The column physics changes the mass of single
# columns (precipitation takes water out, evaporation adds it), and the part of that change outside the
# truncation is in no spectral operator of the dynamics: only the projection can remove it. Here one
# column loses half of its water, as if it had rained there, in an atmosphere at rest. After one
# projection the surface pressure is on the harmonics below the last degree again; the mass of the
# atmosphere and the water of every layer are kept, the dry air takes the difference, and tracers that
# are uniform per unit of dry air stay uniform. The projection of the last degree alone
# (`SURFACE_PRESSURE_PROJECTION[] = :last_degree`, an internal switch of the extension) leaves it there.
@testset "The projection takes the surface pressure back to the truncation [$projection, $(nameof(typeof(test_grid.z)))]" for
        projection in (:truncation, :last_degree),
        (pᵗ, test_grid) in ((0, grid),
                            (200, spectral_column_grid(CPU(), FT; truncation = 31,
                                                       z = PressureLevelVerticalDiscretization(200 .* (1 .- collect(σ_faces)), collect(σ_faces)))))

    HE = Breeze.HydrostaticEquations
    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium()))
    model = AtmosphereModel(test_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, timestepper = :SSPRungeKutta3, microphysics, tracers = (:c, :d),
                            formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
    dynamics = model.dynamics
    op = dynamics.discretization
    pˢ = dynamics.surface_pressure
    ρ = dynamics.density

    # The part of the surface pressure that is not on the harmonics below the last degree, measured with
    # SpeedyTransforms' own transform whatever transform the operator has
    spectral_grid = BreezeSpeedyWeatherExt.speedy_spectral_grid(CPU(), eltype(test_grid), test_grid.conformal_mapping, 1)
    reference_transform = SpeedyWeather.SpectralTransform(spectral_grid)
    surface_grid = zeros(spectral_grid.GridVariable3D, spectral_grid.grid, 1)
    surface_spectrum = zeros(spectral_grid.SpectralVariable3D, spectral_grid.spectrum, 1)
    function outside_truncation()
        surface_grid.data .= view(interior(pˢ), :, 1, 1:1)
        SpeedyWeather.SpeedyTransforms.transform!(surface_spectrum, surface_grid, reference_transform)
        BreezeSpeedyWeatherExt.truncate_last_degree!(surface_spectrum)
        SpeedyWeather.SpeedyTransforms.transform!(surface_grid, surface_spectrum, reference_transform)
        return interior(pˢ)[:, 1, 1] .- vec(surface_grid.data)
    end

    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    λ = reshape([test_grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([test_grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    θ = max.(288 .* (p ./ 1e5) .^ 0.19, 210) ./ Π
    q = 1.5e-2 .* (p ./ 1e5) .^ 2 .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2)
    set!(model; θ, qᵗ = q)
    @test maximum(abs, outside_truncation()) < 1e-6

    # Rain in one column: half of the water of every layer leaves, and the surface pressure with it
    Δσ = reshape(σ_faces[1:end-1] .- σ_faces[2:end], 1, 1, Nz)
    i₀ = argmin(vec(@. abs(φ - 20) + abs(λ - 120)))
    δ = sum(q[i₀, 1, :] .* Δσ[1, 1, :]) * (1e5 - pᵗ) / 2
    interior(pˢ)[i₀, 1, 1] -= δ
    q[i₀, 1, :] .*= (1e5 - pᵗ) / (1e5 - δ - pᵗ) / 2
    set!(model; θ, qᵗ = q)

    water_densities() = sum(interior(ρq) for ρq in HE.water_densities(model))
    layer_mass() = Δσ .* (interior(pˢ) .- pᵗ)
    water() = water_densities() ./ interior(ρ) .* layer_mass()
    dry_air() = interior(ρ) .- water_densities()
    dry_air_mass() = sum(dry_air() ./ interior(ρ) .* layer_mass() .* area)
    mass() = sum(interior(pˢ) .* area)

    c₀, d₀ = 1e-3, 7
    interior(model.tracers.c) .= c₀ .* dry_air()
    interior(model.tracers.d) .= d₀ .* dry_air()
    Oceananigans.TimeSteppers.update_state!(model)

    pˢ₀ = Array(interior(pˢ))
    outside₀ = outside_truncation()
    W₀, D₀, M₀ = water(), dry_air_mass(), mass()
    @test 100 < δ < 1000
    @test abs(outside₀[i₀]) > 0.5δ
    @test sum(W₀[i₀, 1, :]) ≈ δ

    default = BreezeSpeedyWeatherExt.SURFACE_PRESSURE_PROJECTION[]
    BreezeSpeedyWeatherExt.SURFACE_PRESSURE_PROJECTION[] = projection
    try
        BreezeSpeedyWeatherExt.spectral_projection!(model, 1200)
    finally
        BreezeSpeedyWeatherExt.SURFACE_PRESSURE_PROJECTION[] = default
    end
    Oceananigans.TimeSteppers.update_state!(model)

    outside = outside_truncation()
    @info "Projection of the surface pressure" projection pᵗ δ outside₀[i₀] maximum(abs, outside) maximum(abs, interior(pˢ) .- pˢ₀) maximum(abs, water() ./ W₀ .- 1) maximum(abs, interior(model.tracers.c) ./ dry_air() ./ c₀ .- 1) maximum(abs, interior(model.tracers.d) ./ dry_air() ./ d₀ .- 1) (dry_air_mass() / D₀ - 1) (mass() / M₀ - 1)
    if projection === :truncation
        @test maximum(abs, outside) < 1e-6
        @test abs(interior(pˢ)[i₀, 1, 1] - pˢ₀[i₀, 1, 1]) > 0.5δ
    else
        @test abs(outside[i₀]) > 0.5δ
    end
    @test maximum(abs, water() ./ W₀ .- 1) < 1e-12
    @test maximum(abs, interior(model.tracers.c) ./ dry_air() ./ c₀ .- 1) < 1e-12
    @test maximum(abs, interior(model.tracers.d) ./ dry_air() ./ d₀ .- 1) < 1e-12
    @test abs(dry_air_mass() / D₀ - 1) < 1e-12
    @test abs(mass() / M₀ - 1) < 1e-12
end

# The projection is not a source of mass in Float32. An analysis followed by a synthesis returns a uniform
# field times a factor that differs from 1 by the rounding of the transform, always on the same side:
# applied to the whole surface pressure at every step, that is a source of mass of the atmosphere. The
# projection transforms the deviation from the area mean instead. A uniform surface pressure is kept bit
# for bit, and the mean of one with mountains and waves stays within the rounding of its columns.
@testset "The projection of the surface pressure keeps the mass of the atmosphere in Float32" begin
    grid32 = spectral_column_grid(CPU(), Float32; truncation = 31, σ_faces)
    model = AtmosphereModel(grid32; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing, timestepper = :SSPRungeKutta3)
    dynamics = model.dynamics
    pˢ = dynamics.surface_pressure
    project!() = Breeze.HydrostaticEquations.project_surface_pressure!(dynamics.discretization, dynamics)
    mean_pressure() = sum(Float64.(interior(pˢ)[:, 1, 1]) .* area) / sum(area)

    interior(pˢ) .= 101325
    project!()
    @test all(interior(pˢ) .== 101325)

    λ = [grid32.λᶜᶜᵃ[i, 1] for i in 1:N]
    φ = [grid32.φᶜᶜᵃ[i, 1] for i in 1:N]
    interior(pˢ)[:, 1, 1] .= @. 1f5 + 1500 * cosd(φ) * sind(3λ) - 35000 * exp(-((φ - 30)^2 + (λ - 90)^2) / 400)
    project!()
    p₀ = mean_pressure()
    drift = 0.0
    for _ in 1:500
        project!()
        drift = max(drift, abs(mean_pressure() / p₀ - 1))
    end
    @info "Mean surface pressure through 500 projections in Float32" p₀ drift
    @test minimum(interior(pˢ)) < 8f4
    @test drift < 1e-7
end

@testset "Hyperdiffusion time scale scales with the truncation" begin
    τ = Breeze.HydrostaticEquations.default_hyperdiffusion_time_scale
    @test τ(63) == 4 * 3600
    @test τ(31) / 3600 ≈ 11.6 atol = 0.05
    @test τ(42) / 3600 ≈ 7.35 atol = 0.005
    @test τ(127) / 3600 ≈ 1.40 atol = 0.005
    @test τ(255) / 3600 ≈ 0.49 atol = 0.005
    @test τ(126) / τ(63) ≈ 2^-1.5
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing, timestepper = :SSPRungeKutta3)
    @test model.dynamics.discretization.hyperdiffusion_time_scale ≈ 4 * 3600 * (63 / 31)^1.5
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(hyperdiffusion_time_scale = 3600), surface_pressure = 1e5), coriolis = nothing, timestepper = :SSPRungeKutta3)
    @test model.dynamics.discretization.hyperdiffusion_time_scale == 3600
end

@testset "Default time stepper of the spectral dynamics" begin
    ext = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing)
    @test model.timestepper isa ext.ExponentialMultirateInfinitesimalStep
    @test ext.VERTICAL_ADVECTION[] === :implicit_explicit
    set!(model; θ = 300)
    time_step!(model, 1200)
    @test all(isfinite, interior(model.dynamics.surface_pressure))
    @test maximum(abs, interior(model.velocities.u)) < 1e-6
    # The time steppers of Breeze stay available by name
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing, timestepper = :SSPRungeKutta3)
    @test model.timestepper isa Breeze.TimeSteppers.SSPRungeKutta3
end

# The transport scheme is a trait of the type of the momentum advection of the model: every advection
# scheme of Breeze is Eulerian, whose methods are the spectral dynamics as it was. The semi-Lagrangian
# methods come with their advection type and their time stepper.
@testset "Transport scheme of the time stepper [$timestepper]" for timestepper in (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)
    ext = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing, timestepper)
    eulerian = ext.EulerianSpectralTransport()
    semilagrangian = ext.SemiLagrangianTransport()
    @test ext.spectral_transport(model.advection.momentum) === eulerian
    @test ext.spectral_transport(WENO(order = 5)) === eulerian
    @test ext.spectral_transport(model) === eulerian
    @test @inferred(ext.spectral_transport(model)) === eulerian
    @test isnothing(ext.check_transport(eulerian, model.timestepper))
    @test_throws ArgumentError ext.check_transport(semilagrangian, model.timestepper)
    # The semi-Lagrangian transport has its own methods (exercised by its time stepper's tests)
    SL = typeof(semilagrangian)
    @test hasmethod(ext.compute_spectral_derivatives!, Tuple{SL, Any})
    @test hasmethod(ext.set_transport_mass_flux!, Tuple{SL, Any})
    @test hasmethod(ext.add_spectral_dynamics_tendencies!, Tuple{SL, Any, Any})
    @test hasmethod(ext.add_spectral_scalar_transport!, Tuple{SL, Any})
    @test hasmethod(ext.hold_tendency_mass_flux!, Tuple{SL, Any})
end

@testset "set! takes geographic velocities on the column grid" begin
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing, timestepper = :SSPRungeKutta3)
    φ = [grid.φᶜᶜᵃ[i, 1] for i in 1:N]
    u₀ = [20 * cosd(φ[i]) for i in 1:N, j in 1:1, k in 1:Nz]
    v₀ = [5 * sind(2φ[i]) for i in 1:N, j in 1:1, k in 1:Nz]
    set!(model; u = u₀, v = v₀, θ = 300)
    # No rotation: the eastward and northward components are stored as given, in every column
    @test interior(model.velocities.u) ≈ u₀
    @test interior(model.velocities.v) ≈ v₀
    @test !any(isnan, interior(model.velocities.u)) && !any(isnan, interior(model.velocities.v))
end

@testset "SpectralTransform needs the column grid" begin
    rectilinear = RectilinearGrid(CPU(), FT; size = (4, 4, 4), extent = (1, 1, 1))
    @test_throws ArgumentError AtmosphereModel(rectilinear; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing)
end

@testset "The discretization of HydrostaticDynamics on the column grid" begin
    ext = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    @test SpectralTransform() isa SpectralTransform
    @test SpectralTransform(hyperdiffusion_time_scale = 3600, hyperdiffusion_order = 3).hyperdiffusion_order == 3
    @test_throws ArgumentError SpectralTransform(hyperdiffusion_order = 0)
    @test summary(SpectralTransform()) == "SpectralTransform"

    # Without a discretization the dynamics is spectral on the column grid, with the defaults of SpectralTransform()
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(surface_pressure = 1e5), coriolis = nothing)
    @test model.dynamics.discretization isa ext.SpectralHorizontalOperator
    @test model.dynamics.discretization.hyperdiffusion_order == 2
    @test model.timestepper isa ext.ExponentialMultirateInfinitesimalStep

    # and finite volumes on every other grid
    rectilinear = RectilinearGrid(CPU(), FT; size = (4, 4, 4), extent = (1e5, 1e5, 1))
    @test Breeze.HydrostaticEquations.default_discretization(rectilinear) === FiniteVolume()
end

@testset "A Float32 spectral HydrostaticDynamics model is built in Float32" begin
    default = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = Float64
    try
        grid32 = spectral_column_grid(CPU(), Float32; truncation = 31, σ_faces)
        for timestepper in (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)
            model = AtmosphereModel(grid32; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing,
                                    forcing = held_suarez_forcings(), timestepper)
            @test all(f -> eltype(f) == Float32, values(Oceananigans.fields(model)))
            @test all(scheme -> eltype(scheme) == Float32, values(model.advection))
            @test model.thermodynamic_constants.dry_air.heat_capacity isa Float32
            op = model.dynamics.discretization
            for name in fieldnames(typeof(op))
                value = getfield(op, name)
                value isa AbstractFloat && @test value isa Float32
                value isa AbstractArray && @test real(eltype(value)) == Float32
            end
            set!(model; θ = 300)
            time_step!(model, 600)
            time_step!(model, 600)
            @test maximum(abs, interior(model.velocities.u)) < 1f-3
            @test eltype(model.dynamics.surface_pressure) == Float32
        end
    finally
        Oceananigans.defaults.FloatType = default
    end
end

# The stages of the MIS3C-exponential step do not check the state: the update that ends the step does, and
# the time stepper checks again after a step that has thrown
@testset "MIS3C-exponential state validation" begin
    model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                            coriolis = nothing, timestepper = :ExponentialMultirateInfinitesimalStep)
    set!(model; θ = 300)
    validates_state = Breeze.HydrostaticEquations.validates_state
    time_step!(model, 600)
    @test validates_state(model.timestepper)

    # A surface pressure that is not a number: so are the layer masses, through the stages and until
    # the update of the state that ends the step, which stops the integration
    fill!(model.dynamics.surface_pressure, NaN)
    @test_throws DomainError time_step!(model, 600)
    @test validates_state(model.timestepper)
end

@testset "Batched spectral transform against SpeedyTransforms [$ring_grid]" for ring_grid in (:octahedral, :full)
    ext = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    columns = ext.spectral_columns(21, ring_grid)
    ncolumns = 3
    T = ext.BatchedSpectralTransform(CPU(), Float64, columns, ncolumns; radius = 6.371e6)
    spectral_grid = ext.speedy_spectral_grid(CPU(), Float64, columns, ncolumns)
    S = SpeedyWeather.SpectralTransform(spectral_grid)

    f = zeros(spectral_grid.GridVariable3D, spectral_grid.grid, ncolumns)
    f.data .= [sin(i + 0.3k) + 0.1 * cos(7i * k) for i in 1:T.npoints, k in 1:ncolumns]
    s = zeros(spectral_grid.SpectralVariable3D, spectral_grid.spectrum, ncolumns)
    SpeedyWeather.transform!(s, f, S)
    ext.analysis!(T.scratch.spectral, f.data, T, CPU(), ncolumns)
    @test T.scratch.spectral ≈ s.data rtol = 1e-12

    g = zeros(spectral_grid.GridVariable3D, spectral_grid.grid, ncolumns)
    SpeedyWeather.transform!(g, s, S)
    ext.synthesis!(T.scratch.grid, s.data, T, CPU(), ncolumns)
    @test T.scratch.grid ≈ g.data rtol = 1e-12
end

# External drivers call SpeedyWeather's transforms with the transform of the operator: a batched transform
# goes to the SpectralTransform it was built for, the one a :fft model has
@testset "SpeedyWeather's transform! with the batched transform of a model" begin
    ext = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    default = ext.SPECTRAL_TRANSFORM[]
    operator(kind) = try
        ext.SPECTRAL_TRANSFORM[] = kind
        grid = spectral_column_grid(CPU(), Float64; truncation = 21, σ_faces = collect(range(1, 0, length = 5)))
        model = AtmosphereModel(grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5), coriolis = nothing)
        model.dynamics.discretization
    finally
        ext.SPECTRAL_TRANSFORM[] = default
    end
    T = operator(:batched).transform
    S = operator(:fft).transform
    @test T isa ext.BatchedSpectralTransform
    @test ext.speedy_transform(T) isa SpeedyWeather.SpectralTransform
    @test ext.speedy_transform(T) === ext.speedy_transform(T)   # built once

    nlayers = 4
    f = zeros(Float64, S.grid, nlayers)
    f.data .= [sin(i + 0.3k) + 0.1 * cos(7i * k) for i in axes(f.data, 1), k in 1:nlayers]
    sᵀ = zeros(ComplexF64, S.spectrum, nlayers)
    sˢ = zeros(ComplexF64, S.spectrum, nlayers)
    SpeedyWeather.transform!(sᵀ, f, T)
    SpeedyWeather.transform!(sˢ, f, S)
    @test sᵀ.data ≈ sˢ.data rtol = 1e-13

    gᵀ = zeros(Float64, S.grid, nlayers)
    gˢ = zeros(Float64, S.grid, nlayers)
    SpeedyWeather.transform!(gᵀ, sˢ, T)
    SpeedyWeather.transform!(gˢ, sˢ, S)
    @test gᵀ.data ≈ gˢ.data rtol = 1e-13
    SpeedyWeather.transform!(gᵀ, sˢ, T; unscale_coslat = true)
    SpeedyWeather.transform!(gˢ, sˢ, S; unscale_coslat = true)
    @test gᵀ.data ≈ gˢ.data rtol = 1e-13

    @test SpeedyWeather.transform(f, T).data ≈ sˢ.data rtol = 1e-13
end

# The Fourier stage of high truncations (complex FFT plans, shared by the ring lengths) against the Fourier sums
@testset "Batched spectral transform with FFT plans [$ring_grid]" for ring_grid in (:octahedral, :full)
    ext = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    ncolumns = 5
    columns = ext.spectral_columns(21, ring_grid)
    transform(stage) = ext.BatchedSpectralTransform(CPU(), Float64, columns, ncolumns; radius = 6.371e6, fourier_stage = stage)
    Tˢ = transform(:dft)
    T = transform(:fft)
    f = [sin(3p + c) + cos(p * c / 7) for p in 1:T.npoints, c in 1:ncolumns]

    @test isnothing(Tˢ.scratch.fourier_plans)
    sums = zeros(ComplexF64, T.nharmonics, ncolumns)
    ext.analysis!(sums, f, Tˢ, CPU(), ncolumns)
    g_sums = zero(f)
    ext.synthesis!(g_sums, sums, Tˢ, CPU(), ncolumns)

    # The plans are built with the transform, of a concrete type: one for the rings of a length and those
    # of that length over a power of two
    @test isconcretetype(typeof(T.scratch))
    @test T.scratch.fourier_plans isa ext.FourierPlans
    @test length(T.scratch.fourier_plans.forward) == (ring_grid == :full ? 1 : 10) < T.nlat_half

    # Fewer columns than the plans transform: the others are left alone
    for n in (ncolumns, 2)
        ffts = zeros(ComplexF64, T.nharmonics, ncolumns)
        ext.analysis!(ffts, f, T, CPU(), n)
        @test ffts[:, 1:n] ≈ sums[:, 1:n] rtol = 1e-12
        @test all(iszero, ffts[:, n+1:end])
        g_ffts = zero(f)
        ext.synthesis!(g_ffts, sums, T, CPU(), n)
        @test g_ffts[:, 1:n] ≈ g_sums[:, 1:n] rtol = 1e-12
        @test all(iszero, g_ffts[:, n+1:end])
    end

    # The plans follow the scratch when it is widened
    ext.ensure_columns!(T, 2ncolumns)
    @test T.scratch.fourier_plans.columns == T.scratch.max_columns == 2ncolumns
    wide = hcat(f, f)
    ffts = zeros(ComplexF64, T.nharmonics, 2ncolumns)
    ext.analysis!(ffts, wide, T, CPU(), 2ncolumns)
    @test ffts[:, ncolumns+1:end] ≈ sums rtol = 1e-12

    # The automatic choice: the Fourier sums on the CPU, and no plans; the default of a model
    Tᵃ = transform(:auto)
    @test isnothing(Tᵃ.scratch.fourier_plans)
    @test isnothing(ext.fourier_plans(Tᵃ, ncolumns))
    @test ext.BatchedSpectralTransform(CPU(), Float64, columns, 1; radius = 6.371e6).fourier_stage === ext.FOURIER_STAGE[] === :auto
    @test_throws ArgumentError transform(:fftw)

    # The automatic choice plans for all the columns of a scratch where its widest pass takes the plans,
    # else for one, which no pass uses: the plans are rebuilt when a wider scratch takes them
    @test ext.planned_columns(:fft, 48, 5) == 5
    @test ext.planned_columns(:auto, 48, 160) == 1
    @test ext.planned_columns(:auto, 192, 392) == 392
    dormant = ext.build_fourier_plans(T.ring_indices, T.nlat_half, T.scratch.fourier, 1)
    Tᵈ = transform(:auto)
    @test !ext.uses_fourier_plans(Tᵈ, dormant, 1)
    @test ext.widened_plans(dormant, Tᵈ, T.scratch.fourier, 2ncolumns) === dormant
    @test ext.widened_plans(dormant, T, T.scratch.fourier, 2ncolumns).columns == 2ncolumns
    @test !ext.uses_fourier_plans(T, dormant, 2)

    # The cost model of the automatic choice: the plans for many columns of a high truncation
    @test ext.plans_are_faster(192, 392)
    @test !ext.plans_are_faster(192, 1)
    @test !ext.plans_are_faster(48, 160)
end

@testset "Batched spectral dynamics against SpeedyTransforms' transforms [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)

    ext = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    default = ext.SPECTRAL_TRANSFORM[]
    σ = collect(range(1, 0, length = 5))
    σᶜ = (σ[1:end-1] .+ σ[2:end]) ./ 2

    function stepped_state(transform, z_or_σ)
        ext.SPECTRAL_TRANSFORM[] = transform
        small_grid = z_or_σ isa PressureLevelVerticalDiscretization ?
            spectral_column_grid(CPU(), Float64; truncation = 21, z = z_or_σ) :
            spectral_column_grid(CPU(), Float64; truncation = 21, σ_faces = z_or_σ)
        model = AtmosphereModel(small_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                                coriolis = nothing, forcing = held_suarez_forcings(Float64), timestepper,
                                tracers = (:c, :d))
        M = size(small_grid, 1)
        λ = [small_grid.λᶜᶜᵃ[i, 1] for i in 1:M]
        φ = [small_grid.φᶜᶜᵃ[i, 1] for i in 1:M]
        θ = [300 * σᶜ[k]^(-2/7) + 2 * cosd(φ[i]) * sind(2λ[i]) for i in 1:M, _ in 1:1, k in 1:4]
        u = [20 * cosd(φ[i]) * σᶜ[k] + 3 * sind(3λ[i]) * cosd(φ[i])^2 for i in 1:M, _ in 1:1, k in 1:4]
        # The tracers of dry air are in the passes of the mass flux: one uniform per unit mass, one not
        d = [1 + cosd(φ[i]) * sind(2λ[i]) / 2 + σᶜ[k] for i in 1:M, _ in 1:1, k in 1:4]
        set!(model; u, v = 0, θ)
        ρ = interior(model.dynamics.density)
        interior(model.tracers.c) .= ρ
        interior(model.tracers.d) .= ρ .* d
        for _ in 1:3
            time_step!(model, 600)
        end
        return map(f -> Array(interior(f)), (model.dynamics.surface_pressure, model.velocities.u, model.velocities.v,
                                             model.formulation.potential_temperature_density,
                                             model.tracers.c, model.tracers.d, model.dynamics.density))
    end

    try
        for z_or_σ in (σ, PressureLevelVerticalDiscretization(200 .* (1 .- σ), σ))
            batched = stepped_state(:batched, z_or_σ)
            reference = stepped_state(:fft, z_or_σ)
            for (a, b) in zip(batched, reference)
                @test a ≈ b rtol = 1e-9
            end
            @test maximum(abs, batched[2]) > 10
            @test maximum(abs, batched[5] ./ batched[7] .- 1) < 1e-11
            @test maximum(abs, batched[6] ./ batched[7] .- 1) > 0.1
        end
    finally
        ext.SPECTRAL_TRANSFORM[] = default
    end
end

# Moist air: the flux divergences and the flux-form corrections of the densities of water are in the
# passes and the kernels of the mass and of the thermodynamic density, and the switches of the
# prototype ladder take the same paths as field by field
# The last case has cloud: the fast operator acts on the buoyancy through its equilibrium tangent there.
# The last case carries twelve passive tracers with the water: the batched passes take every transported
# density of the model; in the clear case with tracers, the one that is uniform per unit mass stays so
# of the model, however many
@testset "Batched moist spectral dynamics against SpeedyTransforms' transforms [$timestepper, $correction, water correction: $water_correction, q = $q₀, $ntracers tracers]" for
        (timestepper, correction, water_correction, q₀, ntracers) in ((:SSPRungeKutta3, :flux, true, 1e-4, 0),
                                                                      (:ExponentialMultirateInfinitesimalStep, :flux, true, 1e-4, 2),
                                                                      (:ExponentialMultirateInfinitesimalStep, :flux, false, 1e-4, 0),
                                                                      (:ExponentialMultirateInfinitesimalStep, :reference, true, 1e-4, 0),
                                                                      (:ExponentialMultirateInfinitesimalStep, :flux, true, 2e-2, 0),
                                                                      (:ExponentialMultirateInfinitesimalStep, :flux, true, 2e-2, 12))

    ext = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    defaults = (ext.SPECTRAL_TRANSFORM[], ext.FAST_CORRECTION[], ext.WATER_CORRECTION[])
    σ = collect(range(1, 0, length = 5))
    z = PressureLevelVerticalDiscretization(200 .* (1 .- σ), σ)

    tracers = Tuple(Symbol(:c, n) for n in 1:ntracers)

    function stepped_state(transform)
        ext.SPECTRAL_TRANSFORM[] = transform
        microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(Float64;
            cloud_formation = SaturationAdjustment(Float64; equilibrium = WarmPhaseEquilibrium()))
        small_grid = spectral_column_grid(CPU(), Float64; truncation = 21, z)
        model = AtmosphereModel(small_grid; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                                coriolis = nothing, microphysics, timestepper, tracers,
                                formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
        M = size(small_grid, 1)
        set!(model; pˢ = 1e5, θ = 300)
        p = Array(interior(model.dynamics.pressure))
        Π = Array(interior(model.dynamics.exner_function))
        λ = reshape([small_grid.λᶜᶜᵃ[i, 1] for i in 1:M], M, 1, 1)
        φ = reshape([small_grid.φᶜᶜᵃ[i, 1] for i in 1:M], M, 1, 1)
        T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
        u = 20 .* cosd.(φ) .* ones(1, 1, 4) .+ 3 .* sind.(3 .* λ) .* cosd.(φ) .^ 2
        qᵗ = q₀ .* (p ./ 1e5) .^ 2 .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2)
        set!(model; u, v = 0, θ = T ./ Π, qᵗ)
        ρ = Array(interior(model.dynamics.density))
        for (n, name) in enumerate(tracers)
            # The first tracer is uniform per unit mass
            interior(model.tracers[name]) .= n == 1 ? ρ .* 1e-3 : ρ .* 1e-3 .* (1 .+ cosd.(φ) .* sind.(n .* λ) ./ 2) .* (p ./ 1e5) .^ (n / 4)
        end
        for _ in 1:3
            time_step!(model, 600)
        end
        return map(f -> Array(interior(f)), (model.dynamics.surface_pressure, model.velocities.u, model.velocities.v,
                                             model.formulation.potential_temperature_density, model.moisture_density,
                                             model.microphysical_fields.qˡ, values(model.tracers)...,
                                             model.dynamics.density))
    end

    try
        ext.FAST_CORRECTION[] = correction
        ext.WATER_CORRECTION[] = water_correction
        batched = stepped_state(:batched)
        reference = stepped_state(:fft)
        for (a, b) in zip(batched, reference)
            @test a ≈ b rtol = 1e-9
        end
        @test maximum(abs, batched[1] .- 1e5) > 1
        @test maximum(batched[5]) > 2 * minimum(batched[5]) > 0
        @test (maximum(batched[6]) > 1e-4) == (q₀ > 1e-3)
        @test length(batched) == 7 + ntracers
        # Without rain through the ground, which takes mass from the layers and none of the tracer
        ntracers > 0 && q₀ < 1e-3 && @test maximum(abs, batched[7] ./ batched[end] ./ 1e-3 .- 1) < 1e-11
    finally
        ext.SPECTRAL_TRANSFORM[], ext.FAST_CORRECTION[], ext.WATER_CORRECTION[] = defaults
    end
end

# The density of a pressure-level grid is re-diagnosed once for each state (`rediagnose_layer_density!`):
# calls of `update_state!` after the first leave the density, the prognostic densities and every
# diagnostic bitwise as they are, so that a restart, which calls it once more, gives the same state.
@testset "update_state! is idempotent on a pressure-level grid [$scheme]" for scheme in (:dry, :mixed_phase_one_moment)
    model = spectral_test_model(scheme, :SSPRungeKutta3)
    dynamics = model.dynamics
    set!(model; pˢ = 1e5, θ = 300)
    p = Array(interior(dynamics.pressure))
    Π = Array(interior(dynamics.exner_function))
    λ = reshape([model.grid.λᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    φ = reshape([model.grid.φᶜᶜᵃ[i, 1] for i in 1:N], N, 1, 1)
    T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
    u₀ = 20 .* cosd.(φ) .* ones(1, 1, Nz)
    if scheme === :dry
        set!(model; u = u₀, v = 0, θ = T ./ Π)
    else
        set!(model; u = u₀, v = 0, θ = T ./ Π, qᵗ = 1e-3)
    end
    for _ in 1:3
        time_step!(model, 300)
    end

    diagnostics = (; ρ = dynamics.density, θ = model.formulation.potential_temperature,
                     Φ = dynamics.geopotential, ρw = dynamics.vertical_mass_flux)
    snapshot() = Dict(string(name) => copy(interior(field))
                      for (name, field) in pairs(merge(Oceananigans.prognostic_fields(model), diagnostics)))
    snapshots = map(1:3) do _
        Oceananigans.TimeSteppers.update_state!(model)
        snapshot()
    end
    for name in sort(collect(keys(snapshots[1])))
        @test snapshots[2][name] == snapshots[1][name] # bitwise
        @test snapshots[3][name] == snapshots[1][name]
    end
end

# Two SISL models in one process: a hybrid model A, then a model B with other hybrid coefficients (other ΔA, ΔB, Δη, the same
# number of levels). B's construction and first step must not change what A computes. The hybrid rows of the vertical mass density
# used to be a module-level Ref set when a model's workspace was built (at its first step), so stepping B made A use B's rows.
@testset "Two SISL models do not share state" begin
    SISLExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    σ = collect(σ_faces)                       # 9 faces, ground first; both grids have their top at p = 0 and pˢ = 1e5 Pa
    hybrid_a = PressureLevelVerticalDiscretization(zero(σ), σ)                          # p = 1e5 σ
    hybrid_b = PressureLevelVerticalDiscretization(4e4 .* σ .* (1 .- σ), σ .^ 2)        # p = 6e4 σ² + 4e4 σ
    φ = [grid.φᶜᶜᵃ[i, 1] for i in 1:N]
    u₀ = [20 * cosd(φ[i]) * (0.5 + k / Nz) for i in 1:N, j in 1:1, k in 1:Nz]
    v₀ = [5 * sind(2φ[i]) for i in 1:N, j in 1:1, k in 1:Nz]
    θ₀ = [300 + 10 * cosd(2φ[i]) + 2k for i in 1:N, j in 1:1, k in 1:Nz]

    function sisl_model(z)
        g = spectral_column_grid(CPU(), FT; truncation = 31, z)
        model = AtmosphereModel(g; dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                                coriolis = nothing, advection = SISLExt.SemiLagrangian())
        @test model.timestepper isa SISLExt.SemiLagrangianSemiImplicitStep
        set!(model; u = u₀, v = v₀, θ = θ₀)
        return model
    end

    function run_a(with_b)
        A = sisl_model(hybrid_a)
        time_step!(A, 1200)                    # A's workspace exists before B does
        if with_b
            B = sisl_model(hybrid_b)
            time_step!(B, 1200)                # B's workspace is built at its first step
        end
        time_step!(A, 1200); time_step!(A, 1200)
        return Dict(name => copy(Array(interior(f))) for (name, f) in pairs(Oceananigans.prognostic_fields(A)))
    end

    alone = run_a(false)
    shared = run_a(true)
    @test all(isfinite, alone[:ρθ])
    @test maximum(abs, alone[:u]) > 1                   # a flow, so that the trajectories matter
    for name in keys(alone)
        @test shared[name] == alone[name]
    end
end

# The two scalar switches of SISL are read once, when the stepper is built, and carried in its type; the shared update_state! skips the scalar
# tendencies that a pure-trajectory, source-free SISL never reads (AtmosphereModels.uses_scalar_tendencies)
@testset "SISL scalar mode is part of the stepper type" begin
    SISLExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    σ = collect(σ_faces)
    z = PressureLevelVerticalDiscretization(zero(σ), σ)
    build() = AtmosphereModel(spectral_column_grid(CPU(), FT; truncation = 31, z);
                              dynamics = HydrostaticDynamics(discretization = SpectralTransform(), surface_pressure = 1e5),
                              coriolis = nothing, advection = SISLExt.SemiLagrangian())
    ts = build().timestepper
    @test ts.scalar_mode isa SISLExt.SISLScalarMode{true, false}
    @test Breeze.AtmosphereModels.uses_scalar_tendencies(ts) === false
    @test SISLExt.check_scalar_mode(ts) === nothing
    SISLExt.SISL_SCALAR_SOURCES[] = true
    try
        @test_throws ArgumentError SISLExt.check_scalar_mode(ts)          # flipped after construction: loud
        ts_sources = build().timestepper                                    # flipped before construction: the new default
        @test ts_sources.scalar_mode isa SISLExt.SISLScalarMode{true, true}
        @test Breeze.AtmosphereModels.uses_scalar_tendencies(ts_sources) === true
    finally
        SISLExt.SISL_SCALAR_SOURCES[] = false
    end
    @test SISLExt.check_scalar_mode(ts) === nothing
end
