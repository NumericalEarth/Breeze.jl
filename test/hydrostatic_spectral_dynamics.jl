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

@testset "HydrostaticSpectralDynamics at rest" begin
    model = AtmosphereModel(grid; dynamics = HydrostaticSpectralDynamics(surface_pressure = 1e5), coriolis = nothing)
    @test model.dynamics isa HydrostaticDynamics
    @test !isnothing(model.dynamics.horizontal_operator)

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

@testset "HydrostaticSpectralDynamics at rest on a pressure-level grid [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)

    # p = pᵗ + σ (pˢ - pᵗ) with the model top at pᵗ = 200 Pa
    pᵗ = 200
    σ = collect(σ_faces)
    z = PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ), σ)
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z)
    @test pressure_grid isa PressureLevelGrid

    model = AtmosphereModel(pressure_grid; dynamics = HydrostaticSpectralDynamics(surface_pressure = 1e5),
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
@testset "MIS3C-exponential fast correction [$correction, $(nameof(typeof(test_grid.z)))]" for correction in (:flux, :reference),
        test_grid in (grid, spectral_column_grid(CPU(), FT; truncation = 31,
                                                 z = PressureLevelVerticalDiscretization(200 .* (1 .- collect(σ_faces)), collect(σ_faces))))

    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    default = BreezeSpeedyWeatherExt.FAST_CORRECTION[]
    BreezeSpeedyWeatherExt.FAST_CORRECTION[] = correction
    try
        model = AtmosphereModel(test_grid; dynamics = HydrostaticSpectralDynamics(surface_pressure = 1e5),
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

# Rung T1a of the moist path: moist air at rest. The water is carried by the spectral flux form with
# the mass flux of continuity; nothing moves, so nothing may change.
@testset "Moist HydrostaticSpectralDynamics at rest [$timestepper]" for timestepper in
        (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)

    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    BreezeSpeedyWeatherExt = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(FT;
        cloud_formation = SaturationAdjustment(FT; equilibrium = WarmPhaseEquilibrium()))

    pᵗ = 200
    σ = collect(σ_faces)
    z = PressureLevelVerticalDiscretization(pᵗ .* (1 .- σ), σ)
    pressure_grid = spectral_column_grid(CPU(), FT; truncation = 31, z)

    model = AtmosphereModel(pressure_grid; dynamics = HydrostaticSpectralDynamics(surface_pressure = 1e5),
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
        model = AtmosphereModel(pressure_grid; dynamics = HydrostaticSpectralDynamics(surface_pressure = 1e5),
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

    dry = AtmosphereModel(grid; dynamics = HydrostaticSpectralDynamics(surface_pressure = 1e5), coriolis = nothing)
    model = AtmosphereModel(pressure_grid; dynamics = HydrostaticSpectralDynamics(surface_pressure = 1e5),
                            coriolis = nothing, microphysics,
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
        @test HE.filtered_thermodynamic_variable(i, j, k, pressure_grid, arguments...) ≈ θ[i, j, k] + Λ.liquid * qˡ[i, j, k]
    end
    i, j, k = Tuple(clear)
    @test HE.filtered_thermodynamic_variable(i, j, k, pressure_grid, arguments...) == θ[i, j, k]
end

@testset "HydrostaticSpectralDynamics needs the column grid" begin
    rectilinear = RectilinearGrid(CPU(), FT; size = (4, 4, 4), extent = (1, 1, 1))
    @test_throws ArgumentError AtmosphereModel(rectilinear; dynamics = HydrostaticSpectralDynamics(), coriolis = nothing)
end

@testset "A Float32 HydrostaticSpectralDynamics model is built in Float32" begin
    default = Oceananigans.defaults.FloatType
    Oceananigans.defaults.FloatType = Float64
    try
        grid32 = spectral_column_grid(CPU(), Float32; truncation = 31, σ_faces)
        for timestepper in (:SSPRungeKutta3, :ExponentialMultirateInfinitesimalStep)
            model = AtmosphereModel(grid32; dynamics = HydrostaticSpectralDynamics(), coriolis = nothing,
                                    forcing = held_suarez_forcings(), timestepper)
            @test all(f -> eltype(f) == Float32, values(Oceananigans.fields(model)))
            @test all(scheme -> eltype(scheme) == Float32, values(model.advection))
            @test model.thermodynamic_constants.dry_air.heat_capacity isa Float32
            op = model.dynamics.horizontal_operator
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
    ext.analysis!(T.spectral, f.data, T, CPU(), ncolumns)
    @test T.spectral ≈ s.data rtol = 1e-12

    g = zeros(spectral_grid.GridVariable3D, spectral_grid.grid, ncolumns)
    SpeedyWeather.transform!(g, s, S)
    ext.synthesis!(T.grid, s.data, T, CPU(), ncolumns)
    @test T.grid ≈ g.data rtol = 1e-12
end

# The Fourier stage of high truncations (FFT plans per ring length) against the Fourier sums
@testset "Batched spectral transform with FFT plans [$ring_grid]" for ring_grid in (:octahedral, :full)
    ext = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    default = ext.FOURIER_STAGE[]
    ncolumns = 5
    columns = ext.spectral_columns(21, ring_grid)
    T = ext.BatchedSpectralTransform(CPU(), Float64, columns, ncolumns; radius = 6.371e6)
    f = [sin(3p + c) + cos(p * c / 7) for p in 1:T.npoints, c in 1:ncolumns]

    try
        ext.FOURIER_STAGE[] = :dft
        sums = zeros(ComplexF64, T.nharmonics, ncolumns)
        ext.analysis!(sums, f, T, CPU(), ncolumns)
        g_sums = zero(f)
        ext.synthesis!(g_sums, sums, T, CPU(), ncolumns)

        # Fewer columns than the plans transform: the others are left alone
        ext.FOURIER_STAGE[] = :fft
        for n in (ncolumns, 2)
            ffts = zeros(ComplexF64, T.nharmonics, ncolumns)
            ext.analysis!(ffts, f, T, CPU(), n)
            @test T.fourier_plans isa ext.FourierPlans
            @test !T.fourier_plans_failed
            @test ffts[:, 1:n] ≈ sums[:, 1:n] rtol = 1e-12
            @test all(iszero, ffts[:, n+1:end])
            g_ffts = zero(f)
            ext.synthesis!(g_ffts, sums, T, CPU(), n)
            @test g_ffts[:, 1:n] ≈ g_sums[:, 1:n] rtol = 1e-12
            @test all(iszero, g_ffts[:, n+1:end])
        end

        # The plans follow the scratch when it is widened
        ext.ensure_columns!(T, 2ncolumns)
        @test isnothing(T.fourier_plans)
        wide = hcat(f, f)
        ffts = zeros(ComplexF64, T.nharmonics, 2ncolumns)
        ext.analysis!(ffts, wide, T, CPU(), 2ncolumns)
        @test ffts[:, ncolumns+1:end] ≈ sums rtol = 1e-12

        # The automatic choice: the Fourier sums on the CPU
        ext.FOURIER_STAGE[] = :auto
        @test !ext.uses_fourier_plans(T, CPU(), ncolumns)
    finally
        ext.FOURIER_STAGE[] = default
    end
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
        model = AtmosphereModel(small_grid; dynamics = HydrostaticSpectralDynamics(Float64; surface_pressure = 1e5),
                                coriolis = nothing, forcing = held_suarez_forcings(Float64), timestepper)
        M = size(small_grid, 1)
        λ = [small_grid.λᶜᶜᵃ[i, 1] for i in 1:M]
        φ = [small_grid.φᶜᶜᵃ[i, 1] for i in 1:M]
        θ = [300 * σᶜ[k]^(-2/7) + 2 * cosd(φ[i]) * sind(2λ[i]) for i in 1:M, _ in 1:1, k in 1:4]
        u = [20 * cosd(φ[i]) * σᶜ[k] + 3 * sind(3λ[i]) * cosd(φ[i])^2 for i in 1:M, _ in 1:1, k in 1:4]
        set!(model; intrinsic_velocities = true, u, v = 0, θ)
        for _ in 1:3
            time_step!(model, 600)
        end
        return map(f -> Array(interior(f)), (model.dynamics.surface_pressure, model.velocities.u, model.velocities.v,
                                             model.formulation.potential_temperature_density))
    end

    try
        for z_or_σ in (σ, PressureLevelVerticalDiscretization(200 .* (1 .- σ), σ))
            batched = stepped_state(:batched, z_or_σ)
            reference = stepped_state(:fft, z_or_σ)
            for (a, b) in zip(batched, reference)
                @test a ≈ b rtol = 1e-9
            end
            @test maximum(abs, batched[2]) > 10
        end
    finally
        ext.SPECTRAL_TRANSFORM[] = default
    end
end

# Moist air: the flux divergences and the flux-form corrections of the densities of water are in the
# passes and the kernels of the mass and of the thermodynamic density, and the switches of the
# prototype ladder take the same paths as field by field
@testset "Batched moist spectral dynamics against SpeedyTransforms' transforms [$timestepper, $correction, water correction: $water_correction]" for
        (timestepper, correction, water_correction) in ((:SSPRungeKutta3, :flux, true),
                                                        (:ExponentialMultirateInfinitesimalStep, :flux, true),
                                                        (:ExponentialMultirateInfinitesimalStep, :flux, false),
                                                        (:ExponentialMultirateInfinitesimalStep, :reference, true))

    ext = Base.get_extension(Breeze, :BreezeSpeedyWeatherExt)
    BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
    defaults = (ext.SPECTRAL_TRANSFORM[], ext.FAST_CORRECTION[], ext.WATER_CORRECTION[])
    σ = collect(range(1, 0, length = 5))
    z = PressureLevelVerticalDiscretization(200 .* (1 .- σ), σ)

    function stepped_state(transform)
        ext.SPECTRAL_TRANSFORM[] = transform
        microphysics = BreezeCloudMicrophysicsExt.OneMomentCloudMicrophysics(Float64;
            cloud_formation = SaturationAdjustment(Float64; equilibrium = WarmPhaseEquilibrium()))
        small_grid = spectral_column_grid(CPU(), Float64; truncation = 21, z)
        model = AtmosphereModel(small_grid; dynamics = HydrostaticSpectralDynamics(Float64; surface_pressure = 1e5),
                                coriolis = nothing, microphysics, timestepper,
                                formulation = LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent()))
        M = size(small_grid, 1)
        set!(model; pˢ = 1e5, θ = 300)
        p = Array(interior(model.dynamics.pressure))
        Π = Array(interior(model.dynamics.exner_function))
        λ = reshape([small_grid.λᶜᶜᵃ[i, 1] for i in 1:M], M, 1, 1)
        φ = reshape([small_grid.φᶜᶜᵃ[i, 1] for i in 1:M], M, 1, 1)
        T = max.(288 .* (p ./ 1e5) .^ 0.19, 210) .+ 2 .* cosd.(φ) .^ 2 .* cosd.(λ)
        u = 20 .* cosd.(φ) .* ones(1, 1, 4) .+ 3 .* sind.(3 .* λ) .* cosd.(φ) .^ 2
        qᵗ = 1e-4 .* (p ./ 1e5) .^ 2 .* (1 .+ cosd.(φ) .* sind.(2 .* λ) ./ 2)
        set!(model; u, v = 0, θ = T ./ Π, qᵗ)
        for _ in 1:3
            time_step!(model, 600)
        end
        return map(f -> Array(interior(f)), (model.dynamics.surface_pressure, model.velocities.u, model.velocities.v,
                                             model.formulation.potential_temperature_density, model.moisture_density))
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
    finally
        ext.SPECTRAL_TRANSFORM[], ext.FAST_CORRECTION[], ext.WATER_CORRECTION[] = defaults
    end
end
