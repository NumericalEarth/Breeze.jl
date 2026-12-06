include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.HydrostaticEquations: spectral_column_grid
using Breeze.PressureLevelDiscretization: PressureLevelVerticalDiscretization, PressureLevelGrid
using Oceananigans
using Oceananigans.TimeSteppers: time_step!
using SpeedyWeather: SpeedyWeather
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
