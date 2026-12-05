include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.HydrostaticEquations: spectral_column_grid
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
