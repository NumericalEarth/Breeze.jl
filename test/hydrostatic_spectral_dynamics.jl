include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.AtmosphereModels: materialize_dynamics
using Breeze.Forcings: HeldSuarezParameters
using Breeze.HydrostaticEquations: gaussian_latitude_longitude_grid
using Oceananigans
using Oceananigans.TimeSteppers: time_step!
using Oceananigans.Units: day, hour
using SpeedyWeather: SpeedyWeather
using Statistics: mean
using Test

# One grid for the whole file: kernels compile once. T31 is the coarsest truncation SpeedyWeather
# runs routinely; 8 layers, uniform in σ.
const FT = Oceananigans.defaults.FloatType
const truncation = 31
const σ_faces = range(1, 0, length = 9)

# On the CPU: SpeedyWeather's GPU spectral transforms need cuFFT, which the test environment
# does not load. The GPU path is exercised by timing runs.
grid = gaussian_latitude_longitude_grid(CPU(), FT; truncation, σ_faces)
Nλ, Nφ, Nz = size(grid)

@testset "Gaussian LatitudeLongitudeGrid of the spectral core" begin
    # 96 × 48 is the full Gaussian grid of T31 with quadratic alias removal
    @test (Nλ, Nφ, Nz) == (96, 48, 8)

    # Each cell has the area of its Gaussian weight, so the cells tile the sphere to rounding
    cpu_grid = gaussian_latitude_longitude_grid(CPU(), Float64; truncation, σ_faces)
    area = sum(Oceananigans.Operators.Azᶜᶜᶜ(i, j, 1, cpu_grid) for i in 1:Nλ, j in 1:Nφ)
    @test area ≈ 4π * cpu_grid.radius^2 rtol=1e-10

    # The cell centers lie within a small fraction of a cell of the Gaussian latitudes
    φᶜ = Array(φnodes(cpu_grid, Center()))
    φᵍ = reverse(SpeedyWeather.RingGrids.get_latd(SpeedyWeather.FullGaussianGrid, Nφ ÷ 2))
    Δφ = 180 / Nφ
    @test maximum(abs, φᶜ .- φᵍ) < 0.05Δφ

    # z = 1 - σ
    @test Array(znodes(cpu_grid, Face())) ≈ 1 .- collect(σ_faces)
end

@testset "HydrostaticSpectralDynamics construction" begin
    dynamics = HydrostaticSpectralDynamics(FT)
    @test dynamics.spectral_model === nothing
    @test_throws ArgumentError HydrostaticSpectralDynamics(FT; implicit_centering = 0.3)

    # A grid that is not a full Gaussian grid
    bad_grid = LatitudeLongitudeGrid(CPU(), FT; size = (10, 10, 2), longitude = (0, 360),
                                     latitude = (-80, 80), z = (0, 1))
    @test_throws ArgumentError materialize_dynamics(dynamics, bad_grid, nothing, nothing)
end

#####
##### Held and Suarez (1994) on the spectral core
#####
#
# The grid-point state on the Oceananigans grid mirrors the spectral core's grid, the Held–Suarez
# tendencies computed there with Oceananigans kernels reach the spectral core, and the
# semi-implicit leapfrog stays stable at the long time step of a spectral model (40 minutes at
# T31, which is ~ 3 times the explicit gravity-wave limit).

@testset "Held–Suarez on HydrostaticSpectralDynamics" begin
    Δt = 2400

    unforced = materialize_dynamics(HydrostaticSpectralDynamics(FT), grid, nothing, nothing)
    forced = materialize_dynamics(HydrostaticSpectralDynamics(FT; forcing = HeldSuarezParameters()),
                                  grid, nothing, nothing)

    @test forced.grid_state.T.grid === grid

    # The mirrored grid-point state is the spectral core's: compare the lowest layer at one column
    vars = forced.spectral_model.variables
    T_speedy = Array(SpeedyWeather.get_step(vars.grid.temperature, 2).data)
    T_breeze = Array(interior(forced.grid_state.T))
    i, j = 7, 11
    ij = i + (Nφ - j) * Nλ
    @test T_breeze[i, j, 1] == T_speedy[ij, Nz]
    @test T_breeze[i, j, Nz] == T_speedy[ij, 1]

    mean_surface_pressure(d) = mean(Array(interior(d.grid_state.pˢ)))
    pˢ₀ = mean_surface_pressure(forced)

    Nsteps = round(Int, 2day / Δt)
    for n in 1:Nsteps
        time_step!(unforced, Δt)
        time_step!(forced, Δt)
    end

    for d in (unforced, forced)
        for name in (:u, :v, :T, :pˢ)
            @test all(isfinite, Array(interior(d.grid_state[name])))
        end
        @test maximum(abs, Array(interior(d.grid_state.u))) < 100
    end

    # Surface pressure (the dry mass) is conserved to a small fraction by the spectral core
    @test mean_surface_pressure(forced) ≈ pˢ₀ rtol=1e-3

    # The forcing acts: the Held–Suarez friction slows the lowest layer relative to the unforced run,
    # and the relaxation cools the polar surface toward its equilibrium temperature (~ 255 K)
    u_forced = Array(interior(forced.grid_state.u))[:, :, 1]
    u_unforced = Array(interior(unforced.grid_state.u))[:, :, 1]
    @test mean(abs, u_forced) < mean(abs, u_unforced)

    T_forced = Array(interior(forced.grid_state.T))[:, :, 1]
    T_unforced = Array(interior(unforced.grid_state.T))[:, :, 1]
    @test mean(T_forced[:, 1:2]) < mean(T_unforced[:, 1:2])
end
