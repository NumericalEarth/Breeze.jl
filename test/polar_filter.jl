include(joinpath(@__DIR__, "setup.jl"))

#####
##### PolarFilter: the zonal factors, what the filter conserves, and a time step that the
##### cells next to the poles would not allow
#####

using Breeze
using Breeze.CompressibleEquations: PolarFilter, materialize_polar_filter, filter_slow_tendency!,
                                    average_polar_scalars!, store_polar_momentum!, filter_polar_momentum_increments!
using Breeze.AtmosphereModels: thermodynamic_density
using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.Units
using Test

global_grid(FT; Nx=72, Ny=36, Nz=4, latitude=(-90, 90)) =
    LatitudeLongitudeGrid(default_arch, FT; size=(Nx, Ny, Nz), halo=(5, 5, 5), longitude=(0, 360), latitude,
                          z=(0, 10kilometers), topology=(Periodic, Bounded, Bounded))

function filtered_model(FT; polar_filter=PolarFilter(latitude=60), kw...)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(; polar_filter); reference_potential_temperature=300)
    return AtmosphereModel(global_grid(FT); dynamics, advection=WENO(), timestepper=:MultirateInfinitesimalStep, kw...)
end

host(field) = Array(interior(field))

# Reproducible values between 0 and 1 without structure in longitude
noise(field, seed) = reshape([eltype(field)(mod(43758.5453 * sin(seed + 12.9898n), 1)) for n in 1:length(field)], size(field))
zonal_sum(a) = dropdims(sum(a, dims=1), dims=1)

@testset "PolarFilter grids [$FT]" for FT in all_float_types()
    filter = PolarFilter(latitude=60)
    box = RectilinearGrid(default_arch, FT; size=(8, 8, 4), extent=(1, 1, 1))
    @test_throws ArgumentError materialize_polar_filter(box, filter)
    @test_throws ArgumentError materialize_polar_filter(global_grid(FT; latitude=(-50, 50)), filter)
    @test_throws ArgumentError materialize_polar_filter(global_grid(FT; latitude=(-90, 70)), filter)
    @test isnothing(materialize_polar_filter(box, nothing))
    @test materialize_polar_filter(global_grid(FT), filter).rows == 6
end

@testset "PolarFilter zonal factors [$FT]" for FT in all_float_types()
    grid = global_grid(FT)
    filter = materialize_polar_filter(grid, PolarFilter(latitude=60))
    Nx, Ny, Nz = size(grid)
    latitudes = Array(φnodes(grid, Center()))

    for m in (0, 1, 7, Nx ÷ 2)
        G = CenterField(grid)
        wave = [cospi(2m * (i - 1) / Nx) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
        set!(G, wave)
        filter_slow_tendency!(filter, grid, G)
        s = [m == 0 || abs(φ) < 60 ? 1.0 : min(1, 2cosd(φ) / sinpi(m / Nx)) for φ in latitudes]
        @test host(G) ≈ wave .* reshape(s, 1, Ny, 1) .^ 2 rtol=100eps(FT)
    end
end

@testset "PolarFilter averages of the scalars [$FT]" for FT in all_float_types()
    model = filtered_model(FT; tracers=(:c, :uniform))
    grid = model.grid
    filter = model.timestepper.substepper.polar_filter

    ρ = model.dynamics.dry_density
    set!(ρ, 1 .+ noise(ρ, 1) ./ 10)
    set!(model.tracers.uniform, 3 .* host(ρ))
    set!(model.tracers.c, noise(model.tracers.c, 2))
    set!(thermodynamic_density(model.formulation), 300 .* host(ρ))

    c⁻ = host(model.tracers.c)
    average_polar_scalars!(filter, model)
    c = host(model.tracers.c)
    @test host(model.tracers.uniform) ≈ 3 .* host(ρ) rtol=100eps(FT)
    @test host(thermodynamic_density(model.formulation)) ≈ 300 .* host(ρ) rtol=100eps(FT)
    @test c[:, 7:30, :] == c⁻[:, 7:30, :]                       # equatorward of the filter
    @test zonal_sum(c) ≈ zonal_sum(c⁻) rtol=1000eps(FT)          # each row keeps its content
    @test maximum(abs, diff(c[:, 1, :], dims=1)) < maximum(abs, diff(c⁻[:, 1, :], dims=1)) / 2
end

@testset "PolarFilter of the momentum change of the column solves [$FT]" for FT in all_float_types()
    model = filtered_model(FT)
    grid = model.grid
    filter = model.timestepper.substepper.polar_filter
    Nx, Ny, Nz = size(grid)
    ρu, ρv, _ = model.momentum
    set!(ρu, noise(ρu, 3))
    set!(ρv, noise(ρv, 4))
    ρu⁻, ρv⁻ = host(ρu), host(ρv)

    # Momentum that the solves leave alone stays as it is, short waves included
    store_polar_momentum!(filter, model)
    filter_polar_momentum_increments!(filter, model)
    @test host(ρu) ≈ ρu⁻ rtol=100eps(FT)
    @test host(ρv) ≈ ρv⁻ rtol=100eps(FT)

    # The zonal mean of the change survives, and its shortest wave is damped
    grid_wave = [FT((-1)^i) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
    store_polar_momentum!(filter, model)
    set!(ρu, ρu⁻ .+ 1 .+ grid_wave)
    filter_polar_momentum_increments!(filter, model)
    δρu = host(ρu) .- ρu⁻
    @test zonal_sum(δρu) ≈ fill(FT(Nx), Ny, Nz) rtol=1000eps(FT)
    s² = (2cosd(Array(φnodes(grid, Center()))[1]))^2
    @test δρu[:, 1, :] .- 1 ≈ s² .* grid_wave[:, 1, :] rtol=1000eps(FT)
    @test δρu[:, 18, :] ≈ 1 .+ grid_wave[:, 18, :] rtol=1000eps(FT)
end

@testset "PolarFilter time step [$FT]" for FT in (Float32,)
    # A 5° grid: the cells next to the poles are 24 km wide, against 278 km at 60°
    unfiltered = filtered_model(FT; polar_filter=nothing).timestepper.substepper
    model = filtered_model(FT; tracers=:c)
    substepper = model.timestepper.substepper
    @test substepper.polar_filter.minimum_zonal_spacing ≈ 2π * model.grid.radius * cosd(60) / 72 rtol=1e-5
    @test isnothing(unfiltered.polar_filter)

    θ(λ, φ, z) = 300 + 2exp(-((φ - 80) / 10)^2) * cosd(λ)
    u(λ, φ, z) = 20cosd(φ)
    set!(model; θ, u, ρ=model.dynamics.reference_state.density, c=(λ, φ, z) -> 1 + cosd(λ) * cosd(φ))

    # The mass and the tracer content are conserved
    volume = [Oceananigans.Operators.Vᶜᶜᶜ(1, j, k, on_architecture(CPU(), model.grid)) for j in 1:36, k in 1:4]
    content(field) = sum(zonal_sum(Float64.(host(field))) .* volume)
    mass, tracer = content(model.dynamics.dry_density), content(model.tracers.c)

    for _ in 1:10
        time_step!(model, 600)
    end

    @test all(isfinite, host(model.velocities.u))
    @test maximum(abs, host(model.velocities.u)) < 60
    @test maximum(abs, host(model.velocities.v)) < 60
    @test content(model.dynamics.dry_density) ≈ mass rtol=1e-5
    @test content(model.tracers.c) ≈ tracer rtol=1e-5
end
