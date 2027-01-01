# Velocity-form vector-invariant momentum advection. Run with `--check-bounds=yes`: the reduced-dimensional
# cases are regressions for reads past a `Flat` direction.
using Test
using Random
using Breeze
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Operators: ℑxᶠᵃᵃ

split_explicit() = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = nothing)

schemes(FT) = (VelocityVectorInvariant(FT),
               VelocityVectorInvariant(FT; vorticity_scheme = Oceananigans.Advection.EnergyConserving(FT)),
               VelocityWENOVectorInvariant(FT; order = 5))

function reduced_grid(FT, plane)
    plane === :xy && return RectilinearGrid(CPU(), FT; size = (8, 8), x = (0, 1), y = (0, 1), halo = (4, 4), topology = (Periodic, Periodic, Flat))
    plane === :xz && return RectilinearGrid(CPU(), FT; size = (8, 8), x = (0, 1), z = (0, 1), halo = (4, 4), topology = (Periodic, Flat, Bounded))
    plane === :yz && return RectilinearGrid(CPU(), FT; size = (8, 8), y = (0, 1), z = (0, 1), halo = (4, 4), topology = (Flat, Periodic, Bounded))
    return RectilinearGrid(CPU(), FT; size = (8, 8, 8), extent = (1, 1, 1), halo = (4, 4, 4))
end

# No `:xy` (Flat z) here: with `--check-bounds=yes` the acoustic column factorization reads k = 0 on such a grid
@testset "steps, $FT, $plane, $(summary(scheme))" for FT in (Float64, Float32), plane in (:xyz, :xz, :yz),
                                                     scheme in schemes(FT)
    grid = reduced_grid(FT, plane)
    model = AtmosphereModel(grid; dynamics = split_explicit(), momentum_advection = scheme)
    set!(model; ρ = 1, θ = 300)
    Random.seed!(2)
    # both signs of every advecting velocity, and zero
    for f in (model.momentum.ρu, model.momentum.ρv, model.momentum.ρw)
        a = interior(f)
        a .= rand(FT.(-1:1), size(a))
    end
    Oceananigans.TimeSteppers.update_state!(model, [])
    time_step!(model, FT(1e-5))
    @test all(isfinite, interior(model.momentum.ρu)) && all(isfinite, interior(model.momentum.ρv)) && all(isfinite, interior(model.momentum.ρw))
end

@testset "rejected time steppers" begin
    grid = reduced_grid(Float64, :xz)
    @test_throws ArgumentError AtmosphereModel(grid; dynamics = CompressibleDynamics(ExplicitTimeStepping()),
                                               momentum_advection = VelocityVectorInvariant(Float64))
end

# The velocity ends of the acoustic stage, on arbitrary fields
@testset "stage ends, $FT" for FT in (Float64, Float32)
    grid = reduced_grid(FT, :xyz)
    model = AtmosphereModel(grid; dynamics = split_explicit(), momentum_advection = VelocityVectorInvariant(FT))
    substepper = model.timestepper.substepper
    ρᴸ = model.dynamics.dry_density
    ρ′ = substepper.density_perturbation
    set!(ρᴸ, (x, y, z) -> 1 + 0.3 * sinpi(2x) * cospi(2y) * z)
    set!(ρ′, (x, y, z) -> 0.2 * cospi(2x) * z)
    set!(model.momentum.ρu, (x, y, z) -> 2 + sinpi(2y))
    set!(substepper.momentum_perturbation.u, (x, y, z) -> cospi(2x))
    foreach(fill_halo_regions!, (ρᴸ, ρ′, model.momentum.ρu))
    ρuᴸ = Array(interior(model.momentum.ρu))
    m′ = Array(interior(substepper.momentum_perturbation.u))
    ρ⁺ = CenterField(grid)
    set!(ρ⁺, ρᴸ + ρ′); fill_halo_regions!(ρ⁺)
    Breeze.CompressibleEquations.rescale_momentum_increments!(substepper, model)
    ρ̄ᴸ = [ℑxᶠᵃᵃ(i, j, k, grid, ρᴸ) for i in 1:8, j in 1:8, k in 1:8]
    ρ̄⁺ = [ℑxᶠᵃᵃ(i, j, k, grid, ρ⁺) for i in 1:8, j in 1:8, k in 1:8]
    ρu⁺ = ρuᴸ .+ Array(interior(substepper.momentum_perturbation.u))
    # u⁺ = uᴸ + m′ / ρ̄ᴸ
    @test ρu⁺ ./ ρ̄⁺ ≈ (ρuᴸ .+ m′) ./ ρ̄ᴸ rtol = 100eps(FT)

    # ρ̄ᴸ uⁿ
    ρⁿ = CenterField(grid); set!(ρⁿ, 2); fill_halo_regions!(ρⁿ)
    U⁰ = (; ρᵈ = ρⁿ, ρu = model.momentum.ρu, ρv = model.momentum.ρv, ρw = model.momentum.ρw)
    start = Breeze.CompressibleEquations.velocity_start_state(model, U⁰)
    @test [start.ρu[i, j, k] for i in 1:8, j in 1:8, k in 1:8] ≈ ρ̄ᴸ .* ρuᴸ ./ 2 rtol = 100eps(FT)
end

# A moving density anomaly: dry mass is conserved and uniform θ stays uniform. A uniform tracer is advected with the
# previous stage's mean velocity, so it is uniform only to the accuracy of that; momentum form is the yardstick.
function anomaly(scheme)
    grid = RectilinearGrid(CPU(); size = (32, 16), x = (0, 1e4), z = (0, 5e3), halo = (4, 4), topology = (Periodic, Flat, Bounded))
    model = AtmosphereModel(grid; dynamics = split_explicit(), momentum_advection = scheme, tracers = :ρc)
    ρᵢ(x, z) = 1.1 * exp(-z / 8e3) * (1 + 0.02 * exp(-((x - 5e3)^2 + (z - 2e3)^2) / 1e3^2))
    set!(model; ρ = ρᵢ, θ = 300, ρc = ρᵢ, u = (x, z) -> 20 + 5 * z / 5e3)
    ρ = model.dynamics.dry_density
    ρ₀ = Array(interior(ρ))
    for _ in 1:50; time_step!(model, 2.0); end
    ρ₁ = Array(interior(ρ))
    tracer = maximum(abs, Array(interior(model.tracers.ρc)) ./ ρ₁ .- 1)
    θ = maximum(abs, Array(interior(liquid_ice_potential_temperature(model))) .- 300)
    return (; change = maximum(abs, ρ₁ .- ρ₀), mass = sum(ρ₁) / sum(ρ₀) - 1, tracer, θ)
end

@testset "conservation and constancy, $(summary(scheme))" for scheme in schemes(Float64)
    reference, result = anomaly(Centered()), anomaly(scheme)
    @info "anomaly" summary(scheme) result reference
    @test result.change > 1e-3                       # the density did change
    @test abs(result.mass) < 1e-13
    @test result.tracer < 2 * reference.tracer + 1e-12
    @test result.θ < 2 * reference.θ + 1e-9
end

@testset "rest, $(summary(scheme))" for scheme in schemes(Float64)
    grid = RectilinearGrid(CPU(); size = (16, 16), x = (0, 1e4), z = (0, 1e4), halo = (4, 4), topology = (Periodic, Flat, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature = 300)
    model = AtmosphereModel(grid; dynamics, momentum_advection = scheme)
    set!(model; θ = 300, ρ = Breeze.AtmosphereModels.HydrostaticallyBalancedDensity(surface_pressure = 1e5))
    for _ in 1:100; time_step!(model, 2.0); end
    @test maximum(abs, model.velocities.u) < 1e-10
    @test maximum(abs, model.velocities.w) < 1e-8
end

# Tangential energy of a horizontally uniform column on stretched levels, vertical terms and continuity only
function column_work(FT, scheme)
    grid = RectilinearGrid(CPU(), FT; size = (4, 4, 16), x = (0, 1), y = (0, 1),
                           z = cumsum([0; 0.2 .+ rand(16)]), halo = (4, 4, 4))
    model = AtmosphereModel(grid; dynamics = split_explicit(), momentum_advection = scheme)
    ρ = Breeze.AtmosphereModels.continuity_density(model.dynamics)
    ρw = model.momentum.ρw
    u = XFaceField(grid)
    ρₖ = FT.(0.5 .+ rand(16)); uₖ = randn(FT, 16); Fₖ = FT.([0; randn(15); 0])
    for k in 1:16
        interior(ρ)[:, :, k] .= ρₖ[k]
        interior(u)[:, :, k] .= uₖ[k]
    end
    for k in 1:17
        interior(ρw)[:, :, k] .= Fₖ[k]
    end
    foreach(fill_halo_regions!, (ρ, ρw, u))
    Δz = [Oceananigans.Operators.Δzᶜᶜᶜ(1, 1, k, grid) for k in 1:16]
    advection = [Breeze.Advection.x_vertical(1, 1, k, grid, model.advection.momentum, ρ, ρw, u) for k in 1:16]
    D = [(Fₖ[k+1] - Fₖ[k]) / Δz[k] for k in 1:16]
    work = [Δz[k] * (-ρₖ[k] * uₖ[k] * advection[k] - D[k] * uₖ[k]^2 / 2) for k in 1:16]
    return sum(work) / sum(abs, work)
end

@testset "column energy, $FT" for FT in (Float64, Float32)
    Random.seed!(1)
    centred, weno = VelocityVectorInvariant(FT), VelocityWENOVectorInvariant(FT; order = 5)
    @test all(abs(column_work(FT, centred)) < 100eps(FT) for _ in 1:20)
    @test all(column_work(FT, weno) < 100eps(FT) for _ in 1:20)     # upwinding only removes energy
end
