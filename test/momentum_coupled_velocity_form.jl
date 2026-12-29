# Momentum-coupled velocity-form vector-invariant momentum advection. Run with `--check-bounds=yes`: the reduced-dimensional
# cases are regressions for reads past a `Flat` direction.
using Test
using Random
using Breeze
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.TimeSteppers: update_state!

schemes(FT) = (MomentumCoupledVelocityVectorInvariant(FT),
               MomentumCoupledVelocityVectorInvariant(FT; vorticity_scheme = Oceananigans.Advection.EnergyConserving(FT)),
               MomentumCoupledVelocityWENOVectorInvariant(FT; order = 5))

function reduced_grid(FT, plane)
    plane === :xy && return RectilinearGrid(CPU(), FT; size = (8, 8), x = (0, 1), y = (0, 1), halo = (4, 4), topology = (Periodic, Periodic, Flat))
    plane === :xz && return RectilinearGrid(CPU(), FT; size = (8, 8), x = (0, 1), z = (0, 1), halo = (4, 4), topology = (Periodic, Flat, Bounded))
    plane === :yz && return RectilinearGrid(CPU(), FT; size = (8, 8), y = (0, 1), z = (0, 1), halo = (4, 4), topology = (Flat, Periodic, Bounded))
    return RectilinearGrid(CPU(), FT; size = (8, 8, 8), extent = (1, 1, 1), halo = (4, 4, 4))
end

@testset "tendencies, $FT, $plane, $(summary(scheme))" for FT in (Float64, Float32), plane in (:xyz, :xy, :xz, :yz),
                                                          scheme in schemes(FT)
    grid = reduced_grid(FT, plane)
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(ExplicitTimeStepping()), momentum_advection = scheme)
    set!(model; ρ = 1, θ = 300)
    Random.seed!(2)
    # both signs of every advecting velocity, and zero
    for f in (model.momentum.ρu, model.momentum.ρv, model.momentum.ρw)
        a = interior(f)
        a .= rand(FT.(-1:1), size(a))
    end
    update_state!(model, [])
    Gⁿ = model.timestepper.Gⁿ
    @test all(isfinite, interior(Gⁿ.ρu)) && all(isfinite, interior(Gⁿ.ρv)) && all(isfinite, interior(Gⁿ.ρw))
end

# Tangential energy of a horizontally uniform column on stretched levels, vertical terms and continuity only
function column_work(FT, scheme)
    grid = RectilinearGrid(CPU(), FT; size = (4, 4, 16), x = (0, 1), y = (0, 1),
                           z = cumsum([0; 0.2 .+ rand(16)]), halo = (4, 4, 4))
    model = AtmosphereModel(grid; dynamics = CompressibleDynamics(ExplicitTimeStepping()), momentum_advection = scheme)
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
    advection = [Breeze.Advection.x_vertical(1, 1, k, grid, model.advection.momentum.velocity_form, ρ, ρw, u) for k in 1:16]
    D = [(Fₖ[k+1] - Fₖ[k]) / Δz[k] for k in 1:16]
    work = [Δz[k] * (-ρₖ[k] * uₖ[k] * advection[k] - D[k] * uₖ[k]^2 / 2) for k in 1:16]
    return sum(work) / sum(abs, work)
end

@testset "column energy, $FT" for FT in (Float64, Float32)
    Random.seed!(1)
    centred, weno = MomentumCoupledVelocityVectorInvariant(FT), MomentumCoupledVelocityWENOVectorInvariant(FT; order = 5)
    @test all(abs(column_work(FT, centred)) < 100eps(FT) for _ in 1:20)
    @test all(column_work(FT, weno) < 100eps(FT) for _ in 1:20)     # upwinding only removes energy
end
