include(joinpath(@__DIR__, "setup.jl"))

#####
##### TKEBasedTurbulenceClosure on a YinYangGrid: the halos of the diffusivities, interpolated from the
##### other panel, stay nonnegative next to a sharp jump in the TKE, and a sheared, heated state steps
##### stably, with the panel edges like the interior and like a latitude-longitude twin.
#####

using Breeze
using Breeze.AtmosphereModels: fill_bounded_halo_regions!
using Breeze.TurbulenceClosures: TKE_NAME
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: YinYangGrid
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Units
using Oceananigans.Utils: getregion
using Test

function tke_model(grid)
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); base_pressure = 1e5,
                                    reference_potential_temperature = 300)
    boundary_conditions = (; ρθ = FieldBoundaryConditions(bottom = FluxBoundaryCondition(0.3)))
    model = AtmosphereModel(grid; dynamics, boundary_conditions, closure = TKEBasedTurbulenceClosure(),
                            advection = WENO(order=5))
    θᵢ(λ, φ, z) = 300 + 3e-3 * max(z - 1000, 0) + 0.01 * sind(3λ) * cosd(φ)
    uᵢ(λ, φ, z) = 10 * cosd(φ) * z / 3000
    set!(model; θ = θᵢ, u = uᵢ, ρ = HydrostaticallyBalancedDensity())
    return model
end

panel_minimum(field, r) = minimum(Array(parent(getregion(field, r))))

@testset "TKEBasedTurbulenceClosure on a YinYangGrid" begin
    grid = YinYangGrid(default_arch; size=(48, 16, 16), z=(0, 3kilometers), halo=(3, 3, 3))
    model = tke_model(grid)

    @testset "Nonnegative diffusivity halos next to a jump in the TKE" begin
        # Turbulent bands, 5 m²/s², separated by quiescent air: the 4 × 4 Lagrange interpolation that
        # fills the panel halos overshoots below zero next to each jump
        set!(model.tracers[TKE_NAME], (λ, φ, z) -> ifelse(mod(floor(λ / 10), 2) == 0, 6, 0))
        update_state!(model)

        Kᵘ = model.closure_fields.Kᵘ
        for K in (Kᵘ, model.closure_fields.Kᶜ, model.closure_fields.Kᵉ), r in 1:2
            @test panel_minimum(K, r) ≥ 0
        end

        # The unbounded interpolation does overshoot below zero, so the test above is not vacuous
        fill_halo_regions!(Kᵘ)
        @test min(panel_minimum(Kᵘ, 1), panel_minimum(Kᵘ, 2)) < 0
    end

    @testset "Bounded halo fill stays within the donor range" begin
        # A step between 0 and 6, bounded and unbounded, in the interior and above an immersed bottom
        bottom_grid = ImmersedBoundaryGrid(grid, GridFittedBottom((λ, φ) -> ifelse(sind(4λ) > 0.5, 500, 0)))
        for g in (grid, bottom_grid)
            c = CenterField(g)
            set!(c, (λ, φ, z) -> ifelse(mod(floor(λ / 10), 2) == 0, 6, 0))
            fill_bounded_halo_regions!(c)
            for r in 1:2
                data = Array(parent(getregion(c, r)))
                @test minimum(data) ≥ 0
                @test maximum(data) ≤ 6
            end
            fill_halo_regions!(c)
            @test min(panel_minimum(c, 1), panel_minimum(c, 2)) < 0
        end
    end

    @testset "Sheared, heated state steps stably; edges match the interior and lat-lon" begin
        model = tke_model(grid)
        twin = tke_model(LatitudeLongitudeGrid(default_arch; size=(96, 48, 16), longitude=(0, 360),
                                               latitude=(-80, 80), z=(0, 3kilometers), halo=(3, 3, 3)))
        for _ in 1:10
            time_step!(model, 60)
            time_step!(twin, 60)
        end

        ρe = model.tracers[TKE_NAME]
        for r in 1:2
            @test all(isfinite, Array(parent(getregion(ρe, r))))
            @test all(isfinite, Array(parent(getregion(model.velocities.u, r))))
        end
        @test minimum(ρe) ≥ -1e-6 * maximum(ρe)
        @test maximum(ρe) ≈ maximum(twin.tracers[TKE_NAME]) rtol=0.05

        # The surface TKE of the edge columns is that of the interior: the forcing is zonally uniform
        for r in 1:2
            e = Array(interior(getregion(ρe, r), :, :, 1))
            Nx, Ny = size(e)
            edges = vcat(e[1, :], e[Nx, :], e[:, 1], e[:, Ny])
            @test maximum(edges) ≤ 1.1 * maximum(e[4:Nx-3, 4:Ny-3])
        end
    end
end

@testset "SHOC on a Yin–Yang grid" begin
    grid = YinYangGrid(CPU(), Float64; size=(48, 16, 8), z=(0, 8000), halo=(4, 4, 3))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(); reference_potential_temperature=300)
    closure = Breeze.TurbulenceClosures.SimplifiedHigherOrderClosure(Float64)
    model = AtmosphereModel(grid; dynamics, closure, advection=WENO(order=5))
    set!(model; θ=(λ, φ, z) -> 300 + 0.003z, ρ=HydrostaticallyBalancedDensity())
    time_step!(model, 1.0)
    for r in 1:2
        K = interior(getregion(model.closure_fields.Kᶜ, r))
        @test all(isfinite, K)
        @test minimum(K) ≥ 0
    end
end
