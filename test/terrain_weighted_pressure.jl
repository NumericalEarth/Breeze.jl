include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.CompressibleEquations: with_weighted_terrain_pressure, build_vertical_rhs!,
                                    WeightedPerturbation, pressure_faces, dry_mass_weightedᶠᶜᶜ,
                                    dry_mass_weightedᶜᶠᶜ, ∇ˣp′, ∇ʸp′
using Oceananigans
using Oceananigans.Grids: TwoSided, Connected, Closed
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Test

function check_weighted_pressure(FT, topology)
    Nx, Ny, Nz = 8, 8, 6
    z = TerrainFollowingVerticalDiscretization(collect(range(zero(FT), FT(3000), length=Nz+1));
                                             formulation=LinearDecay())
    grid = RectilinearGrid(default_arch, FT; size=(Nx, Ny, Nz), halo=(4, 4, 4),
                           x=(0, 8000), y=(0, 8000), z, topology)
    materialize_terrain!(grid, (x, y) -> 250 * sinpi(x / 4000) * cospi(y / 4000))
    td = SplitExplicitTimeDiscretization(FT; substeps=6)
    dynamics = CompressibleDynamics(td; reference_potential_temperature=FT(300))
    model = with_weighted_terrain_pressure() do
        AtmosphereModel(grid; dynamics)
    end
    state = model.timestepper.substepper
    gradients = state.perturbation_pressure_gradient
    @test keys(gradients) == (:x, :y)
    @test isnothing(AcousticSubstepper(grid, td).perturbation_pressure_gradient)
    weighted = with_weighted_terrain_pressure(cache=false) do
        AcousticSubstepper(grid, td).perturbation_pressure_gradient
    end
    @test weighted === Val(:weighted)
    old = state.density_potential_temperature_perturbation
    predictor = state.density_potential_temperature_predictor
    coefficient = state.linearization_pressure_coefficient
    set!(old, (x, y, z) -> sinpi(x / 4000) * cospi(z / 3000) + sinpi(y / 4000))
    set!(predictor, (x, y, z) -> cospi(x / 4000) + cospi(y / 4000) * sinpi(z / 3000))
    set!(coefficient, (x, y, z) -> 400 + 13 * cospi(y / 4000) + z / 300)
    fill_halo_regions!((old, predictor, coefficient))
    # Zero the non-pressure terms to isolate the contribution to the actual solve.
    for field in (state.density_perturbation, state.density_predictor, state.momentum_perturbation.w,
                  state.slow_vertical_momentum_tendency)
        fill!(parent(field), zero(FT))
    end
    function rhs(mode, a, b)
        fill!(parent(state.vertical_solver_source_term), FT(NaN))
        build_vertical_rhs!(mode, state, grid, model.dynamics, a+b, b, a, FT(9.81), zero(FT))
        return Array(interior(state.vertical_solver_source_term))
    end
    a, b = FT(0.35), FT(0.65)
    for field in gradients
        fill!(parent(field), FT(NaN))
    end
    initial = map(f -> Array(parent(f)), (old, predictor, coefficient))
    for field in (state.stage_pressure_gradient.x, state.stage_pressure_gradient.y)
        fill!(parent(field), FT(17))
    end
    separate = rhs(nothing, a, b)
    direct = rhs(weighted, a, b)
    cached = rhs(gradients, a, b)
    @test all(isfinite, cached)
    @test all(iszero, cached[:, :, [1, end]])
    @test maximum(abs, separate) > 0
    @test isequal(cached, direct)
    @test maximum(abs, direct .- separate) ≤ 32eps(FT) * maximum(abs, separate)
    @test initial == map(f -> Array(parent(f)), (old, predictor, coefficient))
    for field in (state.stage_pressure_gradient.x, state.stage_pressure_gradient.y)
        @test all(==(FT(17)), Array(parent(field)))
    end

    # Include both boundary faces and the periodic wrap. Check each face
    # independently since interpolation can cancel errors at adjacent faces.
    p = WeightedPerturbation(a, old, b, predictor)
    TX, TY, _ = topology
    @test pressure_faces(TX, Nx) == axes(interior(gradients.x), 1)
    @test pressure_faces(TY, Ny) == axes(interior(gradients.y), 2)
    @allowscalar begin
        for k in 1:Nz, j in 1:Ny, i in pressure_faces(TX, Nx)
            expected = dry_mass_weightedᶠᶜᶜ(i, j, k, grid, model.dynamics, ∇ˣp′, p, coefficient)
            @test gradients.x[i, j, k] ≈ expected
        end
        for k in 1:Nz, j in pressure_faces(TY, Ny), i in 1:Nx
            expected = dry_mass_weightedᶜᶠᶜ(i, j, k, grid, model.dynamics, ∇ʸp′, p, coefficient)
            @test gradients.y[i, j, k] ≈ expected
        end
    end

    # Reuse the same storage with nearly cancelling inputs. Compare on the
    # scale of the two unsummed forces, since their sum can vanish.
    parent(predictor) .= -parent(old) .* (one(FT) - eps(FT))
    scale = maximum(abs, rhs(nothing, one(FT), zero(FT)))
    separate = rhs(nothing, FT(0.5), FT(0.5))
    direct = rhs(weighted, FT(0.5), FT(0.5))
    cached = rhs(gradients, FT(0.5), FT(0.5))
    @test isequal(cached, direct)
    @test maximum(abs, direct .- separate) ≤ 32eps(FT) * scale
    @test maximum(abs, cached) ≤ 32eps(FT) * scale
end

@testset "Weighted terrain pressure" begin
    grid = RectilinearGrid(default_arch; size=(8, 6), extent=(8000, 3000), topology=(Periodic, Flat, Bounded))
    flat = with_weighted_terrain_pressure() do
        AcousticSubstepper(grid, SplitExplicitTimeDiscretization())
    end
    @test isnothing(flat.perturbation_pressure_gradient)
    @test pressure_faces(Flat, 1) == 1:1
    @test pressure_faces(Periodic, 8) == 1:8
    @test pressure_faces(TwoSided{Closed, Connected}, 8) == 1:9
    @test pressure_faces(TwoSided{Connected, Closed}, 8) == 1:9
    @test pressure_faces(TwoSided{Connected, Connected}, 8) == 1:9
    for FT in test_float_types(), topology in test_sweep(((Bounded, Bounded, Bounded), (Periodic, Periodic, Bounded)))
        @testset "$FT $topology" begin
            check_weighted_pressure(FT, topology)
        end
    end
end
