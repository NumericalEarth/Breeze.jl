include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using Breeze.Advection: compute_tracer_mass_fluxes!, div_ρUc
using KernelAbstractions: @index, @kernel
using Oceananigans
using Oceananigans.Advection: materialize_advection
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Utils: launch!
using Random
using Test

@kernel function _divergence_from_both_faces!(G, grid, advection, ρ, U, c)
    i, j, k = @index(Global, NTuple)
    @inbounds G[i, j, k] = div_ρUc(i, j, k, grid, advection, ρ, U, c)
end

@kernel function _divergence_from_fluxes!(G, grid, fluxes)
    i, j, k = @index(Global, NTuple)
    @inbounds G[i, j, k] = div_ρUc(i, j, k, grid, fluxes)
end

function random_field!(field, offset)
    set!(field, (args...) -> offset + rand() - 1/2)
    fill_halo_regions!(field)
    return field
end

@testset "Tracer mass fluxes computed once per face [$(FT)]" for FT in test_float_types()
    Oceananigans.defaults.FloatType = FT
    Random.seed!(123)
    grid = RectilinearGrid(default_arch; size=(8, 8, 8), halo=(6, 6, 6), x=(0, 1), y=(0, 2), z=(0, 3),
                           topology=(Periodic, Bounded, Bounded))

    ρ = random_field!(CenterField(grid), 1)
    c = random_field!(CenterField(grid), 0)
    U = (u = random_field!(XFaceField(grid), 0), v = random_field!(YFaceField(grid), 0), w = random_field!(ZFaceField(grid), 0))
    fluxes = (x = XFaceField(grid), y = YFaceField(grid), z = ZFaceField(grid))
    from_both_faces, from_fluxes = CenterField(grid), CenterField(grid)

    @testset "$(summary(scheme))" for scheme in (Centered(order=2), UpwindBiased(order=5), WENO(order=5), WENO(order=9))
        advection = materialize_advection(scheme, grid)
        launch!(default_arch, grid, :xyz, _divergence_from_both_faces!, from_both_faces, grid, advection, ρ, U, c)
        compute_tracer_mass_fluxes!(fluxes, grid, advection, ρ, U, c)
        launch!(default_arch, grid, :xyz, _divergence_from_fluxes!, from_fluxes, grid, fluxes)
        @test Array(interior(from_fluxes)) ≈ Array(interior(from_both_faces)) rtol = 100 * eps(FT)
    end
end
