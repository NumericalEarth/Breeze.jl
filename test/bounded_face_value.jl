include(joinpath(@__DIR__, "setup.jl"))

#####
##### The limited face value of a bounds-preserving WENO reconstruction, θ (ĉ - c) + c, can land one
##### unit in the last place of c below the lower bound where ĉ is far below it (θ ≪ 1). A wind then
##### carries that negative face value into an empty neighbour. The stencil below is the donor cell
##### of the first strict negative of a 2° compressible moist baroclinic wave (c = 2.3e-7, ĉ = -1.9e-4,
##### limited value -2⁻⁷⁵ before the bound).
#####
##### The y-direction check exercises Oceananigans' `bounded_tracer_flux_divergence_y` and needs the
##### face bound there as well (local 0.118.1 fork, branch glw/perf4-bounded-face-value).
#####

using Breeze
using Breeze.Advection: bounded_face_reconstructions, bounded_face_value
using Oceananigans
using Oceananigans.Advection: WENO, materialize_advection, update_bounds_preserving_limiter!, bounded_tracer_flux_divergence_y
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Test

x_line = [0.0, 0.0, 1.1550693491303646e-9, 2.3074555981605267e-7, 6.299184598035999e-10, 0.0, 0.0]
y_line = [0.0, 6.600091921290914e-9, 0.0005607139474906955, 2.3074555981605267e-7, 0.0, 0.001424113730014979, 1.7584014199372012e-23]
z_line = [1.9779071960459006e-7, 6.921392157559246e-7, 2.3074555981605267e-7, 1.5039385981706464e-7, 6.451768829641141e-9, 0.0]

@testset "An empty cell downwind of a bounded-WENO donor receives no negative mass" begin
    Nz = 30
    z = [30e3 * ((k / Nz)^1.6 * 0.8 + 0.2 * k / Nz) for k in 0:Nz]
    grid = RectilinearGrid(default_arch, Float64; size=(8, 8, Nz), halo=(5, 5, 5), x=(0, 8), y=(0, 8), z,
                           topology=(Periodic, Periodic, Bounded))
    scheme = materialize_advection(WENO(Float64; order=5, bounds=(0, 1)), grid)

    q = CenterField(grid)
    ρ = CenterField(grid)
    v = YFaceField(grid)

    i, j, k = 4, 4, 3
    q_host = zeros(size(q))
    for d in -3:3
        q_host[i + d, j, k] = x_line[d + 4]
        q_host[i, j + d, k] = y_line[d + 4]
    end
    q_host[i, j, 1:6] .= z_line
    set!(q, q_host)
    set!(ρ, 1)
    set!(v, 1) # a uniform wind from the donor (j) into the empty cell (j + 1)
    fill_halo_regions!(q)
    fill_halo_regions!(ρ)
    fill_halo_regions!(v)
    update_bounds_preserving_limiter!(scheme, grid, q)

    @test bounded_face_value(scheme, -2.0^-75) == 0
    @test bounded_face_value(scheme, 2.0) == 1

    @allowscalar begin
        @test q[i, j + 1, k] == 0
        @test q[i, j, k] > 0

        # Nothing can leave an empty cell, so its tendency -∇⋅(ρ v q) is not negative
        @test -bounded_tracer_flux_divergence_y(i, j + 1, k, grid, scheme, ρ, v, q) ≥ 0
        @test all(-bounded_tracer_flux_divergence_y(i, jj, k, grid, scheme, ρ, v, q) ≥ 0 for jj in 1:8 if q[i, jj, k] == 0)

        # Breeze's own copy of the vertical face states
        for kk in 2:Nz-1
            @test all(0 .≤ bounded_face_reconstructions(i, j, kk, grid, scheme, q) .≤ 1)
        end
    end
end
