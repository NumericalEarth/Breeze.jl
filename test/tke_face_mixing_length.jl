include(joinpath(@__DIR__, "setup.jl"))

#####
##### The mixing lengths whose faces are independent are computed with one thread per face, over every face of the columns
#####

using Breeze
using Breeze.TurbulenceClosures: compute_mixing_length!, independent_faces, local_mixing_lengthᶜᶜᶠ, parcel_ascent, parcel_descent,
                                 IntegralMixingLength, LocalMinimumMixingLength
using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Operators: ℑzᵃᵃᶠ
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: turbulent_velocityᶜᶜᶜ
using Oceananigans.Utils: KernelParameters
using Test

expected_length(ml::LocalMinimumMixingLength, k, args...) = local_mixing_lengthᶜᶜᶠ(1, 1, k, args...)

function expected_length(ml::IntegralMixingLength, k, grid, closure, e, N²)
    e★ = ℑzᵃᵃᶠ(1, 1, k, grid, turbulent_velocityᶜᶜᶜ, closure, e)^2 / (2 * ml.ℂˢ^2)
    return ml.ℂˢ * min(parcel_ascent(1, 1, k, grid, N², e★), parcel_descent(1, 1, k, grid, N², e★))
end

@testset "Mixing lengths with independent faces [$(nameof(typeof(mixing_length))), $FT]" for
        mixing_length in (IntegralMixingLength(ℂˢ = 0.8), LocalMinimumMixingLength(ℂˢ = 0.8)), FT in (Float64, Float32)
    @test independent_faces(mixing_length)
    grid = RectilinearGrid(default_arch, FT; size = (3, 3, 24), x = (0, 3), y = (0, 3), z = (0, 2400), halo = (3, 3, 3))
    closure = TKEBasedTurbulenceClosure(FT; mixing_length)
    e, N² = CenterField(grid), ZFaceField(grid)
    set!(e, (x, y, z) -> 0.3 + 0.2 * cos(z / 300))
    set!(N², (x, y, z) -> 1e-4 * cos(z / 400)) # convective and stable layers
    fill_halo_regions!((e, N²))

    ℓ, ℓˢ = ZFaceField(grid), ZFaceField(grid)
    compute_mixing_length!(ℓ, ℓˢ, nothing, grid, closure, e, N²; parameters = KernelParameters(0:4, 0:4, 1:24))
    host = on_architecture(CPU(), grid)
    eʰ, N²ʰ = on_architecture(CPU(), e), on_architecture(CPU(), N²)
    expected = [expected_length(closure.mixing_length, k, host, closure, eʰ, N²ʰ) for k in 1:25]
    computed = Array(parent(ℓ))[3:7, 3:7, 4:28]
    @test all(computed[i, j, k] ≈ expected[k] for i in 1:5, j in 1:5, k in 1:25)
    @test Array(interior(ℓˢ)) == Array(interior(ℓ))
end
