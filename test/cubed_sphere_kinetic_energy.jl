using Breeze
using Oceananigans.MultiRegion: LinearExactKineticEnergy, ControlVolumeAverage, DualArcMean, compute_kinetic_energy!,
                                CubedSpherePairing, compute_face_vorticity!, vortex_force_uᶠᶜᶜ, vortex_force_vᶜᶠᶜ,
                                CubedSphereVectorInvariant, CubedSphereKineticMesh
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: CubedSphereKineticMesh, velocity_functional
using Oceananigans.TimeSteppers: update_state!
using Oceananigans.Utils: getregion
using Test

@testset "AtmosphereModel linear-exact kinetic energy on the cubed sphere" begin
    for FT in (Float64, Float32)
        Oceananigans.defaults.FloatType = FT
        N = 12
        grid = ConformalCubedSphereGrid(CPU(), FT; panel_size = (N, N, 4), z = (0, 1000), radius = 6.371e6,
                                        horizontal_direction_halo = 4)
        dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization())
        model = AtmosphereModel(grid; dynamics)
        set!(model; θ = FT(300), ρ = FT(1.1))

        mesh = CubedSphereKineticMesh(grid)
        flow(r) = (-r[2], r[1], 0.0) .* 20 # solid-body rotation, 20 m/s at the equator
        ρu, ρv = model.momentum.ρu, model.momentum.ρv
        for p in 1:6, k in 1:4, j in 1:N, i in 1:N
            f = (p - 1) * 2N^2 + (j - 1) * N + i
            getregion(ρu, p)[i, j, k] = 1.1 * velocity_functional(DualArcMean(), mesh, f, flow)[1]
            getregion(ρv, p)[i, j, k] = 1.1 * velocity_functional(DualArcMean(), mesh, f + N^2, flow)[1]
        end
        fill_halo_regions!((ρu, ρv))
        update_state!(model; compute_tendencies = false)

        scheme = LinearExactKineticEnergy(grid)
        K = CenterField(grid)
        compute_kinetic_energy!(K, scheme, model)

        errors = [abs(getregion(K, p)[i, j, k] - sum(abs2, flow(mesh.centers[(p-1)*N^2 + (j-1)*N + i])) / 2)
                  for p in 1:6, i in 1:N, j in 1:N, k in 1:4]
        @info "AtmosphereModel K" FT maximum(errors) / 200
        @test maximum(errors) / 200 < 0.02
    end
    Oceananigans.defaults.FloatType = Float64
end
