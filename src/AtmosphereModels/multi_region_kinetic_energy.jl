using Oceananigans.MultiRegion: CubedSphereKineticEnergy, compute_kinetic_energy!

"""
    compute_kinetic_energy!(K, scheme::CubedSphereKineticEnergy, model::MultiRegionAtmosphereModel)

Compute the linear-exact cell-centre kinetic energy of `model.velocities` (momentum divided by the two-point
average of density) on a conformal cubed sphere. The velocity halos are those filled by `update_state!`.
This is a diagnostic: no momentum tendency uses it. The linear-exact kinetic energy belongs to scheme C, which
was **rejected as unstable**.
"""
MultiRegion.compute_kinetic_energy!(K, scheme::CubedSphereKineticEnergy, model::MultiRegionAtmosphereModel) =
    compute_kinetic_energy!(K, scheme, model.velocities.u, model.velocities.v)
