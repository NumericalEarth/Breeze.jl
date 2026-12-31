# Adapted from the coupled application 19ce87ab, atmos/gesm_atmosphere.jl.
# CPU-only extraction of the panel rotation normalization. See inputs/LICENSE-application.
using Oceananigans.MultiRegion: MultiRegionGrid, CubedSphereConnectivity, number_of_regions
using Oceananigans.OrthogonalSphericalShellGrids: CubedSphereConformalMapping
using Oceananigans.Utils: MultiRegionObject
using Oceananigans.Grids: topology
function normalized(g,FT)
    RotMat3 = parentmodule(typeof(getregion(g, 1).conformal_mapping.rotation)).RotMatrix3{Float64}
    function normalize_panel(p)
        cm = p.conformal_mapping
        # Keep the corner data: the cube-vertex operators read it
        mapping = CubedSphereConformalMapping(RotMat3(cm.rotation), cm.ξᶠᵃᵃ, cm.ηᵃᶠᵃ, cm.ξᶜᵃᵃ, cm.ηᵃᶜᵃ,
                                              cm.corner_cosines, cm.corner_vorticity_correction, cm.orthogonalization)
        TX, TY, TZ = topology(p)
        return Oceananigans.Grids.OrthogonalSphericalShellGrid{FT, TX, TY, TZ}(
            p.architecture, p.Nx, p.Ny, p.Nz, p.Hx, p.Hy, p.Hz, p.Lz,
            p.λᶜᶜᵃ, p.λᶠᶜᵃ, p.λᶜᶠᵃ, p.λᶠᶠᵃ, p.φᶜᶜᵃ, p.φᶠᶜᵃ, p.φᶜᶠᵃ, p.φᶠᶠᵃ, p.z,
            p.Δxᶜᶜᵃ, p.Δxᶠᶜᵃ, p.Δxᶜᶠᵃ, p.Δxᶠᶠᵃ, p.Δyᶜᶜᵃ, p.Δyᶠᶜᵃ, p.Δyᶜᶠᵃ, p.Δyᶠᶠᵃ,
            p.Azᶜᶜᵃ, p.Azᶠᶜᵃ, p.Azᶜᶠᵃ, p.Azᶠᶠᵃ,
            p.Δx⁻¹ᶜᶜᵃ, p.Δx⁻¹ᶠᶜᵃ, p.Δx⁻¹ᶜᶠᵃ, p.Δx⁻¹ᶠᶠᵃ, p.Δy⁻¹ᶜᶜᵃ, p.Δy⁻¹ᶠᶜᵃ, p.Δy⁻¹ᶜᶠᵃ, p.Δy⁻¹ᶠᶠᵃ,
            p.Az⁻¹ᶜᶜᵃ, p.Az⁻¹ᶠᶜᵃ, p.Az⁻¹ᶜᶠᵃ, p.Az⁻¹ᶠᶠᵃ, p.radius, mapping)
    end
    np = number_of_regions(g)
    panels = MultiRegionObject(ntuple(r -> normalize_panel(getregion(g, r)), np))
    rotations = MultiRegionObject(ntuple(r -> RotMat3(g.connectivity.rotations.regional_objects[r]), np))
    conn = CubedSphereConnectivity(g.connectivity.connections, rotations)
    TX, TY, TZ = topology(g)
    CZ = typeof(getregion(panels, 1).z)
    g_cpu = MultiRegionGrid{FT, TX, TY, TZ, CZ}(CPU(), g.partition, conn, panels)
    return g_cpu
end
