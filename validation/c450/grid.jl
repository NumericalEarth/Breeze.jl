using Oceananigans, Breeze
using Oceananigans.MultiRegion: ConformalCubedSphereGrid
using Oceananigans.Utils: getregion
include("normalize.jl")
function cube(N, FT; terrain=true)
    Oceananigans.defaults.FloatType = FT
    spacing = Oceananigans.OrthogonalSphericalShellGrids.EllipticSpacing()
    nz = terrain ? 10 : 1
    z = terrain ? Breeze.TerrainFollowingVerticalDiscretization(collect(range(FT(0), FT(1000), length=nz+1));
        formulation=Breeze.TerrainFollowingDiscretization.SLEVEDecay(flat_fraction=0.5, decay_scale=10.0)) : (0, 100)
    grid = ConformalCubedSphereGrid(CPU(), FT; panel_size=(N,N,nz), z, horizontal_direction_halo=5,
        z_halo=terrain ? 4 : 1, radius=Oceananigans.defaults.planet_radius, non_uniform_conformal_mapping=true, spacing)
    grid = normalized(grid,FT)
    if terrain
        height = Field{Center, Center, Nothing}(grid)
        for r in 1:6
            fill!(parent(getregion(height,r)),zero(FT))
            Breeze.TerrainFollowingDiscretization.install_panel_terrain!(getregion(grid,r),getregion(height,r))
        end
    end
    return grid
end
