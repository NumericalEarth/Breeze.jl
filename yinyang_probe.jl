# The stock terrain builder stops here before terrain_discretization is consulted.
using Oceananigans, Breeze
using Oceananigans.MultiRegion: YinYangGrid
using Oceananigans.Utils: getregion
for separate_panels in (false,true)
    z = TerrainFollowingVerticalDiscretization(collect(0.:500:4000); formulation=LinearDecay())
    grid = YinYangGrid(CPU(); size=(72,24,8), halo=(5,5,5), z)
    hill(λ,φ) = 120 + 50sind(4λ)*cosd(3φ)
    try
        if separate_panels
            for panel in 1:2
                materialize_terrain!(getregion(grid,panel),hill)
            end
        else
            materialize_terrain!(grid,hill)
        end
        println("Terrain construction succeeded, separate_panels=",separate_panels)
    catch err
        println("separate_panels=",separate_panels,"  ",first(split(sprint(showerror,err),'\n')))
        for f in stacktrace(catch_backtrace())
            occursin("materialize_terrain.jl",string(f.file)) && println("  ",f.func," at materialize_terrain.jl:",f.line)
        end
    end
end
