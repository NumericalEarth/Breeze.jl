include(joinpath(@__DIR__, "setup.jl"))

#####
##### The combined bottom and top fill of the halos of a Yin-Yang velocity, and the choice of the tendency kernels
#####

using Breeze
using Breeze.AtmosphereModels: fill_horizontal_velocity_pair_halos!, SeparateTracerKernels, FusedTracerKernels,
                               validate_tendency_kernels, fusable_vertical_boundary_conditions
using Oceananigans
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: YinYangGrid
using Oceananigans.Utils: getregion, MultiRegionObject
using Test

random_velocity!(u, v) = for r in 1:2, f in (u, v)
    data = parent(getregion(f, r))
    data .= rand(eltype(data), size(data))
end

function copy_velocity!(u, v, u′, v′)
    for r in 1:2
        parent(getregion(u′, r)) .= parent(getregion(u, r))
        parent(getregion(v′, r)) .= parent(getregion(v, r))
    end
end

equal_halos(a, b) = all(parent(getregion(a, r)) == parent(getregion(b, r)) for r in 1:2)

@testset "The halos of a Yin-Yang velocity filled with fewer launches" begin
    grid = YinYangGrid(CPU(), Float64; size=(48, 16, 4), z=(0, 1), halo=(3, 3, 3))

    # The default boundary conditions of the grid, and a value at the bottom with a gradient at the top
    bottom_value_top_gradient(loc) = FieldBoundaryConditions(grid, loc; bottom=ValueBoundaryCondition(0.25), top=GradientBoundaryCondition(0.5))
    default_conditions(loc) = FieldBoundaryConditions(grid, loc)

    for conditions in (default_conditions, bottom_value_top_gradient)
        bcs_u = conditions((Face(), Center(), Center()))
        bcs_v = conditions((Center(), Face(), Center()))
        u = XFaceField(grid; boundary_conditions = bcs_u)
        v = YFaceField(grid; boundary_conditions = bcs_v)
        u′ = XFaceField(grid; boundary_conditions = bcs_u)
        v′ = YFaceField(grid; boundary_conditions = bcs_v)

        random_velocity!(u, v)
        copy_velocity!(u, v, u′, v′)

        fill_horizontal_velocity_pair_halos!(u, v)
        fill_halo_regions!((u′, v′))

        @test equal_halos(u, u′)
        @test equal_halos(v, v′)
    end
end

@testset "Fewer launches only for full fields of both panels on one architecture" begin
    grid = YinYangGrid(CPU(), Float64; size=(48, 16, 4), z=(0, 1), halo=(3, 3, 3))
    u, v = XFaceField(grid), YFaceField(grid)
    @test fusable_vertical_boundary_conditions(u, v)

    # Stand-ins with the fields that the predicate reads, whose panel 2 differs from panel 1
    with(f; kw...) = (; boundary_conditions = f.boundary_conditions, indices = f.indices, grid = f.grid, kw...)
    window_on_panel_2 = MultiRegionObject(((:, :, :), (1:2, :, :)))
    @test !fusable_vertical_boundary_conditions(with(u; indices = window_on_panel_2), v)
    @test !fusable_vertical_boundary_conditions(u, with(v; indices = window_on_panel_2))

    other_architecture = MultiRegionObject(((; architecture = CPU()), (; architecture = :elsewhere)))
    @test !fusable_vertical_boundary_conditions(with(u; grid = other_architecture), v)
end

@testset "tendency_kernels of an AtmosphereModel" begin
    @test validate_tendency_kernels(SeparateTracerKernels()) isa SeparateTracerKernels
    @test validate_tendency_kernels(FusedTracerKernels()) isa FusedTracerKernels
    @test_throws ArgumentError validate_tendency_kernels(:fused)

    grid = RectilinearGrid(CPU(); size=(4, 4, 4), x=(0, 1), y=(0, 1), z=(0, 1), topology=(Periodic, Periodic, Bounded))

    model = AtmosphereModel(grid)
    @test model.tendency_kernels isa SeparateTracerKernels

    model = AtmosphereModel(grid; tendency_kernels = FusedTracerKernels())
    @test model.tendency_kernels isa FusedTracerKernels

    @test_throws ArgumentError AtmosphereModel(grid; tendency_kernels = :fused)
end
