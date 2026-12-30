include(joinpath(@__DIR__, "setup.jl"))

using Breeze
using NumericalRadiation: NumericalRadiation
using Adapt: Adapt, adapt
using Oceananigans
using Oceananigans.Architectures: on_architecture, device
using Test

const NumericalRadiationExt = Base.get_extension(Breeze, :BreezeNumericalRadiationExt)

# Reactant kernel arrays encode their dimensions in the type. Reproduce that property without
# requiring a compiler or a device for this storage test.
struct SizeTypedArray{T, D, S} <: AbstractArray{T, D}
    data :: Array{T, D}
end

SizeTypedArray(data::Array{T, D}) where {T, D} = SizeTypedArray{T, D, size(data)}(data)
Base.size(::SizeTypedArray{T, D, S}) where {T, D, S} = S
@inline Base.getindex(array::SizeTypedArray, i::Int...) = array.data[i...]
Adapt.adapt_storage(::Val{:sizes_in_types}, array::Array) = SizeTypedArray(array)

@testset "Radiation storage with sizes in array types [$FT]" for FT in (Float32, Float64)
    grid = RectilinearGrid(CPU(), FT; size = 4, x = 0, y = 0, z = (0, 3000), topology = (Flat, Flat, Bounded))
    extension = NumericalRadiationExt.materialize_overlying_atmosphere(OverlyingAtmosphereColumn(FT; layers = 3), grid, BackgroundAtmosphere())
    gas_model = NumericalRadiation.EcCKDTabulatedGasOpticsModel(names = (:H₂O, :CO₂),
                                                                pressure_grid = FT[10_000, 100_000],
                                                                temperature_grid = FT[220, 300],
                                                                longwave_absorption = ones(FT, 2, 2, 2, 2),
                                                                shortwave_absorption = ones(FT, 2, 2, 2, 2))
    # Two batch rows of one column, 7 layers, an all-sky workspace (any cloud but `nothing`)
    workspace = NumericalRadiationExt.ColumnWorkspace(CPU(), FT, 1, 2, 4, 7, gas_model, :cloud, extension)
    workspace = adapt(Val(:sizes_in_types), workspace)

    @test eltype(workspace) === FT
    @test all(isconcretetype, fieldtypes(typeof(workspace)))
    # The solvers' scratch and fluxes are per g point (2 here), the fluxes on the 5 grid faces
    @test size(workspace.reflectance) == (2, 2, 7)
    @test size(workspace.stack_albedo) == (2, 2, 8)
    @test size(workspace.upwelling) == (2, 2, 5)
    @test size(workspace.downwelling) == (2, 2, 5)
    @test size(workspace.interface_temperatures) == (2, 8)
    @test size(workspace.liquid_water_path) == (2, 7)
    @test size(workspace.stencil.pressure_index) == (2, 7)
    @test eltype(workspace.stencil.pressure_index) === Int32
    @test size(workspace.extension_pressure) == (2, 4)
    @test size(workspace.cos_zenith) == (4,)
    @test typeof(workspace.reflectance) !== typeof(workspace.stack_albedo)

    extension = workspace.extension
    @test all(isconcretetype, fieldtypes(typeof(extension)))
    @test size(extension.T) == (3,)
    @test size(extension.Δzᵃᵃᶜ) == (3,)
end

# A full block plus one column, with untouched rows on either side of the batch.
# The two spectra share storage. Only one of them ends on an eight-point boundary.
@testset "Weighted g-point fluxes across batch and tile boundaries [$FT]" for FT in (Float32, Float64)
    arch = default_arch
    Nx, Ny, Nz = 43, 5, 2
    rows = 3
    columns = Nx * rows
    faces = Nz + 1
    offset = Nx
    grid = RectilinearGrid(arch, FT; size = (Nx, Ny, Nz), extent = (1, 1, 1), halo = (1, 1, 1))
    gas = NumericalRadiation.EcCKDGasOpticsModel(names = (:H₂O,),
                                                 longwave_absorption = ones(FT, 32, 1),
                                                 shortwave_absorption = ones(FT, 11, 1))
    workspace = NumericalRadiationExt.ColumnWorkspace(arch, FT, Nx, rows, Nx * Ny, Nz, gas, nothing, nothing)
    up = FT[g + 2c + 3k for g in 1:32, c in 1:columns, k in 1:faces]
    down = FT[3g + c + 2k for g in 1:32, c in 1:columns, k in 1:faces]
    copyto!(workspace.upwelling, up)
    copyto!(workspace.downwelling, down)

    for Ng in (32, 11)
        # Integer data and binary weights make both expected sums exactly representable.
        weights = FT.(1:Ng) ./ FT(64)
        expected_up = zeros(FT, Nx, Ny, faces)
        expected_down = zeros(FT, Nx, Ny, faces)
        for k in 1:faces, j in 1:rows, i in 1:Nx, g in 1:Ng
            c = i + (j - 1) * Nx
            expected_up[i, j + 1, k] += weights[g] * up[g, c, faces + 1 - k]
            expected_down[i, j + 1, k] -= weights[g] * down[g, c, faces + 1 - k]
        end

        flux_up = on_architecture(arch, zeros(FT, Nx, Ny, faces))
        flux_down = on_architecture(arch, zeros(FT, Nx, Ny, faces))
        NumericalRadiationExt.launch_sum_g_point_fluxes!(arch, grid, (columns, faces),
                                                        flux_up, flux_down, workspace, Nx, offset,
                                                        on_architecture(arch, weights))
        @test Array(flux_up) == expected_up
        @test Array(flux_down) == expected_down

        # CPU CI normally dispatches to the plain sum. Exercise the shared-memory kernel too.
        if arch isa CPU
            block = NumericalRadiationExt.SUM_G_POINT_COLUMNS
            staged! = NumericalRadiationExt._staged_sum_g_point_fluxes!(device(arch), (block, 1))
            fill!(flux_up, zero(FT))
            fill!(flux_down, zero(FT))
            staged!(flux_up, flux_down, workspace, Nx, offset, weights, Val(Ng);
                    ndrange = (cld(columns, block) * block, faces))
            @test flux_up == expected_up
            @test flux_down == expected_down
        end
    end
end
