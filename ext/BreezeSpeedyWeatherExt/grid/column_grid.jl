#####
##### Reductions of the fields of the column grid
#####

# The columns are the first dimension of a `Flat` × `Flat` grid. Oceananigans reduces a field over all its
# dimensions into a field that is reduced in each, and a reduced `Flat` dimension keeps its length there
# (`length(::Nothing, ::Flat, N) = N`, since a `Flat` dimension elsewhere has one cell): the reduction
# is then taken column by column and the value of the first column returned. Over all dimensions and
# without a condition, the reduction of a field of the column grid is that of its interior.
const ColumnGrid = OrthogonalSphericalShellGrid{<:Any, <:Flat, <:Flat, <:Bounded}
const ColumnGridField = Field{<:Any, <:Any, <:Any, <:Any, <:ColumnGrid}

for reduction in (:sum, :maximum, :minimum, :all, :any, :prod)
    @eval function Base.$(reduction)(f::Function, c::ColumnGridField; dims = :, condition = nothing, kwargs...)
        dims isa Colon && isnothing(condition) && return Base.$(reduction)(f, interior(c))
        return invoke(Base.$(reduction), Tuple{Function, AbstractField}, f, c; dims, condition, kwargs...)
    end
end

#####
##### The grid
#####

# Carried in the `conformal_mapping` slot of the column grid, so that the operator can rebuild the
# transform of the grid. Plain data: it goes to the GPU with the grid.
struct SpectralColumns
    truncation :: Int
    octahedral :: Bool
end

speedy_architecture(::CPU) = SpeedyWeather.CPU()
speedy_architecture(::GPU) = SpeedyWeather.GPU()

function spectral_columns(truncation, ring_grid::Symbol)
    ring_grid ∈ (:octahedral, :full) || throw(ArgumentError("ring_grid must be :octahedral or :full, got :$ring_grid"))
    return SpectralColumns(truncation, ring_grid === :octahedral)
end

speedy_ring_grid(columns::SpectralColumns) = columns.octahedral ? OctahedralGaussianGrid : FullGaussianGrid

speedy_spectral_grid(arch, FT, columns::SpectralColumns, Nz) =
    SpectralGrid(; NF = FT, truncation = columns.truncation, nlayers = Nz,
                   Grid = speedy_ring_grid(columns), architecture = speedy_architecture(arch))

function validate_σ_faces(σ)
    length(σ) ≥ 2 || throw(ArgumentError("σ_faces needs at least two faces"))
    σ[1] == 1 || throw(ArgumentError("σ_faces must start at the ground, σ = 1, got $(σ[1])"))
    σ[end] == 0 || throw(ArgumentError("σ_faces must end at the model top, σ = 0, got $(σ[end])"))
    all(diff(σ) .< 0) || throw(ArgumentError("σ_faces must decrease from the ground to the top"))
    return nothing
end

function HydrostaticEquations.spectral_column_grid(arch = CPU(), FT = Oceananigans.defaults.FloatType;
                                                   truncation, σ_faces = nothing, z = nothing,
                                                   ring_grid = :octahedral, radius = 6.371e6, halo = 3)
    # Either σ faces (a σ grid with p_top = 0) or a PressureLevelVerticalDiscretization (p_top = A[end] > 0)
    if z isa PressureLevelVerticalDiscretization
        isnothing(σ_faces) || throw(ArgumentError("give either σ_faces or z, not both"))
        Nz = length(z.pressure_coefficient) - 1
        vertical = z
    else
        isnothing(z) || throw(ArgumentError("z must be a PressureLevelVerticalDiscretization"))
        isnothing(σ_faces) && throw(ArgumentError("give σ_faces or z"))
        σ_faces = collect(Float64, σ_faces)
        validate_σ_faces(σ_faces)
        Nz = length(σ_faces) - 1
        vertical = 1 .- σ_faces
    end
    columns = spectral_columns(truncation, ring_grid)

    spectral_grid = speedy_spectral_grid(CPU(), Float64, columns, Nz)
    ring = spectral_grid.grid
    longitudes, latitudes = RingGrids.get_londlatds(ring)
    N = length(latitudes)

    # The area of a column: its ring's Gaussian weight shared equally by the points of the ring
    w = RingGrids.get_quadrature_weights(ring)
    area = zeros(N)
    for (j, ring_points) in enumerate(RingGrids.eachring(ring))
        for ij in ring_points
            area[ij] = w[j] * 2π * radius^2 / length(ring_points)
        end
    end

    z_grid = RectilinearGrid(arch, FT; size = Oceananigans.Grids.ColumnEnsembleSize(Nz=Nz, ensemble=(N, 1), Hz=halo),
                             z = vertical, topology = (Flat, Flat, Bounded))

    column_array(values) = on_architecture(arch, OffsetArray(reshape(collect(FT, values), N, 1), 0, 0))
    λ = column_array(longitudes)
    φ = column_array(latitudes)
    A = column_array(area)
    Δ = column_array(sqrt.(area))

    return OrthogonalSphericalShellGrid{Flat, Flat, Bounded}(arch, N, 1, Nz, 0, 0, halo, convert(FT, 1),
                                                             λ, λ, λ, λ, φ, φ, φ, φ, z_grid.z,
                                                             Δ, Δ, Δ, Δ, Δ, Δ, Δ, Δ, A, A, A, A,
                                                             convert(FT, radius), columns)
end

# The velocities of the column grid are geographic (eastward and northward): `set!` must not rotate
# them, which would read the latitude of neighbouring columns of an N × 1 array out of bounds
Oceananigans.Models.HydrostaticFreeSurfaceModels.intrinsic_coordinate_grid(::ColumnGrid) = false
