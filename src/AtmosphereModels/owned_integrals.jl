#####
##### Several owned integrals at once
#####
##### `owned_integral` reduces one integrand per call, panel by panel, and its value is read on the host:
##### several kernels and one transfer from the device per integral. `OwnedIntegrals` takes all the integrands
##### of a correction in one kernel per panel and one reduction, and leaves the sums on the device, where the
##### kernels of the correction read them.
#####

using Oceananigans.MultiRegion: owned_weights
using Oceananigans.Operators: Vᶜᶜᶜ
using Oceananigans.Utils: MultiRegionObject

# The number of operands that one kernel integrates (the arguments of a GPU kernel are limited to 32 KiB)
const owned_integrals_per_kernel = 4

struct OwnedIntegrals{O, W, C, P, R, S}
    operands :: O # the integrands, at cell centers
    weights :: W  # owned_weights(grid)
    columns :: C  # (i, j, operand, chunk, panel): the owned integral of each operand over each chunk of layers of each column
    panels :: P   # the panels of `columns`
    rows :: R     # (j, operand, panel): the sums of `columns` over i and the chunks, the partial sums of the reduction
    sums :: S     # (1, 1, operand, 1): the sums of `columns` over the columns and the panels
end

Base.summary(integrals::OwnedIntegrals) = string("OwnedIntegrals of ", length(integrals.operands), " operands")
Base.show(io::IO, integrals::OwnedIntegrals) = print(io, summary(integrals))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the integrals over the owned cells of the Yin-Yang `grid` of every one of `operands`, a tuple of
fields or operations at cell centers. `compute_owned_integrals!` evaluates them all in one kernel
per panel, and they stay on the device: `owned_sum(integrals.sums, n)` is the integral of operand `n`.

The integrand of a cell is the one of `owned_integral`, `w V f` with `w` the fraction of the cell that its
panel owns; the sums are accumulated in `Float64` whatever the precision of the grid. A column is summed in
chunks of `layers_per_thread` layers, one thread each, which the reduction then adds in a fixed order: a column
kernel with one thread per column occupies a GPU poorly.
"""
function OwnedIntegrals(grid, operands::Tuple; layers_per_thread = 4)
    arch = architecture(grid)
    Nx, Ny, Nz = size(grid)
    N = length(operands)
    Nc = cld(Nz, layers_per_thread)
    columns = zeros(arch, Float64, Nx, Ny, N, Nc, length(regions(grid)))
    panels = MultiRegionObject(Tuple(view(columns, :, :, :, :, r) for r in regions(grid)))
    rows = zeros(arch, Float64, Ny, N, length(regions(grid)))
    sums = zeros(arch, Float64, 1, 1, N, 1)
    return OwnedIntegrals(operands, owned_weights(grid), columns, panels, rows, sums)
end

# The owned integral of operand `n`
@inline owned_sum(sums, n) = @inbounds sums[1, 1, n, 1]

# Cells without an owned part contribute zero, even NaNs
@inline function owned_column_integral(i, j, k₁, k₂, grid, w, operand, T)
    ∫f = zero(T)
    for k in k₁:k₂
        f = w * (@inbounds(operand[i, j, k]) * Vᶜᶜᶜ(i, j, k, grid))
        ∫f += ifelse(w > 0, f, zero(f))
    end
    return ∫f
end

@inline store_owned_column_integrals!(columns, i, j, c, k₁, k₂, n, grid, w) = nothing

@inline function store_owned_column_integrals!(columns, i, j, c, k₁, k₂, n, grid, w, operand, operands...)
    @inbounds columns[i, j, n, c] = owned_column_integral(i, j, k₁, k₂, grid, w, operand, eltype(columns))
    return store_owned_column_integrals!(columns, i, j, c, k₁, k₂, n + 1, grid, w, operands...)
end

@kernel function _integrate_owned_columns!(columns, grid, weights, operands, first_operand)
    i, j, c = @index(Global, NTuple)
    Nz = size(grid, 3)
    Δk = cld(Nz, size(columns, 4))
    k₁ = (c - 1) * Δk + 1
    k₂ = min(c * Δk, Nz)
    @inbounds w = weights[i, j, 1]
    store_owned_column_integrals!(columns, i, j, c, k₁, k₂, first_operand, grid, w, operands...)
end

# The sums of the columns, into the buffers of `integrals`, in two kernels and in a fixed order (the same at every
# call, so that the integrals are reproducible): first over i, for every row, operand and panel, then over the
# rows and the panels. Nothing is allocated (`sum!` allocates its partial sums, which a captured CUDA graph cannot do).
@kernel function _sum_owned_rows!(rows, columns)
    j, n, r = @index(Global, NTuple)
    ∑ = zero(eltype(rows))
    for c in 1:size(columns, 4), i in 1:size(columns, 1)
        ∑ += @inbounds columns[i, j, n, c, r]
    end
    @inbounds rows[j, n, r] = ∑
end

@kernel function _sum_owned_row_sums!(sums, rows)
    n = @index(Global, Linear)
    ∑ = zero(eltype(sums))
    for r in 1:size(rows, 3), j in 1:size(rows, 1)
        ∑ += @inbounds rows[j, n, r]
    end
    @inbounds sums[1, 1, n, 1] = ∑
end

function reduce_owned_columns!(integrals::OwnedIntegrals, grid)
    arch = architecture(grid)
    (; rows, columns, sums) = integrals
    launch!(arch, grid, (size(rows, 1), size(rows, 2), size(rows, 3)), _sum_owned_rows!, rows, columns)
    launch!(arch, grid, (size(sums, 3),), _sum_owned_row_sums!, sums, rows)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Evaluate the owned integrals of `integrals` from the current state of their operands, on the device.
"""
function compute_owned_integrals!(integrals::OwnedIntegrals, grid)
    arch = architecture(grid)
    Nx, Ny, _ = size(grid)
    Nc = size(integrals.columns, 4)
    N = length(integrals.operands)
    # The operands go to the kernels a few at a time: a kernel that takes them all passes more than the 32 KiB of
    # arguments that a GPU kernel accepts, once the integrals of the budgets and of the contents are evaluated together
    for first in 1:owned_integrals_per_kernel:N
        group = integrals.operands[first:min(first + owned_integrals_per_kernel - 1, N)]
        @apply_regionally launch!(arch, grid, (Nx, Ny, Nc), _integrate_owned_columns!,
                                  integrals.panels, grid, integrals.weights, group, first)
    end
    reduce_owned_columns!(integrals, grid)
    return nothing
end
