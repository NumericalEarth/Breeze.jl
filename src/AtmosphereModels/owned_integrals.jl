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

struct OwnedIntegrals{O, W, C, P, S}
    operands :: O # the integrands, at cell centers
    weights :: W  # owned_weights(grid)
    columns :: C  # (i, j, operand, panel): the owned integral of each operand over each column
    panels :: P   # the panels of `columns`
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
panel owns; the sums are accumulated in `Float64` whatever the precision of the grid.
"""
function OwnedIntegrals(grid, operands::Tuple)
    arch = architecture(grid)
    Nx, Ny, _ = size(grid)
    N = length(operands)
    columns = zeros(arch, Float64, Nx, Ny, N, length(regions(grid)))
    panels = MultiRegionObject(Tuple(view(columns, :, :, :, r) for r in regions(grid)))
    sums = zeros(arch, Float64, 1, 1, N, 1)
    return OwnedIntegrals(operands, owned_weights(grid), columns, panels, sums)
end

# The owned integral of operand `n`
@inline owned_sum(sums, n) = @inbounds sums[1, 1, n, 1]

# Cells without an owned part contribute zero, even NaNs
@inline function owned_column_integral(i, j, grid, w, operand, T)
    ∫f = zero(T)
    for k in 1:size(grid, 3)
        f = @inbounds(operand[i, j, k]) * Vᶜᶜᶜ(i, j, k, grid)
        f *= w
        ∫f += ifelse(w > 0, f, zero(f))
    end
    return ∫f
end

@inline store_owned_column_integrals!(columns, i, j, n, grid, w) = nothing

@inline function store_owned_column_integrals!(columns, i, j, n, grid, w, operand, operands...)
    @inbounds columns[i, j, n] = owned_column_integral(i, j, grid, w, operand, eltype(columns))
    return store_owned_column_integrals!(columns, i, j, n + 1, grid, w, operands...)
end

@kernel function _integrate_owned_columns!(columns, grid, weights, operands)
    i, j = @index(Global, NTuple)
    @inbounds w = weights[i, j, 1]
    store_owned_column_integrals!(columns, i, j, 1, grid, w, operands...)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Evaluate the owned integrals of `integrals` from the current state of their operands, on the device.
"""
function compute_owned_integrals!(integrals::OwnedIntegrals, grid)
    arch = architecture(grid)
    @apply_regionally launch!(arch, grid, :xy, _integrate_owned_columns!,
                              integrals.panels, grid, integrals.weights, integrals.operands)
    sum!(integrals.sums, integrals.columns)
    return nothing
end
