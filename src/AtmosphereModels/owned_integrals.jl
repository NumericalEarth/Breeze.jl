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
        f = w * (@inbounds(operand[i, j, k]) * Vᶜᶜᶜ(i, j, k, grid))
        ∫f += ifelse(w > 0, f, zero(f))
    end
    return ∫f
end

@inline store_owned_column_integrals!(columns, i, j, n, grid, w) = nothing

@inline function store_owned_column_integrals!(columns, i, j, n, grid, w, operand, operands...)
    @inbounds columns[i, j, n] = owned_column_integral(i, j, grid, w, operand, eltype(columns))
    return store_owned_column_integrals!(columns, i, j, n + 1, grid, w, operands...)
end

@kernel function _integrate_owned_columns!(columns, grid, weights, first_operand, operands)
    i, j = @index(Global, NTuple)
    @inbounds w = weights[i, j, 1]
    store_owned_column_integrals!(columns, i, j, first_operand, grid, w, operands...)
end

# The operands are integrated a few per kernel: every operand carries its grid, and a kernel takes its
# arguments in a parameter space of 32 KiB on current NVIDIA GPUs, which the integrands of a scheme with
# many prognostic densities exceed in one launch (h2p3, P3: 59.8 KiB). Each operand's integral is the
# same whatever the grouping.
const owned_integrals_per_kernel = 4

integrate_owned_columns!(panels, grid, weights, first_operand, ::Tuple{}) = nothing

function integrate_owned_columns!(panels, grid, weights, first_operand, operands::Tuple)
    n = min(owned_integrals_per_kernel, length(operands))
    group = ntuple(m -> operands[m], n)
    rest = ntuple(m -> operands[n + m], length(operands) - n)
    @apply_regionally launch!(architecture(grid), grid, :xy, _integrate_owned_columns!, panels, grid, weights, first_operand, group)
    return integrate_owned_columns!(panels, grid, weights, first_operand + n, rest)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Evaluate the owned integrals of `integrals` from the current state of their operands, on the device.
"""
function compute_owned_integrals!(integrals::OwnedIntegrals, grid)
    integrate_owned_columns!(integrals.panels, grid, integrals.weights, 1, integrals.operands)
    sum!(integrals.sums, integrals.columns)
    return nothing
end
