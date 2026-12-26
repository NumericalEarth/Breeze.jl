# The averages of the scalars next to the poles in a form that compiles: sums over windows of cells whose number differs
# from row to row are built by doubling, from shifts that are the same in every row.

using Breeze.AtmosphereModels: AtmosphereModel
using Breeze.CompressibleEquations: CompressibleEquations, MaterializedPolarFilter, packed_parameters, packed_row,
                                    limited_slope, center_height, _pack_specific_value!
using KernelAbstractions: @kernel, @index
using Oceananigans: Center, prognostic_fields
using Oceananigans.Architectures: architecture
using Oceananigans.Operators: Vᶜᶜᶜ
using Oceananigans.Utils: launch!
using Reactant: Ops

# The powers of two up to `largest` add up to this: the longitudes that the doublings below reach past a row
total_shift(largest) = 2^ndigits(largest; base = 2) - 1

# The compiler moves no operation across the barrier. On grids split between devices the barrier would add messages.
separated_rows(::ReactantState, a) = only(Ops.optimization_barrier(a))
separated_rows(::Distributed, a) = a

# `a` continued periodically by n cells after its end, or before its start if `direction` is -1. On one
# device a barrier follows, because the compiler otherwise turns slices of the joined array into joined slices.
function continued(arch, a, n, direction)
    whole, part = divrem(n, size(a, 1))
    copies = ntuple(_ -> a, whole + 1)
    joined = direction == 1 ? vcat(copies..., a[1:part, :, :]) : vcat(a[end-part+1:end, :, :], copies...)
    return separated_rows(arch, joined)
end

# The first n cells of `a`, or the last if `direction` is -1
leading(a, n, direction) = direction == 1 ? a[1:n, :, :] : a[end-n+1:end, :, :]

# The n cells of `a` that lie s cells further than these
shifted(a, n, s, direction) = direction == 1 ? a[s+1:s+n, :, :] : a[end-s-n+1:end-s, :, :]

# Σₗ aᵢ₊ₗ and Σₗ l aᵢ₊ₗ over 0 ≤ l < w, or with aᵢ₋ₗ if `direction` is -1. The rows are continued once and get shorter by
# each shift: a periodic shift per doubling would end the compiler's fusion every time.
function window_sums(arch, a, widths, largest, direction)
    n = size(a, 1) + total_shift(largest)
    block = continued(arch, a, total_shift(largest), direction)
    block_moment, total, moment = zero(block), zero(block), zero(block)
    L = 1
    while L ≤ largest
        n -= L
        takes_block = (widths .÷ L) .% 2 .== 1
        near(b) = leading(b, n, direction)
        next(b) = shifted(b, n, L, direction)
        moment = ifelse.(takes_block, near(block_moment) .+ next(moment) .+ L .* next(total), near(moment))
        total = ifelse.(takes_block, near(block) .+ next(total), near(total))
        block_moment = near(block_moment) .+ next(block_moment) .+ L .* next(block)
        block = near(block) .+ next(block)
        L *= 2
    end
    return total, moment
end

# `a` at i + w for the width w of each row, or at i - w if `direction` is -1
function shifted_by_width(arch, a, widths, largest, direction)
    n = size(a, 1) + total_shift(largest)
    a = continued(arch, a, total_shift(largest), direction)
    L = 1
    while L ≤ largest
        n -= L
        a = ifelse.((widths .÷ L) .% 2 .== 1, shifted(a, n, L, direction), leading(a, n, direction))
        L *= 2
    end
    return a
end

# The difference of `a` between the levels `reach` above and below, within the column. A level at a time rather than by
# index, which would gather the array from all devices.
function vertical_difference(a, reach, largest)
    Nz = size(a, 3)
    difference = zero(a)
    for r in 1:min(largest, Nz - 1)
        above = cat(a[:, :, r+1:Nz], repeat(a[:, :, Nz:Nz], 1, 1, r); dims = 3)
        below = cat(repeat(a[:, :, 1:1], 1, 1, r), a[:, :, 1:Nz-r]; dims = 3)
        difference = ifelse.(reach .== r, above .- below, difference)
    end
    return difference
end

# The work arrays are zero in the halo rows
nonzero(a) = ifelse.(a .== 0, one(eltype(a)), a)

@kernel function _pack_mass_and_height!(mass, height, grid, rows, ρ)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, grid.Ny, Center())
    @inbounds mass[i, n, k] = Vᶜᶜᶜ(i, j, k, grid) * ρ[i, j, k]
    @inbounds height[i, n, k] = center_height(i, j, k, grid)
end

@kernel function _unpack_averages!(ρc, rows, Ny, widths, ρ, c)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, Ny, Center())
    @inbounds ρc[i, j, k] = ifelse(widths[1, n, 1] > 1, ρ[i, j, k] * c[i, n, k], ρc[i, j, k])
end

function CompressibleEquations.average_polar_scalars!(filter::MaterializedPolarFilter,
                                                      model::AtmosphereModel{<:Any, <:Any, <:AnyReactantState})
    grid = model.grid
    arch = architecture(grid)
    fields = prognostic_fields(model)
    unfiltered = (AtmosphereModels.prognostic_dynamics_field_names(model.dynamics)..., :ρu, :ρv, :ρw)
    θ_name = AtmosphereModels.thermodynamic_density_name(model.formulation)
    ρ = model.dynamics.dry_density
    parameters = packed_parameters(filter, grid)
    largest = filter.largest_cluster
    w = filter.cluster_widths

    launch!(arch, grid, parameters, _pack_mass_and_height!, filter.clusters.mean, filter.clusters.height, grid, filter.rows, ρ)
    m = copy(filter.clusters.mean)
    z = copy(filter.clusters.height)
    mass, moment = window_sums(arch, m, w, largest, 1)
    mass = nonzero(mass)
    center = moment ./ mass
    thickness = nonzero(vertical_difference(first(window_sums(arch, z, w, largest, 1)), filter.gradient_reach, filter.largest_reach))

    # Heights enter products with the vertical gradient relative to one cell of the row, for the sake of rounding
    z = z .- z[1:1, :, :]
    z̄ = first(window_sums(arch, m .* z, w, largest, 1)) ./ mass
    z̄⁻ = shifted_by_width(arch, z̄, w, largest, -1)
    z̄⁺ = shifted_by_width(arch, z̄, w, largest, 1)

    for name in keys(fields)
        name in unfiltered && continue
        launch!(arch, grid, parameters, _pack_specific_value!, filter.buffer, filter.rows, grid.Ny, fields[name], ρ)
        c = copy(filter.buffer)
        c̄ = first(window_sums(arch, m .* c, w, largest, 1)) ./ mass
        S = name === θ_name ? vertical_difference(first(window_sums(arch, c, w, largest, 1)), filter.gradient_reach, filter.largest_reach) ./ thickness : zero(c)

        δ⁻ = c̄ .- shifted_by_width(arch, c̄, w, largest, -1) .- S .* (z̄ .- z̄⁻)
        δ⁺ = shifted_by_width(arch, c̄, w, largest, 1) .- c̄ .- S .* (z̄⁺ .- z̄)
        s = limited_slope.(δ⁻, δ⁺) ./ w

        # What the w clusters that contain a cell give it, summed over the clusters
        constant = first(window_sums(arch, c̄ .- s .* center .- S .* z̄, w, largest, -1))
        slope = last(window_sums(arch, s, w, largest, -1))
        height = name === θ_name ? z .* first(window_sums(arch, S, w, largest, -1)) : zero(c)
        copyto!(filter.buffer, (constant .+ slope .+ height) ./ w)
        launch!(arch, grid, parameters, _unpack_averages!, fields[name], filter.rows, grid.Ny, filter.cluster_widths, ρ, filter.buffer)
    end

    return nothing
end
