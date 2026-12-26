# The averages of the scalars next to the poles in a form that compiles: sums over windows of cells whose number differs
# from row to row are built by doubling, from shifts that are the same in every row.

using Breeze.AtmosphereModels: AtmosphereModel
using Breeze.CompressibleEquations: CompressibleEquations, MaterializedPolarFilter, packed_parameters, packed_row, row_bands,
                                    limited_slope, center_height, _pack_specific_value!
using KernelAbstractions: @kernel, @index
using Oceananigans: Center, prognostic_fields
using Oceananigans.Architectures: architecture
using Oceananigans.Operators: Vᶜᶜᶜ
using Oceananigans.Utils: launch!

# aᵢ₊ₛ for a shift s of either sign, periodic in i
function shifted(a, s)
    s = mod(s, size(a, 1))
    return s == 0 ? a : vcat(a[s+1:end, :, :], a[1:s, :, :])
end

# Σₗ aᵢ₊ₗ and Σₗ l aᵢ₊ₗ over 0 ≤ l < w, or with aᵢ₋ₗ if `direction` is -1
function window_sums(a, widths, largest, direction)
    block, block_moment = a, zero(a)
    total, moment = zero(a), zero(a)
    L = 1
    while L ≤ largest
        takes_block = (widths .÷ L) .% 2 .== 1
        next_total, next_moment = shifted(total, direction * L), shifted(moment, direction * L)
        moment = ifelse.(takes_block, block_moment .+ next_moment .+ L .* next_total, moment)
        total = ifelse.(takes_block, block .+ next_total, total)
        next_block, next_block_moment = shifted(block, direction * L), shifted(block_moment, direction * L)
        block_moment = block_moment .+ next_block_moment .+ L .* next_block
        block = block .+ next_block
        L *= 2
    end
    return total, moment
end

# `a` at i + w for the width w of each row, or at i - w if `direction` is -1
function shifted_by_width(a, widths, largest, direction)
    L = 1
    while L ≤ largest
        a = ifelse.((widths .÷ L) .% 2 .== 1, shifted(a, direction * L), a)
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
    bands = row_bands(arch, filter.rows)
    largest = filter.largest_cluster
    w = filter.cluster_widths

    for rows in bands
        launch!(arch, grid, packed_parameters(rows, grid), _pack_mass_and_height!, filter.clusters.mean, filter.clusters.height, grid, rows, ρ)
    end
    m = copy(filter.clusters.mean)
    z = copy(filter.clusters.height)
    mass, moment = window_sums(m, w, largest, 1)
    mass = nonzero(mass)
    center = moment ./ mass
    thickness = nonzero(vertical_difference(first(window_sums(z, w, largest, 1)), filter.gradient_reach, filter.largest_reach))

    # Heights enter products with the vertical gradient relative to one cell of the row, for the sake of rounding
    z = z .- z[1:1, :, :]
    z̄ = first(window_sums(m .* z, w, largest, 1)) ./ mass
    z̄⁻ = shifted_by_width(z̄, w, largest, -1)
    z̄⁺ = shifted_by_width(z̄, w, largest, 1)

    for name in keys(fields)
        name in unfiltered && continue
        for rows in bands
            launch!(arch, grid, packed_parameters(rows, grid), _pack_specific_value!, filter.buffer, rows, grid.Ny, fields[name], ρ)
        end
        c = copy(filter.buffer)
        c̄ = first(window_sums(m .* c, w, largest, 1)) ./ mass
        S = name === θ_name ? vertical_difference(first(window_sums(c, w, largest, 1)), filter.gradient_reach, filter.largest_reach) ./ thickness : zero(c)

        δ⁻ = c̄ .- shifted_by_width(c̄, w, largest, -1) .- S .* (z̄ .- z̄⁻)
        δ⁺ = shifted_by_width(c̄, w, largest, 1) .- c̄ .- S .* (z̄⁺ .- z̄)
        s = limited_slope.(δ⁻, δ⁺) ./ w

        # What the w clusters that contain a cell give it, summed over the clusters
        constant = first(window_sums(c̄ .- s .* center .- S .* z̄, w, largest, -1))
        slope = last(window_sums(s, w, largest, -1))
        height = name === θ_name ? z .* first(window_sums(S, w, largest, -1)) : zero(c)
        copyto!(filter.buffer, (constant .+ slope .+ height) ./ w)
        for rows in bands
            launch!(arch, grid, packed_parameters(rows, grid), _unpack_averages!, fields[name], rows, grid.Ny, filter.cluster_widths, ρ, filter.buffer)
        end
    end

    return nothing
end
