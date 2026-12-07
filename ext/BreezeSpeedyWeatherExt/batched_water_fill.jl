#####
##### The fill of negative water with the batched transform: every species in the same kernels, on the device
#####
##### The fill of `water_fill.jl` asks the host, for each density of water and up to four times, whether
##### anything is negative, and launches its kernels for one density at a time. Here the kernels take all
##### the densities of water of the model, however many, and what decides whether a pass has anything to do
##### stays on the device: the passes are always launched, and their threads return at once where the
##### species has nothing negative left. The arithmetic of a species is that of `water_fill.jl`, with two
##### differences at round-off: the contents of all the species are those of the state before any is
##### filled, and the masses of the global scaling are summed by column first.
#####
##### Scratch (free between the last stage and the projection): the contents Λ and the water that the cells
##### can give in `T.scratch.grid`, the requests in `T.scratch.derivatives`, as N × Nz × species arrays.
#####

using Breeze.HydrostaticEquations: buoyancy_tangent_state, buoyancy_sensitivities, water_density_contents,
                                   water_content_arguments, finite_or_zero, water_densities

# The content of one species, as `content_at` reads it
struct SpeciesContent{A}
    data :: A
    species :: Int
end

@inline content_at(Λ::SpeciesContent, i, k) = @inbounds Λ.data[i, k, Λ.species]

@inline store_contents!(Λ, i, k, n, ::Tuple{}, a) = nothing
@inline function store_contents!(Λ, i, k, n, contents::Tuple, a)
    @inbounds Λ[i, k, n] = finite_or_zero(first(contents) / a)
    return store_contents!(Λ, i, k, n + 1, Base.tail(contents), a)
end

# Λᵇ of every density of water (see `compute_water_density_buoyancy_content!`), from one evaluation of the tangent
@kernel function _water_buoyancy_contents!(Λ, grid, s, constants)
    i, j, k = @index(Global, NTuple)
    ∂θᵨ = buoyancy_sensitivities(i, j, k, grid, s, constants)
    e = (∂θᵨ.moisture, map(f -> f * ∂θᵨ.liquid + (1 - f) * ∂θᵨ.ice, s.liquid_fractions)...)
    store_contents!(Λ, i, k, 1, e, ∂θᵨ.a)
end

# Λ of every density of water (see `compute_water_density_content!`)
@kernel function _water_contents!(Λ, grid, arguments)
    i, j, k = @index(Global, NTuple)
    contents = water_density_contents(i, j, k, grid, arguments...)
    store_contents!(Λ, i, k, 1, contents, one(eltype(Λ)))
end

function compute_water_contents!(Λ, model, mode)
    grid = model.grid
    arch = grid.architecture
    if mode === :buoyancy
        equilibrium = AtmosphereModels.saturation_adjusted_equilibrium(model.microphysics)
        state = buoyancy_tangent_state(model.formulation, model.microphysics, model, equilibrium)
        launch!(arch, grid, :xyz, _water_buoyancy_contents!, Λ, grid, state, model.thermodynamic_constants)
    elseif mode === :content
        launch!(arch, grid, :xyz, _water_contents!, Λ, grid, water_content_arguments(model))
    else
        fill!(Λ, 0)
    end
    return nothing
end

# One thread per column: the two sweeps of `_fill_columns!` for every species, and the lowest value that
# they leave in the column
@inline fill_species_columns!(lowest, i, j, Nz, grid, n, ::Tuple{}, ρχ, Λ) = nothing

@inline function fill_species_columns!(lowest, i, j, Nz, grid, n, densities::Tuple, ρχ, Λ)
    ρq = first(densities)
    Λₙ = SpeciesContent(Λ, n)
    for k in 1:Nz
        fill_from_column!(i, j, k, Nz, grid, ρq, ρχ, Λₙ)
    end
    for k in Nz:-1:1
        fill_from_column!(i, j, k, Nz, grid, ρq, ρχ, Λₙ)
    end
    @inbounds begin
        low = ρq[i, j, 1]
        for k in 2:Nz
            low = min(low, ρq[i, j, k])
        end
        lowest[i, n] = low
    end
    return fill_species_columns!(lowest, i, j, Nz, grid, n + 1, Base.tail(densities), ρχ, Λ)
end

@kernel function _fill_all_columns!(lowest, densities, ρχ, grid, Λ)
    i, j = @index(Global, NTuple)
    fill_species_columns!(lowest, i, j, size(grid, 3), grid, 1, densities, ρχ, Λ)
end

# The pass over the neighbours of the columns, for the species that the columns have left negative
# somewhere (`left[1, n] < 0`): `_available_water!`, `_request_water!`, `_sum_requests!` and
# `_exchange_water!` of `water_fill.jl`
@inline store_available!(available, i, j, k, n, V, ::Tuple{}, left) = nothing

@inline function store_available!(available, i, j, k, n, V, densities::Tuple, left)
    @inbounds if left[1, n] < 0
        available[i, k, n] = V * max(first(densities)[i, j, k], 0)
    end
    return store_available!(available, i, j, k, n + 1, V, Base.tail(densities), left)
end

@kernel function _available_all_water!(available, grid, densities, left)
    i, j, k = @index(Global, NTuple)
    store_available!(available, i, j, k, 1, cell_volume(i, j, k, grid), densities, left)
end

@inline store_requests!(request, i, j, k, n, V, ::Tuple{}, available, neighbours, left) = nothing

@inline function store_requests!(request, i, j, k, n, V, densities::Tuple, available, neighbours, left)
    @inbounds if left[1, n] < 0
        lacking = - V * min(first(densities)[i, j, k], 0)
        held = zero(lacking)
        for s in 1:size(neighbours, 2)
            c = neighbours[i, s]
            if c > 0
                held += available[c, k, n]
            end
        end
        asks = (lacking > 0) & (held > 0)
        request[i, k, n] = ifelse(asks, lacking / ifelse(asks, held, one(held)), zero(lacking))
    end
    return store_requests!(request, i, j, k, n + 1, V, Base.tail(densities), available, neighbours, left)
end

@kernel function _request_all_water!(request, grid, densities, available, neighbours, left)
    i, j, k = @index(Global, NTuple)
    store_requests!(request, i, j, k, 1, cell_volume(i, j, k, grid), densities, available, neighbours, left)
end

@kernel function _sum_all_requests!(requested, request, neighbours, left)
    i, k, n = @index(Global, NTuple)
    @inbounds if left[1, n] < 0
        total = zero(eltype(requested))
        for s in 1:size(neighbours, 2)
            c = neighbours[i, s]
            if c > 0
                total += min(request[c, k, n], 1)
            end
        end
        requested[i, k, n] = total
    end
end

@inline exchange_species!(i, j, k, n, V, ::Tuple{}, ρχ, available, request, requested, Λ, neighbours, left) = nothing

@inline function exchange_species!(i, j, k, n, V, densities::Tuple, ρχ, available, request, requested, Λ, neighbours, left)
    ρq = first(densities)
    @inbounds if left[1, n] < 0
        q = ρq[i, j, k]
        if q > 0
            σ = requested[i, k, n]
            if σ > 0
                given = min(σ, 1)
                ρq[i, j, k] = ifelse(σ < 1, q * (1 - given), zero(q))
                ρχ[i, j, k] += Λ[i, k, n] * q * given
            end
        elseif q < 0
            r = request[i, k, n]
            if r > 0
                filled = r ≤ 1
                r = min(r, 1)
                water = zero(q)
                content = zero(q)
                for s in 1:size(neighbours, 2)
                    c = neighbours[i, s]
                    if c > 0
                        σ = requested[c, k, n]
                        share = ifelse(σ > 1, 1 / ifelse(σ > 1, σ, one(σ)), one(σ))
                        filled &= (σ ≤ 1) | (available[c, k, n] == 0)
                        water += available[c, k, n] * share
                        content += Λ[c, k, n] * available[c, k, n] * share
                    end
                end
                ρq[i, j, k] = ifelse(filled, zero(q), min(q + r * water / V, 0))
                ρχ[i, j, k] -= r * content / V
            end
        end
    end
    return exchange_species!(i, j, k, n + 1, V, Base.tail(densities), ρχ, available, request, requested, Λ, neighbours, left)
end

@kernel function _exchange_all_water!(densities, ρχ, grid, available, request, requested, Λ, neighbours, left)
    i, j, k = @index(Global, NTuple)
    exchange_species!(i, j, k, 1, cell_volume(i, j, k, grid), densities, ρχ, available, request, requested, Λ, neighbours, left)
end

# One thread per column: the masses of the positive and of the negative water of the column and the content
# of the positive, in the columns n, nw + n and 2nw + n of `masses`
@inline store_column_masses!(masses, i, j, Nz, grid, n, nw, ::Tuple{}, Λ, left) = nothing

@inline function store_column_masses!(masses, i, j, Nz, grid, n, nw, densities::Tuple, Λ, left)
    ρq = first(densities)
    @inbounds begin
        positive = zero(eltype(masses))
        negative = zero(eltype(masses))
        content = zero(eltype(masses))
        if left[1, n] < 0
            for k in 1:Nz
                V = cell_volume(i, j, k, grid)
                p = V * max(ρq[i, j, k], 0)
                positive += p
                negative += V * min(ρq[i, j, k], 0)
                content += Λ[i, k, n] * p
            end
        end
        masses[i, n] = positive
        masses[i, nw + n] = negative
        masses[i, 2nw + n] = content
    end
    return store_column_masses!(masses, i, j, Nz, grid, n + 1, nw, Base.tail(densities), Λ, left)
end

@kernel function _all_water_column_masses!(masses, grid, densities, Λ, left)
    i, j = @index(Global, NTuple)
    nw = size(masses, 2) ÷ 3
    store_column_masses!(masses, i, j, size(grid, 3), grid, 1, nw, densities, Λ, left)
end

# `_scale_water!` for the species that the passes have left negative: `totals` holds the sums of `masses`
@inline scale_species!(i, j, k, n, nw, ::Tuple{}, ρχ, Λ, totals) = nothing

@inline function scale_species!(i, j, k, n, nw, densities::Tuple, ρχ, Λ, totals)
    ρq = first(densities)
    @inbounds begin
        positive = totals[1, n]
        negative = totals[1, nw + n]
        if negative < 0
            has_water = positive > 0
            safe_positive = ifelse(has_water, positive, one(positive))
            kept = ifelse(has_water, max(positive + negative, 0) / safe_positive, zero(positive))
            Λ̄ = ifelse(has_water, totals[1, 2nw + n] / safe_positive, zero(positive))
            q = ρq[i, j, k]
            if q > 0
                ρq[i, j, k] = q * kept
                ρχ[i, j, k] += Λ[i, k, n] * q * (1 - kept)
            elseif q < 0
                ρq[i, j, k] = zero(q)
                ρχ[i, j, k] += Λ̄ * q
            end
        end
    end
    return scale_species!(i, j, k, n + 1, nw, Base.tail(densities), ρχ, Λ, totals)
end

@kernel function _scale_all_water!(densities, ρχ, Λ, totals)
    i, j, k = @index(Global, NTuple)
    nw = size(totals, 2) ÷ 3
    scale_species!(i, j, k, 1, nw, densities, ρχ, Λ, totals)
end

# For each density of water of `model`, the number of steps in which the fill of the batched path has
# scaled all the water of the species, because the fluxes between pairs of cells had left some of it
# negative. The count is kept on the device; `fill.diagnostics.global_scalings` counts the steps of the
# fill of `water_fill.jl`, which runs with `WATER_FILL_DIAGNOSTICS[]`.
function water_fill_global_scalings(model)
    counts = model.dynamics.horizontal_operator.transform.scratch.water_fill_scalings
    return isempty(counts) ? zeros(Int, length(water_densities(model))) : Int.(vec(Array(counts)))
end

# The scratch of the measured fill of `water_fill.jl` for the batched operator, which has no grid variables:
# columns of the scratch of its transform, free between the last stage and the projection as its own are
function water_fill_scratch(op::BatchedOperator)
    Nz = length(op.layer_thickness)
    (; grid, derivatives) = op.transform.scratch
    layers(a, n) = (; data = view(a, :, (n-1)*Nz+1:n*Nz))
    return (; U = layers(grid, 1), V = layers(grid, 2), ζ = layers(grid, 3), D = layers(grid, 4),
              Eˣ = layers(derivatives, 1), Eʸ = layers(derivatives, 2), Fθ = layers(derivatives, 3),
              Πˣ = layers(derivatives, 4), Πʸ = layers(derivatives, 5))
end

function fill_negative_water!(model, T::BatchedSpectralTransform)
    mode = WATER_FILL[]
    mode === :none && return nothing
    # The measured fill is that of `water_fill.jl`, species by species
    WATER_FILL_DIAGNOSTICS[] && return fill_negative_water!(model, nothing)

    grid = model.grid
    arch = grid.architecture
    op = model.dynamics.horizontal_operator
    neighbours = op.water_fill.neighbours
    densities = water_densities(model)
    ρχ = thermodynamic_density(model.formulation)
    N, _, Nz = size(grid)
    nw = length(densities)

    # What the dry air carries follows it (`carry_with_dry_air!` of `water_fill.jl`): the water before the
    # fill, the mass taken with the dry air and that dry air are three more groups of columns. Without a
    # fill no dry air moves, and nothing is carried.
    carried = dry_air_carried_densities(model)
    ncarry = isempty(carried) ? 0 : 3Nz

    ensure_columns!(T, 2nw * Nz + max(4nw, ncarry))
    Λ = reshape(view(T.scratch.grid, :, 1:nw*Nz), N, Nz, nw)
    available = reshape(view(T.scratch.grid, :, nw*Nz+1:2nw*Nz), N, Nz, nw)
    lowest = view(T.scratch.grid, :, 2nw*Nz+1:2nw*Nz+nw)
    masses = view(T.scratch.grid, :, 2nw*Nz+nw+1:2nw*Nz+4nw)
    request = reshape(view(T.scratch.derivatives, :, 1:nw*Nz), N, Nz, nw)
    requested = reshape(view(T.scratch.derivatives, :, nw*Nz+1:2nw*Nz), N, Nz, nw)

    carry(n) = view(T.scratch.derivatives, :, (2nw+n-1)*Nz+1:(2nw+n)*Nz)
    isempty(carried) || launch!(arch, grid, :xyz, _total_water!, carry(1), densities)

    op.water_fill.diagnostics.steps += 1

    compute_water_contents!(Λ, model, mode)
    launch!(arch, grid, :xy, _fill_all_columns!, lowest, densities, ρχ, grid, Λ)
    left = minimum(lowest; dims = 1)

    for _ in 1:2
        launch!(arch, grid, :xyz, _available_all_water!, available, grid, densities, left)
        launch!(arch, grid, :xyz, _request_all_water!, request, grid, densities, available, neighbours, left)
        launch_transform_kernel!(arch, _sum_all_requests!, (N, Nz, nw), requested, request, neighbours, left)
        launch!(arch, grid, :xyz, _exchange_all_water!, densities, ρχ, grid, available, request, requested, Λ, neighbours, left)
    end

    # What the fluxes between pairs of cells have left: from all the water of the species, in proportion
    launch!(arch, grid, :xy, _all_water_column_masses!, masses, grid, densities, Λ, left)
    totals = sum(masses; dims = 1)
    launch!(arch, grid, :xyz, _scale_all_water!, densities, ρχ, Λ, totals)

    scaled = view(totals, 1:1, nw+1:2nw) .< 0
    scratch = T.scratch
    size(scratch.water_fill_scalings, 2) == nw ||
        (scratch.water_fill_scalings = fill!(similar(scratch.water_fill_scalings, 1, nw), 0))
    scratch.water_fill_scalings .+= scaled

    isempty(carried) || carry_with_dry_air!(model, carried, densities, carry(1), carry(2), carry(3))

    return nothing
end
