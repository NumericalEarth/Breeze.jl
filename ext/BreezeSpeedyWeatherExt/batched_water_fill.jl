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
##### can give in `T.grid`, the requests in `T.derivatives`, as N × Nz × species arrays.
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

"""
    water_fill_global_scalings(model)

Return, for each density of water of `model`, the number of steps in which the fill of the batched path
has scaled all the water of the species, because the fluxes between pairs of cells had left some of it
negative. The count is kept on the device; `fill.diagnostics.global_scalings` counts the steps of the
fill of `water_fill.jl`, which runs with `WATER_FILL_DIAGNOSTICS[]`.
"""
water_fill_global_scalings(model) = water_fill_global_scalings(model, model.dynamics.horizontal_operator.transform)

function water_fill_global_scalings(model, T::BatchedSpectralTransform)
    counts = T.water_fill_scalings
    return isnothing(counts) ? zeros(Int, length(water_densities(model))) : Int.(vec(Array(counts)))
end

# Field by field, the fill of `water_fill.jl` is the only one, and its diagnostics count the scalings
function water_fill_global_scalings(model, transform)
    counts = model.dynamics.horizontal_operator.water_fill.diagnostics.global_scalings
    n = length(water_densities(model))
    return length(counts) == n ? copy(counts) : zeros(Int, n)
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

    # What the dry air carries follows it (`carry_with_dry_air!` of `water_fill.jl`): the water before
    # the fill, and the scratch of the masses that the dry air takes, after that of the fill
    carried = dry_air_carried_densities(model)
    nc = isempty(carried) ? 0 : 3

    ensure_columns!(T, 2nw * Nz + 4nw + nc * Nz)
    Λ = reshape(view(T.grid, :, 1:nw*Nz), N, Nz, nw)
    available = reshape(view(T.grid, :, nw*Nz+1:2nw*Nz), N, Nz, nw)
    lowest = view(T.grid, :, 2nw*Nz+1:2nw*Nz+nw)
    masses = view(T.grid, :, 2nw*Nz+nw+1:2nw*Nz+4nw)
    request = reshape(view(T.derivatives, :, 1:nw*Nz), N, Nz, nw)
    requested = reshape(view(T.derivatives, :, nw*Nz+1:2nw*Nz), N, Nz, nw)

    op.water_fill.diagnostics.steps += 1

    if !isempty(carried)
        first_carried = 2nw * Nz + 4nw
        total⁻ = view(T.grid, :, first_carried+1:first_carried+Nz)
        taken = view(T.grid, :, first_carried+Nz+1:first_carried+2Nz)
        dry = view(T.grid, :, first_carried+2Nz+1:first_carried+3Nz)
        launch!(arch, grid, :xyz, _total_water!, total⁻, densities)
    end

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
    isnothing(T.water_fill_scalings) && (T.water_fill_scalings = fill!(similar(totals, Int32, 1, nw), 0))
    T.water_fill_scalings .+= scaled

    isempty(carried) || carry_with_dry_air_on_device!(model, carried, densities, total⁻, taken, dry)

    return nothing
end

# `_carry_with_dry_air!` of `water_fill.jl`, with the masses that the dry air has taken left on the
# device (`moved` and `all_taken` are their 1 × 1 sums): nothing where the fill has moved no water
@kernel function _carry_with_dry_air_on_device!(ρc, grid, ρqˣ, total⁻, taken, all_taken, moved)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        δ = water_sum(i, j, k, ρqˣ) - total⁻[i, k]
        V = cell_volume(i, j, k, grid)
        some = moved[1, 1] > 0
        mean = all_taken[1, 1] / ifelse(some, moved[1, 1], one(δ))
        change = ifelse(δ > 0, - taken[i, k] / V, ifelse(δ < 0, - mean * δ, zero(δ)))
        ρc[i, j, k] += ifelse(some, change, zero(δ))
    end
end

# `carry_with_dry_air!` of `water_fill.jl` without a read by the host: the kernels are always launched
function carry_with_dry_air_on_device!(model, densities, water, total⁻, taken, dry)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    for ρc in densities
        launch!(arch, grid, :xyz, _mass_taken_with_dry_air!, taken, dry, grid, ρc, water, total⁻, dynamics.pressure_coefficient,
                dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
        moved = sum(dry; dims = (1, 2))
        all_taken = sum(taken; dims = (1, 2))
        launch!(arch, grid, :xyz, _carry_with_dry_air_on_device!, ρc, grid, water, total⁻, taken, all_taken, moved)
    end
    return nothing
end
