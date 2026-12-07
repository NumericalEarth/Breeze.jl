#####
##### Positivity of the water: a conservative fill, once per time step (design/moist_dynamics.md §5.1, level 1)
#####
##### The spectral flux form of the water is conservative and keeps a uniform mass fraction, but it is not
##### bounded: a mass fraction can undershoot zero. After the last stage of a step and before the projection,
##### every prognostic density of water that is negative somewhere is filled by fluxes between pairs of cells:
#####
#####   1. in its column: a layer with negative water takes from the layers above and below it, in
#####      proportion to what they hold, in a sweep up and a sweep down;
#####   2. on its level, where the column could not fill it: from the neighbours of its column on the
#####      Gaussian grid (the next columns of its ring and the nearest ones of the adjacent rings), in
#####      proportion to what they hold; a neighbour that is asked for more than it holds gives all it has,
#####      shared in proportion to the requests. Twice;
#####   3. what is left then (none expected) is taken from all the water in proportion, and counted.
#####
##### Every transfer is a flux f of water from a cell that holds water to a cell that lacks it, and carries
##### Λᵇ f of the thermodynamic variable, with Λᵇ = eˣ / a of the cell it leaves, the ratio of the tangents of
##### the density potential temperature in the water and in the thermodynamic variable
##### (`compute_water_density_buoyancy_content!`). The fill then leaves the buoyancy of both cells where it
##### was, to first order, as the filter of the projection does (§4, rules 3 and 4): the undershoot of the
##### water is the ripple of a transport that carries the thermodynamic variable with the same ripple, and
##### the two compensate in the pressure-gradient force. A fill that carries the content of the water at the
##### temperature of the cell (`compute_water_density_content!`) keeps the temperature, moves the loading
##### and the virtual effect with the water, and makes wind out of that ripple. The masses of the layers
##### are not touched, nothing is done where the water is not negative, a cell that gives is left with
##### water that is not negative, and the integrals of the water and of the thermodynamic variable are kept.
#####
##### The contents are those of the state that the last stage was computed from, which is the one diagnosed
##### when the fill runs.
#####

using Oceananigans.Operators: Azᶜᶜᵃ
using Breeze.HydrostaticEquations: compute_water_density_content!, compute_water_density_buoyancy_content!

# Internal switches of the prototype ladder (not public API).
# `WATER_FILL`: `:buoyancy`, the fill carries what keeps the density potential temperature; `:content`, the
# content of the water at the temperature of the cell (a control: the buoyancy moves with the water);
# `:mass`, the water alone (a control: the water then arrives as heat); `:none`, no fill.
# `WATER_FILL_DIAGNOSTICS`: measure what the fill does at every step (more reductions over the grid).
const WATER_FILL = Ref(:buoyancy)
const WATER_FILL_DIAGNOSTICS = Ref(false)

# What the fill did, per prognostic density of water: at the last step it ran, and summed over the steps.
# The masses are in kg; `negative` is the mass of the negative water before the fill, which is what the
# fill moves, `left_by_columns` and `left_by_rings` what the passes left of it. The masses and the number
# of cells are measured with `WATER_FILL_DIAGNOSTICS[]` only; `global_scalings` always counts the steps
# in which the pairwise passes left negative water.
mutable struct WaterFillDiagnostics
    steps :: Int
    water :: Vector{Float64}
    negative :: Vector{Float64}
    negative_cells :: Vector{Int}
    left_by_columns :: Vector{Float64}
    left_by_rings :: Vector{Float64}
    total_negative :: Vector{Float64}
    global_scalings :: Vector{Int}
end

WaterFillDiagnostics(n = 0) = WaterFillDiagnostics(0, zeros(n), zeros(n), zeros(Int, n), zeros(n), zeros(n), zeros(n), zeros(Int, n))

function resize_diagnostics!(d::WaterFillDiagnostics, n)
    length(d.water) == n && return d
    for name in (:water, :negative, :left_by_columns, :left_by_rings, :total_negative)
        setfield!(d, name, zeros(n))
    end
    d.negative_cells = zeros(Int, n)
    d.global_scalings = zeros(Int, n)
    return d
end

struct WaterFill{NB}
    neighbours :: NB                      # Int32 N × K: the columns next to each column, 0 where there is none
    diagnostics :: WaterFillDiagnostics
end

#####
##### The neighbours of the columns of a Gaussian grid
#####

# The two points of a ring of `n` points, the first at longitude `λ₀`, that bracket the longitude `λ`
function bracketing_points(λ, λ₀, n)
    x = mod(λ - λ₀, 360) / (360 / n)
    q = floor(Int, x)
    return mod(q, n), mod(q + 1, n)
end

"""
    ring_neighbours(ring_grid)

Return the table `Int32[N, K]` of the neighbours of the `N` columns of a grid of RingGrids: the two
next columns of the ring, and the two columns of each adjacent ring that bracket the longitude of the
column (across the pole, for the first and the last ring, the columns of the same ring on the other
side). The relation is made symmetric, and a row is filled with zeros after its last neighbour.
"""
function ring_neighbours(ring)
    lond, _ = RingGrids.get_londlatds(ring)
    rings = collect(RingGrids.eachring(ring))
    N = length(lond)
    nrings = length(rings)
    adjacent = [Set{Int}() for _ in 1:N]
    connect!(c, n) = c == n || (push!(adjacent[c], n); push!(adjacent[n], c))

    for (j, points) in enumerate(rings)
        n = length(points)
        for (p, c) in enumerate(points)
            connect!(c, points[mod1(p + 1, n)])
            for j′ in (j - 1, j + 1)
                # Across the pole: the same ring, half a turn away
                other = 1 ≤ j′ ≤ nrings ? rings[j′] : points
                λ = 1 ≤ j′ ≤ nrings ? lond[c] : lond[c] + 180
                for q in bracketing_points(λ, lond[first(other)], length(other))
                    connect!(c, other[q + 1])
                end
            end
        end
    end

    K = maximum(length, adjacent)
    table = zeros(Int32, N, K)
    for c in 1:N, (s, n) in enumerate(sort!(collect(adjacent[c])))
        table[c, s] = n
    end
    return table
end

WaterFill(arch, ring) = WaterFill(on_architecture(arch, ring_neighbours(ring)), WaterFillDiagnostics())

#####
##### The kernels
#####

# The volume of a cell in the units of the densities: the density of water times it is a mass
@inline cell_volume(i, j, k, grid) = Azᶜᶜᵃ(i, j, k, grid) * Δzᶜᶜᶜ(i, j, k, grid)

@inline content_at(::Nothing, i, k) = false
@inline content_at(Λ, i, k) = @inbounds Λ[i, k]

# The layer k of column i takes the water it lacks from the layers above and below it
@inline function fill_from_column!(i, j, k, Nz, grid, ρq, ρχ, Λ)
    @inbounds begin
        Δz = Δzᶜᶜᶜ(i, j, k, grid)
        Q = ρq[i, j, k] * Δz
        if Q < 0
            k⁻ = max(k - 1, 1)
            k⁺ = min(k + 1, Nz)
            Δz⁻ = Δzᶜᶜᶜ(i, j, k⁻, grid)
            Δz⁺ = Δzᶜᶜᶜ(i, j, k⁺, grid)
            a⁻ = ifelse(k > 1, max(ρq[i, j, k⁻], 0) * Δz⁻, zero(Q))
            a⁺ = ifelse(k < Nz, max(ρq[i, j, k⁺], 0) * Δz⁺, zero(Q))
            available = a⁻ + a⁺
            if available > 0
                filled = - Q ≤ available
                r = ifelse(filled, - Q / available, one(Q))   # the part of their water that the donors give
                f⁻ = r * a⁻
                f⁺ = r * a⁺
                if a⁻ > 0
                    ρq[i, j, k⁻] = ifelse(r < 1, ρq[i, j, k⁻] * (1 - r), zero(Q))
                    ρχ[i, j, k⁻] += content_at(Λ, i, k⁻) * f⁻ / Δz⁻
                end
                if a⁺ > 0
                    ρq[i, j, k⁺] = ifelse(r < 1, ρq[i, j, k⁺] * (1 - r), zero(Q))
                    ρχ[i, j, k⁺] += content_at(Λ, i, k⁺) * f⁺ / Δz⁺
                end
                ρq[i, j, k] = ifelse(filled, zero(Q), (Q + available) / Δz)
                ρχ[i, j, k] -= (content_at(Λ, i, k⁻) * f⁻ + content_at(Λ, i, k⁺) * f⁺) / Δz
            end
        end
    end
    return nothing
end

@kernel function _fill_columns!(ρq, ρχ, grid, Λ)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    for k in 1:Nz
        fill_from_column!(i, j, k, Nz, grid, ρq, ρχ, Λ)
    end
    for k in Nz:-1:1
        fill_from_column!(i, j, k, Nz, grid, ρq, ρχ, Λ)
    end
end

# The mass of water that a cell can give
@kernel function _available_water!(available, grid, ρq)
    i, j, k = @index(Global, NTuple)
    @inbounds available[i, k] = cell_volume(i, j, k, grid) * max(ρq[i, j, k], 0)
end

# The part of the water of its neighbours that a cell asks for: what it lacks over what they hold
@kernel function _request_water!(request, grid, ρq, available, neighbours)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        lacking = - cell_volume(i, j, k, grid) * min(ρq[i, j, k], 0)
        held = zero(lacking)
        for s in 1:size(neighbours, 2)
            n = neighbours[i, s]
            if n > 0
                held += available[n, k]
            end
        end
        asks = (lacking > 0) & (held > 0)
        request[i, k] = ifelse(asks, lacking / ifelse(asks, held, one(held)), zero(lacking))
    end
end

# The part of its water that a cell is asked for by its neighbours together (more than one: it gives all)
@kernel function _sum_requests!(requested, request, neighbours)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        total = zero(eltype(requested))
        for s in 1:size(neighbours, 2)
            n = neighbours[i, s]
            if n > 0
                total += min(request[n, k], 1)
            end
        end
        requested[i, k] = total
    end
end

@kernel function _exchange_water!(ρq, ρχ, grid, available, request, requested, Λ, neighbours)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        q = ρq[i, j, k]
        if q > 0
            # A cell that gives: the part min(1, requested) of its water, with its content
            σ = requested[i, k]
            if σ > 0
                given = min(σ, 1)
                ρq[i, j, k] = ifelse(σ < 1, q * (1 - given), zero(q))
                ρχ[i, j, k] += content_at(Λ, i, k) * q * given
            end
        elseif q < 0
            # A cell that takes: its request of every neighbour, scaled down by a neighbour asked for too much
            r = request[i, k]
            if r > 0
                filled = r ≤ 1
                r = min(r, 1)
                water = zero(q)
                content = zero(q)
                for s in 1:size(neighbours, 2)
                    n = neighbours[i, s]
                    if n > 0
                        σ = requested[n, k]
                        share = ifelse(σ > 1, 1 / ifelse(σ > 1, σ, one(σ)), one(σ))
                        filled &= (σ ≤ 1) | (available[n, k] == 0)
                        water += available[n, k] * share
                        content += content_at(Λ, n, k) * available[n, k] * share
                    end
                end
                V = cell_volume(i, j, k, grid)
                ρq[i, j, k] = ifelse(filled, zero(q), min(q + r * water / V, 0))
                ρχ[i, j, k] -= r * content / V
            end
        end
    end
end

# The masses of the positive and of the negative water of the cells, and the content of the positive
@kernel function _water_masses!(positive, negative, content, grid, ρq, Λ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        V = cell_volume(i, j, k, grid)
        positive[i, k] = V * max(ρq[i, j, k], 0)
        negative[i, k] = V * min(ρq[i, j, k], 0)
        content[i, k] = content_at(Λ, i, k) * positive[i, k]
    end
end

# Every cell with water keeps the part `kept` of it, and the cells without are brought to zero with
# the mean content `Λ̄` of the water that was taken
@kernel function _scale_water!(ρq, ρχ, Λ, kept, Λ̄)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        q = ρq[i, j, k]
        if q > 0
            ρq[i, j, k] = q * kept
            ρχ[i, j, k] += content_at(Λ, i, k) * q * (1 - kept)
        elseif q < 0
            ρq[i, j, k] = zero(q)
            ρχ[i, j, k] += Λ̄ * q
        end
    end
end

#####
##### What the dry air carries
#####
##### The fill moves water between cells at fixed masses of the layers: dry air takes the place of the
##### water, the other way. The densities that are carried per unit of dry air (the moments of the
##### microphysics that are not masses of water, and the tracers) go with it. A cell whose water the fill
##### has raised by δ has lost the dry air δ, with ρc / ρᵈ of the cell; a cell whose water it has lowered
##### has gained dry air, with the mean of what the others lost (the transfers of the fill are not kept
##### pair by pair). The mass of each density is kept, and a density that is uniform per unit of dry
##### air stays so.
#####

@kernel function _total_water!(total, ρqˣ)
    i, j, k = @index(Global, NTuple)
    @inbounds total[i, k] = water_sum(i, j, k, ρqˣ)
end

# The mass of ρc that the dry air leaving the cell takes (zero where the cell has gained dry air), and
# the mass of that dry air. ρᵈ is that of the cell before the fill, with the layer density of the
# surface pressure.
@kernel function _mass_taken_with_dry_air!(taken, dry, grid, ρc, ρqˣ, total⁻, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        V = cell_volume(i, j, k, grid)
        δ = water_sum(i, j, k, ρqˣ) - total⁻[i, k]
        ρᵈ = layer_pressure_thickness(i, j, k, A, B, pˢ) / (g * Δzᶜᶜᶜ(i, j, k, grid)) - total⁻[i, k]
        lost = δ > 0
        taken[i, k] = ifelse(lost, V * δ * ρc[i, j, k] / ρᵈ, zero(δ))
        dry[i, k] = ifelse(lost, V * δ, zero(δ))
    end
end

@kernel function _carry_with_dry_air!(ρc, grid, ρqˣ, total⁻, taken, mean)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        δ = water_sum(i, j, k, ρqˣ) - total⁻[i, k]
        V = cell_volume(i, j, k, grid)
        ρc[i, j, k] += ifelse(δ > 0, - taken[i, k] / V, ifelse(δ < 0, - mean * δ, zero(δ)))
    end
end

# The densities that the dry air carries (see `projected_dry_air_densities`)
function dry_air_carried_densities(model)
    prognostic = Oceananigans.prognostic_fields(model)
    names = filter(name -> name ∉ water_mass_names(model), transported_scalar_names(model))
    return map(name -> prognostic[name], names)
end

function carry_with_dry_air!(model, densities, water, total⁻, taken, dry)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    for ρc in densities
        launch!(arch, grid, :xyz, _mass_taken_with_dry_air!, taken, dry, grid, ρc, water, total⁻, dynamics.pressure_coefficient,
                dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g)
        moved = sum(dry)
        moved > 0 || continue
        mean = convert(eltype(grid), sum(taken) / moved)
        launch!(arch, grid, :xyz, _carry_with_dry_air!, ρc, grid, water, total⁻, taken, mean)
    end
    return nothing
end

#####
##### The fill
#####

grid_columns(g) = reshape(grid_data(g), size(grid_data(g), 1), 1, size(grid_data(g), 2))

negative_water_mass!(scratch, grid, ρq) =
    (launch!(grid.architecture, grid, :xyz, _water_masses!, scratch.positive, scratch.negative, scratch.content, grid, ρq, nothing);
     Float64(sum(scratch.negative)))

# Whether the density is negative somewhere, from a copy of its columns in a scratch array
has_negative_water!(scratch, ρq) = (scratch .= columns(ρq); minimum(scratch) < 0)

fill_negative_water!(model) = nothing

# The grid variables that the fill takes as scratch: U, V, ζ, D, Eˣ, Eʸ, Fθ, Πˣ and Πʸ
water_fill_scratch(op) = op.grid_scratch

fill_negative_water!(model::MoistSpectralHydrostaticModel) =
    fill_negative_water!(model, model.dynamics.horizontal_operator.transform)

# `transform` selects the fill: this one, species by species, unless a method is more specific
function fill_negative_water!(model, transform)
    WATER_FILL[] === :none && return nothing
    grid = model.grid
    arch = grid.architecture
    op = model.dynamics.horizontal_operator
    G = water_fill_scratch(op)
    fill = op.water_fill
    neighbours = fill.neighbours
    diagnostics = resize_diagnostics!(fill.diagnostics, length(water_mass_names(model)))
    measure = WATER_FILL_DIAGNOSTICS[]
    prognostic = Oceananigans.prognostic_fields(model)
    ρχ = thermodynamic_density(model.formulation)

    # Free scratch between the last stage and the projection
    available = grid_data(G.U)
    request = grid_data(G.V)
    requested = grid_data(G.ζ)
    Λ = WATER_FILL[] === :mass ? nothing : grid_data(G.D)
    scratch = (; positive = grid_data(G.Eˣ), negative = grid_data(G.Eʸ), content = grid_data(G.Fθ))

    # What the dry air carries follows it: the water before the first fill, in scratch that is free
    # until the projection
    carried = dry_air_carried_densities(model)
    water = map(name -> prognostic[name], water_mass_names(model))
    total⁻ = grid_data(G.Πˣ)
    filled = false

    diagnostics.steps += 1

    for (n, name) in enumerate(water_mass_names(model))
        ρq = prognostic[name]

        if measure
            negative = negative_water_mass!(scratch, grid, ρq)
            diagnostics.water[n] = Float64(sum(scratch.positive)) + negative
            diagnostics.negative[n] = - negative
            diagnostics.total_negative[n] -= negative
            diagnostics.negative_cells[n] = count(<(0), scratch.negative)
            diagnostics.left_by_columns[n] = 0
            diagnostics.left_by_rings[n] = 0
        end

        has_negative_water!(scratch.negative, ρq) || continue

        if !filled && !isempty(carried)
            launch!(arch, grid, :xyz, _total_water!, total⁻, water)
        end
        filled = true

        WATER_FILL[] === :content && compute_water_density_content!(grid_columns(G.D), model, n)
        WATER_FILL[] === :buoyancy && compute_water_density_buoyancy_content!(grid_columns(G.D), model.formulation, model.microphysics, model, n)

        launch!(arch, grid, :xy, _fill_columns!, ρq, ρχ, grid, Λ)
        measure && (diagnostics.left_by_columns[n] = - negative_water_mass!(scratch, grid, ρq))

        for _ in 1:2
            has_negative_water!(scratch.negative, ρq) || break
            launch!(arch, grid, :xyz, _available_water!, available, grid, ρq)
            launch!(arch, grid, :xyz, _request_water!, request, grid, ρq, available, neighbours)
            launch!(arch, grid, :xyz, _sum_requests!, requested, request, neighbours)
            launch!(arch, grid, :xyz, _exchange_water!, ρq, ρχ, grid, available, request, requested, Λ, neighbours)
        end

        has_negative_water!(scratch.negative, ρq) || continue

        # What the pairwise fluxes have left: from all the water of the species, in proportion
        launch!(arch, grid, :xyz, _water_masses!, scratch.positive, scratch.negative, scratch.content, grid, ρq, Λ)
        positive = sum(scratch.positive)
        negative = sum(scratch.negative)
        measure && (diagnostics.left_by_rings[n] = - Float64(negative))
        diagnostics.global_scalings[n] += 1
        FT = eltype(grid)
        kept = positive > 0 ? convert(FT, max(positive + negative, 0) / positive) : zero(FT)
        Λ̄ = positive > 0 ? convert(FT, sum(scratch.content) / positive) : zero(FT)
        launch!(arch, grid, :xyz, _scale_water!, ρq, ρχ, Λ, kept, Λ̄)
        @debug "The pairwise fill left negative $name: scaled all of it" kept
    end

    filled && !isempty(carried) && carry_with_dry_air!(model, carried, water, total⁻, grid_data(G.Πʸ), grid_data(G.Eʸ))

    return nothing
end
