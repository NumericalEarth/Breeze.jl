#####
##### Mass-weighted scalar stages on a pressure-level grid
#####
#
# On a `PressureLevelGrid` the stages advance a prognostic scalar density ρc through the mass of
# the scalar per unit area, M = (Δp / g) c, and recombine M linearly:
#
#   - when the step starts, the scalars of `U⁰` are stored as M (`store_initial_layer_masses!`);
#   - when a stage starts, pˢ⁻ ← pˢ, and the state of the scalar is M = (Δp⁻ / g) ρc / ρ;
#   - a tendency per unit volume G enters as Δz⁻ G, and transport as the divergence of the face
#     fluxes per unit area (`layer_mass_flux_divergence`);
#   - when the stage ends, c = M / (Δp / g) at the new surface pressure and ρc = ρ c, with the
#     density ρ of the grid that the stage started from: `update_state!` re-diagnoses ρ and
#     carries ρc with it at fixed c.
#
# The conversions (`PressureLevelDiscretization.scalar_layer_mass`, `layer_mass_tendency`,
# `scalar_density_from_layer_mass`) are identities on every other grid, and there the launchers
# below call the kernels of the stages as they were, so that the results are bitwise unchanged.

# The prognostic scalars: every prognostic field but the momentum and the dynamics' own (pˢ)
function layer_mass_scalar_names(model)
    excluded = (prognostic_momentum_field_names(model.dynamics)..., prognostic_dynamics_field_names(model.dynamics)...)
    return filter(name -> name ∉ excluded, keys(prognostic_fields(model)))
end

@kernel function _convert_to_layer_mass!(ρc, grid)
    i, j, k = @index(Global, NTuple)
    @inbounds ρc[i, j, k] = scalar_layer_mass(i, j, k, grid, ρc)
end

@kernel function _convert_tendency_to_layer_mass!(G, grid)
    i, j, k = @index(Global, NTuple)
    @inbounds G[i, j, k] = layer_mass_tendency(i, j, k, grid, G[i, j, k])
end

# The same conversions of every field of a tuple, in one kernel
@inline convert_to_layer_masses_at!(i, j, k, grid, ::Tuple{}) = nothing

@inline function convert_to_layer_masses_at!(i, j, k, grid, ρc::Tuple)
    c = first(ρc)
    @inbounds c[i, j, k] = scalar_layer_mass(i, j, k, grid, c)
    return convert_to_layer_masses_at!(i, j, k, grid, Base.tail(ρc))
end

@inline convert_tendencies_to_layer_mass_at!(i, j, k, grid, ::Tuple{}) = nothing

@inline function convert_tendencies_to_layer_mass_at!(i, j, k, grid, G::Tuple)
    Gᶜ = first(G)
    @inbounds Gᶜ[i, j, k] = layer_mass_tendency(i, j, k, grid, Gᶜ[i, j, k])
    return convert_tendencies_to_layer_mass_at!(i, j, k, grid, Base.tail(G))
end

@kernel function _convert_to_layer_masses!(ρc, grid)
    i, j, k = @index(Global, NTuple)
    convert_to_layer_masses_at!(i, j, k, grid, ρc)
end

@kernel function _convert_tendencies_to_layer_mass!(G, grid)
    i, j, k = @index(Global, NTuple)
    convert_tendencies_to_layer_mass_at!(i, j, k, grid, G)
end

# One launch per field, or one for all of them (see `Breeze.AtmosphereModels.FusedTracerKernels`)
function launch_layer_mass_conversion!(::SeparateTracerKernels, grid, U⁰, names)
    for name in names
        launch!(grid.architecture, grid, :xyz, _convert_to_layer_mass!, U⁰[name], grid)
    end
    return nothing
end

function launch_layer_mass_conversion!(::FusedTracerKernels, grid, U⁰, names)
    isempty(names) && return nothing
    launch!(grid.architecture, grid, :xyz, _convert_to_layer_masses!, map(name -> U⁰[name], names), grid)
    return nothing
end

function launch_layer_mass_tendency_conversion!(::SeparateTracerKernels, grid, G, names)
    for name in names
        launch!(grid.architecture, grid, :xyz, _convert_tendency_to_layer_mass!, G[name], grid)
    end
    return nothing
end

function launch_layer_mass_tendency_conversion!(::FusedTracerKernels, grid, G, names)
    isempty(names) && return nothing
    launch!(grid.architecture, grid, :xyz, _convert_tendencies_to_layer_mass!, map(name -> G[name], names), grid)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

On a [`PressureLevelGrid`](@ref Breeze.PressureLevelDiscretization.PressureLevelGrid), store
the scalars `names` of the initial state `U⁰` of a time step as their masses per unit area,
`M = (Δp / g) ρc / ρ`, at the surface pressure and density of the start of the step, with one
kernel per scalar or one for all of them, as `kernels` chooses. Nothing on any other grid.
"""
store_initial_layer_masses!(kernels, grid, U⁰, names) = nothing

function store_initial_layer_masses!(kernels, grid::PressureLevelGrid, U⁰, names)
    store_previous_surface_pressure!(grid)
    launch_layer_mass_conversion!(kernels, grid, U⁰, names)
    return nothing
end

# On a multi-region grid, region by region: every region has its own surface pressure and density
function store_initial_layer_masses!(kernels, grid::MultiRegionPressureLevelGrid, U⁰, names)
    @apply_regionally store_initial_layer_masses!(kernels, grid, U⁰, names)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Convert the tendencies per unit volume `G` of the fields `names` to the units of the stages, `Δz⁻ G`
with the depth of the cell at the start of the stage, on a
[`PressureLevelGrid`](@ref Breeze.PressureLevelDiscretization.PressureLevelGrid), with one kernel
per field or one for all of them, as `kernels` chooses. Nothing on any other grid.
"""
convert_tendencies_to_layer_mass!(kernels, grid, G, names) = nothing

function convert_tendencies_to_layer_mass!(kernels, grid::PressureLevelGrid, G, names)
    launch_layer_mass_tendency_conversion!(kernels, grid, G, names)
    return nothing
end

function convert_tendencies_to_layer_mass!(kernels, grid::MultiRegionPressureLevelGrid, G, names)
    @apply_regionally convert_tendencies_to_layer_mass!(kernels, grid, G, names)
    return nothing
end

#####
##### The SSP RK3 stage of a scalar
#####

# M = (1 - α) M⁰ + α [M + Δt Δz⁻ G], then ρc = ρ M / (Δp / g) at the new surface pressure, which
# the stage has already set: the surface pressure comes first among the prognostic fields.
@kernel function _layer_mass_ssp_rk3_substep!(u, grid, u⁰, G, Δt, α)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        M = (1 - α) * u⁰[i, j, k] + α * (scalar_layer_mass(i, j, k, grid, u) + Δt * layer_mass_tendency(i, j, k, grid, G[i, j, k]))
        u[i, j, k] = scalar_density_from_layer_mass(i, j, k, grid, M)
    end
end

# On a pressure-level grid the scalars take the mass-weighted stage; the round-off treatments
# of the time stepper are not applied to them (round to nearest).
launch_scalar_ssp_rk3_substep!(grid, scalar, rounding, arch, u, u⁰, G, Δt, α, key) =
    launch_ssp_rk3_substep!(rounding, arch, grid, u, u⁰, G, Δt, α, key)

launch_scalar_ssp_rk3_substep!(grid::PressureLevelGrid, ::Val{true}, rounding, arch, u, u⁰, G, Δt, α, key) =
    launch!(arch, grid, :xyz, _layer_mass_ssp_rk3_substep!, u, grid, u⁰, G, Δt, α)

#####
##### The completion of a stage of the multirate infinitesimal step
#####

@kernel function _set_from_layer_mass_sum!(a, grid, b, c)
    i, j, k = @index(Global, NTuple)
    @inbounds a[i, j, k] = scalar_density_from_layer_mass(i, j, k, grid, b[i, j, k] + c[i, j, k])
end

@kernel function _set_from_layer_mass_increment!(a, grid, b, c)
    i, j, k = @index(Global, NTuple)
    @inbounds a[i, j, k] = scalar_density_from_layer_mass(i, j, k, grid, b[i, j, k] + layer_mass_tendency(i, j, k, grid, c[i, j, k]))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Set the scalar `ρc = U⁰ + δ` from its initial state `U⁰` and the increment `δ` of a stage, both in
the units of the stages: `set_sum!`, or on a pressure-level grid the density of the mass per unit
area `U⁰ + δ` at the current surface pressure.
"""
set_scalar_sum!(ρc, U⁰, δ) = set_scalar_sum!(ρc.grid, ρc, U⁰, δ)
set_scalar_sum!(grid, ρc, U⁰, δ) = set_sum!(ρc, U⁰, δ)

function set_scalar_sum!(grid::PressureLevelGrid, ρc, U⁰, δ)
    launch!(grid.architecture, grid, :xyz, _set_from_layer_mass_sum!, ρc, grid, U⁰, δ)
    return nothing
end

function set_scalar_sum!(grid::MultiRegionPressureLevelGrid, ρc, U⁰, δ)
    @apply_regionally set_scalar_sum!(grid, ρc, U⁰, δ)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Set the scalar `ρc = U⁰ + δ` from its initial state `U⁰`, in the units of the stages, and an increment
`δ` per unit volume, which the gravity-wave substeps advance for the potential temperature
density: `set_sum!`, or on a pressure-level grid the density of `U⁰ + Δz⁻ δ`, with `Δz⁻` the depth of
the cell at the start of the stage.

The substeps evolve the increment per unit volume of the cell they are linearized on; reading it
with the depth of the start of the stage is consistent to first order in the change of the
surface pressure over the stage.
"""
set_substepped_scalar_sum!(ρc, U⁰, δ) = set_substepped_scalar_sum!(ρc.grid, ρc, U⁰, δ)
set_substepped_scalar_sum!(grid, ρc, U⁰, δ) = set_sum!(ρc, U⁰, δ)

function set_substepped_scalar_sum!(grid::PressureLevelGrid, ρc, U⁰, δ)
    launch!(grid.architecture, grid, :xyz, _set_from_layer_mass_increment!, ρc, grid, U⁰, δ)
    return nothing
end

function set_substepped_scalar_sum!(grid::MultiRegionPressureLevelGrid, ρc, U⁰, δ)
    @apply_regionally set_substepped_scalar_sum!(grid, ρc, U⁰, δ)
    return nothing
end
