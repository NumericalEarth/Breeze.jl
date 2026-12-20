#####
##### Conservation of the mass and of the scalar contents of HydrostaticDynamics on a Yin-Yang grid
#####
##### Each panel of a Yin-Yang grid steps all of its cells with its own fluxes, so the panels disagree
##### on the flux through the curve that divides the sphere between them. With w the fraction of a
##### cell that its panel owns, the owned content ∫ w ρc dV of a density changes at the rate -E, with
##### E = ∫ w ∇ʰ·F dV the seam budget of its horizontal flux F: the fluxes through the faces between
##### two owned cells cancel, and the vertical fluxes vanish at the ground and at the model top.
#####
##### The fixer returns E over the whole sphere. It is a global correction: it conserves the owned
##### integrals and nothing else, and it is off unless it is added to a simulation.
#####
#####   * Mass. The surface pressure gains r (pˢ - pᵗ), in proportion to the mass of the column,
#####     with r = Eᵐ / M the seam budget of the layer mass over the mass of the atmosphere.
#####
#####   * Scalars. The mass that a layer gains, ∂ρ/∂pˢ r (pˢ - pᵗ), carries the specific value c of
#####     the layer, and what is left of the seam budget of ρc is returned in proportion to the
#####     part of ρc that has the sign of most of its content:
#####
#####         δ(ρc) = c ∂ρ/∂pˢ r (pˢ - pᵗ) + rᶜ max(0, s ρc) ,    rᶜ = (Eᶜ - r Iᶜ) / Cˢ ,
#####
#####     with Iᶜ = ∫ w c ∂ρ/∂pˢ (pˢ - pᵗ) dV, C⁺ = ∫ w max(0, ρc) dV, C⁻ = ∫ w max(0, -ρc) dV,
#####     s = +1 and Cˢ = C⁺ if C⁺ ≥ C⁻, and s = -1 and Cˢ = C⁻ otherwise. A uniform c has
#####     Eᶜ = c Eᵐ and Iᶜ = c M, so rᶜ = 0 and it stays uniform on every layer of the hybrid
#####     coordinate.
#####
#####     The weight is defined for a scalar of either sign. A non-negative scalar is scaled by
#####     1 + rᶜ, which keeps it non-negative and its zeros zero, and its undershoots, if a
#####     transport scheme left any, are not amplified; a non-positive scalar is scaled by
#####     1 - rᶜ, likewise. Of a scalar that takes both signs only the part of the dominant sign
#####     is scaled, and no value changes sign while |rᶜ| < 1. Only a scalar that vanishes in
#####     every owned cell has no weight (C⁺ = C⁻ = 0): it has no content to restore, and it is
#####     left as it is. The choice of the part switches where C⁺ = C⁻; either choice conserves
#####     the integral. The seam budget of the potential temperature includes that of the
#####     hyperdiffusion, when there is one.
#####
##### The same correction serves the tendencies of the full state (kg s⁻¹) and the increment of a
##### stage of a split-explicit time stepper, whose substeps move mass with the velocity
##### perturbation (kg): only the fields that the integrals are taken over differ.
#####

struct HydrostaticConservationFixer{T, S}
    tendency_budgets :: T # seam budgets of the tendencies of the full state (see `seam_budgets`)
    stage_budgets :: S    # seam budgets of the substeps of a stage of a split-explicit time stepper, or nothing
end

Base.summary(fixer::HydrostaticConservationFixer) =
    string("HydrostaticConservationFixer of pˢ, ", join(keys(fixer.tendency_budgets.specific), ", ", " and "))
Base.summary(fixer::HydrostaticConservationFixer{Nothing}) = "HydrostaticConservationFixer of the convex scalar stages"

Base.show(io::IO, fixer::HydrostaticConservationFixer) = print(io, summary(fixer))

# Oceananigans' `add_conservation_fixer!` builds the fixer of a Yin-Yang grid through `YinYangConservationFixer`
MultiRegion.YinYangConservationFixer(model::HydrostaticModel) = HydrostaticConservationFixer(model)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The callback that conserves the dry mass and the content of every prognostic scalar of `model`,
an `AtmosphereModel` with [`HydrostaticDynamics`](@ref) on a `YinYangGrid`, which
`add_conservation_fixer!` adds to a simulation at the `TracerTendencyCallsite`.

The panels of a Yin-Yang grid disagree on the fluxes through the curve that divides the sphere
between them, so the integrals over the sphere of the mass, of the potential temperature density
and of the tracers are not conserved. The fixer returns what the seam takes to the tendency of the
surface pressure of every column, in proportion to the mass of the column, and to the tendency of
every scalar in proportion to the part of it that has the sign of most of its content, so that
a uniform mixing ratio stays uniform and a scalar of either sign, or of both, keeps the sign of
every value. With
`:GravityWaveMultirateInfinitesimalStep` it also returns the mass and the scalar contents that
the gravity-wave substeps of each stage move through the seam.

The correction is global: the integrals over the sphere are conserved to rounding error, and the
fluxes of the two panels across the seam are left as they are. Without the fixer, which is the
default, the integrals drift. The velocities are not corrected.

```jldoctest
julia> using Breeze, Oceananigans

julia> using Oceananigans.MultiRegion: YinYangGrid

julia> grid = YinYangGrid(size=(48, 16, 4), z=(0, 1), halo=(3, 3, 3));

julia> model = AtmosphereModel(grid; dynamics=HydrostaticDynamics(), momentum_advection=VectorInvariant(), tracers=:c);

julia> Breeze.HydrostaticEquations.HydrostaticConservationFixer(model)
HydrostaticConservationFixer of pˢ, ρθ, ρqᵛ and c
```
"""
function HydrostaticConservationFixer(model::HydrostaticModel)
    dynamics = model.dynamics
    specific = specific_closure_scalar_fields(model)
    flux_divergences = NamedTuple{keys(specific)}(map(name -> total_flux_divergence(model, name), keys(specific)))

    tendency_budgets = seam_budgets(model, dynamics.density, dynamics.surface_pressure, model.velocities,
                                    specific, flux_divergences)

    return HydrostaticConservationFixer(tendency_budgets, stage_seam_budgets(model.timestepper, model))
end

# The horizontal flux divergence of a scalar in the tendencies: that of advection, and for the
# potential temperature also that of the hyperdiffusion, whose fluxes the panels disagree on at
# the seam like any others
function total_flux_divergence(model, name)
    advective = flux_divergence(model, name)
    hyperdiffusion = model.dynamics.hyperdiffusion
    name == thermodynamic_density_name(model.formulation) || return advective
    return total_flux_divergence(advective, hyperdiffusion, model)
end

total_flux_divergence(advective, ::Nothing, model) = advective

total_flux_divergence(advective, hyperdiffusion, model) =
    advective + KernelFunctionOperation{Center, Center, Center}(hyperdiffusion_flux_divergence, model.grid, hyperdiffusion,
                                                                model.dynamics.density,
                                                                model.formulation.potential_temperature)

# The seam budgets of the substeps of a time stepper that has them
stage_seam_budgets(timestepper, model) = nothing

#####
##### Seam budgets
#####

# Horizontal divergence of the mass flux of layer `k` per unit volume of the grid
@inline layer_mass_flux_divergence(i, j, k, grid, ρ, u, v) =
    V⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, mass_flux_x, ρ, u) + δyᵃᶜᵃ(i, j, k, grid, mass_flux_y, ρ, v))

# The density of a scalar that the mass (pˢ - pᵗ) / g of its column, spread over the layers as the
# surface pressure spreads it, would carry: c ∂ρ/∂pˢ (pˢ - pᵗ)
@inline mass_coupled_density(i, j, k, grid, c, pˢ, B, pᵗ, g) =
    @inbounds c[i, j, k] * layer_mass_derivative(i, j, k, grid, B, g) * (pˢ[i, j, 1] - pᵗ)

# The parts of the density of a scalar of either sign, and the weight of its correction: the part
# whose sign is `s` (+1 or -1)
@inline positive_density(i, j, k, grid, ρ, c) = @inbounds max(0, ρ[i, j, k] * c[i, j, k])
@inline negative_density(i, j, k, grid, ρ, c) = @inbounds max(0, - ρ[i, j, k] * c[i, j, k])
@inline signed_density(i, j, k, grid, ρ, c, s) = @inbounds max(0, s * (ρ[i, j, k] * c[i, j, k]))

#####
##### The integrals of a correction are taken together, in one kernel per panel (`OwnedIntegrals`), and
##### stay on the device, where the kernels of the correction read them: no value crosses to the host.
##### They come in two groups, each led by the integral of the mass and followed by those of the
##### scalars in their order:
#####
#####   * the budgets: Eᵐ, then Eᶜ of every scalar;
#####   * the contents: M, then Iᶜ, C⁺ and C⁻ of every scalar.
#####

# The mass (pˢ - pᵗ) / g of the atmosphere returns at the rate r = Δtˢ Eᵐ / M, where Δtˢ is the
# length of the stage whose budgets are rates, and 1 for budgets that are already integrated
@inline mass_return_rate(budgets, contents, Δtˢ) = Δtˢ * owned_sum(budgets, 1) / owned_sum(contents, 1)

# What is left of the budget of scalar `n` once the returned mass has carried its share, over the
# content of the part that has the sign `s` of most of the scalar: rᶜ, with s
@inline function scalar_return_rate(budgets, contents, Δtˢ, n)
    r = mass_return_rate(budgets, contents, Δtˢ)
    Iᶜ = owned_sum(contents, 3n - 1)
    C⁺ = owned_sum(contents, 3n)
    C⁻ = owned_sum(contents, 3n + 1)
    s = ifelse(C⁺ ≥ C⁻, 1, -1)
    Cˢ = max(C⁺, C⁻)
    E = Δtˢ * owned_sum(budgets, n + 1) - r * Iᶜ
    rᶜ = ifelse(Cˢ > 0, E / Cˢ, zero(Cˢ))
    return rᶜ, s
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the integrals over the owned cells of a Yin-Yang grid from which the seam budget of the
layer mass `ρ` of the surface pressure `pˢ`, carried by the horizontal velocities `u` and `v` of
`velocities`, is returned, with the budgets of the scalars whose `specific` values and horizontal
`flux_divergences` are given by name, as two `OwnedIntegrals`:

- `budgets`: ``Eᵐ = ∫ w ∇ʰ·(ρ 𝐮) dV``, then ``Eᶜ = ∫ w ∇ʰ·F dV`` of every scalar;
- `contents`: ``M = ∫ w ρ dV``, then for every scalar ``Iᶜ = ∫ w c ∂ρ/∂pˢ (pˢ - pᵗ) dV``,
  ``C⁺ = ∫ w \\max(0, ρ c) dV`` and ``C⁻ = ∫ w \\max(0, -ρ c) dV``.
"""
function seam_budgets(model, ρ, pˢ, velocities, specific, flux_divergences)
    grid = model.grid
    dynamics = model.dynamics
    B = dynamics.surface_pressure_coefficient
    pᵗ = dynamics.top_pressure
    g = model.thermodynamic_constants.gravitational_acceleration
    center_operation(f, args...) = KernelFunctionOperation{Center, Center, Center}(f, grid, args...)

    mass_budget = center_operation(layer_mass_flux_divergence, ρ, velocities.u, velocities.v)

    scalar_contents = map(values(specific)) do c
        (center_operation(mass_coupled_density, c, pˢ, B, pᵗ, g),
         center_operation(positive_density, ρ, c),
         center_operation(negative_density, ρ, c))
    end

    budgets = OwnedIntegrals(grid, (mass_budget, values(flux_divergences)...))
    contents = OwnedIntegrals(grid, (ρ, reduce((a, b) -> (a..., b...), scalar_contents; init=())...))

    return (; ρ, pˢ, specific, budgets, contents)
end

#####
##### The correction
#####

@kernel function _return_mass_budget!(Gpˢ, pˢ, pᵗ, budgets, contents, Δtˢ)
    i, j = @index(Global, NTuple)
    r = convert(eltype(Gpˢ), mass_return_rate(budgets, contents, Δtˢ))
    @inbounds Gpˢ[i, j, 1] += r * (pˢ[i, j, 1] - pᵗ)
end

@kernel function _return_scalar_budget!(Gρc, grid, c, ρ, pˢ, B, pᵗ, g, budgets, contents, n)
    i, j, k = @index(Global, NTuple)
    FT = eltype(Gρc)
    r = convert(FT, mass_return_rate(budgets, contents, 1))
    rᶜ, s = scalar_return_rate(budgets, contents, 1, n)
    @inbounds Gρc[i, j, k] += r * mass_coupled_density(i, j, k, grid, c, pˢ, B, pᵗ, g) +
                              convert(FT, rᶜ) * signed_density(i, j, k, grid, ρ, c, s)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Add to the surface pressure and to the scalars of every `NamedTuple` of `targets` the seam
budgets of `budgets` (see [`seam_budgets`](@ref)): to tendencies when the budgets are those of
the fluxes, and to increments when they are those of the fluxes integrated over a stage.
"""
function return_seam_budgets!(targets, budgets, model)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    B = dynamics.surface_pressure_coefficient
    pᵗ = dynamics.top_pressure
    g = model.thermodynamic_constants.gravitational_acceleration
    (; ρ, pˢ, specific) = budgets
    E = budgets.budgets.sums
    C = budgets.contents.sums

    compute_owned_integrals!(budgets.budgets, grid)
    compute_owned_integrals!(budgets.contents, grid)

    for target in targets
        @apply_regionally launch!(arch, grid, :xy, _return_mass_budget!, target.pˢ, pˢ, pᵗ, E, C, 1)
    end

    for (n, name) in enumerate(keys(specific))
        for target in targets
            @apply_regionally launch!(arch, grid, :xyz, _return_scalar_budget!, target[name], grid,
                                      specific[name], ρ, pˢ, B, pᵗ, g, E, C, n)
        end
    end

    return nothing
end

# At the `TracerTendencyCallsite` of every stage the tendencies about to be integrated have just
# been computed from the current state, and the tracers are specific
function (fixer::HydrostaticConservationFixer)(model)
    return_seam_budgets!(tuple(model.timestepper.Gⁿ), fixer.tendency_budgets, model)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return to the fields of every `NamedTuple` of `targets` what the substeps of the stage that a
split-explicit time stepper has just completed moved through the seam of a Yin-Yang grid. Called
by the time stepper for the function of each of its tendency callbacks: only a
[`HydrostaticConservationFixer`](@ref) acts.
"""
correct_completed_stage!(callback_function, model, targets) = nothing

function correct_completed_stage!(fixer::HydrostaticConservationFixer, model, targets)
    return_seam_budgets!(targets, fixer.stage_budgets, model)
    return nothing
end

#####
##### Seam budgets of the gravity-wave substeps
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the [`seam_budgets`](@ref) of a stage of the gravity-wave substeps of `substepper`. The
substeps move the layer mass, the potential temperature and the other scalars of the state at
the start of the time step, whose surface pressure is `pˢ⁰`, with the mass fluxes of the
velocity perturbation, which are linear in it. Their budget over a stage is therefore that of
the flux of the integrated velocity perturbation, once the time stepper has taken from it the
part that the full tendencies carry.
"""
function gravity_wave_seam_budgets(substepper::GravityWaveSubstepper, pˢ⁰, model)
    grid = model.grid
    ρᴸ = substepper.linearization.ρ
    (; u, v) = substepper.integrated_velocities
    θ_name = thermodynamic_density_name(model.formulation)
    specific = merge(NamedTuple{(θ_name,)}((substepper.linearization.θ,)), substepper.specific_scalars)

    flux_divergences = map(specific) do cᴸ
        KernelFunctionOperation{Center, Center, Center}(div_xy_ρUc, grid, substepper.advection, ρᴸ, (; u, v), cᴸ)
    end

    return seam_budgets(model, ρᴸ, pˢ⁰, (; u, v), specific, flux_divergences)
end

#####
##### Seam budgets of the convex scalar stages
#####
##### A convex stage carries the layer mass and every scalar of `specific_scalars` with one mass flux, that of
##### the stage velocities 𝐮̂ (`compute_stage_transport_velocities!`), from the state the stage starts from:
#####
#####     Mⁱ = (1 - w) M⁰ + w M^{i-1} - Δtˢ ∇·F ,
#####
##### so what the seam takes from the owned content over the stage is Δtˢ E, with E = ∫ w ∇·F dV. The stage kernel
##### of each scalar leaves the flux divergence that it applies in a field of the budgets (`divergences`), so E is
##### the owned integral of what the stage did, with its limiters, and the WENO fluxes are not formed a second
##### time (the vertical fluxes vanish at the ground and at the top, so the owned integral of the divergence is that
##### of its horizontal part). The budgets and the contents are integrated together, once the stage is complete.
##### Returning Δtˢ E at every stage restores the owned content to the convex combination of the owned contents,
##### so that the integrals over the sphere are conserved.
#####
##### On a pressure-level grid the layer density is diagnosed from the surface pressure by `update_state!`,
##### which carries every scalar density at fixed mixing ratio: the mass returned through pˢ brings the scalar
##### mass c ΔB δpˢ / g with it, and only the rest, Δtˢ Eᶜ - r Iᶜ, is returned to the scalar itself, in
##### proportion to the part of it with the sign of most of its content. The potential temperature is not a
##### convex-stage scalar (the substeps advance it) and is not corrected here.

mutable struct ConvexStageSeamBudgets{N, D, I, B, C}
    names :: N               # the convex-stage scalars, in the order of their integrals
    divergences :: D         # the flux divergence of every scalar that its stage kernel applied, by name
    integrals :: I           # the owned integrals of the budgets followed by those of the contents, in one evaluation
    budgets :: B             # the sums of the budgets (kg s⁻¹): Eᵐ, then Eᶜ of every scalar (a view of `integrals.sums`)
    contents :: C            # the sums of the contents of the state the stage completed: M, then Iᶜ, C⁺ and C⁻ of every scalar
    stage_time_step :: Float64 # Δtˢ of the stage whose budgets are recorded: it moved Δtˢ Eᵐ and Δtˢ Eᶜ through the seam
end

# The content of a layer per unit volume of the grid, (Δp / g) / (Az Δz) times its own area: owned_integral of it is
# the owned mass of the layers at the current surface pressure (exact, whatever density the grid still holds)
@inline layer_mass_density(i, j, k, grid) = layer_mass(i, j, k, grid) / Δzᶜᶜᶜ(i, j, k, grid)
@inline signed_scalar_content(i, j, k, grid, r, s) = @inbounds max(0, s * r[i, j, k]) * layer_mass_density(i, j, k, grid)
@inline scalar_mass_coupled(i, j, k, grid, r, B, pˢ, pᵗ, g) =
    @inbounds r[i, j, k] * (B[i, j, k] - B[i, j, k+1]) * (pˢ[i, j, 1] - pᵗ) / (g * Δzᶜᶜᶜ(i, j, k, grid))

# The flux divergence that a stage kernel left, in the units of the integrals (per unit volume): `layer_mass_flux_divergence`
# is per unit area on a pressure-level grid
@inline stage_flux_divergence_density(i, j, k, grid, D) = @inbounds D[i, j, k]
@inline stage_flux_divergence_density(i, j, k, grid::PressureLevelGrid, D) =
    @inbounds D[i, j, k] * (Azᶜᶜᶜ(i, j, k, grid) / Vᶜᶜᶜ(i, j, k, grid))

function convex_stage_seam_budgets(timestepper, model)
    grid = model.grid
    substepper = timestepper.substepper
    ρ = model.dynamics.density
    ∫𝐮′ = substepper.integrated_velocities
    B = model.dynamics.surface_pressure_coefficient
    pˢ = model.dynamics.surface_pressure
    pᵗ = model.dynamics.top_pressure
    g = model.thermodynamic_constants.gravitational_acceleration
    prognostic = prognostic_fields(model)
    names = keys(substepper.specific_scalars)
    operation(f, args...) = KernelFunctionOperation{Center, Center, Center}(f, grid, args...)
    fractions = map(name -> LayerMassFraction(prognostic[name], ρ), names)

    divergences = NamedTuple{names}(map(_ -> CenterField(grid), names))
    scalar_budgets = map(D -> operation(stage_flux_divergence_density, D), values(divergences))

    scalar_contents = map(fractions) do r
        (operation(scalar_mass_coupled, r, B, pˢ, pᵗ, g),
         operation(signed_scalar_content, r, 1),
         operation(signed_scalar_content, r, -1))
    end

    # One evaluation at the end of the stage serves both: the flux divergences stay in their fields until the next
    # stage, and the mass flux and the layer masses of the stage are those of the state it started from
    # (the density is diagnosed by `update_state!`, after the return)
    budget_operands = (operation(layer_mass_flux_divergence, ρ, ∫𝐮′.u, ∫𝐮′.v), scalar_budgets...)
    content_operands = (operation(layer_mass_density), reduce((a, b) -> (a..., b...), scalar_contents; init=())...)
    integrals = OwnedIntegrals(grid, (budget_operands..., content_operands...))
    nb = length(budget_operands)
    budgets = view(integrals.sums, :, :, 1:nb, :)
    contents = view(integrals.sums, :, :, nb+1:size(integrals.sums, 3), :)

    return ConvexStageSeamBudgets(names, divergences, integrals, budgets, contents, 0.0)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Record the length `Δtˢ` of a convex scalar stage: called by the time stepper once the stage kernels of the scalars
have advanced them, leaving their flux divergences in `stage_flux_divergences`. The integrals of the budgets and of
the contents are evaluated together, once, when the stage is returned. Only a [`HydrostaticConservationFixer`](@ref)
whose stage budgets are those of the convex scalar stages acts.
"""
record_stage_seam_budgets!(callback_function, model, Δtˢ) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The fields, by scalar name, in which the stage kernels of the convex scalar stages leave the flux divergence that they
apply, for the budgets of the fixer `callback_function`; `nothing` for any other callback.
"""
stage_flux_divergences(callback_function) = nothing
stage_flux_divergences(fixer::HydrostaticConservationFixer{<:Any, <:ConvexStageSeamBudgets}) = fixer.stage_budgets.divergences
record_stage_seam_budgets!(fixer::HydrostaticConservationFixer, model, Δtˢ) =
    record_stage_seam_budgets!(fixer.stage_budgets, model, Δtˢ)

function record_stage_seam_budgets!(budgets::ConvexStageSeamBudgets, model, Δtˢ)
    budgets.stage_time_step = Δtˢ
    return nothing
end

@kernel function _return_convex_scalar_budget!(ρc, budgets, contents, Δtˢ, n)
    i, j, k = @index(Global, NTuple)
    rᶜ, s = scalar_return_rate(budgets, contents, Δtˢ, n)
    @inbounds ρc[i, j, k] += convert(eltype(ρc), rᶜ) * max(0, s * ρc[i, j, k])
end

function return_convex_stage_seam_budgets!(targets, budgets::ConvexStageSeamBudgets, model)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    pˢ = dynamics.surface_pressure
    pᵗ = dynamics.top_pressure
    E = budgets.budgets
    C = budgets.contents
    Δtˢ = budgets.stage_time_step
    prognostic = prognostic_fields(model)

    compute_owned_integrals!(budgets.integrals, grid)

    launch_convex_stage_returns!(model.tendency_kernels, arch, grid, map(target -> target.pˢ, targets),
                                 map(name -> prognostic[name], budgets.names), pˢ, pᵗ, E, C, Δtˢ)

    return nothing
end

# One launch per surface pressure and per scalar, or one for the surface pressures and one for the scalars
# (see `Breeze.AtmosphereModels.FusedTracerKernels`)
function launch_convex_stage_returns!(::SeparateTracerKernels, arch, grid, surface_pressures, scalars, pˢ, pᵗ, E, C, Δtˢ)
    for target in surface_pressures
        @apply_regionally launch!(arch, grid, :xy, _return_mass_budget!, target, pˢ, pᵗ, E, C, Δtˢ)
    end

    for (n, ρc) in enumerate(scalars)
        @apply_regionally launch!(arch, grid, :xyz, _return_convex_scalar_budget!, ρc, E, C, Δtˢ, n)
    end

    return nothing
end

function launch_convex_stage_returns!(::FusedTracerKernels, arch, grid, surface_pressures, scalars, pˢ, pᵗ, E, C, Δtˢ)
    if isempty(scalars)
        @apply_regionally launch!(arch, grid, :xy, _return_mass_budgets!, surface_pressures, pˢ, pᵗ, E, C, Δtˢ)
    else
        @apply_regionally launch!(arch, grid, :xyz, _return_convex_stage_budgets!, surface_pressures, scalars, pˢ, pᵗ, E, C, Δtˢ)
    end
    return nothing
end

# The return of the mass to every target of a tuple. One of them may be the surface pressure `pˢ` itself, which each
# of the separate kernels reads before that target is changed: so the return is computed first, from `pˢ` unchanged.
@inline add_to_targets_at!(i, j, ::Tuple{}, δ) = nothing

@inline function add_to_targets_at!(i, j, targets::Tuple, δ)
    @inbounds first(targets)[i, j, 1] += δ
    return add_to_targets_at!(i, j, Base.tail(targets), δ)
end

@kernel function _return_mass_budgets!(targets, pˢ, pᵗ, budgets, contents, Δtˢ)
    i, j = @index(Global, NTuple)
    r = convert(eltype(pˢ), mass_return_rate(budgets, contents, Δtˢ))
    δ = @inbounds r * (pˢ[i, j, 1] - pᵗ)
    add_to_targets_at!(i, j, targets, δ)
end

# The return of the budget of every scalar of a tuple, the `n`th budget to its first
@inline return_convex_scalar_budgets_at!(i, j, k, ::Tuple{}, budgets, contents, Δtˢ, n) = nothing

@inline function return_convex_scalar_budgets_at!(i, j, k, scalars::Tuple, budgets, contents, Δtˢ, n)
    ρc = first(scalars)
    rᶜ, s = scalar_return_rate(budgets, contents, Δtˢ, n)
    @inbounds ρc[i, j, k] += convert(eltype(ρc), rᶜ) * max(0, s * ρc[i, j, k])
    return return_convex_scalar_budgets_at!(i, j, k, Base.tail(scalars), budgets, contents, Δtˢ, n + 1)
end

# The return of the mass and of every scalar in one kernel: the thread of the lowest layer of a column returns the mass,
# and is the only one to read the surface pressure of the column before the targets change
@kernel function _return_convex_stage_budgets!(targets, scalars, pˢ, pᵗ, budgets, contents, Δtˢ)
    i, j, k = @index(Global, NTuple)
    if k == 1
        r = convert(eltype(pˢ), mass_return_rate(budgets, contents, Δtˢ))
        δ = @inbounds r * (pˢ[i, j, 1] - pᵗ)
        add_to_targets_at!(i, j, targets, δ)
    end
    return_convex_scalar_budgets_at!(i, j, k, scalars, budgets, contents, Δtˢ, 1)
end

@kernel function _return_convex_scalar_budgets!(scalars, budgets, contents, Δtˢ)
    i, j, k = @index(Global, NTuple)
    return_convex_scalar_budgets_at!(i, j, k, scalars, budgets, contents, Δtˢ, 1)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return what the last convex scalar stage returned, for diagnostics: `mass`, the rate `r` of the surface
pressure, and `scalars`, the rate `rᶜ` of every scalar by name. The rates are read from the device.
"""
function last_stage_correction(budgets::ConvexStageSeamBudgets)
    E = on_architecture(CPU(), budgets.budgets)
    C = on_architecture(CPU(), budgets.contents)
    Δtˢ = budgets.stage_time_step
    rates = ntuple(n -> first(scalar_return_rate(E, C, Δtˢ, n)), length(budgets.names))
    return (mass = mass_return_rate(E, C, Δtˢ), scalars = NamedTuple{budgets.names}(rates))
end

correct_completed_stage!(fixer::HydrostaticConservationFixer{<:Any, <:ConvexStageSeamBudgets}, model, targets) =
    return_convex_stage_seam_budgets!(targets, fixer.stage_budgets, model)

# With convex scalar stages the mass and the convex-stage scalars are corrected stage by stage, with the
# budgets of the stage mass flux; the tendencies carry no transport of those scalars to correct
(fixer::HydrostaticConservationFixer{<:Any, <:ConvexStageSeamBudgets})(model) = nothing
