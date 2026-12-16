#####
##### Implicit-explicit vertical advection
#####
##### The stages of the multirate step carry the scalars and the velocities through the z-faces with the
##### mass flux of continuity W, explicitly and with centered interface values: a grid-point storm with a
##### vertical Courant number of 3 to 4 breaks the column. The mass flux of every face is split by clipping,
#####
#####   Wᵉ = sign(W) min(|W|, ν★ min(m⁻, m⁺) / Δt) ,   Wⁱ = W - Wᵉ ,
#####
##### with m the masses per unit area of the layers beside the face. The stages advect with Wᵉ. For the
##### scalars they let Wⁱ cross each layer with the specific value c⁰ that the layer had at the start of the
##### step (a placeholder, `- c⁰ δWⁱ`, which advects nothing and keeps the mass of the scalar with the mass
##### of the layer), and after the third stage one backward Euler upwind step per column replaces the
##### placeholder by the flux of the new values, with the flux W̄ = Σ bⱼ Wⁱ⁽ʲ⁾ that the stages recombined:
#####
#####   Mⁿ⁺¹ = M* + Δt c⁰ δW̄ - Δt δ(W̄ c̃ⁿ⁺¹) ,   c̃ the value of the layer the flux leaves.
#####
##### The column mass of every scalar changes by its horizontal fluxes and sources alone, a uniform
##### specific value stays uniform, and so does a uniform ratio per unit of dry air (the scheme is linear
##### and the same for every scalar). The velocities take the upwind advective form, which keeps a
##### maximum principle. Where no face exceeds ν★ the step is bitwise the explicit one.
#####

# Internal switches of the prototype ladder (not public API). `VERTICAL_ADVECTION`: `:implicit_explicit`,
# the scheme above under `ExponentialMultirateInfinitesimalStep`; `:explicit`, all of W in the stages.
# `EXPLICIT_VERTICAL_COURANT`: ν★, the Courant number of the time step above which a face is implicit.
const VERTICAL_ADVECTION = Ref(:implicit_explicit)
const EXPLICIT_VERTICAL_COURANT = Ref(1.0)

# The state of the scheme, in the horizontal operator: the implicit mass flux Wⁱ of the diagnosed state,
# that of the state the tendencies were computed on, the flux W̄ of the step (N × (Nz + 1) each), the time
# step of the split (zero: no split), and whether Wⁱ is non-zero in the state, in the tendencies, in the step
struct ImplicitVerticalAdvection{W, FT, S}
    mass_flux :: W
    tendency_mass_flux :: W
    step_mass_flux :: W
    time_step :: Base.RefValue{FT}
    active :: Base.RefValue{Bool}
    tendency_active :: Base.RefValue{Bool}
    step_active :: S
end

# Whether the flux W̄ of the last step is non-zero. The step does not read it: it launches whenever the
# scheme has run (`launched`), so that no step waits on the device. Queried as `step_active[]`, a
# diagnostic, it reads W̄ on the host.
struct StepFlux{W}
    launched :: Base.RefValue{Bool}
    flux :: W
end

Base.getindex(s::StepFlux) = s.launched[] && any(!iszero, s.flux)
Base.setindex!(s::StepFlux, launched::Bool) = (s.launched[] = launched; s)

function ImplicitVerticalAdvection(arch, FT, N, Nz)
    face_array() = on_architecture(arch, zeros(FT, N, Nz + 1))
    W̄ = face_array()
    return ImplicitVerticalAdvection(face_array(), face_array(), W̄, Ref(zero(FT)), Ref(false), Ref(false), StepFlux(Ref(false), W̄))
end

@kernel function _split_vertical_mass_flux!(ρw, Wⁱ, grid, A, B, pˢ, ν_gΔt)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds begin
        Wⁱ[i, 1] = zero(grid)
        Wⁱ[i, Nz+1] = zero(grid)
        for k in 2:Nz
            Δp = min(layer_pressure_thickness(i, j, k - 1, A, B, pˢ), layer_pressure_thickness(i, j, k, A, B, pˢ))
            W★ = ν_gΔt * Δp
            W = ρw[i, j, k]
            Wᵉ = clamp(W, -W★, W★)
            Wⁱ[i, k] = W - Wᵉ
            ρw[i, j, k] = Wᵉ
        end
    end
end

# Split the vertical mass flux of the diagnosed state: the explicit part stays in the field of the
# model, which the tendencies of the stages read; the implicit part goes to the operator
function split_vertical_mass_flux!(model)
    dynamics = model.dynamics
    ia = dynamics.discretization.implicit_advection
    Δt = ia.time_step[]

    if Δt == 0
        ia.active[] && fill!(ia.mass_flux, 0)
        ia.active[] = false
        return nothing
    end

    grid = model.grid
    FT = eltype(grid)
    g = model.thermodynamic_constants.gravitational_acceleration
    ν_gΔt = convert(FT, EXPLICIT_VERTICAL_COURANT[] / (g * Δt))
    launch!(grid.architecture, grid, :xy, _split_vertical_mass_flux!, dynamics.vertical_mass_flux, ia.mass_flux, grid,
            dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure, ν_gΔt)
    # The split is not read on the host (a synchronization at every state update): with IEVA on, the stages and the
    # implicit step always take the implicit part, which is exactly zero where the explicit Courant limit holds,
    # and the transport velocity is computed again from the explicit part, which is then the whole flux, bit for bit
    ia.active[] = true
    explicit_transport_velocity!(grid, model)
    return nothing
end

# The scalars of a grid without pressure levels are carried by the velocity `w` through the coordinate
# surfaces (`HydrostaticEquations.coordinate_transport_velocities`), which `_compute_spectral_vertical_mass_flux!`
# computed from the whole mass flux: it is computed again from the explicit part, which the stages carry, so
# that the part the implicit step carries is not carried twice. A pressure-level grid carries its scalars with
# the mass flux itself.
explicit_transport_velocity!(grid::PressureLevelGrid, model) = nothing

function explicit_transport_velocity!(grid, model)
    dynamics = model.dynamics
    launch!(grid.architecture, grid, :xy, _explicit_transport_velocity!, model.velocities.w, grid,
            dynamics.vertical_mass_flux, dynamics.density)
    return nothing
end

@kernel function _explicit_transport_velocity!(w, grid, ρw, ρ)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    @inbounds for k in 1:Nz-1
        w[i, j, k+1] = 2 * ρw[i, j, k+1] / (ρ[i, j, k] + ρ[i, j, k+1])
    end
end

# The implicit mass flux of the state whose tendencies are being computed: the stages read this copy,
# whatever diagnoses the state again before they do
function hold_tendency_mass_flux!(::EulerianSpectralTransport, model)
    ia = model.dynamics.discretization.implicit_advection
    (ia.active[] || ia.tendency_active[]) && copyto!(ia.tendency_mass_flux, ia.mass_flux)
    ia.tendency_active[] = ia.active[]
    return nothing
end

# The time step of the split, before the tendencies of the step are computed
function set_implicit_advection_time_step!(model, Δt)
    ia = model.dynamics.discretization.implicit_advection
    ia.time_step[] = VERTICAL_ADVECTION[] === :implicit_explicit ? Δt : zero(Δt)
    return nothing
end

# The placeholders of several scalars in one launch
@kernel function _add_implicit_flux_placeholders!(Gs, grid, Wⁱ, ρc⁰s, ρ⁰)
    i, j, k = @index(Global, NTuple)
    map((G, ρc⁰) -> (@inbounds G[i, j, k] -= ρc⁰[i, j, k] / ρ⁰[i, k] * (Wⁱ[i, k+1] - Wⁱ[i, k]) / stage_layer_depth(i, j, k, grid); nothing), Gs, ρc⁰s)
end

# Stage i: the placeholder in the tendencies `G` of the scalars `names`, in the units of the stages,
# and the flux of the step, W̄ += bᵢ Wⁱ
function add_implicit_flux_placeholders!(G, U⁰, fast, op, model, names, i, bᵢ)
    ia = op.implicit_advection
    i == 1 && (ia.step_active.launched[] && fill!(ia.step_mass_flux, 0); ia.step_active[] = false)
    ia.tendency_active[] || return nothing

    grid = model.grid
    ia.step_mass_flux .+= convert(eltype(grid), bᵢ) .* ia.tendency_mass_flux
    ia.step_active[] = true
    isempty(names) || launch!(grid.architecture, grid, :xyz, _add_implicit_flux_placeholders!,
                              map(name -> G[name], names), grid, ia.tendency_mass_flux, map(name -> U⁰[name], names), fast.frozen.ρ)
    return nothing
end

# What the solve reads and changes. A scalar (`Val(true)`: flux form): the specific value after the
# stages, c* = (U⁰ + δ) / m in the units of the stages, that of the start of the step, c⁰ = U⁰ / ρ⁰, and
# the increment δ takes m d. A velocity (`Val(false)`: advective form): the field itself.
@inline staged_value(i, j, k, grid, ::Val{true}, δ, U⁰, ρ⁰, m) = @inbounds (U⁰[i, j, k] + δ[i, j, k]) * stage_layer_depth(i, j, k, grid) / m
@inline staged_value(i, j, k, grid, ::Val{false}, u, U⁰, ρ⁰, m) = @inbounds u[i, j, k]
@inline placeholder_residual(i, j, k, ::Val{true}, c, U⁰, ρ⁰) = @inbounds c - U⁰[i, j, k] / ρ⁰[i, k]
@inline placeholder_residual(i, j, k, ::Val{false}, c, U⁰, ρ⁰) = zero(c)
@inline flux_form_diagonal(::Val{true}, W⁻ᵏ, W⁺ᵏ, W⁻ᵏ⁺, W⁺ᵏ⁺) = W⁺ᵏ⁺ - W⁻ᵏ
@inline flux_form_diagonal(::Val{false}, W⁻ᵏ, W⁺ᵏ, W⁻ᵏ⁺, W⁺ᵏ⁺) = W⁺ᵏ - W⁻ᵏ⁺
@inline staged_change(i, j, k, grid, ::Val{true}, d, m) = m * d / stage_layer_depth(i, j, k, grid)
@inline staged_change(i, j, k, grid, ::Val{false}, d, m) = d

@inline layer_mass_per_area(i, j, k, A, B, pˢ, g) = layer_pressure_thickness(i, j, k, A, B, pˢ) / g

# One backward Euler upwind step of the advection by W̄ over Δt in every column, solved for the change d
# of the specific value (the right-hand side is a sum of differences: zero for a uniform value) by the
# Thomas algorithm. Face k is between layers k - 1 and k; W̄ vanishes on faces 1 and Nz + 1.
#
#   - Δt W⁺ₖ dₖ₋₁ + [m + Δt D] dₖ + Δt W⁻ₖ₊₁ dₖ₊₁ = - Δt [W⁻ₖ₊₁ (c*ₖ₊₁ - c*ₖ) + W⁺ₖ (c*ₖ - c*ₖ₋₁) + (c*ₖ - c⁰ₖ)(W̄ₖ₊₁ - W̄ₖ)]
#
# with D = W⁺ₖ₊₁ - W⁻ₖ in flux form (column sums m: the mass is kept) and D = W⁺ₖ - W⁻ₖ₊₁, without the
# last term of the right-hand side, in advective form (row sums m: a maximum principle).
@inline function implicit_column_step!(f, i, j, grid, form, U⁰, ρ⁰, W̄, γ, d, A, B, pˢ, g, Δt)
    Nz = size(grid, 3)

    @inbounds begin
        β = one(Δt)
        for k in 1:Nz
            k⁻ = max(k - 1, 1)
            k⁺ = min(k + 1, Nz)
            m = layer_mass_per_area(i, j, k, A, B, pˢ, g)
            c = staged_value(i, j, k, grid, form, f, U⁰, ρ⁰, m)
            c⁻ = staged_value(i, j, k⁻, grid, form, f, U⁰, ρ⁰, layer_mass_per_area(i, j, k⁻, A, B, pˢ, g))
            c⁺ = staged_value(i, j, k⁺, grid, form, f, U⁰, ρ⁰, layer_mass_per_area(i, j, k⁺, A, B, pˢ, g))

            W⁻ᵏ = min(W̄[i, k], zero(Δt))
            W⁺ᵏ = max(W̄[i, k], zero(Δt))
            W⁻ᵏ⁺ = min(W̄[i, k+1], zero(Δt))
            W⁺ᵏ⁺ = max(W̄[i, k+1], zero(Δt))

            r = - Δt * (W⁻ᵏ⁺ * (c⁺ - c) + W⁺ᵏ * (c - c⁻) + placeholder_residual(i, j, k, form, c, U⁰, ρ⁰) * (W̄[i, k+1] - W̄[i, k]))
            a = - Δt * W⁺ᵏ
            b = m + Δt * flux_form_diagonal(form, W⁻ᵏ, W⁺ᵏ, W⁻ᵏ⁺, W⁺ᵏ⁺)

            if k == 1
                β = b
                d[i, 1] = r / β
            else
                γ[i, k] = Δt * W⁻ᵏ / β    # the upper coefficient of row k - 1 over its pivot
                β = b - a * γ[i, k]
                d[i, k] = (r - a * d[i, k-1]) / β
            end
        end

        for k in Nz-1:-1:1
            d[i, k] -= γ[i, k+1] * d[i, k+1]
        end

        for k in 1:Nz
            m = layer_mass_per_area(i, j, k, A, B, pˢ, g)
            f[i, j, k] += staged_change(i, j, k, grid, form, d[i, k], m)
        end
    end
    return nothing
end

@kernel function _step_implicit_vertical_advection!(f, grid, form, U⁰, ρ⁰, W̄, γ, d, A, B, pˢ, g, Δt)
    i, j = @index(Global, NTuple)
    implicit_column_step!(f, i, j, grid, form, U⁰, ρ⁰, W̄, γ, d, A, B, pˢ, g, Δt)
end

# Whether the stages left any flux of a column to the implicit step: where they did not, every field of
# the column is left as it is (the solve would change it by exactly zero)
@inline function column_has_implicit_flux(i, grid, W̄)
    Nz = size(grid, 3)
    any = false
    for k in 2:Nz
        @inbounds any |= !iszero(W̄[i, k])
    end
    return any
end

@inline implicit_column_steps!(::Tuple{}, i, j, grid, W̄, γ, d, A, B, pˢ, g, Δt) = nothing
@inline function implicit_column_steps!(fields::Tuple, i, j, grid, W̄, γ, d, A, B, pˢ, g, Δt)
    (f, form, U⁰, ρ⁰) = first(fields)
    implicit_column_step!(f, i, j, grid, form, U⁰, ρ⁰, W̄, γ, d, A, B, pˢ, g, Δt)
    return implicit_column_steps!(Base.tail(fields), i, j, grid, W̄, γ, d, A, B, pˢ, g, Δt)
end

# One thread per column for a group of fields (velocities and scalars), the columns without implicit flux skipped
@kernel function _step_implicit_vertical_advection_group!(fields, grid, W̄, γ, d, A, B, pˢ, g, Δt)
    i, j = @index(Global, NTuple)
    column_has_implicit_flux(i, grid, W̄) && implicit_column_steps!(fields, i, j, grid, W̄, γ, d, A, B, pˢ, g, Δt)
end

# Two N × Nz arrays of scratch for the solve (the batched transform has a method)
implicit_advection_scratch(op) = (grid_data(op.grid_scratch.U), grid_data(op.grid_scratch.V))

# After the third stage, once the surface pressure and the velocities of the stage are set: the
# velocities in place, and the increments `ΔY` of the scalars `names`, in the units of the stages
function step_implicit_vertical_advection!(ΔY, U⁰, fast, op, model, names, Δt)
    ia = op.implicit_advection
    ia.step_active.launched[] || return nothing

    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    γ, d = implicit_advection_scratch(op)   # free scratch between the corrections of the last stage and the fill
    Δt = convert(eltype(grid), Δt)
    mass = (dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure, g, Δt)

    # All the fields in one launch per group of eight (the parameters of a kernel are bounded)
    fields = ((model.velocities.u, Val(false), nothing, nothing), (model.velocities.v, Val(false), nothing, nothing),
              map(name -> (ΔY[name], Val(true), U⁰[name], fast.frozen.ρ), names)...)
    for m in 1:8:length(fields)
        group = fields[m:min(m + 7, length(fields))]
        launch!(arch, grid, :xy, _step_implicit_vertical_advection_group!, group, grid, ia.step_mass_flux, γ, d, mass...)
    end
    return nothing
end
