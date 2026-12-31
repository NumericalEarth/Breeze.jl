#####
##### Time discretization types for CompressibleDynamics
#####
##### Two top-level choices:
#####   - SplitExplicitTimeDiscretization — a multistage outer loop (a multirate
#####     infinitesimal step by default, or Wicker-Skamarock RK3) with an inner
#####     substep that evolves linearized acoustic perturbations. The default uses
#####     off-centered Crank-Nicolson and Klemp 2018 horizontal divergence damping.
#####   - ExplicitTimeStepping — fully explicit time-stepping. Tendencies
#####     (advection + PGF + buoyancy) are computed together; the time-step
#####     is bounded by the acoustic CFL.
#####

#####
##### Outer scheme interface
#####

"""
$(TYPEDEF)

Abstract supertype for the outer Runge–Kutta scheme of
[`AcousticRungeKutta3`](@ref Breeze.TimeSteppers.AcousticRungeKutta3), whose stages all
restart from the step-start state. There is a single concrete subtype:

  - [`WickerSkamarock3`](@ref) — three-stage Wicker–Skamarock RK3 with stage
    fractions ``β = (1/3, 1/2, 1)``.

A concrete subtype is expected to provide a [`stage_fractions`](@ref) method returning
its stage-fraction tuple. The other outer time stepper of
[`SplitExplicitTimeDiscretization`](@ref),
[`MultirateInfinitesimalStep`](@ref Breeze.TimeSteppers.MultirateInfinitesimalStep), is
not described by this interface: its coefficients are a
[`MultirateInfinitesimalStepTableau`](@ref Breeze.TimeSteppers.MultirateInfinitesimalStepTableau).
"""
abstract type AcousticOuterScheme end

"""
$(TYPEDEF)

Three-stage Wicker–Skamarock RK3 outer scheme
([Wicker and Skamarock 2002](@cite WickerSkamarock2002)) with canonical stage
fractions ``β = (1/3, 1/2, 1)``. Each stage resets the prognostic state to
``U^n`` and applies a fraction ``β_k Δt`` of the slow tendency evaluated at
the previous-stage state, while the acoustic substep loop advances
linearized perturbations about each RK stage-entry state.
"""
struct WickerSkamarock3 <: AcousticOuterScheme end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the stage-fraction tuple ``(β_1, β_2, β_3)`` for the outer Runge–Kutta
scheme. For [`WickerSkamarock3`](@ref) this is the canonical
``(1/3, 1/2, 1)`` of [Wicker and Skamarock (2002)](@cite WickerSkamarock2002).
"""
stage_fractions(::WickerSkamarock3) = (1//3, 1//2, 1//1)

#####
##### Acoustic substep distribution across the stages of the outer scheme
#####

"""
$(TYPEDEF)

Abstract supertype for the choice of how acoustic substeps are distributed
across the stages of the outer scheme, each of which covers a fraction ``β`` of the outer step.

Concrete subtypes:

  - [`ProportionalSubsteps`](@ref) — each stage independently covers its own
    interval ``β Δt`` with ``Nτ = ⌈β N⌉`` substeps of size ``Δτ = β Δt / Nτ``
    (count proportional to the stage fraction; size fitted so the substeps exactly
    tile ``β Δt``). This is the default.

  - [`ConstantSubstepSize`](@ref) — every stage uses the same substep size
    ``Δτ = Δt/N`` (``N`` rounded up to a multiple of 6 so ``β N`` is integral),
    with stage-dependent counts ``Nτ = β N``.

  - [`MonolithicFirstStage`](@ref) — every stage shorter than ``5 Δt / 12`` takes a
    single substep over its interval; longer stages are the same as `ConstantSubstepSize`.
"""
abstract type AcousticSubstepDistribution end

"""
$(TYPEDEF)

Acoustic substep distribution where each stage of the outer scheme independently covers its
interval ``β_\\mathrm{stage} Δt`` with ``Nτ = ⌈β_\\mathrm{stage} N⌉`` substeps of
size ``Δτ = β_\\mathrm{stage} Δt / Nτ``. The count is proportional to the stage
fraction and the size is fitted so the substeps exactly tile each stage — exact
coverage at the minimum substep count (no global quantization; Δτ may differ
slightly by stage).

When the substep count is adaptive (`substeps = nothing`), a stage covering more
than half of ``Δt`` takes at least two substeps: a single acoustic substep over
most of the outer step can be unstable even below the acoustic CFL target.

This is the default.
"""
struct ProportionalSubsteps <: AcousticSubstepDistribution end

"""
$(TYPEDEF)

Acoustic substep distribution where every stage uses the same substep size
``Δτ = Δt/N``. ``N`` is rounded up to a multiple of 6 (= LCM of the WS-RK3 stage
denominators 2 and 3) so the per-stage count ``Nτ = β_\\mathrm{stage} N`` is an
exact integer and each stage covers exactly ``β Δt`` — uniform Δτ, at the cost of
over-resolving (substep count is the next multiple of 6 ≥ the CFL minimum). A stage
whose ``β N`` is not an integer, as in most multirate infinitesimal step tableaux, takes
``\\mathrm{round}(β N)`` substeps sized to cover ``β Δt`` exactly.
"""
struct ConstantSubstepSize <: AcousticSubstepDistribution end

"""
$(TYPEDEF)

Acoustic substep distribution where every stage shorter than ``5 Δt / 12`` takes a
single substep over its interval ``β Δt``, and longer stages are the same as
[`ConstantSubstepSize`](@ref).

The name comes from WS-RK3, whose only such stage is the first (``β = 1/3``): stage 1
takes one substep of size ``Δt/3``, and stages 2 and 3 take ``N/2`` and ``N`` substeps
of size ``Δτ = Δt/N``. Under a multirate infinitesimal step, more than one stage, and
not necessarily the first, can be shorter than ``5 Δt / 12``.
"""
struct MonolithicFirstStage <: AcousticSubstepDistribution end

#####
##### Acoustic divergence damping strategies
#####

"""
$(TYPEDEF)

Abstract supertype for divergence damping applied inside the substep loop.

Concrete subtypes:

  - [`NoDivergenceDamping`](@ref) — no damping.
  - [`ThermalDivergenceDamping`](@ref) — [Klemp, Skamarock & Ha (2018)](@cite KlempSkamarockHa2018)
    momentum correction using the discrete ``δ_τ(ρθ)`` tendency as the
    divergence proxy. This is the default used by
    [`SplitExplicitTimeDiscretization`](@ref).
"""
abstract type AcousticDampingStrategy end

"""
$(TYPEDEF)

No acoustic divergence damping. The substep loop advances perturbation
fields without applying any post-substep momentum correction.
"""
struct NoDivergenceDamping <: AcousticDampingStrategy end

"""
$(TYPEDEF)

Acoustic divergence damping that uses the **(ρθ)′ tendency as a
discrete proxy for the momentum divergence**. From the linearized
ρθ-continuity equation
``\\partial_t (ρθ)' + \\nabla\\cdot(ρθ^L u') = 0``, the per-substep
quantity

```math
D \\equiv \\frac{(ρθ)' - (ρθ)'_\\mathrm{old}}{θ^L}
       \\approx -Δτ \\, \\nabla\\cdot(ρu)'
```

is what would otherwise require an extra divergence operator and an
extra kernel pass. Building the correction from `D` reuses the
substep's already-resident `(ρθ)′` snapshots — that's the algorithmic
choice this damping is named for.

Used by
[Klemp, Skamarock & Ha (2018)](@cite KlempSkamarockHa2018) /
[Skamarock & Klemp (1992)](@cite SkamarockKlemp1992) /
[Baldauf (2010)](@cite Baldauf2010). After each acoustic substep, the
horizontal momentum perturbation components ``(ρu)′`` and ``(ρv)′`` pick
up an explicit correction proportional to the horizontal gradient of
``D``. If `damp_vertical = true`, the vertical component is folded
implicitly into the column tridiag as a Laplacian on the acoustic vertical
momentum perturbation: ``(ρw)′`` for height-coordinate dynamics and
``(ρ\tilde{w})′`` for terrain-following dynamics. By default,
`damp_vertical = false` and vertical acoustic damping comes from the
off-centered implicit solve.

Per-substep momentum correction (Klemp, Skamarock & Ha 2018 eq. 36, MPAS form):

```math
Δ(ρu)′ = -γ · ∂_x D , \\quad
Δ(ρv)′ = -γ · ∂_y D .
```

with local per-direction horizontal diffusivities. On a uniform square grid
this is the finite-difference analogue of MPAS's
`coef_divdamp = 2·smdiv·config_len_disp/Δτ`:

```math
γ_x = α \\, Δx^2 / Δτ , \\qquad γ_y = α \\, Δy^2 / Δτ .
```

On anisotropic or latitude-longitude grids, using the local per-direction
spacing keeps the nondimensional explicit damping strength approximately
uniform across the mesh. Pass `length_scale = ℓ` to override the automatic
local scale with the fixed diffusivity ``γ = α ℓ^2 / Δτ`` when a nominal
mesh length is more appropriate. The optional vertical tridiag contribution uses
``γ_z = α Δz² / Δτ`` when `damp_vertical = true`.

``α`` is the dimensionless Klemp 2018 coefficient (= MPAS
`config_smdiv`, default `0.1`). The combined 2-D horizontal
explicit-time stability bound is ``8α ≤ 2 → α ≤ 0.25``; the default
sits well below it. Combined with the `SplitExplicitTimeDiscretization`
default ``\\omega = 0.65``, this preserves the exact discrete rest
atmosphere at Δt = 20 s and damps divergent acoustic noise in production
runs. It should not be read as a guarantee that every grid-scale
balanced-mode growth diagnostic is physically correct.

Fields
======

- `coefficient`: Dimensionless damping coefficient ``α`` (Klemp 2018 /
  MPAS `config_smdiv`). Default `0.1`. The horizontal part is explicit
  and obeys the usual `8α ≤ 2` 2-D combined CFL. When
  `damp_vertical = true`, the vertical contribution is implicit and is
  folded into the column tridiag.
- `length_scale`: Optional override for the dispersion length ``d``.
  Default `nothing` (auto: local ``γ_x = α Δx^2 / Δτ`` and
  ``γ_y = α Δy^2 / Δτ``). Setting `length_scale = ℓ` forces a fixed
  ``γ = α \\, ℓ² / Δτ`` in both horizontal directions.
- `damp_vertical`: If `true`, the vertical part of the divergence
  damping is folded into the column tridiag (a Laplacian on `(ρw)′` in
  height coordinates or `(ρw̃)′` in terrain-following coordinates).
  If `false` (default), no extra vertical damping is applied — the
  vertical acoustic modes are damped solely by the off-centering of the
  implicit pressure-gradient solve (``\\omega > 0.5``), which Klemp et
  al. 2018 eq. (32) shows is algebraically equivalent to a vertical
  divergence damping with diffusivity ``γ_z = c² Δτ s/2`` where
  ``s = 2\\omega - 1``.
- `minimum_vertical_spacing`: Not a keyword argument. The minimum vertical
  grid spacing ``Δz`` of ``γ_z``, stored when the model is built and
  `damp_vertical = true`. It is `nothing` otherwise, and on a grid whose
  vertical spacing changes in time, where it is computed on every substep.
"""
struct ThermalDivergenceDamping{FT, LS, Z} <: AcousticDampingStrategy
    coefficient :: FT
    length_scale :: LS
    damp_vertical :: Bool
    minimum_vertical_spacing :: Z
end

function ThermalDivergenceDamping(; coefficient = 0.1,
                                    length_scale = nothing,
                                    damp_vertical = false)
    FT = Oceananigans.defaults.FloatType
    length_scale = isnothing(length_scale) ? nothing : convert(FT, length_scale)
    return ThermalDivergenceDamping(convert(FT, coefficient), length_scale, damp_vertical, nothing)
end

"""
$(TYPEDEF)

Acoustic divergence damping that forms the **horizontal** θ-flux divergence
``δ = ∂ₓ(θᴸ(ρu)′) + ∂_y(θᴸ(ρv)′)`` **directly** from the perturbation momentum, rather than approximating
it through the ``(ρθ)′`` substep tendency the way [`ThermalDivergenceDamping`](@ref) does (Klemp,
Skamarock & Ha 2018, their eq. 36). After each acoustic substep the horizontal perturbation momentum
receives the correction

```math
Δ(ρu)′ = α\\, Δx²\\, ∂ₓ δ / θᴸ, \\qquad Δ(ρv)′ = α\\, Δy²\\, ∂_y δ / θᴸ,
```

with the single dimensionless coefficient `α` (MPAS `config_smdiv`, default `0.1`; the Laplacian-diffusion
stability bound is `α ≲ 0.2`). The divergence is **horizontal only**: the damped quantity must match the
divergence in the ``Θ = ρθ`` equation, and folding in the vertical θ-flux divergence damps the resolved
vertical flux and destabilizes the flow. Differencing the velocity field directly (rather than the
``(ρθ)′`` tendency) carries no ``1/Δτ`` in the diffusivity, which also avoids the thermal proxy's
cold-start ``∝ α/Δτ`` spurious force (cf. PR #794).
"""
struct DirectDivergenceDamping{FT} <: AcousticDampingStrategy
    coefficient :: FT
end

DirectDivergenceDamping(; coefficient = 0.1) =
    DirectDivergenceDamping{Oceananigans.defaults.FloatType}(convert(Oceananigans.defaults.FloatType, coefficient))

#####
##### Split-explicit time discretization
#####

"""
$(TYPEDEF)

Split-explicit time discretization for compressible dynamics.

Outer integration is by default the Wicker–Skamarock RK3 scheme
([Wicker and Skamarock 2002](@cite WickerSkamarock2002))
with stage fractions ``β = (1/3, 1/2, 1)``; passing `timestepper = :MultirateInfinitesimalStep`
to `AtmosphereModel` selects a multirate infinitesimal step
([`MultirateInfinitesimalStep`](@ref Breeze.TimeSteppers.MultirateInfinitesimalStep)) instead. Within each stage, an inner substep loop
evolves linearized acoustic perturbations, about the step-start state under a multirate
infinitesimal step and about each stage-entry state under Wicker–Skamarock RK3.
The vertically implicit solve uses an off-centered Crank-Nicolson
scheme with off-centering parameter ``\\omega`` (default 0.65; ``\\omega = 0.5``
is classic centered CN).

The substep distribution across stages is selectable via the
[`AcousticSubstepDistribution`](@ref) interface.

Fields
======

- `substeps`: Number of acoustic substeps ``N`` per outer ``Δt``. Default
  `nothing` adaptively chooses ``N`` from the horizontal acoustic CFL each
  step (see `acoustic_cfl`).
- `acoustic_cfl`: Target horizontal acoustic Courant number used by the
  adaptive substep count when `substeps === nothing`. The substep count
  is ``N \\approx \\lceil \\Delta t \\, c^{ac} /
  (\\mathrm{acoustic\\_cfl} \\cdot \\Delta x_\\min) \\rceil``, so smaller
  values give more substeps. Default `0.5` (the ERF/WRF target —
  equivalent to the conventional safety factor of `2`). Ignored when
  `substeps` is set explicitly.
- `forward_weight`: Off-centering parameter ``\\omega`` for the vertically
  implicit solve. ``\\omega = 0.5`` is classic centered Crank-Nicolson;
  the default ``\\omega = 0.65`` adds modest off-centering
  (``\\varepsilon = 2\\omega - 1 = 0.3``). Combined with the default
  divergence damping, it keeps a rest atmosphere at machine ε at
  production ``\\Delta t = 20`` s and survives the DCMIP-2016 dry/moist
  baroclinic-wave smoke tests at production grid.

  **Note on residual non-normality**: the column tridiag has
  anti-symmetric buoyancy off-diagonals (gravity-wave
  physics) and asymmetric PGF off-diagonals on a stratified ``\\bar\\theta(z)``,
  so the substep operator ``U`` has spectral radius ``\\rho(U) = 1``
  but operator norm ``\\|U\\|_2 \\gg 1`` (≈ 44 at ``\\Delta t = 20`` s,
  ``\\omega = 0.55``, no damping). Perturbations can transiently project
  onto the non-normal amplified subspace. The stage-rewind formulation
  keeps the exact discrete rest atmosphere bounded even without divergence
  damping, while the default off-centering plus Klemp horizontal
  divergence damping damps acoustic noise in production baroclinic-wave
  and LES runs.
- `damping`: Acoustic divergence damping strategy. Default:
  [`ThermalDivergenceDamping`](@ref) with coefficient 0.1. The exact
  discrete rest atmosphere is covered by `test/substepper_rest_state.jl`
  even with [`NoDivergenceDamping`](@ref), but noisy acoustic production
  cases use damping to control grid-scale divergent modes.
- `sponge`: Optional [`UpperSponge`](@ref) that applies implicit
  Rayleigh damping to ``(ρw)′`` inside the substep loop's column tridiag,
  absorbing acoustic / gravity-wave energy in a layer below the rigid
  lid. Default `nothing` (off). Passing `UpperSponge(; ...)` enables it
  with the configured `damping_rate` and `depth`.
- `substep_distribution`: How acoustic substeps are distributed across the
  stages of the outer scheme.
- `open_boundary_relaxation`: Per-substep relaxation factor ``α \\in (0, 1]``
  applied at the outermost open-boundary cell of ``ρ′,(ρθ)′`` to enforce the
  prescribed wall value across the acoustic substeps. Default ``α = 0.5``,
  matching FV3-LAM's outermost-blend-row weight (``\\approx 0.6``). Without
  this enforcement the perturbation halos reflect, biasing the discrete mass
  balance under transient open-boundary inflow (issue #738). At these cells,
  thermal divergence damping uses the acoustic change after subtracting the
  prescribed relaxation and the substep's stage forcing. The relaxation is
  a no-op when no side carries an active open BC (periodic, walls, impenetrable
  defaults all skip it).

# Backward integration

Backward integration (`Δt < 0`) is supported. The off-centered
Crank–Nicolson vertical solve with ``ω ∈ [0.5, 1]`` has amplification
factor ``|A|^2 = (1 + ((1-ω) ω_0 Δτ)^2) / (1 + (ω ω_0 Δτ)^2) \\le 1``
for either sign of ``Δτ``, so the linearized acoustic substep is A-stable
in both directions. Horizontal divergence damping is sign-self-consistent
(``γ \\propto Δτ^{-1}`` and ``(ρθ)' - (ρθ)'_\\mathrm{old} \\propto Δτ``
both flip sign with `Δt`). The adaptive substep count uses ``|Δt|``, and
the optional [`UpperSponge`](@ref) keeps its dissipative sign so it acts
as a one-sided regularizer in both directions (i.e. backward integration
through a sponge layer is stable but not an exact inverse of the forward
step inside the sponge).

See also [`ExplicitTimeStepping`](@ref).
"""
convert_acoustic_parameter(::Type{FT}, damping::NoDivergenceDamping) where FT = damping

function convert_acoustic_parameter(::Type{FT}, damping::ThermalDivergenceDamping) where FT
    length_scale = isnothing(damping.length_scale) ? nothing : convert(FT, damping.length_scale)
    Δz = isnothing(damping.minimum_vertical_spacing) ? nothing : convert(FT, damping.minimum_vertical_spacing)
    return ThermalDivergenceDamping(convert(FT, damping.coefficient), length_scale, damping.damp_vertical, Δz)
end

convert_acoustic_parameter(::Type{FT}, damping::DirectDivergenceDamping) where FT =
    DirectDivergenceDamping{FT}(convert(FT, damping.coefficient))

"""
$(TYPEDEF)

Abstract supertype for upper-sponge ramp shapes. A concrete `AbstractRamp`
is callable as `(ramp)(z, sponge_top, depth)` and returns a value in
``[0, 1]``, rising monotonically to one at the lid ``z = z_{\\rm sponge\\_top}``.

Most shapes have *compact support*, meaning they are exactly zero below the
layer base ``z_{\\rm sponge\\_top} - \\text{depth}``; [`GaussianRamp`](@ref)
deliberately does not, and instead carries a weak tail all the way down.

Choose a shape on absorption behaviour alone. [`UpperSponge`](@ref) evaluates
the ramp once per z-face at construction and stores the resulting 1D profile,
so the substep loop never sees the shape, however expensive it is to evaluate.
"""
abstract type AbstractRamp end

"""
$(TYPEDEF)

Linear sponge ramp. Cheap but introduces a kink at the bottom of the
sponge layer (nonzero slope at ``z = H − \\text{depth}``), which can
cause small partial reflection of upgoing waves in idealised tests.
WRF's older `damp_opt = 2` form uses this.
"""
struct LinearRamp <: AbstractRamp end

@inline function (::LinearRamp)(z, sponge_top, depth)
    z_start = sponge_top - depth
    return clamp((z - z_start) / depth, zero(z), one(z))
end

"""
$(TYPEDEF)

Hermite cubic "smoothstep" sponge ramp. ``s² (3 − 2s)`` where
``s = \\text{clamp}((z − (H − \\text{depth}))/\\text{depth}, 0, 1)``.

Has zero derivative at both the layer base and the lid, so absorbs
upgoing waves smoothly without the reflective kink of [`LinearRamp`](@ref).
Functionally equivalent to [`Sin2Ramp`](@ref). The default, and the shape to
prefer when the dynamics just below the sponge must be provably untouched;
see [`GaussianRamp`](@ref) for the trade against far-field cleanliness.
"""
struct CubicRamp <: AbstractRamp end

@inline function (::CubicRamp)(z, sponge_top, depth)
    z_start = sponge_top - depth
    s       = clamp((z - z_start) / depth, zero(z), one(z))
    return s * s * (3 - 2 * s)
end

"""
$(TYPEDEF)

``\\sin^2`` sponge ramp from Klemp, Dudhia & Hassiotis (2008). Same
zero-derivative-at-both-ends behaviour as [`CubicRamp`](@ref). Provided for
parity with WRF (`damp_opt = 3`) / MPAS-Atmosphere.
"""
struct Sin2Ramp <: AbstractRamp end

@inline function (::Sin2Ramp)(z, sponge_top, depth)
    z_start = sponge_top - depth
    s       = clamp((z - z_start) / depth, zero(z), one(z))
    return sin(π/2 * s)^2
end

"""
$(TYPEDEF)

Gaussian sponge ramp, ``\\exp[-(z - H)^2 / \\text{depth}^2]``, reaching 1 at the lid and
``e^{-1}`` one `depth` below it. Unlike [`CubicRamp`](@ref), [`Sin2Ramp`](@ref) and
[`LinearRamp`](@ref) it is **not** clamped to zero at the layer base: a weak tail continues all
the way down.

That tail is the point: on a long mountain-wave integration a compactly-supported ramp leaves a
residual in the far field, worst downstream of the ridge, that a tailed one removes at half the
`depth`. Neither deepening nor strengthening the clamped ramp substitutes — both come out worse
downstream, and with a slightly *larger* core wave, so what they add is reflection rather than
absorption. A clamped ramp's relative gradient `(1/γ)|∂z γ|` is unbounded at its base, and
deepening it only moves that base closer to the wave; a Gaussian has no base to reflect off.

What the tail costs is weak damping below the nominal layer. For a steadily forced wave that is
not `exp(-rate × ramp × t)`: the response equilibrates against advection, so the amplitude cost
scales with `rate × ramp(z) / (U k)`, which on the Schär case is 10% at `z = H/2` and 0.07% at
`H/4`. Measured rms `w` over `0.5 < z < 10` km differs from the clamped ramp by 0.4%. Prefer a
clamped ramp when the dynamics just below the sponge must be provably untouched, and this one
when a quiet far field matters more.
"""
struct GaussianRamp <: AbstractRamp end

@inline (::GaussianRamp)(z, sponge_top, depth) = exp(-(z - sponge_top)^2 / depth^2)

"""
$(TYPEDEF)

Implicit upper Rayleigh sponge for the substepper. Damps the vertical momentum
toward zero inside a layer of thickness `depth` below the model lid, with peak
damping rate `damping_rate` (in 1/s) at the lid scaled by `ramp(z)`.

The damping acts on the **total** momentum, which the substep loop carries as
``ρw = ρw^L + (ρw)′``, so it is applied in two matching pieces:

  - the stage-entry part ``-\\text{rate} × \\text{ramp}(z) × ρw^L`` is a known
    constant across the substeps and enters the slow tendency ``G^s_{ρw}``. This
    half targets the **Cartesian** ``ρw`` on every grid, height-coordinate and
    terrain-following alike, because a horizontally uniform wind over sloping
    coordinate surfaces has ``ρw = 0`` but ``ρ\\tilde{w} = -\\text{slope} · ρu``,
    so damping ``ρ\\tilde{w}^L`` would drive the mean flow to follow the
    coordinate surfaces;
  - the acoustic perturbation part is CN-weighted **inside the column tridiag**
    (paralleling the implicit divergence damping): ``δτᵐ⁺ × \\text{rate} ×
    \\text{ramp}(z)`` on the LHS diagonal, ``δτˢ⁻ × \\text{rate} ×
    \\text{ramp}(z)`` on the explicit-half RHS. This half acts on whichever
    vertical-momentum perturbation the substep evolves, ``(ρw)′`` in height
    coordinates and ``(ρ\\tilde{w})′`` in terrain-following coordinates. Either
    way it needs no Cartesian correction, since the mean-flow offset lives
    entirely in the stage-entry state.

Damping ``(ρw)′`` alone would not absorb anything: the perturbation measures the
*change* over an RK stage, so a quasi-steady gravity wave passes through
untouched. This split matches the Rayleigh-layer form of the Klemp, Dudhia &
Hassiotis (2008) absorbing treatment used in WRF (`damp_opt=3`) and
MPAS-Atmosphere. The profile shape is controlled by `ramp`; use
[`Sin2Ramp`](@ref) for the classic ``\\sin^2`` profile.

# Keyword arguments

- `damping_rate`: peak damping rate at the lid, in 1/s. Default `0.2`.

  Because the damping is **fully implicit** in the inner-loop tridiag, it
  is unconditionally stable for any positive value, so the choice is
  guided by physics rather than CFL. Typical guidance:

  - ``\\text{rate} ≳ N`` (Brunt–Väisälä frequency, ~0.01 /s in the
    stratosphere) is the lower bound at which gravity waves are absorbed
    rather than reflected within the layer crossing time.
  - WRF's `dampcoef` default and Klemp et al.'s recommendation is
    `0.2` (i.e. τ ≈ 5 s at the lid) — comfortably above ``N`` and
    aggressive enough to absorb in one or two crossings.
  - Larger values are fine numerically but produce a sharper "cap"
    near the lid; if the application cares about resolved dynamics
    just below the sponge, prefer ``\\text{rate} ≈ 0.1`` and a deeper
    layer.

- `depth`: sponge-layer thickness below the lid, in metres along the
  reference vertical coordinate. Default `5e3`.

  Should span at least ~10 grid cells in the vertical to give the smooth
  profile room to absorb without aliasing; for ``Δz ≈ 1\\,\\text{km}`` the
  default of 5 km gives 5 cells (marginal — bump to 10 km if w-spectrum
  has structure right below the lid).

- `ramp`: an [`AbstractRamp`](@ref) controlling the profile shape.
  Default [`CubicRamp()`](@ref). Other built-ins: [`Sin2Ramp()`](@ref),
  [`GaussianRamp()`](@ref), [`LinearRamp()`](@ref). Custom shapes are
  supported by subtyping `AbstractRamp` and defining
  `(::MyRamp)(z, sponge_top, depth)`.

- `mask`: optional extra damping region, a function `mask(x, y, z)` of the
  face node coordinates (`λ, φ, z` on a `LatitudeLongitudeGrid`) returning a
  value in ``[0, 1]``. The damping rate becomes
  ``γ = \\text{rate} × \\max(\\text{ramp}(z), \\text{mask}(x, y, z))``, so the
  same implicit Rayleigh treatment covers, for example, the lateral relaxation
  zone of a nested limited-area model. Default `nothing` (lid layer only).
  Because the damping is implicit, it removes the `rate × Δt ≲ 2.5` stability
  limit that an explicit `Relaxation`
  forcing on `ρw` imposes on the outer time step.

Without a `mask`, the ramp depends only on the reference vertical coordinate (no horizontal
variation), so the sponge does not break zonal symmetry and remains uniform
over terrain-following grids. That is also what makes the damping rate
``γ(z) = \\text{rate} × \\text{ramp}(z)`` a 1D profile over z-faces:
`UpperSponge(; ...)` is a lightweight skeleton with `damping_profile = nothing`,
and `materialize_sponge` evaluates `ramp` once per face at
`AcousticSubstepper` construction and stores the result. The substep kernels
then read `γ` with a single load instead of re-evaluating the shape twice per
face per acoustic substep.
"""
struct UpperSponge{FT, R <: AbstractRamp, M, P}
    damping_rate :: FT
    depth :: FT
    ramp :: R
    mask :: M
    damping_profile :: P
end

function UpperSponge(; damping_rate = 0.2, depth = 5e3, ramp = CubicRamp(), mask = nothing)
    ramp isa AbstractRamp ||
        throw(ArgumentError("`ramp` must be an `<:AbstractRamp` (e.g. `CubicRamp()`, `Sin2Ramp()`, `GaussianRamp()`, `LinearRamp()`)"))
    FT = Oceananigans.defaults.FloatType
    return UpperSponge(convert(FT, damping_rate), convert(FT, depth), ramp, mask, nothing)
end

# The substep kernels read only the precomputed `damping_profile`; `ramp` and `mask` were
# evaluated into it at construction, so the (possibly closure-valued) mask stays on the host.
Adapt.adapt_structure(to, sponge::UpperSponge) =
    UpperSponge(sponge.damping_rate,
                sponge.depth,
                sponge.ramp,
                nothing,
                adapt(to, sponge.damping_profile))

# On a MultiRegionGrid `damping_profile` is a multi-region field: the substepper's regional kernels need the
# panel's own field (without this the whole MultiRegionObject reaches the GPU kernel as a non-bitstype argument).
@regional UpperSponge

convert_acoustic_parameter(::Type{FT}, ::Nothing) where FT = nothing

# Only the scalars are converted here: this runs on the gridless skeleton, and
# `materialize_sponge` rebuilds both them and `damping_profile` at the grid's float type.
convert_acoustic_parameter(::Type{FT}, sponge::UpperSponge) where FT =
    UpperSponge(convert(FT, sponge.damping_rate), convert(FT, sponge.depth),
                sponge.ramp, sponge.mask, sponge.damping_profile)

#####
##### Launch configuration of the horizontal momentum update
#####

"""
$(TYPEDEF)

A launch configuration for the kernels of the acoustic substep that visit every grid point: the
explicit update of the horizontal momentum, and the stores of the terrain perturbation pressure
gradients. Passed to [`SplitExplicitTimeDiscretization`](@ref) as `launch_configuration`. The kernels are those of the
default launch (`launch_configuration = nothing`, Oceananigans' `launch!` with its 16 × 16 blocks):
only the shape of the blocks and the register allocation change, so the results are identical.

Fields:
- `workgroup`: the threads of a block, `(wx, wy, wz)`, for both the momentum update and the stores.
- `maximum_registers`: a cap on the registers per thread of the momentum update on CUDA devices
  (`nothing` for none). The stores are launched without a cap. Ignored on other architectures.

On an A100 at 750 × 750 × 94 (Float32) blocks of 128 × 1 × 1 with at most 96 registers take a whole
acoustic substep from 25.3 to 23.4 ms.
"""
struct LaunchConfiguration{W, R}
    workgroup :: W
    maximum_registers :: R
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a [`LaunchConfiguration`](@ref) with blocks of `workgroup` threads and a cap of
`maximum_registers` registers per thread for the horizontal momentum update.
"""
function LaunchConfiguration(; workgroup = (128, 1, 1), maximum_registers = 96)
    workgroup isa NTuple{3, Int} && all(>(0), workgroup) ||
        throw(ArgumentError("`workgroup` must be a tuple of three positive integers (got $(workgroup))"))

    maximum_registers isa Union{Nothing, Int} ||
        throw(ArgumentError("`maximum_registers` must be `nothing` or an integer (got $(maximum_registers))"))

    return LaunchConfiguration(workgroup, maximum_registers)
end

"""
$(TYPEDEF)

An opt-in form of the explicit update of the horizontal momentum in the acoustic substep for
[`AdjointPressureFlux`](@ref) with [`CartesianVerticalMomentum`](@ref), passed to
[`SplitExplicitTimeDiscretization`](@ref) as `launch_configuration`.

With that ordering the horizontal pressure force of a substep is read by the update of the
horizontal momentum alone, and the ground constraint changes its bottom level only. So the update
forms the force itself: the bottom level is cached and constrained in two-dimensional launches, and
no three-dimensional force is stored and reloaded.

What the user builds holds no arrays (`storage = nothing`). `AtmosphereModel` allocates the storage
when it materializes the acoustic substepper for its grid and dynamics.

Fields:
- `launch_configuration`: the launch of the kernels with one thread per grid point, `nothing` or a
  [`LaunchConfiguration`](@ref). Every other dynamics and ordering launches its momentum update with
  it, unchanged.
- `column_workgroup`: `nothing` for one thread per grid point, or the horizontal workgroup
  `(wx, wy)` of a launch with one thread per column, which marches up the column and loads every
  level of the pressure of a column once (grids with at least three levels).
- `maximum_registers`: a cap on the registers per thread of the column kernel on CUDA devices
  (`nothing` for none).
- `stage_folds`: `(tendency, damping)`, whether the column kernel reads what is constant over a
  stage from one field per component: the slow tendency less the stage pressure gradient,
  written once per stage, and the coefficient of the divergence damping over the potential
  temperature, written when the linearization is refreshed (once per outer step where the
  time stepper freezes it for the step). The fields are force caches that the ordering leaves
  idle, so neither takes new storage. A fold costs one launch and saves loads and divisions in
  every substep.
- `storage`: two planes for the constrained force of the bottom level, which the column kernel
  reads, and the state of the damping fold, allocated with the substepper (`nothing` until then).
"""
struct FusedHorizontalMomentumUpdate{L, W, R, F, S}
    launch_configuration :: L
    column_workgroup :: W
    maximum_registers :: R
    stage_folds :: F
    storage :: S
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a [`FusedHorizontalMomentumUpdate`](@ref). `columns = true` takes one thread per column with blocks of
`workgroup = (wx, wy)` threads, `columns = false` one thread per grid point launched with `launch_configuration`.
`stage_folds` is `true`, `false` or `(; tendency, damping)`.
"""
function FusedHorizontalMomentumUpdate(; launch_configuration = LaunchConfiguration(), columns = true, workgroup = (128, 1),
                             maximum_registers = nothing, stage_folds = true)
    launch_configuration isa Union{Nothing, LaunchConfiguration} ||
        throw(ArgumentError("`launch_configuration` must be `nothing` or a `LaunchConfiguration`"))

    workgroup isa NTuple{2, Int} && all(>(0), workgroup) ||
        throw(ArgumentError("`workgroup` must be a tuple of two positive integers (got $(workgroup))"))

    maximum_registers isa Union{Nothing, Int} ||
        throw(ArgumentError("`maximum_registers` must be `nothing` or an integer (got $(maximum_registers))"))

    stage_folds isa Bool && (stage_folds = (tendency = stage_folds, damping = stage_folds))
    stage_folds isa NamedTuple{(:tendency, :damping), Tuple{Bool, Bool}} ||
        throw(ArgumentError("`stage_folds` must be a Bool or `(; tendency, damping)` of Bools (got $(stage_folds))"))

    return FusedHorizontalMomentumUpdate(launch_configuration, columns ? workgroup : nothing, maximum_registers, stage_folds, nothing)
end

#####
##### Column solve of the acoustic substep
#####

"""
$(TYPEDEF)

How an acoustic substep launches its vertically implicit part: the right-hand side of the ``(ρw)′``
tridiagonal system, its solve, and the recovery of ``ρ′`` and ``(ρθ)′`` from the solution.
"""
abstract type AcousticColumnSolve end

"""
$(TYPEDEF)

The default [`AcousticColumnSolve`](@ref): one launch over all faces for the right-hand side, one
column launch for the tridiagonal substitution, and one launch over all cells for the recovery.
"""
struct SeparateColumnLaunches <: AcousticColumnSolve end

"""
$(TYPEDEF)

An [`AcousticColumnSolve`](@ref) with one thread per column, which sweeps the column twice. The
upward sweep forms the right-hand side of the ``(ρw)′`` system at each face, carrying the values of
the level below, and eliminates it with the factorization stored for the stage. The downward sweep
substitutes back, recovers ``ρ′`` and ``(ρθ)′`` and accumulates the transport average. The
right-hand side is never stored, and each array is loaded once per level. The arithmetic is that of
[`SeparateColumnLaunches`](@ref), operation for operation: on a CPU the results are identical.

Fields:
- `workgroup`: the horizontal workgroup `(wx, wy)` of the launch, the threads of a block on a GPU;
  `nothing` (default) takes blocks of up to 128 threads along `x`.
- `maximum_registers`: a cap on the registers per thread of the compiled kernel on CUDA devices;
  `nothing` (default) leaves the allocation to the compiler. The cap changes the register
  allocation only, not the instructions: with fewer registers per thread more columns are in
  flight. Ignored on other architectures.

On a GPU the results differ from those of [`SeparateColumnLaunches`](@ref) in the last bits, since
the device's compiler contracts multiplications and additions differently in the two kernels.
"""
struct TwoSweepColumn{W, R} <: AcousticColumnSolve
    workgroup :: W
    maximum_registers :: R
end

function validate_column_launch(workgroup, maximum_registers)
    workgroup isa Union{Nothing, NTuple{2, Int}} ||
        throw(ArgumentError("`workgroup` must be `nothing` or a tuple of two integers (got $(workgroup))"))

    maximum_registers isa Union{Nothing, Int} ||
        throw(ArgumentError("`maximum_registers` must be `nothing` or an integer (got $(maximum_registers))"))

    return nothing
end

function TwoSweepColumn(; workgroup=nothing, maximum_registers=nothing)
    validate_column_launch(workgroup, maximum_registers)
    return TwoSweepColumn(workgroup, maximum_registers)
end

"""
$(TYPEDEF)

An [`AcousticColumnSolve`](@ref) with one thread per column that also takes in the predictors of the
substep and their implicit vertical advection, so that everything after the update of the
horizontal momentum is one launch. It sweeps the column three times: up for the predictors, down for the right-hand side of the
``(ρw)′`` system and its elimination, up for the solution and the recovery of ``ρ′`` and ``(ρθ)′``.
Over terrain it requires `substep_ordering = CartesianVerticalMomentum()`: with
[`TerrainRelativeFlux`](@ref) a column reads the predicted pressure of its neighbours.

The equations are those of [`SeparateColumnLaunches`](@ref), and the results agree to rounding.

Fields:
- `workgroup`: the horizontal workgroup `(wx, wy)` of the launch, as in [`TwoSweepColumn`](@ref).
- `maximum_registers`: a cap on the registers per thread on CUDA devices, as in [`TwoSweepColumn`](@ref).
"""
struct ThreeSweepColumn{W, R} <: AcousticColumnSolve
    workgroup :: W
    maximum_registers :: R
end

function ThreeSweepColumn(; workgroup=nothing, maximum_registers=nothing)
    validate_column_launch(workgroup, maximum_registers)
    return ThreeSweepColumn(workgroup, maximum_registers)
end

#####
##### Ordering of the terrain coupling in the acoustic substep
#####

"""
$(TYPEDEF)

How an acoustic substep couples the vertical momentum to the horizontal momentum over terrain.
The choice has no effect on grids without terrain.
"""
abstract type AcousticSubstepOrdering end

"""
$(TYPEDEF)

The default [`AcousticSubstepOrdering`](@ref). The substeps advance the momentum through the
coordinate surfaces, ``ρw̃ = ρw - B(ρu, ρv)`` with ``B`` the terrain flux operator. Its force
includes the slope projection of the horizontal pressure force, of the pressure at the start
of the substep and of the predicted pressure.
"""
struct TerrainRelativeFlux <: AcousticSubstepOrdering end

"""
$(TYPEDEF)

Experimental [`AcousticSubstepOrdering`](@ref) that follows WRF and ICON. The substeps advance the
Cartesian vertical momentum ``ρw``, which feels vertical forces only. The flux through the
coordinate surfaces is diagnosed once per substep by applying the terrain flux operator ``B`` to
the horizontal momentum that the substep has already advanced, and enters the pressure and density
predictors with the whole substep as its weight. No horizontal pressure gradient is evaluated at
vertical faces. With `terrain_discretization = AdjointPressureFlux()` and `forward_weight = 0.5`
the substep conserves a discrete acoustic energy.
"""
struct CartesianVerticalMomentum <: AcousticSubstepOrdering end

"""
$(TYPEDEF)

Time discretization for fully compressible dynamics that integrates slow
terms with a multistage outer loop (Wicker–Skamarock RK3 by default,
or a multirate infinitesimal step) and acoustic terms with split-explicit inner substeps.

The constructor accepts `substeps` or an `acoustic_cfl` for choosing the
number of acoustic substeps, a `forward_weight` for off-centering the acoustic
solve, an acoustic `damping` strategy such as
[`ThermalDivergenceDamping`](@ref), an optional [`UpperSponge`](@ref), a
`substep_distribution` such as [`ProportionalSubsteps`](@ref), and a `column_solve`, the
[`AcousticColumnSolve`](@ref) of the vertically implicit part of a substep
([`SeparateColumnLaunches`](@ref) by default, [`TwoSweepColumn`](@ref) or
[`ThreeSweepColumn`](@ref)). `substep_ordering`
selects the [`AcousticSubstepOrdering`](@ref) of the terrain coupling
([`TerrainRelativeFlux`](@ref) by default, or the experimental [`CartesianVerticalMomentum`](@ref)).
`launch_configuration` is the launch configuration of the explicit update of the horizontal momentum and of the
stores of the terrain perturbation pressure gradients (`nothing`, Oceananigans' `launch!`, by default, a
[`LaunchConfiguration`](@ref), or a [`FusedHorizontalMomentumUpdate`](@ref)).

Backward integration (`time_step!(model, Δt)` with `Δt < 0`) is supported
for the linearized acoustic substep loop. See the field-documentation
docstring for the A-stability argument, sign-handling of the adaptive
substep count, and the irreversibility caveat for the optional
[`UpperSponge`](@ref).
"""
struct SplitExplicitTimeDiscretization{N, FT, D, US, AD <: AcousticSubstepDistribution, CS <: AcousticColumnSolve,
                                       SO <: AcousticSubstepOrdering, HL}
    substeps :: N
    acoustic_cfl :: FT
    forward_weight :: FT
    thermodynamic_tendency_factor :: FT
    vertical_momentum_tendency_factor :: FT
    vertical_pressure_tendency_factor :: FT
    final_stage_vertical_pressure_tendency_factor :: FT
    damping :: D
    sponge :: US
    substep_distribution :: AD
    open_boundary_relaxation :: FT
    column_solve :: CS
    substep_ordering :: SO
    launch_configuration :: HL
end

function SplitExplicitTimeDiscretization(FT=Oceananigans.defaults.FloatType;
                                         substeps = nothing,
                                         acoustic_cfl = FT(0.5),
                                         forward_weight = FT(0.65),
                                         thermodynamic_tendency_factor = FT(1),
                                         vertical_momentum_tendency_factor = FT(1),
                                         vertical_pressure_tendency_factor = FT(1),
                                         final_stage_vertical_pressure_tendency_factor = FT(1),
                                         damping = ThermalDivergenceDamping(; coefficient = FT(0.1)),
                                         sponge = nothing,
                                         substep_distribution = ProportionalSubsteps(),
                                         open_boundary_relaxation = FT(0.5),
                                         column_solve = SeparateColumnLaunches(),
                                         substep_ordering = TerrainRelativeFlux(),
                                         launch_configuration = nothing)

    damping isa AcousticDampingStrategy ||
        throw(ArgumentError("`damping` must be an `AcousticDampingStrategy`"))

    sponge isa Union{Nothing, UpperSponge} ||
        throw(ArgumentError("`sponge` must be `nothing` or an `UpperSponge`"))

    acoustic_cfl > 0 ||
        throw(ArgumentError("`acoustic_cfl` must be positive (got $(acoustic_cfl))"))

    0 < open_boundary_relaxation ≤ 1 ||
        throw(ArgumentError("`open_boundary_relaxation` must be in (0, 1] (got $(open_boundary_relaxation))"))

    column_solve isa AcousticColumnSolve ||
        throw(ArgumentError("`column_solve` must be an `AcousticColumnSolve`"))

    substep_ordering isa AcousticSubstepOrdering ||
        throw(ArgumentError("`substep_ordering` must be an `AcousticSubstepOrdering`"))

    launch_configuration isa Union{Nothing, LaunchConfiguration, FusedHorizontalMomentumUpdate} ||
        throw(ArgumentError("`launch_configuration` must be `nothing`, a `LaunchConfiguration` or a `FusedHorizontalMomentumUpdate`"))

    return SplitExplicitTimeDiscretization(
        substeps,
        convert(FT, acoustic_cfl),
        convert(FT, forward_weight),
        convert(FT, thermodynamic_tendency_factor),
        convert(FT, vertical_momentum_tendency_factor),
        convert(FT, vertical_pressure_tendency_factor),
        convert(FT, final_stage_vertical_pressure_tendency_factor),
        convert_acoustic_parameter(FT, damping),
        convert_acoustic_parameter(FT, sponge),
        substep_distribution,
        convert(FT, open_boundary_relaxation),
        column_solve,
        substep_ordering,
        launch_configuration,
    )
end

"""
$(TYPEDEF)

Standard explicit time discretization for compressible dynamics.

All tendencies (including pressure gradient and acoustic modes) are computed
together and time-stepped explicitly. This requires small time steps limited
by the acoustic CFL condition (sound speed ~340 m/s).

Use [`SplitExplicitTimeDiscretization`](@ref) for more efficient time-stepping
with larger Δt.
"""
struct ExplicitTimeStepping end
