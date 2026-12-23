# [Compressible dynamics](@id Compressible-section)

[`CompressibleDynamics`](@ref) solves the fully compressible Euler equations with prognostic
dry-air density ``ρ^d``; the total density ``ρ = ρ^d + ρ^t`` adds the water partial densities
``ρ^t`` (vapor plus condensate). The formulation retains acoustic waves and is suitable for problems
where full compressibility is important — global atmospheric flows, baroclinic-wave benchmarks, and
acoustic-mode validation.

## Prognostic equations

The compressible formulation advances dry density ``ρ^d``, momentum ``ρ^d \boldsymbol{u}``, a
thermodynamic variable ``χ`` (see [Governing equations](@ref Dycore-section)), total moisture
``ρ q^t``, and tracers in flux form:

```math
\begin{aligned}
&\text{Dry mass:} && ∂_t ρ^d + ∇·(ρ^d \boldsymbol{u}) = 0 ,\\
&\text{Momentum:} && ∂_t(ρ^d \boldsymbol{u}) + ∇·(ρ^d \boldsymbol{u} \boldsymbol{u}) = - q^d ∇ p - ρ^d g \hat{\boldsymbol{z}} + ρ^d \boldsymbol{f} + ∇·\boldsymbol{\mathcal{T}} ,\\
&\text{Thermodynamic:} && ∂_t ρᵡ + ∇·(ρᵡ \boldsymbol{u}) = ρᵈ \, \mathcal{E}_χ \frac{\mathrm{D} \ln p}{\mathrm{D} t} + S_χ ,\\
&\text{Moisture:} && ∂_t(ρ q^t) + ∇·(ρ q^t \boldsymbol{u}) = S_q .
\end{aligned}
```

Dry air is the prognostic mass because its continuity equation has no sedimentation or phase-change
source, and the momentum to match is the dry-air momentum ``ρ^d \boldsymbol{u}``, not the mixture
momentum ``ρ \boldsymbol{u}``: ``\boldsymbol{u} = (ρ^d \boldsymbol{u})/ρ^d``. Since dry-air
continuity carries no diffusive flux, ``\boldsymbol{u}`` is the velocity **of dry air**,
rather than the barycentric velocity of the mixture. All species share this resolved advecting
velocity. Sedimentation adds species-dependent transport velocities, and configured turbulence
closures can contribute diffusive scalar fluxes; their contributions to the moisture equation are
included in ``S_q``.

Under this common-velocity approximation, the momentum balance is formulated as

```math
ρ \frac{D\boldsymbol{u}}{Dt} = -∇p - ρ g \hat{\boldsymbol{z}},
```

where ``ρ`` is the **total mixture density**. This formulation incorporates the full pressure
gradient and the total gravitational force per unit volume, ``ρ g``. To express the balance in
terms of the dry-air momentum, we multiply by ``ρ^d/ρ`` and use dry-air continuity. The resulting
conservative form above therefore contains the pressure term ``-(ρ^d/ρ)∇p`` and the gravitational
term ``-ρ^d g\hat{\boldsymbol{z}}``. The dry-air mass fraction is

```math
q^d = ρ^d / ρ = 1 - q^t .
```

The pressure and gravitational terms are the height-coordinate form of the ``μ^d α`` and
``-g μ^d`` factors in the dry-mass-coordinate equations of
[Skamarock & Klemp (2008)](@cite SkamarockKlemp2008); without them a parcel at ``q^t = 0.02`` falls
2% too fast. Advection and Coriolis already carry ``ρ^d \boldsymbol{u}``, so they are exact without
a weight. The stress is modeled with the dry-air density, ``\boldsymbol{\mathcal{T}} = ρ^d ν \boldsymbol{S}``,
so its divergence acts on ``ρ^d \boldsymbol{u}`` directly; this is a closure choice shared with
WRF-ARW rather than an identity, since the rescaled mixture stress ``q^d ∇·(ρ ν \boldsymbol{S})``
differs from it by ``ρ ν \boldsymbol{S}·∇q^d``, a term proportional to the moisture gradient. The
same weight converts the bulk surface drag and the energy fluxes at the walls, and the
buoyancy-flux source of the static energy equation below. In the code the weight is
`dynamics_mass_fractionᶠᶜᶜ` and its ``ᶜᶠᶜ``/``ᶜᶜᶠ`` counterparts, a ratio of face-interpolated
densities so the discrete gravitational force is exactly ``-g \, ℑ^z(ρ^d)``.

Pressure is closed by the moist ideal gas law

```math
p = ρ R^m T ,
```

where ``R^m`` is the mixture gas constant and ``ρ`` is the total density. The thermodynamic
prognostic ``ρᵡ = ρᵈ χ`` is weighted by the dry-air density, and
``\mathcal{E}_χ = (∂χ / ∂\ln p)_{η, q}`` is the expansion coefficient of the state function ``χ``
(see [Governing equations](@ref Dycore-section)). For the liquid-ice potential temperature,
``χ = θˡⁱ``, the expansion source is proportional to the condensate and the pressure tendency is
approximated hydrostatically, ``\mathrm{D} \ln p / \mathrm{D} t ≈ - g ρ w / p``; the exact
tendency, and why its adiabatic part alone would not be a better estimate, are discussed in
[The expansion source on the two dynamical cores](@ref "The expansion source on the two dynamical cores").
For static energy, ``χ = s``, the source encodes the pressure work and the geopotential change,
``ρ \, \mathrm{D}s/\mathrm{D}t ∋ \mathrm{D}p/\mathrm{D}t + ρ g w``, evaluated as the mixture buoyancy
flux of the [anelastic core](@ref Anelastic-section) and applied to ``ρ^d s`` with the factor
``q^d``, like the forces on the dry-air momentum.

## Time integration options

`CompressibleDynamics` accepts a `time_discretization` keyword that selects between two
strategies:

- [`SplitExplicitTimeDiscretization`](@ref Breeze.CompressibleEquations.SplitExplicitTimeDiscretization):
  A multistage outer integration with an inner acoustic substep loop: Wicker–Skamarock RK3
  by default, or a multirate infinitesimal step. The outer step
  is bounded by the **advective** CFL (``Δt \sim Δx / U``); the inner substep is bounded by the
  **horizontal acoustic** CFL (``Δτ \sim Δx / c_s``). This is the recommended choice and the
  rest of this page describes its design.

- [`ExplicitTimeStepping`](@ref Breeze.CompressibleEquations.ExplicitTimeStepping): All
  tendencies (advection, pressure gradient, buoyancy) computed together. The time step is
  bounded by the full 3-D acoustic CFL ``Δt < \min(Δx, Δy, Δz)/c_s``.

Both time steppers accept a round-off treatment for their stage updates, for example
`timestepper_kwargs = (; rounding = StochasticRounding())`, which removes the bias that
round-to-nearest introduces for slow tendencies in `Float32`; see
[Round-off in reduced precision](@ref round-off-section).

## Split-explicit time integration

Subcycling fast pressure and gravity-wave dynamics inside an outer Runge–Kutta integration is
the strategy introduced by [Klemp and Wilhelmson (1978)](@cite Klemp1978) and refined for
production models including WRF
([Skamarock and Klemp 1994](@cite SkamarockKlemp1994);
[Wicker and Skamarock 2002](@cite WickerSkamarock2002);
[Klemp, Skamarock, and Dudhia 2007](@cite KlempSkamarockDudhia2007)),
MPAS-Atmosphere ([Skamarock et al. 2012](@cite SkamarockEtAl2012)),
COSMO ([Baldauf et al. 2011](@cite BaldaufEtAl2011)),
and CM1 ([Bryan and Fritsch 2002](@cite BryanFritsch2002)). The presentation here follows the
linear stability analysis of [Baldauf (2010)](@cite Baldauf2010) and the divergence-damping
prescription of [Klemp, Skamarock, and Ha (2018)](@cite KlempSkamarockHa2018), with the
outer/inner coupling stability argument from
[Knoth and Wensch (2014)](@cite KnothWensch2014).

On spherical grids, Breeze can use either the full nontraditional spherical Coriolis
operator or the traditional approximation. `SphericalCoriolis()` includes the horizontal
component of planetary rotation and therefore the ``2Ω cosφ`` coupling between zonal and
vertical momentum. `HydrostaticSphericalCoriolis()` omits that coupling. This choice is
independent of whether the dynamics evolve prognostic vertical momentum: nonhydrostatic
models may still use the traditional approximation when the benchmark or forcing assumes it.

Each panel of a Yin-Yang grid steps all of its cells with its own fluxes and interpolates its halos
from the other panel, so the two panels disagree on the flux through the curve that divides the
sphere between them, and the total content of every density drifts. `add_conservation_fixer!(simulation)`
adds the callback that removes that spurious mass, evaluated from the model's own fluxes, from the
tendencies of every stage, and from the state the acoustic loop leaves after the third stage of
`AcousticRungeKutta3`. Each density loses its own spurious mass in proportion to its positive part,
which keeps it non-negative and keeps a uniform mixing ratio uniform. Momentum is not corrected, so
the fixer conserves momentum and changes the velocity by the inverse of the factor by which it
changes the dry density, which differs from one by the relative spurious mass of a stage.

### Slow/fast decomposition and linearization point

Let ``U = (ρ, ρ\boldsymbol{u}, ρθ, ρq^t, …)`` be the prognostic state vector. The right-hand
side is decomposed into

```math
∂_t U = G^{\text{slow}}(U) + G^{\text{fast}}(U; U^L) ,
```

where the **slow operator** ``G^{\text{slow}}`` is evaluated once per outer stage from the
current stage-entry state and held fixed during that stage's substep loop. It contains
advective flux divergences, Coriolis and other body forces, subgrid stresses, microphysics,
radiation, and boundary flux tendencies. The ordinary momentum-tendency kernels run in a
mode that excludes pressure-gradient and buoyancy forces; those forces are reintroduced in
the acoustic substep loop as a stage-entry background contribution plus a linearized
perturbation contribution.

The **fast operator** ``G^{\text{fast}}`` is the linearization of the acoustic and buoyancy
dynamics about a **linearization state** ``U^L``, whose background fields are cached:

```math
ρ^L, \quad (ρθ)^L, \quad p^L, \quad θ^L = (ρθ)^L/ρ^L, \quad C^L .
```

When the cache is refreshed depends on the outer scheme. [`AcousticRungeKutta3`](@ref) refreshes
it before every stage, so ``U^L`` is the stage-entry state. [`MultirateInfinitesimalStep`](@ref),
the default, linearizes once per outer step: the coefficients ``θ^L`` and ``C^L`` are those of the
outer-step-start state ``U^n`` for every stage, so that all stages share one fast operator, while
the stage-entry pressure gradient and buoyancy are still evaluated at each stage's entry state.
The part of that stage-entry force which the frozen operator does not carry is slow, and is
recombined across stages with the other slow tendencies. (`relinearize_stages = true` refreshes
the cache every stage under a multirate infinitesimal step as well, at first-order accuracy for
a non-diagonal tableau.)

``C^L`` is the slope ``∂p/∂(ρθ)`` of the compressible core's equation of state at ``U^L``, at
fixed dry density and composition. With ``p = ρ R^m T`` and the temperature inverted from
``c^p_m T = \hat{c}^p Π θ^{li} + H^c``, where ``Π = (p / p^{st})^{\hat κ}`` with the formulation's
Exner exponent ``\hat κ``, ``\hat{c}^p`` is the vapor-equivalent heat capacity and
``H^c = ℒ^l_0 q^l + ℒ^i_0 q^i`` the condensate latent energy, the slope is the dry-air
``γ p / (ρθ)`` with an effective heat-capacity ratio ``γ^e``:

```math
C^L = \frac{γ^e p^L}{(ρθ)^L} , \qquad
\frac{1}{γ^e} = 1 - \hat κ + \frac{H^c}{\hat{c}^p Π θ} ,
```

where ``\hat{c}^p Π θ = c^p_m T - H^c``. This is the slope at the root that an iterating
`temperature_solver` converges to. With `temperature_solver = nothing`, the core closes with the
non-iterated inversion ``T = \tilde{T} + \hat γ H^c / c^p_m`` instead, where ``\tilde{T}`` is the
condensate-free root and ``\hat γ = 1 / (1 - \hat κ)``, so that the latent shift is the heating at
fixed density. Its slope has ``γ^e = \hat γ (1 - \hat γ H^c / (c^p_m T))``.
The implementation evaluates ``C^L = ρ R^m θ ∂T/∂θ / (ρθ)^L`` by propagating the temperature
sensitivity through the selected inversion's actual iterations. Thus zero iterations agree with
`nothing`, and a solve stopped before convergence uses the slope of its returned temperature.
Without condensate all give ``γ^e = 1 / (1 - \hat κ)``, which is
``γ^m = c^p_m / c^v_m`` with the vapor-equivalent exponent and ``γ^d`` with the dry one; condensate
lowers it. In dry air ``C^L = γ^d R^d (p^L / p^{st})^{κ^d}``.

The substep loop also moves the dry density and holds the water densities fixed. The water and
tracer tendencies are built either between stages or after each stage's own loop
(`post_loop_scalar_tendencies` in `timestepper_kwargs`). Built between stages, they advect the
water with the preceding loop's mean velocity (the outer-step-start velocity in stage 1;
[#1089](https://github.com/NumericalEarth/Breeze.jl/issues/1089)), so the water follows the
loop-mean compression of the air, one stage late, but not the acoustic oscillation within a loop.
Because the preceding loop's mean differs from the one continuity applies, a uniform mass fraction
does not stay uniform. Built after each stage's own loop, from its mean mass flux, as WRF and MPAS
do, their fluxes are exactly ``q / (1 - q)`` times the dry-mass flux the stage applied, and a
uniform mass fraction stays uniform to round-off. This is the default of
[`MultirateInfinitesimalStep`](@ref); [`AcousticRungeKutta3`](@ref) builds them between stages
unless `post_loop_scalar_tendencies = true`. Under
a multirate infinitesimal step the whole post-loop tendency, advection included, is recombined
across stages with the tableau like any other slow tendency. Leaving the advective part at weight
one from the current stage would keep the fluxes paired with continuity's, but it integrates
advection with a first-order, anti-diffusive method that amplifies scalars at every Courant
number. Recombined, the tendencies of earlier stages carry the mass fluxes ``F_j`` of those stages'
loops, while stage ``i`` moves the dry air with ``d_i F_i``. Each stage therefore transports the
water and the tracers with the mass flux ``F_j + R_j``,
``R_j = \sum_{k \le j} W_{jk} F_k``, ``W = β^{-1} \mathrm{diag}(d) - I``, for which the recombined
fluxes carry the stage's own: ``\sum_j β_{ij} (F_j + R_j) = d_i F_i``. With it the stage applies
exactly its own mass flux to a uniform mass fraction, which stays uniform to round-off with every
coefficient set. ``F_j + R_j`` is the slow mass flux that the stages would recombine into the dry
air's own, and one reconstruction of the scalar carries both parts, so the scalars keep the order
of accuracy of the slow method where the mass flux changes during a step. The correction is
recombined with the rest of the tendency, so a strong-stability-preserving coefficient set still
advances the scalars by convex combinations of forward-Euler steps of their own advection
operator. Under adaptive implicit vertical advection the implicit remainder
forms the mass fraction it transports with the density the loop has compressed the cell to,
for the same reason.

The pressure that the loop integrates changes with the water densities over a stage, through
their stage forcing and the dilution it is paired with. Built after the loop, a stage's water
tendencies are not in hand when its loop starts. The loop is given the forcing with the tendencies
that the stage before built in place of the stage's own (in the first stage, those of the last
stage of the step before): the same transport, of the mass fractions one stage earlier. What the
loop's pressure missed of the change of the water over the stage reaches the next stage with the
state it starts from. Without this the loop would see the water one stage late, which amplifies
the vertical velocity where a sharp vapor gradient is advected
([#1093](https://github.com/NumericalEarth/Breeze.jl/issues/1093)) and makes a multirate
infinitesimal step first-order accurate.

The loop linearizes at
fixed composition. This is exact for the slow, loop-mean compression, where it keeps the loop
consistent with the re-diagnosed pressure in balanced flow, and it gives the moist adiabatic
compressibility. For the oscillation itself the re-diagnosed state is closer to fixed water
densities, against which ``C^L`` is stiffer by ``ρ^v R^v / (ρ^d R^d)`` in ``c^2``, about 3% for
20 g/kg of vapor.

At fixed composition and ``ρθ``, the pressure depends on the dry density only through the
condensate latent energy:

```math
\frac{∂p}{∂ρ^d} = C^L θ^L \frac{H^c}{c^p_m T - H^c}
```

at the converged root. Without condensate this vanishes for every inversion, so
``p' = C^L (ρθ)'`` is the complete linearization. In cloud the loop omits it; for 5 g/kg of cloud
liquid it is about 5% of ``C^L θ^L``.

Where the microphysics adjusts the partition of its moisture density to saturation, as
saturation adjustment does in cloud, the pressure that the core re-diagnoses is that of the
adjusted partition: the vapor density is the saturation one, ``ρ^{v+}(T)``, and the cloud
condensate takes up the rest of the moisture density, a fraction ``λ(T)`` of it as liquid.
Warming evaporates condensate, which takes up most of the heat. The loop linearizes that
pressure there. Let ``\bar{C}^L`` be the slope above, at the held partition, and ``Λ^x`` the
thermodynamic density that a unit of phase ``x`` holds at fixed pressure,
``∂p/∂ρ^x = - \bar{C}^L Λ^x``, with ``Λ^c = λ Λ^l + (1 - λ) Λ^i`` that of the cloud condensate.
A change at the held temperature puts the moisture into the cloud condensate; the temperature
then moves, and with it the partition. With ``s^v = \mathrm{d}ρ^{v+}/\mathrm{d}T`` and ``ρ^c`` the
cloud condensate density, eliminating the temperature between the two and
``p = (ρ^d R^d + ρ^v R^v) T`` gives the slope at fixed densities,

```math
\frac{∂p}{∂(ρθ)} = ζ \, \bar{C}^L , \qquad
ζ = \frac{1}{1 + \bar{C}^L σ} , \qquad
σ = \frac{(Λ^v - Λ^c) \, s^v + (Λ^l - Λ^i) \, ρ^c \, \mathrm{d}λ/\mathrm{d}T}{ρ R^m + R^v T s^v} ,
```

and, at fixed ``ρθ`` and mixing ratios,

```math
\frac{∂p}{∂ρ^d} = ζ \, \bar{C}^L \left( Λ^H + E \right) , \qquad
Λ^H = θ^L \frac{H^c}{c^p_m T - H^c} , \qquad
E = (Λ^v - Λ^c) \frac{ρ^v}{ρ^d} + R^d T σ .
```

``ζ`` is about 0.4 at 290 K: at fixed densities the adjusted pressure responds to the
thermodynamic density at less than half the rate of a held partition, and a unit of dry air
adds the rest of its partial pressure, so that ``E`` is about as large as ``θ``. The loop's own
flux compresses the air at fixed ``θ`` and mixing ratios, and along that path the adjusted
pressure follows the moist adiabat. There the loop's coefficient is the slope along its flux,

```math
C^L = ζ \, \bar{C}^L \left( 1 + \frac{E}{θ^L + Λ^H} \right) ,
```

which is 10 to 15% below ``\bar{C}^L``, the ratio of the equilibrium to the frozen sound speed
squared. A loop that linearized at the held partition would be that much stiffer than the
pressure which the next stage re-diagnoses, and grid-scale modes in saturated air would grow at
large time steps without divergence damping
([#1086](https://github.com/NumericalEarth/Breeze.jl/issues/1086)). What does not follow the
loop's flux, the state a stage starts from and its slow tendencies, enters the loop's pressure
with the slopes above, in units of ``C^L``. ``s^v`` and ``\mathrm{d}λ/\mathrm{d}T`` are centered
differences of the saturation vapor density and liquid fraction that the adjustment itself
uses, so they follow the selected saturation vapor pressure and phase equilibrium.

The momentum is the dry-mass momentum ``ρ^d \boldsymbol{u}``, and the compressible core applies
the pressure gradient and gravity to it weighted by the dry-air mass fraction ``q^d = ρ^d / ρ``
introduced above, as WRF-ARW does. Its acoustic inertia is therefore the total density ``ρ``, and
the sound speed is ``\sqrt{γ^e p / ρ} = \sqrt{γ^e R^m T}``. In unsaturated air ``γ^e = γ^m`` with
the vapor-equivalent exponent, which gives the mixture value ``\sqrt{γ^m R^m T}``. With the dry
exponent, ``γ^e = γ^d``; it exceeds ``γ^m`` by 0.2% at 20 g/kg because that formulation's adiabat
uses ``κ^d``. In unsaturated air ``C^L`` gives the substep loop the same speed as the stage-entry
pressure gradient and
[`ExplicitTimeStepping`](@ref Breeze.CompressibleEquations.ExplicitTimeStepping), which both use
the exact equation of state. In cloud they differ: the loop omits ``∂p/∂ρ^d``, which lowers its
``c^2`` by the fraction ``H^c / (c^p_m T - H^c)``, and holds the composition fixed. Where
saturation adjustment re-equilibrates the condensate at every stage, the loop has the sound speed
along the moist adiabat, as the pressure that the adjustment re-diagnoses does. Without the
``q^d`` weight the inertia would be ``ρ^d``, and the sound speed would exceed ``\sqrt{γ^e R^m T}``
by the factor ``\sqrt{ρ / ρ^d}``, about 1% for 20 g/kg of vapor
([#1210](https://github.com/NumericalEarth/Breeze.jl/issues/1210)).

Only the substep loop linearizes the equation of state:
[`ExplicitTimeStepping`](@ref Breeze.CompressibleEquations.ExplicitTimeStepping) diagnoses the full
pressure from it every stage, and anelastic dynamics hold the thermodynamic pressure at the
reference state.

Saturation adjustment also evaluates its residual with the selected temperature inversion.
This keeps the adjusted vapor and condensate in equilibrium at the temperature that the
dynamics diagnose, including with non-iterated or stopped temperature solves. Any error of the
inversion therefore moves into the condensate. The non-iterated inversion overshoots the root by
about ``\hat κ (\hat γ H^c / c^p_m)^2 / (2 \tilde{T})``, a few tenths of a kelvin for 5 g/kg of cloud
liquid, which leaves about 1% less condensate than the converged equilibrium. One Newton step
removes nearly all of it.

The outer-step-start state ``U^n`` is also stored. A stage whose start state ``U^0`` differs from
its entry state initializes the perturbations with the rewind term ``U^0 - U^L_{\text{entry}}``,
so that the full state at the beginning of its substep loop is ``U^0``. Under Wicker–Skamarock RK3
every stage starts from ``U^0 = U^n``, which is Breeze's stage-rewind formulation for preserving
the Wicker–Skamarock invariant; under a multirate infinitesimal step stage ``i`` starts from
``U^0 = U^n + \sum_j α_{ij} (Y_j - U^n)``, a combination of the earlier stage results ``Y_j``. It should not be read as identical to every production
small-step implementation: for example, MPAS-Atmosphere stores stage-state increments
with different bookkeeping rather than literally initializing these Breeze perturbation
fields to ``U^n - U^L``.

### Vertically implicit diffusion and wall exchange

The column solves of a vertically implicit closure, and of the bulk wall fluxes that relax the
near-wall air, follow the acoustic loop of a stage. If the loop knew nothing of them, the pressure
would meet their heating, moistening, and stress only in the next stage, as an imbalance that
radiates sound, and a surface heat flux that balances an interior cooling would not leave the
column at rest. Each stage of length ``Δt_s = N_τ Δτ`` therefore proceeds in four steps:

1. **Explicit fluxes.** Prescribed and filtered boundary fluxes join the slow tendency ``G``
   before the forcing of the stage is assembled. A bulk flux ``J = F_e + λ ψ`` stays out of ``G``, and its
   transfer velocity and wall value are frozen at the stage entry.
2. **Prediction.** One column solve per variable estimates the tendency ``D`` that the solves after
   the loop will produce, from the value that the slow forcing alone would reach,

   ```math
   ψ^⋆ = \frac{ϕ^0 + Δt_s G}{ρ} , \qquad \left(1 - Δt_s \mathcal{L} ρ^{-1}\right) D = \mathcal{L} ψ^⋆ ,
   ```

   where ``\mathcal{L}`` holds the diffusion and the wall exchange. It covers the thermodynamic density,
   the moisture density, every condensate, ``ρu``, and ``ρv``. The change of the carrier density is taken
   out of ``ψ^⋆``, and what an adaptive implicit vertical advection withholds from ``G`` is put
   back, so a uniform value has ``D = 0`` in any flow. For the momentum ``G`` includes the frozen
   pressure gradient, so a drag that balances it is predicted to stay.
3. **Acoustic loop.** ``D`` forces the loop along with ``G``. The water enters through the
   pressure sensitivities ``Λ^x`` above; diffusing a cloud moves liquid and ``θ^{li}`` in
   opposite senses, and their pressures nearly cancel.
4. **Removal and solve.** At the end of the loop ``Δt_s D`` is taken off again, and the column solves run
   on the transported state. The prediction thus shapes the acoustic response and leaves the
   diffusion itself, and its conservation, to the solves.

Over terrain the loop advances the contravariant ``ρ\tilde{w} = ρw - s_x ρu - s_y ρv``, with ``s_x`` and
``s_y`` the slopes of the coordinate surface, and so feels
``\tilde{D}^w = D^w - s_x D^u - s_y D^v``. For a flow along the terrain ``D^w`` offsets most of the
other two terms, so the stress on ``ρw`` is predicted there as well.

Equilibrium moisture ``q^e`` is vapor up to saturation, and a wall exchanges vapor alone. Its flux
is ``F_e + λ \min(q^e, q^{v+})``, which is affine on either side of saturation. Both the prediction and
the final solve start on the clear side and repeat the column where the solution turns out cloudy, at most
once per wall.

The solves weigh mass fractions with the density that includes every explicit change of the water
over the stage, but not the vapor that the walls exchange within the solve itself. Where an explicit
sink opposes the wall flux, a humidity that the two hold uniform diffuses slightly, by at most a
fraction ``q`` of the water exchanged.

With `advection = nothing` nothing transports the thermodynamic variable, but the mass flux of the
stage entry still compresses the dry air. The slow tendency then holds that compression alone,
``G_{ρθ} = θ G_{ρᵈ}``, which leaves ``θ`` in place.

### Outer schemes

The default outer scheme for [`SplitExplicitTimeDiscretization`](@ref) is Wicker–Skamarock RK3,
[`AcousticRungeKutta3`](@ref). Select [`MultirateInfinitesimalStep`](@ref), with its default
`:ConvexLinearMIS6` coefficients, with `timestepper = :MultirateInfinitesimalStep`.

A multirate infinitesimal step
([Wensch et al. 2009](@cite WenschKnothGalant2009); [Knoth and Wensch 2014](@cite KnothWensch2014))
with ``s`` stages and coefficients ``α``, ``β``, ``γ`` integrates, in stage ``i``,

```math
∂_τ V = G^{\text{fast}}(V) + \frac{1}{d_i} \left [ \sum_{j \le i} β_{ij} \, G^{\text{slow}}(Y_{j-1})
        + \sum_{j < i} γ_{ij} \frac{Y_j - U^n}{Δt} \right ] , \qquad
V(0) = U^n + \sum_{j < i} α_{ij} (Y_j - U^n) ,
```

over the interval ``d_i Δt``, with ``d_i = \sum_j β_{ij}``, ``Y_0 = U^n``, and sets ``Y_i`` to the
result; ``U^{n+1} = Y_s``. The acoustic substep loop is the integrator of each stage. The default
`:ConvexLinearMIS6` set has six stages and a diagonal ``β``; `:SSPMIS43`, `:MIS4a`, `:TVDMISB`, `:WickerSkamarock3`
and others are also available
(see [`MultirateInfinitesimalStep`](@ref)). Wicker–Skamarock RK3 is the special case
``α = γ = 0``, ``β = \mathrm{diag}(1/3, 1/2, 1)``.

A substep advances the horizontal momentum with the old pressure and then the pressure with the
new momentum, which leaves the momentum half a substep behind the pressure. Stages that start from
or are forced with the increments of earlier stages (``α ≠ 0`` or ``γ ≠ 0``) cannot tolerate that
skew: it amplifies the acoustic modes. Their first substep therefore advances the horizontal
momentum over ``Δτ / 2`` and the stage closes with another ``Δτ / 2``, so that each stage is a
sequence of symmetric substeps (momentum over ``Δτ / 2``, pressure over ``Δτ``, momentum over
``Δτ / 2``). The stages of Wicker–Skamarock RK3 all start from ``U^n`` and keep the plain
forward–backward substeps.

The [`AcousticRungeKutta3`](@ref) time stepper is the three-stage Wicker–Skamarock RK3
([Wicker and Skamarock 2002](@cite WickerSkamarock2002)) with stage fractions
``β = (1/3, 1/2, 1)``:

```math
\begin{aligned}
U^{(1)} &= U^n + β_1 \, Δt \, R(U^n) , \\
U^{(2)} &= U^n + β_2 \, Δt \, R(U^{(1)}) , \\
U^{n+1} &= U^n + β_3 \, Δt \, R(U^{(2)}) .
\end{aligned}
```

Each stage applies a fraction ``β_k Δt`` of the slow tendency evaluated at the
previous-stage state. The acoustic substep loop is invoked inside ``R(\cdot)`` to advance
perturbations about the current stage-entry state, initialized with the rewind term
described above.

With either outer scheme, a stage covers a fraction ``β_k`` of the outer step (``β_k = d_k``
for a multirate infinitesimal step). By default
([`ProportionalSubsteps`](@ref Breeze.CompressibleEquations.ProportionalSubsteps)) each stage
tiles its own interval exactly, with

```math
N_τ = \max(\lceil β_k N \rceil, \, 1) , \qquad Δτ = β_k Δt / N_τ ,
```

substeps for a fixed full-step count ``N``, so ``Δτ`` can differ slightly between stages. With
the adaptive default `substeps = nothing`, ``N_τ`` is instead the acoustic-CFL count for the
stage interval ``β_k Δt``, and a stage covering more than half of the outer step takes at
least two substeps. The distribution is selectable via the `substep_distribution` keyword
([`AcousticSubstepDistribution`](@ref Breeze.CompressibleEquations.AcousticSubstepDistribution)).
[`ConstantSubstepSize`](@ref Breeze.CompressibleEquations.ConstantSubstepSize) shares one substep
size ``Δτ = Δt / N`` between all stages, with ``N`` rounded up to a multiple of 6 and
``N_τ = \max(\mathrm{round}(β_k N), 1)``: the canonical Wicker–Skamarock distribution of
``N/3, N/2, N`` substeps in stages 1, 2, 3.
[`MonolithicFirstStage`](@ref Breeze.CompressibleEquations.MonolithicFirstStage) is the same
except that it collapses stage 1 to a single substep of size ``Δt/3``.

### Linearized perturbation equations

Let primes denote perturbations about ``U^L``: ``ρ' = ρ - ρ^L``, ``(ρθ)' = ρθ - (ρθ)^L``, and
``(ρu)' = ρu - (ρu)^L`` (likewise for ``v, w``). The linearized perturbation system advanced
inside the substep loop is

```math
\begin{aligned}
∂_τ ρ'    &+ ∇·(ρ\boldsymbol{u})' = G^s_ρ , \\
∂_τ (ρθ)' &+ ∇·\!\left(θ^L (ρ\boldsymbol{u})'\right) = G^s_{ρθ} , \\
∂_τ (ρu)' &+ q^d \left[∂_x p^L + ∂_x \left(C^L (ρθ)'\right)\right] = G^s_{ρu} , \\
∂_τ (ρv)' &+ q^d \left[∂_y p^L + ∂_y \left(C^L (ρθ)'\right)\right] = G^s_{ρv} , \\
∂_τ (ρw)' &+ q^d \left[∂_z \left(C^L (ρθ)'\right) + g\, ρ'\right] = G^s_{ρw} .
\end{aligned}
```

The dry-air mass fraction ``q^d = ρ^d/ρ`` is frozen at ``U^L`` with the other linearization
coefficients (water densities are fixed across the substeps, so ``ρ'`` is both the dry and the
total density perturbation) and evaluated at the face of the momentum component it acts on. It
also multiplies the corresponding entries of the vertically implicit tridiagonal matrix, keeping
matrix and right-hand side consistent, and is identically 1 for dry runs.

Each ``G^s`` is the slow tendency for that variable (under a multirate infinitesimal step, the
stage's combination of slow tendencies and increments), held constant across the ``N_τ``
substeps of a given stage. For vertical momentum, ``G^s_{ρw}`` is assembled by adding the
stage-entry vertical pressure-gradient and buoyancy imbalance,
``-q^d\left[∂_z(p^L - p_r) + g(ρ^L - ρ_r)\right]``, to the slow non-pressure tendency. The
linearized pressure coefficient ``C^L`` and the temperature-flux factor ``θ^L`` are cached (for the
stage under Wicker–Skamarock RK3, for the outer step under a multirate infinitesimal step), which is
what makes each stage's substep system linear.

### Terrain-following fast acoustic system

When [`CompressibleDynamics`](@ref) is given terrain metrics, the acoustic substep loop
uses the contravariant vertical momentum ``ρ\tilde{w}`` for transport through
``\zeta``-surfaces. The perturbation stored in the substepper's vertical momentum slot is

```math
(ρ\tilde{w})' =
\left[ρw - \left(\frac{\partial z}{\partial x}\right)_\zeta ρu
          - \left(\frac{\partial z}{\partial y}\right)_\zeta ρv \right]
-
\left[ρw - \left(\frac{\partial z}{\partial x}\right)_\zeta ρu
          - \left(\frac{\partial z}{\partial y}\right)_\zeta ρv \right]^L .
```

The horizontally explicit momentum update still advances Cartesian momenta ``(ρu)'`` and
``(ρv)'``, but the pressure-gradient operator is the terrain-aware physical gradient
``(\partial p / \partial x)_z`` and ``(\partial p / \partial y)_z`` described in
[Terrain-following coordinates](@ref Terrain-following-section). The mass and thermodynamic
fast equations use the contravariant vertical perturbation flux:

```math
\begin{aligned}
∂_τ ρ'    &+ ∂_x(ρu)' + ∂_y(ρv)' + ∂_\zeta (ρ\tilde{w})' = G^s_ρ , \\
∂_τ (ρθ)' &+ ∂_x\!\left(θ^L (ρu)'\right)
            + ∂_y\!\left(θ^L (ρv)'\right)
            + ∂_\zeta\!\left(θ^L (ρ\tilde{w})'\right) = G^s_{ρθ}.
\end{aligned}
```

The vertical acoustic equation is projected onto the same contravariant
momentum. With static terrain slopes, the pressure part of the fast force is

```math
q^d \, \partial_\zeta p'
- \left(\frac{\partial z}{\partial x}\right)_\zeta q^d \, \partial_x p'
- \left(\frac{\partial z}{\partial y}\right)_\zeta q^d \, \partial_y p' ,
```

where each ``q^d`` sits at the face of the momentum component whose force it converts — the
horizontal ones exactly as they enter the ``(ρu)'`` and ``(ρv)'`` updates, so the contravariant
projection stays in step with them.

The slow vertical tendency is projected consistently as the Cartesian
vertical-momentum slow tendency minus the slope-weighted horizontal slow
tendencies, plus the slope-weighted frozen horizontal pressure gradients.
This prevents the recovery step below from adding a spurious slope times
horizontal momentum update to the Cartesian ``ρw`` tendency.

The vertically implicit column solve remains a tridiagonal solve in the contravariant
vertical-momentum perturbation. After the solve, Breeze recovers the Cartesian vertical
momentum needed by the rest of the model through

```math
(ρw)^{τ+Δτ} =
(ρ\tilde{w})^{τ+Δτ}
+ \left(\frac{\partial z}{\partial x}\right)_\zeta (ρu)^{τ+Δτ}
+ \left(\frac{\partial z}{\partial y}\right)_\zeta (ρv)^{τ+Δτ}.
```

At the lower boundary, the no-normal-flow condition is imposed as
``\tilde{w} = 0`` and ``ρ\tilde{w} = 0`` on the bottom face. This is the terrain-surface
impenetrability condition; enforcing only Cartesian ``w = 0`` would allow a nonzero normal
flux when the lower coordinate surface is sloped.

For zero terrain, ``(\partial z / \partial x)_\zeta =
(\partial z / \partial y)_\zeta = 0``. Therefore ``\tilde{w} = w``,
``ρ\tilde{w} = ρw``, the terrain pressure-gradient operator reduces to the Cartesian
operator, and the terrain acoustic substep equations reduce exactly to the height-coordinate
system above.

### [Reference state and discrete hydrostatic balance](@id reference-state)

The slow vertical PGF ``-∂_z p^L - ρ^L g`` is the difference between two large numbers,
each ``\mathcal{O}(10^4)`` in SI units, whose true value is small everywhere and exactly zero
in a rest atmosphere. To preserve this cancellation at the discrete level,
`CompressibleDynamics` accepts a `reference_state` keyword that builds a
[`ExnerReferenceState`](@ref) ``(ρ_r, p_r, Π_r)`` satisfying

```math
\frac{p_{r,k} - p_{r,k-1}}{Δz_k^f} + g \, \frac{ρ_{r,k} + ρ_{r,k-1}}{2} = 0
```

at every interior z-face ``k`` — the *discrete* hydrostatic balance with the same
two-point face derivative and arithmetic face-average that the substepper itself uses.
The slow vertical momentum tendency uses the *imbalance*
``-∂_z(p^L - p_r) - (ρ^L - ρ_r) g`` so that a column in exact discrete balance contributes
zero buoyancy forcing, no matter how steeply ``ρ_r(z)`` and ``p_r(z)`` vary.

#### Per-column Newton integration

For a prescribed background ``\bar{θ}(z)`` and optional ``\bar{q}^v(z)``, the level-local
moist EOS

```math
ρ_{r,k} = \frac{p_{r,k}}{R^m_k \, T_{r,k}}, \quad
T_{r,k} = \bar{θ}_k \, Π_{r,k}, \quad
Π_{r,k} = \!\left(\frac{p_{r,k}}{p^{st}}\right)^{κ^m_k}, \quad
κ^m_k = \frac{R^m_k}{c^{pm}_k}
```

is substituted into the discrete-balance constraint. The result is a scalar residual

```math
F_k(p) \;=\; \frac{p - p_{r,k-1}}{Δz_k^f}
      + g \, \frac{ρ(p) + ρ_{r,k-1}}{2},
\qquad
ρ(p) = \frac{p^{1-κ^m_k} \, (p^{st})^{κ^m_k}}{R^m_k \, \bar{θ}_k}
```

that is monotone increasing in ``p``; Newton iteration from a continuous-``Π`` guess
converges in O(few) iterations and runs inside the per-column loop of a single GPU
kernel. The first cell center is anchored by the continuous ``Π`` recurrence over the
half-step below it (face ``k=1`` is the impenetrability boundary — no discrete-balance
constraint applies there, so the anchor is free).

Why the discrete (rather than continuous) balance matters: an MPAS-style up-then-down
``Π`` integration satisfies the *continuous* hydrostatic equation but leaves an
``\mathcal{O}(Δz^2)`` truncation residual of order ``10^{-3}\,``N/m³ in the substepper's
discrete face operator. At production ``Δt`` that residual seeds an acoustic instability;
discrete balance brings it to machine precision and the rest-atmosphere test in
`test/substepper_rest_state.jl` holds at ulp.

#### Moist reference states

Passing `vapor_mass_fraction` to `ExnerReferenceState` replaces the dry constants with the
level-local moist mixture

```math
R^m_k = (1 - q^v_k)\, R^d + q^v_k\, R^v, \qquad
c^{pm}_k = (1 - q^v_k)\, c^{pd} + q^v_k\, c^{pv} .
```

The dry path (`vapor_mass_fraction === nothing`) uses a `ZeroField` for ``q^v`` and is
recovered *exactly* — same residual, same Newton trajectory, no bit-level drift.

`CompressibleDynamics` exposes this through the `reference_vapor_mass_fraction` keyword:
moist convection cases that target a state with ``\bar{q}^v(z) > 0`` must pass both
`reference_potential_temperature` and `reference_vapor_mass_fraction`, otherwise the
reference state is dry and the moist resting atmosphere is not in discrete balance —
which radiates spurious acoustic / gravity waves on startup.

#### 1D and 3D reference backgrounds

A constant or 1-argument ``\bar{θ}(z)`` builds a single column broadcast to all ``(i,j)``;
a multi-argument ``\bar{θ}(x, y, z)`` (e.g. the latitude-dependent profile of the
DCMIP-2016 baroclinic wave) triggers a per-column integration via the same kernel,
indexed over ``(i, j)``. Both paths support `vapor_mass_fraction`; the 3D path accepts
``\bar{q}^v(x, y, z)`` and allocates a `CenterField`, while the 1D path uses the column
field. Either way, every column individually satisfies the discrete balance above to
machine precision.

#### Pressure-balanced density for initial conditions

A reference state in discrete balance is necessary but not sufficient — an initial
``θ`` perturbation that leaves ``ρ = ρ_r`` unchanged shifts ``ρθ`` and therefore the
diagnosed initial pressure, putting the perturbed state *out* of balance even though
the background is balanced. The
[`pressure_balanced_density`](@ref Breeze.Thermodynamics.pressure_balanced_density)
helper preserves ``ρθ`` under a ``θ`` perturbation:

```math
ρ(x,y,z) \;=\; ρ_r(z)\, \frac{\bar{θ}(z)}{θ(x,y,z)} .
```

Initializing ``ρ`` from this helper, instead of ``ρ = ρ_r`` directly, keeps the resting
discrete balance under perturbations and suppresses the acoustic / gravity-wave noise
that an unbalanced startup would otherwise radiate.

### Time discretization of the substep loop

Within each substep of size ``Δτ``, the perturbation update has two phases.

**Forward step — horizontal momenta.**

```math
\begin{aligned}
(ρu)'_{τ+Δτ} &= (ρu)'_τ + Δτ \! \left[ G^s_{ρu} - ∂_x p^L - ∂_x \left(C^L (ρθ)'_τ\right) \right] , \\
(ρv)'_{τ+Δτ} &= (ρv)'_τ + Δτ \! \left[ G^s_{ρv} - ∂_y p^L - ∂_y \left(C^L (ρθ)'_τ\right) \right] .
\end{aligned}
```

Both the frozen ``∇p^L`` term and the perturbation pressure gradient ``∇(C^L (ρθ)')``
are applied on every substep, including the first. The frozen term appears here because
the slow tendency mode excludes pressure gradients. The perturbation pressure gradient is
needed on the first substep because each stage's perturbations are initialized with the
rewind term ``U^n - U^L``, which is nonzero in stages 2 and 3.

**Vertical implicit solve — column tridiag in the acoustic vertical momentum.** The
vertical-momentum, density, and ``ρθ`` perturbations are coupled through the vertical pressure gradient, the vertical
divergence in the mass and ``ρθ`` equations, and the buoyancy term. To remove the
``Δτ < Δz / c_s`` constraint that an explicit treatment would impose on vertically refined
grids, the vertical block is treated implicitly. Using the off-centering parameter
``ω`` (default `0.65`), the vertical update is split into explicit weight ``1 - ω`` and
implicit weight ``ω``:

```math
\begin{aligned}
(ρw)'_{τ+Δτ} &= (ρw)'_τ + Δτ \, G^s_{ρw} - g\, Δτ \! \left[ (1-ω) ρ'_τ + ω\, ρ'_{τ+Δτ}\right] \\
&\quad - Δτ \! \left[ (1-ω) ∂_z \left(C^L (ρθ)'_τ\right) + ω\, ∂_z \left(C^L (ρθ)'_{τ+Δτ}\right) \right] .
\end{aligned}
```

For height-coordinate dynamics the tridiagonal unknown is ``(ρw)'``. For
terrain-following dynamics the same column solve advances the contravariant
vertical momentum perturbation ``(ρ\tilde{w})'`` and recovers Cartesian ``ρw``
after the acoustic update.

The horizontal divergence in the mass and ``ρθ`` equations is taken from the just-updated
horizontal momenta ``(ρu)'_{τ+Δτ}, (ρv)'_{τ+Δτ}`` (forward–backward coupling). Substituting
the discrete updates of ``ρ'`` and ``(ρθ)'`` into the vertical-momentum equation yields a
tridiagonal Schur system at z-faces, with diagonals proportional to
``ω^2 Δτ^2`` and the local ``C^L`` and ``g`` coefficients. Importantly, the
pressure perturbation is ``p' = C^L (ρθ)'`` at cell centers, so the discrete pressure
gradient is the gradient of this product, not ``C^L`` interpolated to a face times
``∂(ρθ)'``. After the tridiag is solved the perturbations of ``ρ'`` and ``(ρθ)'`` are
recovered by back-substitution.

The off-centering parameter ``ω = 1/2`` is classical centered Crank–Nicolson — neutrally
stable for the linearized inviscid system but susceptible to amplification of distributed
floating-point noise through the non-normal substep operator (see
[Stability analysis](@ref stability-analysis)).
A fully implicit backward Euler scheme is obtained with ``ω = 1`` and offers the most dissipation.
The default ``ω = 0.65`` adds modest dissipation; the dimensionless parameter ``ε = 2ω - 1 = 0.3`` quantifies the deviation from centered.

### Lateral boundary conditions

Each substep zeros normal momentum perturbations on bounded lateral faces, including prescribed-flow
faces. Prescribed momentum is carried by the stage-entry state, with BCs reapplied after stage recovery.
This deliberately replaces west/south open-face updates, matching east/north.

At active `NormalFlowBoundaryCondition` sides, the outermost ``ρ'`` and ``(ρθ)'`` cells relax
toward prescribed scalar values each substep, controlled by `open_boundary_relaxation`.
With moisture, the loop's ``(ρθ)'`` also holds the moisture's part of the pressure, which the end
of the stage takes off every cell. The target of the relaxation holds the same content, evaluated
after each substep, so that the boundary cell relaxes toward the prescribed ``ρθ`` itself.

### Recovery

After ``N_τ`` substeps, the full prognostic state is recovered by addition:

```math
ρ = ρ^L + ρ' , \qquad ρθ = (ρθ)^L + (ρθ)' , \qquad ρ\boldsymbol{u} = (ρ\boldsymbol{u})^L + (ρ\boldsymbol{u})' .
```

There is no Exner-to-``ρθ`` conversion and no convex blend, because the perturbation system
already advances the same prognostic variables as the outer scheme. The slow tendencies
``G^s`` are applied through the substep loop, so the stage update of the outer scheme (for
WS-RK3, ``U^{(k)} = U^n + β_k Δt R(U^{(k-1)})``) falls out of the same loop.

## [Klemp divergence damping](@id klemp-damping)

[Klemp, Skamarock, and Ha (2018)](@cite KlempSkamarockHa2018) prescribe a per-substep
divergence-damping correction that targets acoustic divergence modes while leaving
discrete rest states and balanced flow essentially unchanged, building on
[Skamarock and Klemp (1992)](@cite SkamarockKlemp1992) and the linear stability analysis of
[Baldauf (2010)](@cite Baldauf2010). Breeze applies the horizontal part by default as a
practical acoustic filter for production runs; it is not intended as an explanation for every
resolved high-wavenumber feature in baroclinic-wave diagnostics.

The discrete divergence proxy is the per-substep change in ``(ρθ)'``, normalized by the
stage-entry ``θ^L`` cache used by the acoustic transport equation:

```math
D_τ \equiv \frac{(ρθ)'_τ - (ρθ)'_{τ-Δτ}}{θ^L} \;≈\; -\, Δτ \, ∇·(ρ\boldsymbol{u})' .
```

After the implicit Schur solve, the horizontal momentum perturbation components pick up the
explicit correction

```math
\begin{aligned}
Δ(ρu)' &= - γ_x \, ∂_x D_τ , \\
Δ(ρv)' &= - γ_y \, ∂_y D_τ .
\end{aligned}
```

This horizontal divergence damping is applied by default. Breeze can also fold the vertical component into the column tridiag by setting
`damp_vertical = true` on [`ThermalDivergenceDamping`](@ref
Breeze.CompressibleEquations.ThermalDivergenceDamping). The default leaves this explicit
vertical divergence-damping term off; vertical acoustic damping comes from the off-centered
implicit solve. This distinction matters when comparing the equations below to the code:
there is no default post-substep ``(ρw)'`` correction kernel.

### Horizontal scaling

The implemented default uses local per-direction horizontal diffusivities

```math
γ_x = α \, \frac{Δx^2}{Δτ}, \qquad γ_y = α \, \frac{Δy^2}{Δτ},
```

where ``α`` is the dimensionless Klemp/MPAS divergence-damping coefficient. On a uniform
square grid this is the finite-difference analogue of the MPAS small-step coefficient
`coef_divdamp = 2 * smdiv * config_len_disp / dts`. On anisotropic or latitude-longitude
grids the local spacings keep the nondimensional explicit damping strength approximately
uniform across the mesh. Passing a `length_scale = ℓ` keyword overrides the automatic
local scale with a fixed ``γ = α ℓ^2 / Δτ`` in both horizontal directions.
The combined 2-D explicit-time stability bound for the horizontal correction is

```math
8α ≤ 2 \;⟹\; α ≤ 0.25 ,
```

so the empirical safe range is ``α ∈ [0.05, 0.20]``. The default ``α = 0.1`` sits well below
the bound and is the verified pairing for the default ``ω = 0.65``.

If `damp_vertical = true`, the vertical part is represented implicitly as a Laplacian on
the same vertical-momentum perturbation, ``(ρw)'`` in height coordinates or
``(ρ\tilde{w})'`` in terrain-following coordinates, inside the tridiagonal solve,
with CN-split factors proportional to ``ω α Δz_{\min}^2`` and
``(1-ω) α Δz_{\min}^2`` on the implicit and explicit sides.

## [Stability analysis](@id stability-analysis)

The split-explicit scheme has two sources of acoustic-mode amplification that can interact.
Off-centering and divergence damping are the available controls.

### 1 — Substep-operator non-normality

Define the substep operator ``\mathcal{U}: U'_τ ↦ U'_{τ+Δτ}`` that advances the perturbation
through one substep at fixed slow tendency. For a stratified ``\bar{θ}(z)`` reference, the
column tridiag has *anti-symmetric* buoyancy off-diagonals (gravity-wave physics — these
*cannot* be symmetrized without breaking the physics) and *asymmetric* PGF off-diagonals
(stratified ``Π^0_z``). The eigenvalues of ``\mathcal{U}`` lie on the unit circle, so

```math
ρ(\mathcal{U}) = 1 ,
```

i.e. the spectral radius is exactly unity. But the operator is **non-normal**:
``\mathcal{U}\mathcal{U}^* ≠ \mathcal{U}^*\mathcal{U}``. The norm gap means perturbations
can transiently project onto amplified subspaces even when every individual eigenmode is
neutrally stable. The stage-rewind formulation preserves the exact discrete rest state in
`test/substepper_rest_state.jl`; off-centering and divergence damping reduce amplification
of noisy divergent acoustic components in production runs.

### 2 — Outer/inner coupling

[Knoth and Wensch (2014)](@cite KnothWensch2014) analyze the coupled stability of an
outer Runge–Kutta scheme with an inner forward-backward substep and show that the
WS-RK3 + substepper combination is **conditionally unstable** for centered Crank–Nicolson
*regardless of how the substep operator itself is constructed*. The mechanism is that any
acoustic perturbation generated inside the substep loop is re-injected on the next outer
stage through the slow-tendency evaluation; for centered CN this re-injection has no
dissipative channel, so the coupled amplification factor exceeds unity for a non-empty
range of acoustic CFL.

This means damping is not only a patch for one implementation error; it is a standard
control for the WS-RK3 + substepper coupling. The same practical conclusion follows from
the analysis in
[Skamarock and Klemp (1992)](@cite SkamarockKlemp1992),
[Baldauf (2010)](@cite Baldauf2010), and
[Klemp, Skamarock, and Ha (2018)](@cite KlempSkamarockHa2018), which all prescribe
divergence damping as a robust acoustic filter for practical integrations.

### 3 — Damping as a filter

The Klemp damping acts as a wavenumber-controlled filter that targets the divergent
acoustic component while leaving balanced (non-divergent) modes essentially untouched. The
divergence proxy ``D_τ ≈ -Δτ ∇·(ρ\boldsymbol{u})'`` vanishes for a discrete rest state and
for purely solenoidal flow. Divergent acoustic perturbations pick up dissipation; resolved
balanced modes with nonzero divergence should be assessed with convergence and benchmark
diagnostics rather than attributed to the filter alone.

## Stability constraints and practical guidance

Two CFL-like constraints govern the choice of ``Δt`` and the substep count ``N``:

1. **Acoustic substep CFL** (horizontal):

   ```math
   Δτ ≤ \frac{\min(Δx, Δy)}{c_s + |\boldsymbol{u}|} .
   ```

   The speed of sound ``c_s = \sqrt{\gamma^d R^d T_r}``, where the reference temperature is chosen to be ``T_r = 300\,``K.

   The vertical implicit solve removes the vertical acoustic CFL constraint entirely.

2. **Advective CFL for the outer step**:

   ```math
   Δt ≤ \frac{\min(Δx, Δy, Δz)}{|\boldsymbol{u}|} .
   ```

   The split-explicit treatment decouples the fastest acoustic propagation from the outer
   integrator, so the advective CFL is the first outer-step constraint to check. It is not
   the only practical constraint, however: moist cases with strong initial acoustic
   adjustment can still require a smaller outer-step cap than the advective CFL alone
   would choose. In reduced RICO validation with one-moment microphysics, uncapped adaptive
   stepping became unstable when the outer step grew to roughly ``30\,``s, while
   ``max_Δt = 20\,``s completed a 6-hour compact run.

For LES cases translated from anelastic dynamics, the advective CFL is therefore a
performance knob rather than a complete stability criterion. Same-resolution BOMEX and
RICO pilot runs with compressible substepping completed 6 simulated hours at
``\mathrm{CFL} = 1.4``, but this did not guarantee a faster end-to-end run: the
split-explicit acoustic loop can dominate the cost. In the same RICO harness the anelastic
run failed at ``\mathrm{CFL} = 1.4`` and completed at ``\mathrm{CFL} = 0.7``. Benchmark
both the accepted ``Δt`` and the acoustic substep count ``N`` when comparing formulations.

The default `substeps = nothing` adaptively chooses the substep count of each stage from the
horizontal acoustic CFL of its interval ``β_k Δt``:

```math
N_τ \approx
\left\lceil \frac{β_k Δt \, c^{ac}}{ν \, Δx_\min} \right\rceil ,
```

with ``c^{ac} = \sqrt{γ^d R^d T_r}`` evaluated at a nominal reference temperature ``T_r = 300\,``K and
``ν = `` `acoustic_cfl` (default ``0.5``, the ERF/WRF target — equivalent to the
conventional safety factor of ``2``). Lower ``ν`` produces more substeps and a shorter
``Δτ``; raise it (closer to the linear stability bound of ``1``) only after verifying that
the resulting acoustic noise level remains acceptable. The setting is ignored when
`substeps` is given an explicit integer ``N``, which pins the substep counts
(``\lceil β_k N \rceil`` per stage by default) for reproducibility.

## Defaults and verification

The default split-explicit configuration is

```julia
SplitExplicitTimeDiscretization(
    forward_weight = 0.65,
    damping = ThermalDivergenceDamping(coefficient = 0.1),
    substep_distribution = ProportionalSubsteps(),
)
```

The pairing ``ω = 0.65, α = 0.1`` is verified by:

| Test                                     | Result                                          |
|------------------------------------------|-------------------------------------------------|
| `test/substepper_rest_state.jl`          | Rest atmosphere at machine ``ε`` over 200 outer steps × ``Δt = 20\,``s |
| DCMIP-2016 dry baroclinic wave           | Stable for 12 simulated h × ``Δt = 225\,``s on ``360 × 160 × 64`` lat-lon grid |
| DCMIP-2016 moist baroclinic wave         | Stable for 1 simulated h × ``Δt = 20\,``s on ``360 × 160 × 64`` lat-lon grid with one-moment microphysics |

The exact discrete rest atmosphere is also covered with
`NoDivergenceDamping()` and ``ω = 0.55`` in `test/substepper_rest_state.jl`; the
stage-rewind formulation keeps that state bounded at ``Δt = 20\,``s. This should not be
interpreted as a recommendation to remove damping in production: noisy baroclinic-wave and
LES cases still use the default horizontal Klemp damping to control grid-scale divergent
acoustic modes.

## Comparison with anelastic dynamics

| Property             | [`AnelasticDynamics`](@ref Breeze.AnelasticEquations.AnelasticDynamics) | [`CompressibleDynamics`](@ref) |
|----------------------|-------------------|----------------------|
| Acoustic waves       | Filtered          | Resolved             |
| Density              | Reference ``ρ_r(z)`` only | Prognostic ``ρ(x,y,z,t)`` |
| Pressure             | Solved from Poisson equation | Computed from equation of state |
| Time step            | Limited by advective CFL | Advective CFL (split-explicit) or full acoustic CFL (explicit) |
| Typical applications | LES, mesoscale    | Global flows, baroclinic waves, acoustic studies, validation |
