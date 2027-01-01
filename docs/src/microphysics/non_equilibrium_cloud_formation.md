# [Non-equilibrium cloud formation](@id section:non-equilibrium-cloud-formation)

With [`NonEquilibriumCloudFormation`](@ref) cloud liquid and cloud ice are prognostic, and vapor
relaxes toward saturation over liquid and over ice rather than being adjusted to it at once
(see [Morrison and Grabowski (2008)](@cite Morrison2008novel), Appendix A). With the vapor excess
over liquid ``δqᵛ⁺ˡ = qᵛ - qᵛ⁺ˡ`` and over ice ``δqᵛ⁺ⁱ = qᵛ - qᵛ⁺ⁱ``, the rates of condensation
and deposition are

```math
Sˡ = \frac{δqᵛ⁺ˡ}{ξˡˡ τˡ} , \qquad Sⁱ = \frac{δqᵛ⁺ⁱ}{ξⁱⁱ τⁱ} ,
```

where ``τˡ`` and ``τⁱ`` are the relaxation time scales and ``ξᵃᵇ = 1 + \mathrm{d}qᵛ⁺ᵃ / \mathrm{d}qᵇ``
is the response of the excess over surface ``a`` to forming condensate of phase ``b`` from vapor:
the vapor that is removed, and the rise of the saturation specific humidity with the latent
heating, at the variables that the thermodynamic state conserves. Negative rates are evaporation
and sublimation, which remove a condensate ``q`` no faster than ``q / (ξ τ)``.

Parcel models and other gridless callers of `microphysical_tendency` use these rates as they are.

## Relaxation over a stage of the time stepper

A time stepper applies a rate over the interval ``Δt`` of a stage. Applied as it is, the
relaxation passes saturation where ``Δt > τ`` and is unstable where ``Δt > 2τ``, and sooner where
liquid and ice both act: they draw on one vapor and heat one air,

```math
∂_t δqᵛ⁺ˡ = Aˡ - ξˡˡ Sˡ - ξˡⁱ Sⁱ , \qquad ∂_t δqᵛ⁺ⁱ = Aⁱ - ξⁱˡ Sˡ - ξⁱⁱ Sⁱ ,
```

so that the excess decays at close to the sum of the two rates, ``1/τˡ + 1/τⁱ``. Here ``A`` is the
external forcing of each excess, for which the schemes take hydrostatic adiabatic cooling and
expansion at the local vertical velocity.

On the grid the one-moment schemes of CloudMicrophysics therefore advance the relaxation by
backward Euler over the coming stage, liquid and ice together: the rates are those of the excess
that the stage ends with, ``ξᵃᵃ τᵃ Sᵃ = δqᵛ⁺ᵃ + Δt \, ∂_t δqᵛ⁺ᵃ``, which is a linear system for the
two rates,

```math
\begin{aligned}
ξˡˡ (τˡ + Δt) Sˡ + Δt \, ξˡⁱ Sⁱ &= δqᵛ⁺ˡ + Δt \, Aˡ , \\
Δt \, ξⁱˡ Sˡ + ξⁱⁱ (τⁱ + Δt) Sⁱ &= δqᵛ⁺ⁱ + Δt \, Aⁱ .
\end{aligned}
```

- At ``Δt = 0`` the rates are the explicit ones above.
- With one phase, ``S = (δqᵛ⁺ + Δt A) / (ξ (τ + Δt))``: the stage ends with the fraction
  ``τ / (τ + Δt)`` of the excess that it would end with without phase change, on the same side of
  saturation for any ``Δt``, and in steady forcing the excess settles at ``A τ`` for any ``Δt``.
- With both phases, where ice draws the vapor below saturation over liquid within the stage, the
  liquid evaporates in that stage (the Wegener–Bergeron–Findeisen transfer).
- Evaporation and sublimation are limited to the backward-Euler decay of the condensate that the
  stage has, ``S ≥ -\tilde{q} / (ξ τ + Δt)``, where ``\tilde{q}`` is what the state the stage starts
  from and every other tendency leave of it. A rate that meets its limit is held there and the
  other phase is relaxed alone. These rates are not also weighted by the Patankar fraction of the
  cloud they draw on; the other sinks of that cloud are budgeted against what they leave.
- The excess is that of the state the stage starts from: where a stage starts from the state at
  the start of the time step, the vapor and cloud ice that separate it from the current state are
  returned to the excess of the current state with their latent heat.
- The two excesses decay together only where ``ξˡⁱ ξⁱˡ ≤ ξˡˡ ξⁱⁱ``. The linearized responses exceed
  this by up to 0.44 % (from 200 to 270 K and 200 to 1000 hPa; not above about 265 K), so
  ``ξˡⁱ`` is limited to ``ξˡˡ ξⁱⁱ / ξⁱˡ`` in the liquid equation: the effect on the excess over
  liquid of the ice that forms is counted up to 0.44 % short there, which is of second order in ``Δt`` and
  absent at ``Δt = 0``.
- The ice time scale can differ between growth and sublimation. It is that of the sign the ice
  rate takes, which is the sign of the excess over ice that the stage would end with if liquid
  relaxed alone; the rate vanishes where that sign changes.
- Before the first time step, when the stage interval is not known, the rates are the explicit ones.

The rates are linear in the response ``ξ``, so the vapor that a long stage leaves can differ from
saturation by the curvature of the saturation specific humidity over the temperature change of
the stage.

Only the exchange of vapor with cloud liquid and cloud ice is implicit. Autoconversion, accretion
and the other conversions to and between rain and snow, and the evaporation of rain and sublimation
of snow, keep their explicit rates, evaluated with the cloud that the stage starts with: over a
stage much longer than ``τ`` they convert less of the cloud that forms during the stage than a
sequence of short stages would. Transport and mixing within the stage, other than the adiabatic
forcing ``A``, also reach the relaxation only at the next stage.
