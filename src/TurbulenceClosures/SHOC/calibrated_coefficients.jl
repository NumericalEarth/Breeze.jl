#####
##### Calibrated SHOC coefficients (not the default)
#####

# The member it04/m157 of the phase-4 EKI calibration `eki-shocp-cp1-ph4-3157120a-bounds4b` (arm shocp-cp1: every real
# coefficient of `closure_parameters(SimplifiedHigherOrderClosure())` trained except ℂᴾ, held at 1), calibrated on Breeze
# 3157120a against the CfSite/Shen LES library, the canonical cloud windows and D5 in single anelastic columns at Δt = 300 s,
# Float64, with P3 condensation from SHOC's PDF and homogeneous radiation. Held-out score 711.2 (defaults: 6724).
# ℂᴰ₂ = ρᴰ ℂᴰ₁ with ρᴰ = 1.5284960607958198. ℂᵝ₁ and ℂᵍ₂ sit at their lower bounds.
const CALIBRATED_SHOC_COEFFICIENTS = (ℂᴾ = 1.0,
    ℂˡ₁ = 0.3454061867472107, ℂˡ₂ = 2.074782874249963, ℂˡ₃ = 0.0002022637499517812, ℂˡ₄ = 4.19930648387386,
    ℂˡ₅ = 14.106490120143555, ℂᵘ = 0.037892341260370166, ℂᶜ = 0.6533116594016521,
    ℂᵝ₁ = 1.0283621462482891e-05, ℂᵝ₂ = 0.04176282419404665, ℂᵝ₃ = 5.427372450857003, ℂᵝ₄ = 0.08968260227397229,
    ℂᴰ₁ = 0.16446049978012134, ℂᴰ₂ = 0.25137722607042723, ℂᴰ₃ = 0.17064976532413723, ℂᴰ₄ = 0.4815312362399081,
    ℂᴰ₅ = 0.42108194850730524, ℂᵛ₁ = 4.250423130653287, ℂᵛ₂ = 0.2248812943015454, ℂᵛ₃ = 0.46994611585835355,
    ℂʷ₁ = 0.21422071743354512, ℂʷ₂ = 6.013870901452791, ℂʷ₃ = 0.1846808254279524, ℂʷ₄ = 2.9933451969514175,
    ℂʷ₅ = 0.26552592804017583, ℂʷ₆ = 2.376601468103446, ℂʷ₇ = 4.130533300570999, ℂʷ₈ = 1.6141898275491124,
    ℂʷ₉ = 1.8004809559809694, ℂʷ₁₀ = 4.66341023682719, ℂʷ₁₁ = 0.3522707652865296,
    ℂᵍ₁ = 0.05552201324617629, ℂᵍ₂ = 0.24543181377537954, ℂᵍ₃ = 0.0786775903698194, ℂᵍ₄ = 0.3532533431630859,
    ℂᵐ = 0.7457721225602224)

"""
    calibrated_simplified_higher_order_closure(FT = Oceananigans.defaults.FloatType; kw...)

Return a [`SimplifiedHigherOrderClosure`](@ref) with the coefficients of the EKI calibration member it04/m157
(`CALIBRATED_SHOC_COEFFICIENTS`) in place of E3SM's published ones. Keywords override either.
Calibrated in single columns at Δt = 300 s in Float64; not validated on other grids or time steps.
"""
calibrated_simplified_higher_order_closure(FT::DataType = Oceananigans.defaults.FloatType; kw...) =
    SimplifiedHigherOrderClosure(FT; CALIBRATED_SHOC_COEFFICIENTS..., kw...)
