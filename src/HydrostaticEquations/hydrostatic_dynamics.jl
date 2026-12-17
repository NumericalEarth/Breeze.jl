#####
##### HydrostaticDynamics definition
#####

struct HydrostaticDynamics{A, B, PS, GS, D, P, E, EF, G, W, HD, VD, FT, M, HC, R, HO, S}
    pressure_coefficient :: A          # A at z-faces, in Pa: p = A + B pˢ
    surface_pressure_coefficient :: B  # B at z-faces: p = A + B pˢ
    surface_pressure :: PS             # pˢ (prognostic, two-dimensional)
    surface_geopotential :: GS         # Φˢ (two-dimensional)
    density :: D                       # ρ = Δp / (g Δz), the layer mass per unit area and unit of z
    pressure :: P                      # layer pressure p = pˢᵗ Π^(1/κ)
    exner_function :: E                # layer Exner function Π: the mass-weighted mean of (p / pˢᵗ)^κ
    interface_exner_function :: EF     # Πᶠ = (p / pˢᵗ)^κ at z-faces
    geopotential :: G                  # Φ at cell centers
    vertical_mass_flux :: W            # ρw at z-faces: the mass flux through coordinate surfaces
    hyperdiffusion :: HD               # GridScaleHyperdiffusion of u, v and θ along coordinate surfaces, or nothing
    vertical_diffusion :: VD           # VerticalDiffusion of u, v and θ in the column, or nothing
    top_pressure :: FT                 # pressure of the model top, a coordinate surface
    standard_pressure :: FT            # pˢᵗ, the reference pressure of the potential temperature
    moisture :: M                      # HydrostaticMoisture: the diagnostics of the moist column, or nothing (dry air)
    height_coordinate :: HC            # HydrostaticHeightCoordinate: the grid of physical heights, or nothing
    pressure_gradient_reference :: R   # reference atmosphere subtracted from the pressure-gradient force, or nothing
    discretization :: HO               # horizontal discretization: FiniteVolume, or a spectral transform operator
    density_stamp :: S                 # stamp of the state whose density was last diagnosed, on a pressure-level grid
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `HydrostaticDynamics` representing hydrostatic dynamics on a hybrid sigma-pressure
coordinate: of dry air, or of moist air when the model has a microphysics scheme.

The grid's vertical coordinate labels coordinate surfaces rather than heights: the pressure on
the z-face `k` of a column with surface pressure `pˢ` is `p = A[k] + B[k] * pˢ`, so the lowest face
is the ground (`A = 0`, `B = 1`) and the highest is the model top, a surface of constant pressure
(`B = 0`). The surface pressure `pˢ`, the horizontal velocities `u` and `v`, and the potential
temperature density `ρθ` are prognostic, with `ρ = Δp / (g Δz)` the mass of a layer per unit area
and unit of the grid's vertical coordinate. The mass flux through the coordinate surfaces is
diagnosed from continuity and the geopotential from hydrostatic balance; `model.velocities.w` is
the velocity through the coordinate surfaces, in units of the grid's vertical coordinate per
second.

The layer Exner function is the mass-weighted layer mean of `(p / pˢᵗ)^κ` and the hydrostatic
integral is the exact one for a layer of uniform potential temperature, so that the
pressure-gradient force of a resting isentropic atmosphere vanishes over any terrain.

On a `YinYangGrid` each panel integrates its own cells, and the halos of the surface pressure,
of the scalars and of the diagnostics of the column are interpolated from the other panel, those
of the velocities as a rotated pair. Nothing matches the fluxes of the two panels where they
meet, so the integrals over the sphere of the mass and of the scalars are not conserved unless
`add_conservation_fixer!` adds the global
[`HydrostaticConservationFixer`](@ref Breeze.HydrostaticEquations.HydrostaticConservationFixer)
to a simulation.

Momentum advection is `VectorInvariant` with a kinetic energy gradient that is `EnergyConserving`,
which with second-order `Centered` advection of the potential temperature is the configuration
whose pressure-gradient work cancels the conversion of internal and potential energy; or a
`WENOVectorInvariant`; or a centered or upwind-biased scheme such as `WENO(order=5)`, with which
the momentum equations are advanced in flux form. An upwind-biased scalar advection scheme
reconstructs the potential temperature on the faces in all three directions. The upwind-biased
schemes dissipate energy rather than conserve it. The thermodynamic formulation must be
`LiquidIcePotentialTemperatureFormulation`. The time stepper is `:SSPRungeKutta3`, which
integrates the equations unsplit, or `:GravityWaveMultirateInfinitesimalStep`, which substeps
the gravity waves.

Not supported, and rejected with an `ArgumentError`:

- Turbulence closures other than a vertically implicit `TKEBasedTurbulenceClosure` without a
  subgrid distribution, of moist dynamics, which is evaluated in the heights of the columns and
  solved in the budgets of the coordinate in the stages of the time stepper
  (`HydrostaticMoistTurbulence`). Dry dissipation is part of the dynamics: see `hyperdiffusion`
  and `vertical_diffusion` below.
- Moisture in a model without microphysics: its equations are those of dry air, so the moisture
  density must remain zero and may not be forced.
- Every microphysics scheme other than the warm-phase one-moment scheme with saturation
  adjustment (see "Moisture" below), and with it: forcings and boundary fluxes of water, fluxes of
  energy through a boundary, radiation, `hyperdiffusion`, `vertical_diffusion`, a negative
  moisture correction, the conservation fixer, an Exner exponent other than `DryExponent()`, a
  saturation vapor pressure other than `ClausiusClapeyron`, and the time stepper
  `:GravityWaveMultirateInfinitesimalStep` unless it is built with
  `moist_gravity_wave_operator = true`.
- Radiation on a multi-region grid, and radiative transfer models that do not take the pressures
  of the coordinate surfaces from the dynamics.
- A Coriolis force with a horizontal component of the rotation: only `FPlane`, `BetaPlane` and
  `HydrostaticSphericalCoriolis` are accepted. The vertical velocity of this model is the
  velocity through the coordinate surfaces, which the non-traditional terms must not be given.
- Forcings of the velocities other than functions of the coordinates and time (without
  parameters or field dependencies), supplied under `u` or `v` as an acceleration or under `ρu`
  or `ρv` as a force per unit volume, and
  [`held_suarez_forcings`](@ref Breeze.Forcings.held_suarez_forcings).

A radiative transfer model heats the air through its flux divergence, which enters `ρθ` divided
by `cᵖᵈ Π`, and is given the exact pressures `A + B pˢ` of the coordinate surfaces as its level
pressures. A flux of energy through a boundary, supplied under `ρE`, enters `ρθ` divided by
`cᵖᵈ Π` likewise.

# Moisture

A model built with `microphysics = OneMomentCloudMicrophysics(cloud_formation =
SaturationAdjustment(equilibrium = WarmPhaseEquilibrium()))` and `formulation =
LiquidIcePotentialTemperatureFormulation(exner_exponent = DryExponent())` carries vapor, cloud
liquid and rain. The coordinate, continuity and every prognostic weight are those of the total
mass, dry air and water together: the prognostic surface pressure `pˢ` is the total surface
pressure, and `ρ` the total layer mass, so the equations hold as they are without dry air. Water
is carried as a mass fraction per unit total mass by the mass fluxes that carry `θ`; water that
leaves or enters the column through the ground changes `pˢ` by its weight. The pressure-gradient
force and the hydrostatic integral use the density potential temperature `θᵨ = T Rᵐ / (Rᵈ Π)` in
place of `θ`, an energy source enters `ρθ` divided by `ĉᵖ Π` with
`ĉᵖ = cᵖᵈ + qᵗ (cᵖᵛ - cᵖᵈ)` and `qᵗ` the mass fraction of all water, and the
tendency of `ρθ` includes the expansion work that the first law requires of `θ` with the dry
exponent. Cloud forms by saturation adjustment in every stage. Rain forms, evaporates and falls
once per time step after the dynamics (first-order operator splitting), with rates and a fall
speed evaluated at the density of the air in kg m⁻³ and a sedimentation that is implicit in the
physical layer depths. Falling rain carries its enthalpy from layer to layer and through the
ground, and the potential energy it releases heats the air it falls through; what leaves through
the ground is accumulated in `dynamics.moisture.ledger`.

Every layer must have a positive mass, that is a positive pressure thickness
`Δp = ΔA + ΔB pˢ`, in every column. This depends on the surface pressure, so it is checked each
time the layer mass is diagnosed: a surface pressure that leaves a layer without mass is
rejected with an `ArgumentError` when it is set, and stops a time step with a `DomainError`.

!!! warning "Known gate: vorticity and Coriolis schemes on the sphere"
    The vorticity flux `(ζ + f) ẑ × u` is that of Oceananigans' `VectorInvariant` scheme for a
    layer of uniform thickness. With the variable layer mass of this coordinate it conserves
    neither the mass-weighted kinetic energy nor the potential vorticity `(ζ + f) / ρ`: both
    need the mass fluxes and the layer mass in the vorticity flux. This is not verified to be
    harmless on the sphere, and it must be before the core is used for climate integrations.

Keyword arguments
=================

- `surface_pressure`: initial surface pressure `pˢ` in Pa: a number, a function of the horizontal
  coordinates, or an array.
- `top_pressure`: pressure of the model top in Pa, used to build the default coefficients.
- `standard_pressure`: reference pressure `pˢᵗ` of the potential temperature, in Pa.
- `surface_geopotential`: geopotential `Φˢ` of the ground in m² s⁻²: a number, a function of the
  horizontal coordinates, or an array.
- `pressure_coefficient`, `surface_pressure_coefficient`: the coefficients `A` (in Pa) and `B` on
  the z-faces, ordered from the ground to the model top. By default the coordinate is pure sigma,
  uniform in the grid's vertical coordinate: with `σ` the fraction of the vertical extent above
  a z-face, `A = (1 - σ) * top_pressure` and `B = σ`.
- `hyperdiffusion`: `nothing` (default) or a
  [`GridScaleHyperdiffusion`](@ref Breeze.HydrostaticEquations.GridScaleHyperdiffusion) of `u`,
  `v` and `θ` along the coordinate surfaces.
- `vertical_diffusion`: `nothing` (default) or a
  [`VerticalDiffusion`](@ref Breeze.HydrostaticEquations.VerticalDiffusion) of `u`, `v` and `θ` in
  the column, solved implicitly at the end of every time step.
- `physical_height_grid`: whether to carry a second grid whose vertical spacings and nodes are the
  heights of the hydrostatic column in meters, updated in every `update_state!` and returned by
  [`physical_height_grid`](@ref Breeze.HydrostaticEquations.physical_height_grid), for kernel
  functions written for a height coordinate. The dynamics does not read it. Default `false`.
- `discretization`: the horizontal discretization, [`FiniteVolume`](@ref Breeze.HydrostaticEquations.FiniteVolume)`()`
  (finite volumes on the grid) or [`SpectralTransform`](@ref Breeze.HydrostaticEquations.SpectralTransform)`()`
  (spherical harmonic transforms on the columns of a Gaussian grid). Default: `nothing`, which takes the
  discretization of the grid: `SpectralTransform()` on the grid of `spectral_column_grid` and
  `FiniteVolume()` on every other grid.
- `pressure_gradient_reference`: `nothing` (default) or a reference atmosphere such as
  [`StandardAtmosphereReference`](@ref Breeze.HydrostaticEquations.StandardAtmosphereReference)
  whose pressure-gradient force, zero in the continuous equations, is subtracted from the discrete
  force: the force then reads the departures of θ (θᵨ with water) and Φ from the reference, and its
  error over terrain scales with those departures.

```jldoctest
using Breeze

HydrostaticDynamics(top_pressure=200)

# output
HydrostaticDynamics
├── surface_pressure: 101325
├── top_pressure: 200.0
├── standard_pressure: 100000.0
└── surface_geopotential: 0
```
"""
function HydrostaticDynamics(; surface_pressure = 101325,
                               top_pressure = 0,
                               standard_pressure = 1e5,
                               surface_geopotential = 0,
                               pressure_coefficient = nothing,
                               surface_pressure_coefficient = nothing,
                               hyperdiffusion = nothing,
                               vertical_diffusion = nothing,
                               physical_height_grid :: Bool = false,
                               pressure_gradient_reference = nothing,
                               discretization = nothing)

    isnothing(pressure_coefficient) == isnothing(surface_pressure_coefficient) ||
        throw(ArgumentError("pressure_coefficient and surface_pressure_coefficient must be given together."))

    top_pressure, standard_pressure = promote(top_pressure, standard_pressure)

    return HydrostaticDynamics(pressure_coefficient, surface_pressure_coefficient,
                               surface_pressure, surface_geopotential,
                               nothing, nothing, nothing, nothing, nothing, nothing,
                               hyperdiffusion, vertical_diffusion,
                               top_pressure, standard_pressure, nothing, physical_height_grid,
                               pressure_gradient_reference, discretization, nothing)
end

Adapt.adapt_structure(to, dynamics::HydrostaticDynamics) =
    HydrostaticDynamics(adapt(to, dynamics.pressure_coefficient),
                        adapt(to, dynamics.surface_pressure_coefficient),
                        adapt(to, dynamics.surface_pressure),
                        adapt(to, dynamics.surface_geopotential),
                        adapt(to, dynamics.density),
                        adapt(to, dynamics.pressure),
                        adapt(to, dynamics.exner_function),
                        adapt(to, dynamics.interface_exner_function),
                        adapt(to, dynamics.geopotential),
                        adapt(to, dynamics.vertical_mass_flux),
                        adapt(to, dynamics.hyperdiffusion),
                        adapt(to, dynamics.vertical_diffusion),
                        dynamics.top_pressure,
                        dynamics.standard_pressure,
                        adapt(to, dynamics.moisture),
                        adapt(to, dynamics.height_coordinate),
                        adapt(to, dynamics.pressure_gradient_reference),
                        adapt(to, dynamics.discretization),
                        nothing)

@regional HydrostaticDynamics

#####
##### Hybrid coefficients
#####

# Pure sigma, uniform in the grid's vertical coordinate: σ = 1 at the ground and 0 at the top
function hybrid_coefficients(grid, ::Nothing, ::Nothing, top_pressure)
    z = on_architecture(CPU(), znodes(grid, Face()))
    z = collect(z)
    σ = (z[end] .- z) ./ (z[end] - z[1])
    A = (1 .- σ) .* top_pressure
    B = σ
    return A, B
end

hybrid_coefficients(grid, A, B, top_pressure) = collect(A), collect(B)

# A pressure-level grid holds the hybrid coefficients, the surface pressure and the density: the
# dynamics takes its coefficients and works on its arrays, so that the metrics of the grid are
# those of the state
grid_hybrid_coefficients(grid, dynamics) =
    hybrid_coefficients(grid, dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.top_pressure)

function grid_hybrid_coefficients(grid::PressureLevelGrid, dynamics)
    isnothing(dynamics.pressure_coefficient) ||
        throw(ArgumentError("HydrostaticDynamics on a PressureLevelGrid takes its hybrid coefficients from the grid: " *
                            "do not give pressure_coefficient and surface_pressure_coefficient."))
    Nz = size(grid, 3)
    z = on_architecture(CPU(), grid.z)
    return [z.pressure_coefficient[k] for k in 1:Nz+1], [z.surface_pressure_coefficient[k] for k in 1:Nz+1]
end

coordinate_surface_pressure(grid) = Field{Center, Center, Nothing}(grid)
coordinate_surface_pressure(grid::PressureLevelGrid) = Field{Center, Center, Nothing}(grid; data = grid.z.surface_pressure)

coordinate_density(grid) = CenterField(grid)
coordinate_density(grid::PressureLevelGrid) = CenterField(grid; data = grid.z.density)

# On a multi-region grid every region has its own coordinate: the fields of the dynamics are built on
# the arrays of the grid of each region, so that the metrics of every region are those of its state.
# Their halos across the seams are filled as those of any field of the grid, which fills the halos
# of the arrays of the grids with them.
grid_surface_pressure(grid) = grid.z.surface_pressure
grid_density(grid) = grid.z.density

coordinate_surface_pressure(grid::MultiRegionPressureLevelGrid) =
    Field{Center, Center, Nothing}(grid; data = construct_regionally(grid_surface_pressure, grid))

coordinate_density(grid::MultiRegionPressureLevelGrid) =
    CenterField(grid; data = construct_regionally(grid_density, grid))

function validate_hybrid_coefficients(grid, A, B, standard_pressure)
    Nz = size(grid, 3)

    (length(A) == Nz + 1 && length(B) == Nz + 1) ||
        throw(ArgumentError("The hybrid coefficients must have one value per z-face, Nz + 1 = $(Nz + 1), " *
                            "but have $(length(A)) and $(length(B))."))

    (A[1] == 0 && B[1] == 1) ||
        throw(ArgumentError("The lowest z-face must be the ground, where the pressure is the surface " *
                            "pressure: pressure_coefficient = 0 and surface_pressure_coefficient = 1."))

    B[end] == 0 ||
        throw(ArgumentError("The model top must be a surface of constant pressure: " *
                            "surface_pressure_coefficient = 0 on the highest z-face."))

    (all(A .≥ 0) && all(diff(B) .≤ 0)) ||
        throw(ArgumentError("The hybrid coefficients are ordered from the ground to the model top, so " *
                            "pressure_coefficient may not be negative and surface_pressure_coefficient may not increase."))

    all(diff(A .+ B .* standard_pressure) .< 0) ||
        throw(ArgumentError("The pressure A + B pˢ must decrease from each z-face to the next at pˢ = $standard_pressure Pa."))

    return nothing
end

broadcast_column!(column, data) = (interior(column) .= data; nothing)

# A column of z-face values, readable in kernels at any (i, j)
function z_face_column_field(grid, values)
    column = Field{Nothing, Nothing, Face}(grid)
    FT = eltype(grid)
    data = on_architecture(architecture(grid), reshape(convert(Vector{FT}, values), 1, 1, :))
    # Broadcast, not copy: on a grid with Flat horizontal directions the reduced field keeps every column
    @apply_regionally broadcast_column!(column, data)
    return column
end

#####
##### Materialization
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Materialize a stub `HydrostaticDynamics` into a full dynamics object: the hybrid coefficients
on the z-faces of `grid`, the prognostic surface pressure, and the diagnostic fields of the
hydrostatic column.
"""
function AtmosphereModels.materialize_dynamics(dynamics::HydrostaticDynamics, grid, boundary_conditions, constants)
    topology(grid, 3) === Flat &&
        throw(ArgumentError("HydrostaticDynamics requires a grid with a vertical dimension."))

    FT = eltype(grid)

    A, B = grid_hybrid_coefficients(grid, dynamics)
    standard_pressure = convert(FT, dynamics.standard_pressure)
    validate_hybrid_coefficients(grid, A, B, standard_pressure)
    top_pressure = convert(FT, A[end])

    pressure_coefficient = z_face_column_field(grid, A)
    surface_pressure_coefficient = z_face_column_field(grid, B)

    surface_pressure = coordinate_surface_pressure(grid)
    set!(surface_pressure, dynamics.surface_pressure)
    fill_halo_regions!(surface_pressure)
    store_previous_surface_pressure!(grid)

    surface_geopotential = Field{Center, Center, Nothing}(grid)
    set!(surface_geopotential, dynamics.surface_geopotential)
    fill_halo_regions!(surface_geopotential)

    density = coordinate_density(grid)
    pressure = CenterField(grid)
    exner_function = CenterField(grid)
    interface_exner_function = ZFaceField(grid)
    geopotential = CenterField(grid)
    vertical_mass_flux = ZFaceField(grid)

    return HydrostaticDynamics(pressure_coefficient, surface_pressure_coefficient,
                               surface_pressure, surface_geopotential,
                               density, pressure, exner_function, interface_exner_function,
                               geopotential, vertical_mass_flux,
                               materialize_hyperdiffusion(dynamics.hyperdiffusion, grid),
                               materialize_vertical_diffusion(dynamics.vertical_diffusion, grid),
                               top_pressure, standard_pressure, nothing,
                               materialize_height_coordinate(dynamics.height_coordinate, grid, geopotential,
                                                             surface_geopotential, constants),
                               materialize_pressure_gradient_reference(dynamics.pressure_gradient_reference, grid, constants),
                               materialize_discretization(dynamics.discretization, grid, dynamics),
                               coordinate_density_stamp(grid))
end

# The horizontal velocities are prognostic; `w` is the diagnosed velocity through the coordinate surfaces.
function AtmosphereModels.materialize_momentum_and_velocities(::HydrostaticDynamics, grid, boundary_conditions)
    u = XFaceField(grid, boundary_conditions=boundary_conditions.u)
    v = YFaceField(grid, boundary_conditions=boundary_conditions.v)
    w = ZFaceField(grid)
    return (; u, v), (; u, v, w)
end

#####
##### Dynamics interface
#####

AtmosphereModels.prognostic_momentum_field_names(::HydrostaticDynamics) = (:u, :v)
AtmosphereModels.prognostic_dynamics_field_names(::HydrostaticDynamics) = tuple(:pˢ)
AtmosphereModels.additional_dynamics_field_names(::HydrostaticDynamics) = ()
AtmosphereModels.dynamics_prognostic_fields(dynamics::HydrostaticDynamics) = (; pˢ=dynamics.surface_pressure)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the continuity density of `HydrostaticDynamics`: the mass of a layer per unit area and
unit of the grid's vertical coordinate, ``ρ = Δp / (g Δz)``, diagnosed from the surface pressure.
"""
AtmosphereModels.continuity_density(dynamics::HydrostaticDynamics) = dynamics.density

# The air is dry and the layer mass is diagnosed, not prognostic: an energy flux through a boundary
# enters ρθ undiluted, as 𝒬 / (cᵖᵈ Π).
AtmosphereModels.energy_flux_density(::HydrostaticDynamics) = AtmosphereModels.DryAirDensity()

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the layer pressure of `HydrostaticDynamics`, in Pa: the pressure ``pˢᵗ Π^{1/κ}`` at which
the Exner function equals the mass-weighted layer mean ``Π``, so that ``T = θ Π``.
"""
AtmosphereModels.dynamics_pressure(dynamics::HydrostaticDynamics) = dynamics.pressure

AtmosphereModels.pressure_anomaly(::HydrostaticDynamics) = ZeroField()
AtmosphereModels.total_pressure(dynamics::HydrostaticDynamics) = dynamics.pressure
AtmosphereModels.surface_pressure(dynamics::HydrostaticDynamics) = dynamics.surface_pressure
AtmosphereModels.standard_pressure(dynamics::HydrostaticDynamics) = dynamics.standard_pressure
AtmosphereModels.dynamics_pressure_solver(::HydrostaticDynamics, grid) = nothing

# The layer mass is not the density of the local state, which is the equation of state at the
# layer pressure: ρ = p / (Rᵐ T).
@inline AtmosphereModels.thermodynamic_state_density(i, j, k, dynamics::HydrostaticDynamics, T, q, constants) =
    fixed_pressure_state_density(i, j, k, dynamics, T, q, constants)

# The horizontal velocities are prognostic and carry boundary conditions; `w` is diagnosed.
function AtmosphereModels.validate_velocity_boundary_conditions(dynamics::HydrostaticDynamics, boundary_conditions)
    :w ∈ keys(boundary_conditions) &&
        throw(ArgumentError("Boundary conditions for w are not supported for $(summary(dynamics)), " *
                            "whose vertical velocity is diagnosed from continuity."))
    return nothing
end

#####
##### Restart state of a pressure-level grid
#####

# The density of a pressure-level grid converts its prognostic densities to specific values and is
# re-diagnosed from them (`rediagnose_layer_density!`): it is history, and a restart carries it.
# On other grids the layer mass follows from the surface pressure and nothing is carried.
# The stamp of the state whose density was diagnosed is carried with it: a restored state is
# rediagnosed exactly when the state that was saved would have been (`rediagnose_layer_density!`).
coordinate_restart_state(dynamics) = coordinate_restart_state(dynamics.density.grid, dynamics)
coordinate_restart_state(grid, dynamics) = nothing
coordinate_restart_state(::PressureLevelGrid, dynamics) = (density = Oceananigans.prognostic_state(dynamics.density),
                                                           density_stamp = saved_stamp(dynamics.density_stamp))

function restore_coordinate_state!(dynamics, from)
    ρ = dynamics.density
    Oceananigans.restore_prognostic_state!(ρ, from.density)
    fill_halo_regions!(ρ)
    restore_stamp!(dynamics.density_stamp, from.density_stamp)
    return nothing
end

AtmosphereModels.dynamics_restart_state(dynamics::HydrostaticDynamics) = coordinate_restart_state(dynamics)

function AtmosphereModels.restore_dynamics_restart_state!(dynamics::HydrostaticDynamics, from)
    restore_coordinate_state!(dynamics, from)
    return dynamics
end

AtmosphereModels.restore_dynamics_restart_state!(dynamics::HydrostaticDynamics, ::Nothing) = dynamics

AtmosphereModels.validate_timestepper(::Val{:SSPRungeKutta3}, ::HydrostaticDynamics) = nothing

AtmosphereModels.validate_timestepper(::Val{:GravityWaveMultirateInfinitesimalStep}, ::HydrostaticDynamics) = nothing
AtmosphereModels.timestepper_uses_dynamics(::Val{:GravityWaveMultirateInfinitesimalStep}) = true

AtmosphereModels.validate_timestepper(::Val{name}, ::HydrostaticDynamics) where name =
    throw(ArgumentError("HydrostaticDynamics is integrated by :SSPRungeKutta3 or " *
                        ":GravityWaveMultirateInfinitesimalStep, got :$name."))

#####
##### Show methods
#####

Base.summary(dynamics::HydrostaticDynamics) =
    string("HydrostaticDynamics(top_pressure=", prettysummary(dynamics.top_pressure),
           ", pˢᵗ=", prettysummary(dynamics.standard_pressure), ")")

function Base.show(io::IO, dynamics::HydrostaticDynamics)
    print(io, "HydrostaticDynamics\n")
    print(io, "├── surface_pressure: ", prettysummary(dynamics.surface_pressure), '\n')
    print(io, "├── top_pressure: ", prettysummary(dynamics.top_pressure), '\n')
    print(io, "├── standard_pressure: ", prettysummary(dynamics.standard_pressure), '\n')
    print(io, "└── surface_geopotential: ", prettysummary(dynamics.surface_geopotential))
end
