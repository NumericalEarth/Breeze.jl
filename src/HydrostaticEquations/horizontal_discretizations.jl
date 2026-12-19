#####
##### The horizontal discretizations of HydrostaticDynamics
#####
##### `HydrostaticDynamics(; discretization)` holds one, as given; `materialize_dynamics` replaces it
##### with what the dynamics computes with (`materialize_discretization`). A discretization without
##### a materialized form is its own.
#####

"""
$(TYPEDEF)

The finite-volume horizontal discretization of [`HydrostaticDynamics`](@ref): the fluxes, the
vorticity and the gradients along the coordinate surfaces are those of the cells and faces of
the grid. It is the discretization of `HydrostaticDynamics` on every grid but the grid of
`spectral_column_grid`, whose is [`SpectralTransform`](@ref).
"""
struct FiniteVolume{S}
    substeps :: S   # inner solver of the gravity-wave substeps, or nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the [`FiniteVolume`](@ref) horizontal discretization of [`HydrostaticDynamics`](@ref).

Keyword arguments
=================

- `substeps`: the integrator of the gravity-wave substeps of the time stepper
  `:GravityWaveMultirateInfinitesimalStep`,
  [`VerletSubsteps`](@ref Breeze.HydrostaticEquations.VerletSubsteps)`()` or
  [`ForwardBackwardSubsteps`](@ref Breeze.HydrostaticEquations.ForwardBackwardSubsteps)`(divergence_damping=0.1)`,
  used when its `timestepper_kwargs` give no `inner_solver`. Default: `nothing`.

```jldoctest
using Breeze
using Breeze.HydrostaticEquations: VerletSubsteps

FiniteVolume(substeps = VerletSubsteps())

# output
FiniteVolume(substeps=VerletSubsteps())
```
"""
function FiniteVolume(; substeps = nothing)
    substeps isa Union{Nothing, ForwardBackwardSubsteps, VerletSubsteps} ||
        throw(ArgumentError("substeps must be VerletSubsteps(), ForwardBackwardSubsteps() or nothing, got $substeps."))
    return FiniteVolume(substeps)
end

Base.summary(::FiniteVolume{Nothing}) = "FiniteVolume()"
Base.summary(fv::FiniteVolume) = string("FiniteVolume(substeps=", summary(fv.substeps), ")")
Base.show(io::IO, fv::FiniteVolume) = print(io, summary(fv))

# The discretization of `HydrostaticDynamics` on `grid` when none is given
default_discretization(grid) = FiniteVolume()

materialize_discretization(::Nothing, grid, dynamics) =
    materialize_discretization(default_discretization(grid), grid, dynamics)

materialize_discretization(discretization::FiniteVolume, grid, dynamics) = discretization

# The surface pressure that a user has set, on what the discretization represents of it. Nothing to
# do for finite volumes.
project_surface_pressure!(discretization, dynamics) = nothing

# The inner solver of the gravity-wave substeps that the discretization sets, or nothing
gravity_wave_inner_solver(discretization) = nothing
gravity_wave_inner_solver(discretization::FiniteVolume) = discretization.substeps
