#####
##### How the kernels that treat several tracers alike are launched
#####

"""
$(TYPEDEF)

Launch one kernel for each prognostic scalar wherever a time stepper or a tendency applies the same
operation to several of them (the stage of a tracer, its conversion between units, its forcing):
the launches are small and each is compiled for one scalar. The default on a CPU.
"""
struct SeparateTracerKernels end

"""
$(TYPEDEF)

Launch one kernel over a tuple of the prognostic scalars wherever a time stepper or a tendency
applies the same operation to several of them, and likewise for the stage arithmetic of the
variables a stage advances together. Every scalar is computed by the same operations as with
[`SeparateTracerKernels`](@ref), in one launch, which is what a step that is bound by the number
of kernel launches (a GPU at low resolution) needs. Dynamics that have no fused kernels launch
them separately whatever the choice.
"""
struct FusedTracerKernels end

const TendencyKernels = Union{SeparateTracerKernels, FusedTracerKernels}

Base.summary(::SeparateTracerKernels) = "SeparateTracerKernels()"
Base.summary(::FusedTracerKernels) = "FusedTracerKernels()"

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the `tendency_kernels` of an `AtmosphereModel` with `dynamics` on the architecture `arch`
when none is given: [`SeparateTracerKernels`](@ref), unless the dynamics extends this for an
architecture on which its step is bound by the number of launches.
"""
default_tendency_kernels(arch, dynamics) = SeparateTracerKernels()

validate_tendency_kernels(kernels::TendencyKernels) = kernels

validate_tendency_kernels(kernels) =
    throw(ArgumentError("tendency_kernels must be SeparateTracerKernels() or FusedTracerKernels(), got $kernels."))
