#####
##### What a time step reads from the clock
#####
##### The kernels of the tendencies and of the halos take the clock by value, as the time, the last time
##### step, the iteration and the stage at the moment they are launched. A sequence of launches that
##### is recorded once and repeated every time step (a graph of the device) repeats the clock of the
##### recording. For a time step of fixed length the stage and the last time step are the same at
##### every repetition; the time and the iteration are not. A forcing or a boundary condition that
##### reads them would be evaluated at the time of the recording for ever, and a `FieldTimeSeries`
##### is advanced on the host from the time. `clock_dependent_inputs` finds the inputs of a model
##### that may do so; a model without any gives the same result with the clock of the recording.
#####

using Oceananigans.BoundaryConditions: MultiRegionCommunication
using Oceananigans.Fields: AbstractField

# A boundary condition reads the clock through its condition: a number, an array or a field does
# not; a function of the coordinates and time does, and so may anything that is not known
condition_reads_clock(condition) = true
condition_reads_clock(::Union{Nothing, Number, AbstractArray, AbstractField}) = false

reads_clock(bc::BoundaryCondition) = condition_reads_clock(bc.condition)
reads_clock(::BoundaryCondition{<:MultiRegionCommunication}) = false

clock_reading_sides(boundary_conditions) = Symbol[]

function clock_reading_sides(boundary_conditions::FieldBoundaryConditions)
    sides = (:west, :east, :south, :north, :bottom, :top, :immersed)
    return [side for side in sides if reads_clock(getproperty(boundary_conditions, side))]
end

# The boundary conditions of every region of a field, or none for what has no boundary conditions
field_boundary_conditions(field) = hasproperty(field, :boundary_conditions) ? every_region(field.boundary_conditions) : ()
every_region(boundary_conditions) = (boundary_conditions,)
every_region(boundary_conditions::MultiRegionObject) = boundary_conditions.regional_objects

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the names of the inputs of `model` that may read the time or the iteration of its clock
during a time step: `"forcing of ρθ"` for a forcing for which [`reads_clock`](@ref) holds,
`"west boundary condition of u"` for a boundary condition whose condition is neither a number, an
array nor a field, and `"field time series"` if a forcing or a field holds a `FieldTimeSeries`.
Empty for a model whose time step gives the same result whatever the time and the iteration its
kernels are handed.

The check errs on the side of naming an input: anything that is not known to ignore the clock is
named.
"""
function clock_dependent_inputs(model::AtmosphereModel)
    inputs = String[]

    for name in keys(model.forcing)
        reads_clock(model.forcing[name]) && push!(inputs, "forcing of $name")
    end

    model_fields = fields(model)
    for name in keys(model_fields)
        for boundary_conditions in field_boundary_conditions(model_fields[name])
            for side in clock_reading_sides(boundary_conditions)
                input = "$side boundary condition of $name"
                input ∈ inputs || push!(inputs, input)
            end
        end
    end

    isempty(extract_field_time_series((model_fields, model.forcing))) || push!(inputs, "field time series")

    return inputs
end
