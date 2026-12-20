#####
##### Time steps that the device repeats from a recording
#####
##### A time step of `GravityWaveMultirateInfinitesimalStep` gives the device a few hundred kernels, and
##### on a small grid the host spends more time launching them than the device spends running them.
##### `time_step_stages!` gives the device the same kernels with the same arguments at every time step
##### of a given length and substep counts, and reads nothing back. So the sequence can be recorded
##### once, as a graph of the device, and repeated with one launch per time step, the host doing only
##### what `prepare_time_step!` and `complete_time_step!` do and ticking the clock.
#####
##### What a recording freezes, and why that is right or what refuses it:
#####
##### - the time step, the last time step of the clock, the substep counts, the callbacks and whether the
#####   final tendencies are built: they are the key of a recording, and another combination is another one;
##### - the addresses of the fields: they belong to the model and do not move;
##### - the stage of the clock, which every stage of every time step ticks through in the same way;
##### - the time and the iteration of the clock, which are those of the recording for ever: a model with
#####   an input that may read them is refused (`Breeze.AtmosphereModels.clock_dependent_inputs`);
##### - what the host decides inside a time step from a schedule or from the device (radiation, a field
#####   time series, the checks of dry dynamics and of the vertical diffusion, a callback that is not known
#####   to do the same at every time step): such a model is refused (`capture_obstacles`).
#####
##### A recording is made by running the host side of `time_step_stages!` while the device records
##### instead of working, which forbids three things in between: compiling a kernel, waiting for the
##### device or copying from it, and allocating on the device (the allocation would belong to the
##### recording). So a key first takes an eager turn, which compiles its kernels and counts the
##### allocations of the device, and is recorded at its next turn only if there were none. A recording
##### that fails leaves the device untouched: the host state is restored and the turn is taken eagerly.
##### Every refusal and every failure is printed, once, and kept (`captured_time_step_summary`).
#####
##### The recording itself belongs to a device backend: `BreezeCUDAExt` for CUDA.jl.
#####

using Oceananigans.Utils: IterationInterval
using Breeze.AtmosphereModels: clock_dependent_inputs
using Breeze.HydrostaticEquations: surface_precipitation_iteration, column_physics_in_time_step

#####
##### What a device backend provides
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return whether a backend that records the work of the device is loaded for the architecture `arch`.
"""
supports_device_graphs(arch) = false

"""
    capture_device_work(f, arch)

Call `f()` while the device of `arch` records the work it is given instead of doing it, and return
the recording, which `launch_device_work!` gives back to the device as one launch. `f` may
not wait for the device, copy from it, allocate on it or compile a kernel. Throws if the work
cannot be recorded; nothing of it has then reached the device.
"""
function capture_device_work end

"""
    launch_device_work!(work)

Give the device the recorded `work` (see `capture_device_work`), without waiting for it.
"""
function launch_device_work! end

# The number of allocations of device memory made so far on `arch`, for backends that count them
device_allocation_count(arch) = 0

# A description of a recording for a log line
describe_device_work(work) = summary(work)

#####
##### What cannot be recorded
#####

# A callback that gives the device the same work at every time step, and whose host side a
# repetition need not run: the conservation fixer of a Yin-Yang grid, called at every iteration
recordable_callback(callback) =
    callback.func isa HydrostaticEquations.HydrostaticConservationFixer &&
    callback.schedule isa IterationInterval &&
    callback.schedule.interval == 1 && callback.schedule.offset == 0

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the reasons for which the time steps of `model` with `callbacks` cannot be recorded for the
device to repeat, as strings; empty if nothing is known against it.

With `allow_stale_clock = true` an input that may read the time or the iteration of the clock is
accepted (see `Breeze.AtmosphereModels.clock_dependent_inputs`): it then reads those of the
recording at every repetition. With `allow_callbacks = true` any callback is accepted: its host
side runs at the recording only.
"""
function capture_obstacles(model::GravityWaveMultirateModel, callbacks=[];
                           allow_stale_clock = false,
                           allow_callbacks = false)
    obstacles = String[]
    arch = architecture(model.grid)
    dynamics = model.dynamics

    supports_device_graphs(arch) ||
        push!(obstacles, "no backend that records the work of the device is loaded for $(summary(arch)) " *
                         "(CUDA.jl with BreezeCUDAExt)")

    isnothing(model.radiation) ||
        push!(obstacles, "the radiation of the model is updated on a schedule that the host evaluates inside the time step")

    isnothing(dynamics.moisture) &&
        push!(obstacles, "dry HydrostaticDynamics checks its state on the host in every update_state!")

    isnothing(dynamics.vertical_diffusion) ||
        push!(obstacles, "the vertical diffusion of the dynamics checks its diffusivities on the host in every time step")

    isnothing(model.closure) ||
        push!(obstacles, "the closure of the model is not known to give the device the same work at every time step " *
                         "without reading it on the host")

    for input in clock_dependent_inputs(model)
        if input == "field time series"
            push!(obstacles, "a field time series is advanced on the host from the time of the clock")
        elseif !allow_stale_clock
            push!(obstacles, "the $input may read the time or the iteration of the clock, which a recording does " *
                             "not advance (allow_stale_clock=true records it all the same)")
        end
    end

    for callback in callbacks
        (allow_callbacks || recordable_callback(callback)) ||
            push!(obstacles, "the callback $(summary(callback.func)) is not known to do the same at every time step " *
                             "on the device alone (allow_callbacks=true records it all the same)")
    end

    return obstacles
end

#####
##### Reports
#####

const capture_trace_keys = ("Breeze", "Oceananigans", "CUDA", "KernelAbstractions", "NumericalEarth")

one_line(text, limit=600) = first(replace(text, '\n' => " | "), limit)

# Print every exception of the stack being handled and where it came from, and return the first as
# one line. Called inside a `catch`: a recording that fails throws the error of the end of the
# recording on top of the error of the call that broke it.
function report_capture_failure(io, what)
    stack = Base.current_exceptions()
    reason = "unknown"

    for (n, entry) in enumerate(stack)
        message = one_line(sprint(showerror, entry.exception))
        n == 1 && (reason = message)
        println(io, "GRAPH_CAPTURE_FAIL ", what, " exception ", n, "/", length(stack), ": ", message)

        frames = try
            stacktrace(entry.backtrace)
        catch
            []
        end

        shown = 0
        for frame in frames
            file = string(frame.file)
            any(key -> occursin(key, file), capture_trace_keys) || continue
            println(io, "GRAPH_CAPTURE_TRACE ", what, " [", n, "] ", frame.func, " at ", file, ":", frame.line)
            shown += 1
            shown ≥ 25 && break
        end
    end

    flush(io)

    return reason
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return what `capture_time_step!` has done for `model` so far: the numbers of recorded time steps and
substep loops, of recordings made, of repetitions and of eager time steps, the reasons for which the
model is not recorded (`obstacles`) and those for which a recording failed (`failures`).
"""
function captured_time_step_summary(model::GravityWaveMultirateModel)
    captured = model.timestepper.captured
    return (time_steps = length(captured.time_steps),
            substep_loops = length(captured.substep_loops),
            captures = captured.captures,
            replays = captured.replays,
            eager_steps = captured.eager_steps,
            obstacles = copy(captured.obstacles),
            failures = collect(values(captured.failures)))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Forget every recording of `model`, and what was found against recording it: after a change of its
callbacks, of its forcings or of anything else that changes the work of a time step without
changing the time step or the substep counts. The next `capture_time_step!` starts again from eager
time steps.
"""
function reset_captured_time_steps!(model::GravityWaveMultirateModel)
    captured = model.timestepper.captured
    forget_captured_time_steps!(captured)
    captured.eager_steps = 0
    return nothing
end

function forget_captured_time_steps!(captured::CapturedTimeSteps)
    empty!(captured.time_steps)
    empty!(captured.substep_loops)
    empty!(captured.probed)
    empty!(captured.failures)
    captured.obstacles = String[]
    empty!(captured.obstacle_sets)
    captured.inputs_fingerprint = UInt(0)
    return nothing
end

# The most keys (recordings, probed and failed keys, sets of obstacles) kept for a model. Callbacks
# built anew at every call are new keys at every call: past this many everything is forgotten, so that
# what is kept stays bounded, and the recording starts again from eager turns.
const maximum_captured_keys = 64

function limit_captured_keys!(captured::CapturedTimeSteps, io)
    keys_kept = length(captured.time_steps) + length(captured.substep_loops) + length(captured.probed) +
                length(captured.failures) + length(captured.obstacle_sets)

    if keys_kept > maximum_captured_keys
        println(io, "GRAPH_CAPTURE_RESET more than ", maximum_captured_keys, " keys kept (callbacks built anew at ",
                    "every call?): every recording is forgotten")
        flush(io)
        forget_captured_time_steps!(captured)
    end

    return nothing
end

# What the recordings know of the forcings and of the boundary conditions of the model, which they freeze
inputs_fingerprint(model) =
    objectid((model.forcing, Tuple(field.boundary_conditions for field in values(Oceananigans.prognostic_fields(model)))))

#####
##### The host state that the stages of a time step change
#####

function host_step_state(model)
    clock = model.clock
    precipitation = surface_precipitation_iteration(model)
    return (time = clock.time,
            last_Δt = clock.last_Δt,
            last_stage_Δt = clock.last_stage_Δt,
            iteration = clock.iteration,
            stage = clock.stage,
            precipitation_iteration = isnothing(precipitation) ? nothing : precipitation[])
end

function restore_host_step_state!(model, state)
    clock = model.clock
    clock.time = state.time
    clock.last_Δt = state.last_Δt
    clock.last_stage_Δt = state.last_stage_Δt
    clock.iteration = state.iteration
    clock.stage = state.stage

    precipitation = surface_precipitation_iteration(model)
    isnothing(precipitation) || (precipitation[] = state.precipitation_iteration)

    return nothing
end

# What the stages do on the host, without their work: for a time step that the device repeats
function repeat_host_step!(model, recording::RecordedTimeStep, Δt)
    tick_time_step_clock!(model.clock, model.timestepper.tableau, Δt)

    if recording.marks_surface_precipitation
        precipitation = surface_precipitation_iteration(model)
        isnothing(precipitation) || (precipitation[] = model.clock.iteration)
    end

    return nothing
end

#####
##### The substep loop of a stage
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Record the gravity-wave substep loop of `model` for `Nτ` substeps of `Δτ`
(`Breeze.HydrostaticEquations.gravity_wave_substep_loop!`) and return the recording, which
`launch_device_work!` gives the device: the substeps are not taken by this call. The loop
must have been taken once before with the same model, so that its kernels are compiled. Throws if
it cannot be recorded.
"""
function capture_gravity_wave_substep_loop(model::GravityWaveMultirateModel, Nτ, Δτ)
    substepper = model.timestepper.substepper
    arch = architecture(model.grid)
    return capture_device_work(() -> gravity_wave_substep_loop!(substepper, model, Nτ, Δτ), arch)
end

# Take the substep loop of a stage from its recording, which is made at the second turn of a pair
# (Nτ, Δτ): the first is eager, to compile the kernels and count the allocations of the device
function captured_substep_loop!(captured::CapturedTimeSteps, substepper, model, Nτ, Δτ, io)
    key = (:substeps, Nτ, Δτ)
    recording = get(captured.substep_loops, key, nothing)

    if !isnothing(recording)
        launch_device_work!(recording.work)
        captured.replays += 1
        return nothing
    end

    if haskey(captured.failures, key)
        gravity_wave_substep_loop!(substepper, model, Nτ, Δτ)
        return nothing
    end

    arch = architecture(model.grid)

    if key ∉ captured.probed
        allocations = device_allocation_count(arch)
        gravity_wave_substep_loop!(substepper, model, Nτ, Δτ)
        allocations = device_allocation_count(arch) - allocations

        if allocations == 0
            push!(captured.probed, key)
        else
            captured.failures[key] = "the substep loop with Nτ = $Nτ allocates on the device ($allocations allocations)"
            println(io, "GRAPH_CAPTURE_FAIL substep loop Nτ=", Nτ, " Δτ=", Δτ, ": ", captured.failures[key], ", not recorded")
        end

        return nothing
    end

    work = try
        capture_gravity_wave_substep_loop(model, Nτ, Δτ)
    catch
        captured.failures[key] = report_capture_failure(io, "substep loop Nτ=$Nτ Δτ=$Δτ")
        nothing
    end

    if isnothing(work)
        # Nothing reached the device, and the loop changes nothing on the host
        gravity_wave_substep_loop!(substepper, model, Nτ, Δτ)
    else
        captured.substep_loops[key] = RecordedSubstepLoop(work)
        captured.captures += 1
        println(io, "GRAPH_CAPTURE substep loop Nτ=", Nτ, " Δτ=", Δτ, " recorded: ", describe_device_work(work))
        launch_device_work!(work)
    end

    return nothing
end

#####
##### The time step
#####

# What the work of the stages of a time step depends on, besides the model: see the head of this file.
# The radiation is never updated in a recorded time step (a model with radiation is refused).
function time_step_key(model, Δt, substep_counts, callbacks, compute_final_tendencies)
    updates_radiation = false
    return (:time_step, Δt, model.clock.last_Δt, model.clock.stage, substep_counts, updates_radiation,
            compute_final_tendencies, column_physics_in_time_step(model), Tuple(objectid(callback) for callback in callbacks))
end

function eager_stages_and_completion!(model, Δt, substep_counts, callbacks, compute_final_tendencies)
    time_step_stages!(model, Δt, substep_counts, callbacks; compute_final_tendencies)
    complete_time_step!(model)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Step forward `model` one time step `Δt`, as `time_step!` does, from a recording of the work of the
device when there is one, and make the recording when there can be one. Opt-in: nothing else calls
it. Returns how the time step was taken:

- `:eager`: by `time_step!`, during the first `warmup_steps` calls, for a model that cannot be
  recorded (see `capture_obstacles`) and after a recording failed;
- `:probe`: eagerly, the first time a combination of time step, last time step, substep counts,
  callbacks and `compute_final_tendencies` is met, to compile its kernels and to count the
  allocations of the device, which a recording may not hold;
- `:captured`: the stages were recorded, and the recording given to the device once;
- `:replay`: the recording was given to the device, and the host ticked the clock;
- `:substep_loops`: with `scope = :substeps`, eagerly but for the substep loop of every stage,
  which is recorded and repeated on its own (one recording per substep count and substep).

Between the device work of two time steps the host does what `time_step!` does: it reads the wave
speed when the substep counts are due (`Breeze.HydrostaticEquations.substep_refresh_interval!`:
with the default interval of 1 the host waits for the device once per time step, which a larger
interval avoids) and checks the state at its interval
(`Breeze.HydrostaticEquations.state_validation_interval!`).

The device is given the same kernels with the same arguments as by `time_step!`, but for the time
and the iteration of the clock (see `allow_stale_clock`), so the results are meant to be those of
`time_step!`.

Every refusal and every failure is printed to `io` on a line that starts with `GRAPH_CAPTURE`, once,
and kept: see `captured_time_step_summary`. After a change of the forcings or of the boundary
conditions, call `reset_captured_time_steps!`: a time step that would repeat a recording made with
other forcings or boundary conditions (other objects) throws an `ArgumentError`. At most
`maximum_captured_keys` keys are kept; past them every recording is forgotten.

Keyword arguments
=================

- `callbacks`: as for `time_step!`.
- `compute_final_tendencies`: whether the `update_state!` that ends the time step builds the
  tendencies, as `time_step!` does (default); `false` for a driver that calls `update_state!`
  itself before the next time step.
- `scope`: `:time_step` (default) to record the stages of the whole time step, `:substeps` to record
  the substep loops only.
- `warmup_steps`: the number of eager time steps before anything is probed or recorded. Default: 2.
- `allow_stale_clock`, `allow_callbacks`: see `capture_obstacles`. Default: `false`.
- `io`: where the lines are printed. Default: `stdout`.
"""
function capture_time_step!(model::GravityWaveMultirateModel, Δt;
                            callbacks = [],
                            compute_final_tendencies = true,
                            scope = :time_step,
                            warmup_steps = 2,
                            allow_stale_clock = false,
                            allow_callbacks = false,
                            io = stdout)

    scope ∈ (:time_step, :substeps) ||
        throw(ArgumentError("scope must be :time_step or :substeps, got :$scope."))

    captured = model.timestepper.captured

    limit_captured_keys!(captured, io)

    # The obstacles of every combination of callbacks and permissions, found and printed at its first call
    obstacle_key = (UInt[objectid(callback) for callback in callbacks], allow_stale_clock, allow_callbacks)
    obstacles = get(captured.obstacle_sets, obstacle_key, nothing)

    if isnothing(obstacles)
        obstacles = capture_obstacles(model, callbacks; allow_stale_clock, allow_callbacks)
        captured.obstacle_sets[obstacle_key] = obstacles
        for obstacle in obstacles
            println(io, "GRAPH_CAPTURE_REFUSED ", obstacle)
        end
        isempty(obstacles) || println(io, "GRAPH_CAPTURE_REFUSED the time steps are taken eagerly")
        flush(io)
    end

    captured.obstacles = obstacles

    if !isempty(captured.obstacles) || captured.eager_steps < warmup_steps || model.clock.iteration == 0
        gravity_wave_multirate_time_step!(model, Δt, callbacks, compute_final_tendencies)
        captured.eager_steps += 1
        return :eager
    end

    fingerprint = inputs_fingerprint(model)

    if !isempty(captured.time_steps) && fingerprint != captured.inputs_fingerprint
        throw(ArgumentError("the forcings or the boundary conditions of the model changed since its time steps " *
                            "were recorded, and a recording would repeat the old ones: call " *
                            "reset_captured_time_steps!(model) after changing them."))
    end

    substep_counts = prepare_time_step!(model, Δt, callbacks)

    if scope === :substeps
        substep_loop!(substepper, model, Nτ, Δτ) = captured_substep_loop!(captured, substepper, model, Nτ, Δτ, io)
        time_step_stages!(model, Δt, substep_counts, callbacks; compute_final_tendencies, substep_loop!)
        complete_time_step!(model)
        return :substep_loops
    end

    key = time_step_key(model, Δt, substep_counts, callbacks, compute_final_tendencies)
    recording = get(captured.time_steps, key, nothing)

    if !isnothing(recording)
        launch_device_work!(recording.work)
        repeat_host_step!(model, recording, Δt)
        complete_time_step!(model)
        captured.replays += 1
        return :replay
    end

    if haskey(captured.failures, key)
        eager_stages_and_completion!(model, Δt, substep_counts, callbacks, compute_final_tendencies)
        captured.eager_steps += 1
        return :eager
    end

    arch = architecture(model.grid)

    if key ∉ captured.probed
        allocations = device_allocation_count(arch)
        eager_stages_and_completion!(model, Δt, substep_counts, callbacks, compute_final_tendencies)
        allocations = device_allocation_count(arch) - allocations
        captured.eager_steps += 1

        if allocations == 0
            push!(captured.probed, key)
        else
            captured.failures[key] = "the time step allocates on the device ($allocations allocations in the probed time step)"
            println(io, "GRAPH_CAPTURE_FAIL time step Δt=", Δt, " substeps=", substep_counts, ": ", captured.failures[key], ", not recorded")
            flush(io)
        end

        return :probe
    end

    # Record: the host side of the stages runs, the device records. On a failure nothing has reached
    # the device, so the host state is put back and the stages are taken eagerly.
    state = host_step_state(model)
    allocations = device_allocation_count(arch)

    work = try
        capture_device_work(arch) do
            time_step_stages!(model, Δt, substep_counts, callbacks; compute_final_tendencies)
        end
    catch
        captured.failures[key] = report_capture_failure(io, "time step Δt=$Δt substeps=$substep_counts")
        nothing
    end

    allocations = device_allocation_count(arch) - allocations

    if !isnothing(work) && allocations > 0
        # The allocations belong to the recording, and a repetition would use their addresses again
        captured.failures[key] = "the recording of the time step holds $allocations allocations of the device"
        println(io, "GRAPH_CAPTURE_FAIL time step Δt=", Δt, " substeps=", substep_counts, ": ", captured.failures[key], ", discarded")
        flush(io)
        work = nothing
    end

    if isnothing(work)
        restore_host_step_state!(model, state)
        eager_stages_and_completion!(model, Δt, substep_counts, callbacks, compute_final_tendencies)
        captured.eager_steps += 1
        return :eager
    end

    precipitation = surface_precipitation_iteration(model)
    marks_surface_precipitation = !isnothing(precipitation) && precipitation[] != state.precipitation_iteration
    captured.time_steps[key] = RecordedTimeStep(work, marks_surface_precipitation)
    captured.inputs_fingerprint = fingerprint
    captured.captures += 1
    println(io, "GRAPH_CAPTURE time step Δt=", Δt, " substeps=", substep_counts, " recorded: ", describe_device_work(work))
    flush(io)

    # The recording did not run: the device takes this time step from it
    launch_device_work!(work)
    complete_time_step!(model)

    return :captured
end
