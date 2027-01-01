include(joinpath(dirname(@__DIR__), "setup.jl"))

#####
##### A compiled step with a TKE closure, falling rain and bounds-preserving advection against the step on the
##### CPU. There the scalars are advected with fluxes stored once per face, the limiter is computed only where it
##### is needed, and cells where nothing falls or where the closure's explicit fluxes vanish are skipped. On
##### `ReactantState` the kernels take none of these branches, and the results must agree.
#####

using Breeze
using CloudMicrophysics
using CUDA
using Oceananigans
using Oceananigans.Architectures: CPU, ReactantState
using Reactant
using Test

using Breeze.Microphysics: NonEquilibriumCloudFormation

BreezeCloudMicrophysicsExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
using .BreezeCloudMicrophysicsExt: OneMomentCloudMicrophysics

if get(ENV, "GITHUB_ACTIONS", "false") == "true"
    Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = true
end

Reactant.set_default_backend(default_arch isa GPU ? "gpu" : "cpu")

const compile_options = Reactant.CompileOptions(; raise=true, unroll_threshold=2)

# Rain fills part of the column, so that some cells have falling condensate and others have none
set_rainy_state!(model) = set!(model; ρ=model.dynamics.reference_state.density, v=1,
                               u=(x, y, z) -> 5 * z / 1e3,
                               θ=(x, y, z) -> 300 + z / 1e3 + 0.1 * sin(2π * x / 1e3),
                               qᵛ=(x, y, z) -> 0.008 + 0.001 * cos(2π * x / 1e3),
                               ρqʳ=(x, y, z) -> 1e-3 * (300 < z < 700) * (1 + sin(2π * x / 1e3)),
                               ρe=0.1)

function rainy_model(arch)
    grid = RectilinearGrid(arch; size=(8, 8, 8), halo=(5, 5, 5), x=(0, 1e3), y=(0, 1e3), z=(0, 1e3),
                           topology=(Periodic, Periodic, Bounded))
    dynamics = CompressibleDynamics(SplitExplicitTimeDiscretization(; substeps=6);
                                    reference_potential_temperature=300)
    microphysics = OneMomentCloudMicrophysics(; cloud_formation=NonEquilibriumCloudFormation(nothing, nothing))
    bounded = WENO(order=5, bounds=(0, 1))
    model = AtmosphereModel(grid; dynamics, microphysics,
                            closure=TKEBasedTurbulenceClosure(skip_interior_divergence=true),
                            momentum_advection=WENO(order=5),
                            scalar_advection=(; ρθ=WENO(order=5), ρqᵛ=bounded, ρqᶜˡ=bounded, ρqʳ=bounded,
                                              ρe=WENO(order=5, bounds=(0.0, Inf))),
                            timestepper=:MultirateInfinitesimalStep)
    arch isa ReactantState ? Reactant.@jit(set_rainy_state!(model)) : set_rainy_state!(model)
    return model
end

@testset "Steps with a TKE closure and falling rain match the CPU steps" begin
    Δt = 0.5
    cpu_model = rainy_model(CPU())
    reactant_model = rainy_model(ReactantState())
    @test cpu_model.closure.skip_interior_divergence === Val(true)
    @test reactant_model.closure.skip_interior_divergence === Val(false)

    initial_rain = Array(interior(cpu_model.microphysical_fields.ρqʳ))
    @test any(>(0), initial_rain) && any(iszero, initial_rain)

    compiled_step! = Reactant.@compile compile_options=compile_options time_step!(reactant_model, Δt)
    for _ in 1:3
        time_step!(cpu_model, Δt)
        compiled_step!(reactant_model, Δt)
    end

    @test !isapprox(Array(interior(cpu_model.microphysical_fields.ρqʳ)), initial_rain; rtol=1e-3)

    Ψᶜ = Oceananigans.prognostic_fields(cpu_model)
    Ψʳ = Oceananigans.prognostic_fields(reactant_model)
    for name in keys(Ψᶜ)
        a, b = Array(interior(Ψᶜ[name])), Array(interior(Ψʳ[name]))
        @test isapprox(a, b; rtol=1e-7, atol=1e-12)
    end
end
