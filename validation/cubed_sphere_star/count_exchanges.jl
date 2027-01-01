# Applications of S, and of the face-pair halo exchanges around it, in one outer step of the new scheme
include(joinpath(@__DIR__, "moist_tests.jl"))
using Oceananigans.MultiRegion: MultiRegion
const counts = Dict{String, Int}()
note(key) = (counts[key] = get(counts, key, 0) + 1)
@eval Breeze.AtmosphereModels begin
    function star_flux!(f::StarMassFluxes, out, u, v)
        grid = out.u.grid
        if isnothing(f.terrain)
            Main.note("S")
            apply_star!(out.u, out.v, u, v)
        else
            Main.note("S"); Main.note("exchange in star_flux! (weighted input)")
            scratch = f.terrain.scratch
            @apply_regionally weigh_faces!(scratch.u, scratch.v, grid, u, v)
            fill_halo_regions!((scratch.u, scratch.v))
            apply_star!(out.u, out.v, scratch.u, scratch.v)
            @apply_regionally unweigh_faces!(out.u, out.v, grid)
        end
        Main.note("exchange in star_flux! (output)")
        fill_halo_regions!((out.u, out.v))
        return nothing
    end
    update_perturbation_fluxes!(f::StarMassFluxes, perturbation) =
        isnothing(f.terrain) ? (Main.note("S"); apply_star!(f.perturbation.u, f.perturbation.v, perturbation.u, perturbation.v)) :
                               (Main.note("S in substeps"); star_flux!(f, f.perturbation, perturbation.u, perturbation.v))
end
case = case_definition("jet")
N = 12
for place in ("none", "vertex")
    topography = place == "none" ? nothing : mountain(mountain_center(place, N), 2000.0)
    model = build_model("new", case, N; topography, microphysics = one_moment(Float64))
    initialize_moist!(model, case, "jet", "new")
    time_step!(model, 600.0)
    empty!(counts)
    time_step!(model, 600.0)
    substepper = model.timestepper.substepper
    substeps = sum(Breeze.CompressibleEquations.stage_substep_count_and_size(substepper.substep_distribution, β, 600.0,
        substepper.minimum_horizontal_spacing, model.thermodynamic_constants, substepper.acoustic_cfl, substepper.substeps)[1] for β in model.timestepper.tableau.d)
    println("COUNT ", place, " stages ", length(model.timestepper.tableau.d), " substeps ", substeps, " ", sort!(collect(counts)))
end
