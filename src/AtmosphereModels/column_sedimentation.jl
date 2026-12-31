#####
##### Sedimentation of condensate content, a column at a time
#####
#
# A cell's tendency (`sedimentation_content_tendency`) takes the mass fluxes through its two faces and the
# content of three cells. Neighboring cells share both, so a loop up the column forms each of them once.

function launch_sedimentation!(arch, grid, args...)
    workspec, kernel! = sedimentation_kernel(child_architecture(arch))
    launch!(arch, grid, workspec, kernel!, args...)
    return nothing
end

sedimentation_kernel(arch) = :xy, _sediment_columns!
sedimentation_kernel(::ReactantState) = :xyz, _sediment_cells! # a traced kernel takes no data-dependent branch

@kernel function _sediment_cells!(φ, grid, Δt, condensates, wᵗ, mass_fluxes, ρ, content_args)
    i, j, k = @index(Global, NTuple)
    @inbounds φ[i, j, k] += Δt * sedimentation_content_tendency(i, j, k, grid, condensates, wᵗ, mass_fluxes, ρ, content_args...)
end

@kernel function _sediment_columns!(φ, grid, Δt, condensates, wᵗ, mass_fluxes, ρ, content_args)
    i, j = @index(Global, NTuple)
    ρᵈ = continuity_density(content_args[2])
    c⁰ = c⁺ = condensate_content(i, j, 1, grid, content_args...)
    F⁻ = falling_mass_fluxes(i, j, 1, grid, condensates, wᵗ, mass_fluxes, ρ)
    carried = false # whether c⁰ and c⁺ are the contents of cells k - 1 and k

    for k in 1:grid.Nz
        F⁺ = falling_mass_fluxes(i, j, k+1, grid, condensates, wᵗ, mass_fluxes, ρ)
        moves_content = any_mass_flux(F⁻) | any_mass_flux(F⁺) # otherwise the tendency is zero

        if moves_content
            c⁻ = carried ? c⁰ : condensate_content(i, j, max(k-1, 1), grid, content_args...)
            c⁰ = carried ? c⁺ : condensate_content(i, j, k, grid, content_args...)
            c⁺ = k == grid.Nz ? c⁰ : condensate_content(i, j, k+1, grid, content_args...)
            @inbounds φ[i, j, k] += Δt * content_tendency(i, j, k, grid, condensates, wᵗ, F⁻, F⁺, ρ, ρᵈ, c⁻, c⁰, c⁺)
        end

        carried = moves_content
        F⁻ = F⁺
    end
end

# Condensate that does not fall is transported at `wᵗ + 0`: its two fluxes deliver the same content, and cancel.
@inline falling_condensate(i, j, k, condensate) = @inbounds condensate.velocity[i, j, k] != 0

@inline falling_mass_fluxes(i, j, k, grid, condensates, wᵗ, mass_fluxes, ρ) =
    map(condensates) do condensate
        falling_condensate(i, j, k, condensate) ? mass_fluxes(i, j, k, grid, condensate, wᵗ, ρ) : (zero(grid), zero(grid))
    end

@inline any_mass_flux(fluxes) = any(F -> (F[1] != 0) | (F[2] != 0), fluxes)
