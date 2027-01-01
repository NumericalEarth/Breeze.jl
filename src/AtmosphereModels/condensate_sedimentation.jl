#####
##### Sedimentation of condensate content
#####

function launch_sedimentation!(arch, grid, workgroup, args...)
    launch_with_workgroup!(workgroup, arch, grid, :xyz, sedimentation_kernel(child_architecture(arch)), args...)
    return nothing
end

sedimentation_kernel(arch) = _sediment_falling_cells!
sedimentation_kernel(::ReactantState) = _sediment_cells! # a traced kernel takes no data-dependent branch

@kernel function _sediment_cells!(φ, grid, Δt, condensates, wᵗ, mass_fluxes::M, ρ, content_args) where M
    i, j, k = @index(Global, NTuple)
    @inbounds φ[i, j, k] += Δt * sedimentation_content_tendency(i, j, k, grid, condensates, wᵗ, mass_fluxes, ρ, content_args...)
end

# The contents are the expensive part, and most cells have no condensate falling through their faces
@kernel function _sediment_falling_cells!(φ, grid, Δt, condensates, wᵗ, mass_fluxes::M, ρ, content_args) where M
    i, j, k = @index(Global, NTuple)
    F⁻ = falling_mass_fluxes(i, j, k,   grid, condensates, wᵗ, mass_fluxes, ρ)
    F⁺ = falling_mass_fluxes(i, j, k+1, grid, condensates, wᵗ, mass_fluxes, ρ)
    if any_mass_flux(F⁻) | any_mass_flux(F⁺)
        @inbounds φ[i, j, k] += Δt * content_tendency(i, j, k, grid, condensates, wᵗ, F⁻, F⁺, ρ, content_args...)
    end
end

# Condensate that does not fall is transported at `wᵗ + 0`: its two fluxes deliver the same content, and cancel.
@inline falling_condensate(i, j, k, condensate) = @inbounds condensate.velocity[i, j, k] != 0

@inline falling_mass_fluxes(i, j, k, grid, condensates, wᵗ, mass_fluxes::M, ρ) where M =
    map(condensates) do condensate
        falling_condensate(i, j, k, condensate) ? mass_fluxes(i, j, k, grid, condensate, wᵗ, ρ) : (zero(grid), zero(grid))
    end

@inline any_mass_flux(fluxes) = any(F -> (F[1] != 0) | (F[2] != 0), fluxes)
