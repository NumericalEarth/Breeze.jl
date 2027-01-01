#####
##### Stepping the velocity through the acoustic loop
#####
##### With a momentum advection scheme for which `AtmosphereModels.steps_velocity` holds, the stepped horizontal and
##### vertical variables are u, v, w, while `model.momentum` carries ρ̄ u of the current state and the tendencies
##### carry ρ̄ ∂t u (ρ̄ is the dry density at the velocity point). The loop linearizes about the stage-entry density
##### ρᴸ, so m′ = ρ̄ᴸ u′ obeys the momentum-perturbation equation it already integrates, and only its two ends change:
#####
#####   - it starts from m′ = ρ̄ᴸ (uⁿ - uᴸ): the start state is read as `VelocityStartMomentum`, ρ̄ᴸ uⁿ;
#####   - it ends at u⁺ = uᴸ + m′ / ρ̄ᴸ, so the momentum recovered is ρ̄⁺ (ρuᴸ + m′) / ρ̄ᴸ
#####     (`rescale_momentum_increments!`, run before the recovery overwrites the density).
#####

# ρ̄ᴸ uⁿ at the faces normal to `direction`, formed where it is read from the momentum and density of the start state
struct VelocityStartMomentum{T, D, G, M, R, S} <: AbstractArray{T, 3}
    direction :: D
    grid :: G
    ρuⁿ :: M
    ρⁿ :: R
    ρᴸ :: S
end

VelocityStartMomentum(direction, grid, ρuⁿ, ρⁿ, ρᴸ) =
    VelocityStartMomentum{eltype(grid), typeof(direction), typeof(grid), typeof(ρuⁿ), typeof(ρⁿ), typeof(ρᴸ)}(direction, grid, ρuⁿ, ρⁿ, ρᴸ)

Adapt.adapt_structure(to, m::VelocityStartMomentum) =
    VelocityStartMomentum(m.direction, adapt(to, m.grid), adapt(to, m.ρuⁿ), adapt(to, m.ρⁿ), adapt(to, m.ρᴸ))

Base.size(m::VelocityStartMomentum) = size(m.ρuⁿ)

@inline face_density(i, j, k, grid, ::Val{:x}, ρ) = ℑxᶠᵃᵃ(i, j, k, grid, ρ)
@inline face_density(i, j, k, grid, ::Val{:y}, ρ) = ℑyᵃᶠᵃ(i, j, k, grid, ρ)
@inline face_density(i, j, k, grid, ::Val{:z}, ρ) = ℑzᵃᵃᶠ(i, j, k, grid, ρ)

# ρuⁿ + ρuⁿ (ρ̄ᴸ - ρ̄ⁿ) / ρ̄ⁿ, so that it is ρuⁿ exactly where the density has not changed
Base.@propagate_inbounds function Base.getindex(m::VelocityStartMomentum, i::Int, j::Int, k::Int)
    ρ̄ⁿ = face_density(i, j, k, m.grid, m.direction, m.ρⁿ)
    ρ̄ᴸ = face_density(i, j, k, m.grid, m.direction, m.ρᴸ)
    ρu = m.ρuⁿ[i, j, k]
    return ρu + ρu * (ρ̄ᴸ - ρ̄ⁿ) / ρ̄ⁿ
end

@regional VelocityStartMomentum

# The start state as the loop reads it
velocity_start_state(model, U⁰) = velocity_start_state(Val(AtmosphereModels.steps_velocity(model.advection.momentum)), model, U⁰)
velocity_start_state(::Val{false}, model, U⁰) = U⁰

function velocity_start_state(::Val{true}, model, U⁰)
    grid = model.grid
    ρᴸ = model.dynamics.dry_density
    ρu = VelocityStartMomentum(Val(:x), grid, U⁰.ρu, U⁰.ρᵈ, ρᴸ)
    ρv = VelocityStartMomentum(Val(:y), grid, U⁰.ρv, U⁰.ρᵈ, ρᴸ)
    ρw = VelocityStartMomentum(Val(:z), grid, U⁰.ρw, U⁰.ρᵈ, ρᴸ)
    return merge(U⁰, (; ρu, ρv, ρw))
end

# m′ ← ρ̄⁺ (ρuᴸ + m′) / ρ̄ᴸ - ρuᴸ, with ρ⁺ = ρᴸ + ρ′, so that the recovery ρuᴸ + m′ is the momentum of u⁺
rescale_momentum_increments!(substepper, model) =
    rescale_momentum_increments!(Val(AtmosphereModels.steps_velocity(model.advection.momentum)), substepper, model)

rescale_momentum_increments!(::Val{false}, substepper, model) = nothing

function rescale_momentum_increments!(::Val{true}, substepper, model)
    grid = model.grid
    arch = architecture(grid)
    ρ′ = substepper.density_perturbation
    m′ = substepper.momentum_perturbation
    fill_halo_regions!(ρ′)
    @apply_regionally launch!(arch, grid, :xyz, _rescale_momentum_increments!,
                              m′.u, m′.v, m′.w, grid,
                              model.momentum.ρu, model.momentum.ρv, model.momentum.ρw,
                              model.dynamics.dry_density, ρ′)
    return nothing
end

@kernel function _rescale_momentum_increments!(ρu′, ρv′, ρw′, grid, ρuᴸ, ρvᴸ, ρwᴸ, ρᴸ, ρ′)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ρu′[i, j, k] += (ρuᴸ[i, j, k] + ρu′[i, j, k]) * ℑxᶠᵃᵃ(i, j, k, grid, ρ′) / ℑxᶠᵃᵃ(i, j, k, grid, ρᴸ)
        ρv′[i, j, k] += (ρvᴸ[i, j, k] + ρv′[i, j, k]) * ℑyᵃᶠᵃ(i, j, k, grid, ρ′) / ℑyᵃᶠᵃ(i, j, k, grid, ρᴸ)
        ρw′[i, j, k] += (ρwᴸ[i, j, k] + ρw′[i, j, k]) * ℑzᵃᵃᶠ(i, j, k, grid, ρ′) / ℑzᵃᵃᶠ(i, j, k, grid, ρᴸ) * (k > 1)
    end
end
