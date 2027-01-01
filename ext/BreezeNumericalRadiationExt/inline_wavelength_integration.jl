#####
##### Inline wavelength integration: kernels that sum the g points as they sweep
#####
##### With `InlineWavelengthIntegration`, a model on a GPU that updates its fluxes between solves runs these two instead
##### of the g-point kernels and the deferred sums of `radiative_transfer_kernels.jl`. A work group holds all g points
##### of a few columns. The fluxes of a few faces at a time go through local memory, where one work item
##### per face sums them over the g points, in their order. The longwave solver has no scattering, so its
##### layer coefficients and downwelling flux do not depend on the surface temperature: the response to
##### it is one more upward flux in the same sweep. Fluxes agree with the deferred sum to rounding.
#####

using NumericalRadiation: no_scattering_longwave_sources, shortwave_two_stream_layer

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The tabulated `gas_model` (on the host) with the tables of all gases in a fixed proportion `mole_fractions`
to dry air merged into one, or `nothing` where that does not apply. The optical depth is linear in the tables,
so ``∑ⱼ cⱼ (χⱼ - rⱼ) n`` is one table times the dry air amount `n`, with `rⱼ` the reference mole fractions.
Water vapor keeps its own table, which also depends on its mole fraction. Each band needs at least
`minimum_g_points`.
"""
merge_well_mixed_gases(gas_model, mole_fractions, minimum_g_points) = nothing

function merge_well_mixed_gases(gas_model::EcCKDTabulatedGasOpticsModel{FT, Names}, mole_fractions,
                                minimum_g_points) where {FT, Names}
    Names == ECCKD_GAS_NAMES || return nothing
    water, ozone = findfirst(==(:H₂O), Names), findfirst(==(:O₃), Names)
    tables = (; gas_model.longwave_absorption, gas_model.shortwave_absorption)
    all(table -> size(table, 1) >= minimum_g_points && all(iszero, view(table, :, water, :, :)), tables) || return nothing

    χ = map(Names) do name
        name === :dry_air ? one(FT) : name in (:H₂O, :O₃) ? zero(FT) : convert(FT, mole_fractions[name])
    end
    reference = gas_model.gas_reference_mole_fractions

    merged = map(tables) do table
        well_mixed = sum(table[:, j:j, :, :] .* (χ[j] - reference[j]) for j in eachindex(Names))
        cat(well_mixed, table[:, ozone:ozone, :, :]; dims = 2)
    end

    names = fieldnames(typeof(gas_model))
    fields = NamedTuple{names}(map(name -> getfield(gas_model, name), names))
    fields = merge(fields, merged, (; gas_reference_mole_fractions = zeros(FT, 2)))
    arrays = Base.front(Tuple(fields))
    return EcCKDTabulatedGasOpticsModel{FT, (:dry_air, :O₃), map(typeof, arrays)...}(arrays..., gas_model.stefan_boltzmann)
end

# The integration a radiation model solves with: the inline integration, with its merged gas model, on a GPU,
# and the deferred sum elsewhere
materialize_wavelength_integration(integration::DeferredWavelengthIntegration, arch, gas_model, mole_fractions) = integration
materialize_wavelength_integration(::InlineWavelengthIntegration, arch, gas_model, mole_fractions) = DeferredWavelengthIntegration()

function materialize_wavelength_integration(integration::InlineWavelengthIntegration, arch::GPU, gas_model, mole_fractions)
    minimum_g_points = 2 * integration.faces_per_tile
    merged = merge_well_mixed_gases(adapt(Array, gas_model), mole_fractions, minimum_g_points)
    isnothing(merged) &&
        throw(ArgumentError("InlineWavelengthIntegration needs a tabulated gas model with the gases $ECCKD_GAS_NAMES, no absorption " *
                            "of water vapor outside its own table, and at least $minimum_g_points g points in each band; " *
                            "omit `wavelength_integration` to use the deferred sum."))
    merged = adapt(array_type(arch){eltype(merged.longwave_weights)}, merged)
    return InlineWavelengthIntegration(integration.columns_per_workgroup, integration.faces_per_tile,
                                       integration.maximum_registers, merged)
end

# The inline kernels solve the longwave response in the same sweep, so they run only where it is solved
integrates_inline(arch, rtm) = false
integrates_inline(::GPU, rtm) = solves_longwave_response(rtm) && rtm.longwave_solver.wavelength_integration isa InlineWavelengthIntegration

# The CUDA module when `loop!` is a CUDA kernel, found through Oceananigans' CUDA extension
function cuda_module(loop!)
    nameof(typeof(KernelAbstractions.backend(loop!))) === :CUDABackend || return nothing
    extension = Base.get_extension(Oceananigans, :OceananigansCUDAExt)
    isnothing(extension) && return nothing
    CUDA = extension.CUDA
    return isdefined(CUDA, :CUDACore) ? CUDA.CUDACore : CUDA
end

# KernelAbstractions has no register option, so on CUDA devices this repeats what its backend does, with `maxregs`
function launch_inline_kernel!(integration, arch, kernel!, Ng, Nx, rows, args...)
    Nc = gcd(integration.columns_per_workgroup, Nx)   # whole work groups only, so that every work item reaches the barriers
    loop! = kernel!(device(arch), StaticSize((Ng, Nc, 1)), StaticSize((Ng, Nx, rows)))
    args = (convert_to_device(arch, args)..., Val(Ng), Val(integration.faces_per_tile), Val(Nc))
    launch_with_registers!(cuda_module(loop!), loop!, args, integration.maximum_registers)
    return nothing
end

# Without CUDA or without a register limit, KernelAbstractions launches the kernel
launch_with_registers!(cuda, loop!, args, maximum_registers) = loop!(args...)

function launch_with_registers!(cuda::Module, loop!, args, maximum_registers::Integer)
    ndrange, _, iterspace, _ = KernelAbstractions.launch_config(loop!, nothing, nothing)
    context = KernelAbstractions.mkcontext(loop!, ndrange, iterspace)
    threads = length(KernelAbstractions.workitems(iterspace))
    blocks = length(KernelAbstractions.blocks(iterspace))
    kernel_args = map(cuda.cudaconvert, (context, args...))
    kernel = cuda.cufunction(loop!.f, Tuple{map(Core.Typeof, kernel_args)...}; maxthreads = threads, maxregs = maximum_registers,
                             always_inline = KernelAbstractions.backend(loop!).always_inline)
    kernel(kernel_args...; threads, blocks)
    return nothing
end

function solve_columns_inline!(rtm, state, (Nx, rows))
    arch = architecture(state.grid)
    longwave, shortwave = rtm.longwave_solver, rtm.shortwave_solver
    surface, updates = rtm.surface_radiation, rtm.approximate_updates
    integration = longwave.wavelength_integration
    gas_model = integration.merged_gas_model
    radii = (rtm.liquid_effective_radius.radius, rtm.ice_effective_radius.radius)

    launch_inline_kernel!(integration, arch, _inline_longwave_fluxes!, length(gas_model.longwave_weights), Nx, rows,
                            rtm.upwelling_longwave_flux, rtm.downwelling_longwave_flux,
                            updates.upwelling_longwave_response, updates.downwelling_longwave_response,
                            rtm.atmospheric_state, Nx, state.row_offset, gas_model, longwave.cloud, longwave.mole_fractions,
                            surface.surface_temperature, surface_temperature_bounds(rtm), surface.surface_emissivity, radii...)

    launch_inline_kernel!(integration, arch, _inline_shortwave_fluxes!, length(gas_model.shortwave_weights), Nx, rows,
                            rtm.upwelling_shortwave_flux, rtm.downwelling_shortwave_flux,
                            rtm.atmospheric_state, Nx, state.row_offset, gas_model, shortwave.cloud, longwave.mole_fractions,
                            shortwave.solar_constant, surface.direct_surface_albedo, surface.diffuse_surface_albedo, radii...)
    return nothing
end

@inline longwave_layer_depth(o::LayerOptics{Longwave}, g, k) = begin
    w, c = o.workspace, o.column
    gases = layer_gas_amounts(stored_layer_gases(c, k, w), o.mole_fractions)
    stencil = stored_layer_stencil(c, k, w.stencil)
    longwave_optical_depth(o.gas_model, g, gases, stencil) +
        cloud_absorption_optical_depth(o.liquid_cloud, g, o.liquid_bracket, stored_water_path(c, k, w.liquid_water_path)) +
        cloud_absorption_optical_depth(o.ice_cloud, g, o.ice_bracket, stored_water_path(c, k, w.ice_water_path))
end

# GPU only: a work group holds all Ng g points (first dimension) of Nc columns. Fluxes of CH faces at a time go
# through local memory, and work item g then sums face g of the chunk over the g points, in their order.
@kernel function _inline_longwave_fluxes!(F_up, F_dn, R_up, R_dn, workspace, Nx, row_offset, gas_model, cloud, χ, T₀, bounds,
                                     emissivity, rˡ, rⁱ, ::Val{Ng}, ::Val{CH}, ::Val{Nc}) where {Ng, CH, Nc}
    FT = eltype(workspace)
    tile = @localmem eltype(workspace) (Ng + 1, 2CH, Nc)
    g, i, jᵇ = @index(Global, NTuple)
    _, q, _ = @index(Local, NTuple)
    j = jᵇ + row_offset
    c = batch_column(i, jᵇ, Nx)
    N = number_of_layers(workspace)
    Nf = size(F_up, 3)
    Nₑ = N + 1 - Nf
    weights = gas_model.longwave_weights
    𝒯 = workspace.transmittance
    S = workspace.reflectance
    optics = LayerOptics(Longwave(), gas_model, workspace, χ, cloud, rˡ, rⁱ, c)

    down = zero(FT)
    B = planck_source(gas_model, g, c, 1, workspace)
    for k in 1:Nₑ
        B₊ = planck_source(gas_model, g, c, k + 1, workspace)
        t, _, s = no_scattering_longwave_sources(FT, longwave_layer_depth(optics, g, k), B, B₊)
        down = down * t + s
        B = B₊
    end
    for m₀ in 0:CH:Nf-1
        for s in 1:CH
            m = m₀ + s
            if m <= Nf
                @inbounds tile[g, s, q] = down
                if m < Nf
                    k = Nₑ + m
                    B₊ = planck_source(gas_model, g, c, k + 1, workspace)
                    t, u, d = no_scattering_longwave_sources(FT, longwave_layer_depth(optics, g, k), B, B₊)
                    @inbounds 𝒯[g, c, k] = t
                    @inbounds S[g, c, k] = u
                    down = down * t + d
                    B = B₊
                end
            end
        end
        @synchronize
        if g <= CH && m₀ + g <= Nf
            a = zero(FT)
            for h in 1:Ng
                @inbounds a += convert(FT, weights[h]) * tile[h, g, q]
            end
            @inbounds F_dn[i, j, Nf + 1 - m₀ - g] = -a
            @inbounds R_dn[i, j, Nf + 1 - m₀ - g] = -a
        end
        @synchronize
    end

    @inbounds ε = emissivity[i, j, 1]
    @inbounds T = T₀[i, j, 1]
    up = TabulatedSurfaceEmission(gas_model, T; emissivity = ε)[g] + (1 - ε) * down
    up′ = TabulatedSurfaceEmission(gas_model, perturbed_surface_temperature(T, bounds); emissivity = ε)[g] + (1 - ε) * down
    for m₀ in 0:CH:Nf-1
        for s in 1:CH
            kᶠ = m₀ + s
            if kᶠ <= Nf
                @inbounds tile[g, s, q] = up
                @inbounds tile[g, CH + s, q] = up′
                if kᶠ < Nf
                    k = N + 1 - kᶠ
                    @inbounds t = 𝒯[g, c, k]
                    @inbounds u = S[g, c, k]
                    up = up * t + u
                    up′ = up′ * t + u
                end
            end
        end
        @synchronize
        if g <= 2CH
            s = ifelse(g > CH, g - CH, g)
            if m₀ + s <= Nf
                a = zero(FT)
                for h in 1:Ng
                    @inbounds a += convert(FT, weights[h]) * tile[h, g, q]
                end
                if g > CH
                    @inbounds R_up[i, j, m₀ + s] = a
                else
                    @inbounds F_up[i, j, m₀ + s] = a
                end
            end
        end
        @synchronize
    end
end

@kernel function _inline_shortwave_fluxes!(F_up, F_dn, workspace, Nx, row_offset, gas_model, cloud, χ, S₀, α_dir, α_dif,
                                      rˡ, rⁱ, ::Val{Ng}, ::Val{CH}, ::Val{Nc}) where {Ng, CH, Nc}
    FT = eltype(workspace)
    tile = @localmem eltype(workspace) (Ng + 1, 2CH, Nc)
    g, i, jᵇ = @index(Global, NTuple)
    _, q, _ = @index(Local, NTuple)
    j = jᵇ + row_offset
    c = batch_column(i, jᵇ, Nx)
    N = number_of_layers(workspace)
    Nf = size(F_up, 3)
    Nₑ = N + 1 - Nf
    weights = gas_model.shortwave_weights
    @inbounds μ = workspace.cos_zenith[column_index(i, j, Nx)]
    sunlit = μ > 0
    μ₀ = max(μ, sqrt(eps(FT)))
    normal = solar_constant_at(S₀, i, j) * μ / μ₀
    R, 𝒯, Rd, 𝒯d, D, A, S = workspace.reflectance, workspace.transmittance, workspace.direct_reflectance,
                            workspace.direct_diffuse_transmittance, workspace.direct_flux, workspace.stack_albedo, workspace.source
    if sunlit
        optics = LayerOptics(Shortwave(), gas_model, workspace, χ, cloud, rˡ, rⁱ, c)
        direct = normal
        @inbounds for k in 1:N
            τₐ, τₛ, 𝒢 = optics(g, k)
            τₐ = max(τₐ, zero(FT)); τₛ = max(τₛ, zero(FT)); τ = τₐ + τₛ
            ω = ifelse(τ == zero(FT), zero(FT), τₛ / τ)
            R[g, c, k], 𝒯[g, c, k], Rd[g, c, k], 𝒯d[g, c, k], b = shortwave_two_stream_layer(FT, μ₀, τ, ω, clamp(𝒢, -one(FT), one(FT)))
            direct *= b
            D[g, c, k] = direct
        end
        @inbounds below = α_dif[i, j, 1]
        @inbounds src = α_dir[i, j, 1] * direct * μ₀
        @inbounds A[g, c, N + 1] = below
        @inbounds S[g, c, N + 1] = src
        @inbounds for n in 1:N
            k = N + 1 - n
            r, t = R[g, c, k], 𝒯[g, c, k]
            above = k == 1 ? normal : D[g, c, k - 1]
            e = inv(one(FT) - below * r)
            ub = src + below * 𝒯d[g, c, k] * above
            src = Rd[g, c, k] * above + t * ub * e
            below = r + t * t * below * e
            A[g, c, k] = below
            S[g, c, k] = src
        end
    end
    diffuse = zero(FT)
    above = normal
    fu = zero(FT)
    fd = zero(FT)
    if sunlit
        @inbounds fu = S[g, c, 1]
        fd = normal * μ₀
        @inbounds for k in 1:Nₑ
            below, r, s⁺, here = A[g, c, k + 1], R[g, c, k], S[g, c, k + 1], D[g, c, k]
            diffuse = (𝒯[g, c, k] * diffuse + r * s⁺ + 𝒯d[g, c, k] * above) * inv(one(FT) - below * r)
            fu = below * diffuse + s⁺
            fd = diffuse + here * μ₀
            above = here
        end
    end
    for m₀ in 0:CH:Nf-1
        for s in 1:CH
            m = m₀ + s
            if m <= Nf
                @inbounds tile[g, s, q] = fu
                @inbounds tile[g, CH + s, q] = fd
                if m < Nf && sunlit
                    k = Nₑ + m
                    @inbounds below, r, s⁺, here = A[g, c, k + 1], R[g, c, k], S[g, c, k + 1], D[g, c, k]
                    @inbounds diffuse = (𝒯[g, c, k] * diffuse + r * s⁺ + 𝒯d[g, c, k] * above) * inv(one(FT) - below * r)
                    fu = below * diffuse + s⁺
                    fd = diffuse + here * μ₀
                    above = here
                end
            end
        end
        @synchronize
        if g <= 2CH
            s = ifelse(g > CH, g - CH, g)
            m = m₀ + s
            if m <= Nf
                a = zero(FT)
                if sunlit
                    for h in 1:Ng
                        @inbounds a += convert(FT, weights[h]) * tile[h, g, q]
                    end
                end
                if g > CH
                    @inbounds F_dn[i, j, Nf + 1 - m] = -a
                else
                    @inbounds F_up[i, j, Nf + 1 - m] = a
                end
            end
        end
        @synchronize
    end
end
