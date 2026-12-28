using RRTMGP.AtmosphericStates: refresh_transposed_state!, col_dry_view, p_lay_view, t_lay_view, get_dims
using RRTMGP.Fluxes: FluxLW, compute_net_flux!, apply_metric_scaling!
using RRTMGP.Optics: compute_optical_props!, compute_gas_optics, interp1d_equispaced
using RRTMGP.RTESolver: _build_cloud_mask!, lw_2stream_coeffs, adding_layer

# Leave optional diagnostics and aerosol and precipitation processing to RRTMGP.
function broadband_columns(as, rte)
    cs = as.cloud_state
    return isnothing(rte.band_flux) && isnothing(as.aerosol_state) &&
           (isnothing(cs) || (isnothing(cs.cld_cover_lw) && isnothing(cs.cld_cover_sw) && isnothing(cs.cld_path_sno)))
end

can_share_optics(as, lws, sws, lookups) =
    broadband_columns(as, lws) && isnothing(last(lookups)) && size(lws.flux.flux_up) == size(sws.flux.flux_up)

# A single reduction avoids the shortwave spectral loop for a fully dark batch.
# A NaN or any positive cosine keeps the normal solve.
dark_batch(as, sws) = broadband_columns(as, sws) && all(μ -> μ <= 0, sws.bcs.cos_zenith)

function zero_shortwave_fluxes!(flux)
    FT = eltype(flux.flux_up)
    fill!(flux.flux_up, zero(FT))
    fill!(flux.flux_dn, zero(FT))
    fill!(flux.flux_net, zero(FT))
    fill!(flux.flux_dn_dir, zero(FT))
    return nothing
end

# Only the bottom boundary source depends on surface temperature. Recompute its
# Planck fraction for one layer to avoid storing it for every column and g-point.
@inline function surface_source(as, cache, lookup, T, c, g, band)
    @inbounds begin
        dry = col_dry_view(cache, as, c)[1]
        p = p_lay_view(cache, as, c)[1]
        t = t_lay_view(cache, as, c)[1]
        _, _, _, fraction = compute_gas_optics(lookup, as.vmr, dry, g, band, p, t, one(g), c)
        table = view(lookup.planck.tot_planck, :, band)
        return interp1d_equispaced(T, lookup.planck.t_planck, table) * fraction
    end
end

# Accumulate in spectral order. The first g-point overwrites the previous batch,
# including any NaNs left in the buffers.
@inline function add_flux!(flux, c, k, g, up, down)
    @inbounds begin
        flux.flux_up[c, k] = ifelse(isone(g), up, flux.flux_up[c, k] + up)
        flux.flux_dn[c, k] = ifelse(isone(g), down, flux.flux_dn[c, k] + down)
    end
    return nothing
end

# Both boundary conditions have the same layer optics, transmission and albedo.
# Carry two source terms through RRTMGP's adding method. The unused net-flux
# work planes hold the second source and offset until the downward sweep.
@inline function paired_sweep!(work, flux, response, src, bcs, op, c, g, band, nlay, second_source)
    FT = eltype(op.τ)
    top = nlay + one(nlay)
    transmission, offset = work.flux_up, work.flux_dn
    source′, offset′ = work.flux_net, response.flux_net
    @inbounds begin
        ε = bcs.sfc_emis[band, c]
        α = one(FT) - ε
        S = FT(π) * ε * src.sfc_source[c]
        S′ = FT(π) * ε * second_source
        src.albedo[c, 1] = α
        src.src[c, 1] = S
        source′[c, 1] = S′
        for k in one(nlay):nlay
            kp = k + one(k)
            r, t, u, d = lw_2stream_coeffs(op.τ[c, k], op.ssa[c, k], op.g[c, k],
                                           src.lev_source[c, k], src.lev_source[c, kp])
            transmission[c, k], offset[c, k], α⁺, S⁺ = adding_layer(r, t, u, d, α, S)
            _, offset′[c, k], _, S′ = adding_layer(r, t, u, d, α, S′)
            α, S = α⁺, S⁺
            src.albedo[c, kp] = α
            src.src[c, kp] = S
            source′[c, kp] = S′
        end

        D = isnothing(bcs.inc_flux) ? zero(FT) : bcs.inc_flux[c, g]
        D′ = D
        add_flux!(flux, c, top, g, D * α + S, D)
        add_flux!(response, c, top, g, D′ * α + S′, D′)
        for k in nlay:-one(nlay):one(nlay)
            D = transmission[c, k] * D + offset[c, k]
            D′ = transmission[c, k] * D′ + offset′[c, k]
            add_flux!(flux, c, k, g, D * src.albedo[c, k] + src.src[c, k], D)
            add_flux!(response, c, k, g, D′ * src.albedo[c, k] + source′[c, k], D′)
        end
    end
    return nothing
end

@kernel function _paired_longwave!(work, flux, response, src, bcs, op, as, cache, lookup, clouds, bounds, Nx)
    i, j = @index(Global, NTuple)
    c = column_index(i, j, Nx)
    nlay, ncol = get_dims(as)
    nlev = nlay + one(nlay)
    bands = lookup.band_data.major_gpt2bnd

    @inbounds begin
        T′ = perturbed_surface_temperature(as.t_sfc[c], bounds)
        for g in one(nlay):oftype(nlay, length(bands))
            band = oftype(g, bands[g])
            _build_cloud_mask!(as.cloud_state, Val(:mask_lw), c, g)
            compute_optical_props!(op, as, cache, src, c, g, lookup, clouds, nothing, nothing)
            source′ = surface_source(as, cache, lookup, T′, c, g, band)
            paired_sweep!(work, flux, response, src, bcs, op, c, g, band, nlay, source′)
        end
        compute_net_flux!(flux, c, nlev)
        compute_net_flux!(response, c, nlev)
    end
end

function solve_longwave_with_response!(rtm, solver, grid, as, lws, sws, scaling, batch_rows, j_offset)
    # Shortwave overwrites every flux after the longwave response has been copied.
    response = FluxLW(sws.flux.flux_up, sws.flux.flux_dn, sws.flux.flux_net)
    lookup, clouds, _ = longwave_lookups(solver.lookups, solver.radiation_method)
    refresh_transposed_state!(lws.state_cache, as)
    launch!(architecture(grid), grid, (grid.Nx, batch_rows), _paired_longwave!,
            lws.fluxb, lws.flux, response, lws.src, lws.bcs, lws.op, as, lws.state_cache,
            lookup, clouds, surface_temperature_bounds(rtm), grid.Nx)

    apply_metric_scaling!(lws.flux, scaling)
    apply_metric_scaling!(response, scaling)
    update_presentation!(solver.presented_flux_lw, response)
    updates = rtm.approximate_updates
    copy_rrtmgp_longwave_fluxes!(updates.upwelling_longwave_response, updates.downwelling_longwave_response,
                                 solver, grid, batch_rows, j_offset)
    return nothing
end
