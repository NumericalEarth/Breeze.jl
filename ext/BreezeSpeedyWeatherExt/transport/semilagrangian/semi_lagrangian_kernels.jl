# Semi-lagrangian kernels for the spectral dycore (SISL transport), ported from the slbench prototype (src/SLKernels.jl).
# Fields are (npoints, Nz) or (npoints, Nz, ntracers) in RingGrids ring order (north → south, longitude from 0). Rings outside 1:nlat
# are reflected across the pole (ring 1 − r or 2nlat + 1 − r, longitude + π). Status: ported, not yet wired into a stepper.

abstract type AbstractSemiLagrangianInterpolation end
struct LinearSemiLagrangian <: AbstractSemiLagrangianInterpolation end
struct QuasiCubicSemiLagrangian <: AbstractSemiLagrangianInterpolation end
struct CubicSemiLagrangian <: AbstractSemiLagrangianInterpolation end
# Diagnosis (AMIP cloud tests): one direction linear, the other cubic. VerticalLinear: horizontal bicubic on the two
# bracketing levels, linear between them. HorizontalLinear: bilinear on each level, cubic in the vertical.
struct VerticalLinearSemiLagrangian <: AbstractSemiLagrangianInterpolation end
struct HorizontalLinearSemiLagrangian <: AbstractSemiLagrangianInterpolation end

struct SemiLagrangianGeometry{V, VI}
    nlat::Int
    npoints::Int
    Nz::Int
    colat::V        # (nlat,) ring colatitudes [rad]
    ring_start::VI  # (nlat,) 0-based offset of the ring's first point
    nlon::VI        # (nlat,)
    σ::V            # (Nz,) full-level σ (increasing downward, σ=1 at surface)
    dσ::V           # (Nz,) layer thickness in σ
    area::V         # (npoints,) quadrature weights (sum 4π)
    lon::V          # (npoints,) point longitudes [rad]
    lat::V          # (npoints,) point latitudes [rad]
    ring_of::VI     # (npoints,) ring index of each point
    radius::Float64 # sphere radius [m]
    dA::V           # (Nz,) layer ΔA [Pa] for the fixer's layer mass ΔA + ΔB pˢ (zero on σ grids)
    dB::V           # (Nz,) layer ΔB (= dσ on σ grids)
end
Adapt.@adapt_structure SemiLagrangianGeometry

function SemiLagrangianGeometry(nlat_half::Integer, σ::AbstractVector, dσ::AbstractVector; ArrayType = Array, FT = Float32, radius = 6.371e6,
                                dA = zeros(length(dσ)), dB = dσ)
    length(σ) >= 4 || throw(ArgumentError("SemiLagrangianGeometry needs at least 4 levels for the cubic vertical stencil (got $(length(σ)))"))
    grid = OctahedralGaussianGrid(nlat_half)
    nlat = RingGrids.get_nlat(grid)
    nlons = [RingGrids.get_nlon_per_ring(grid, j) for j in 1:nlat]
    starts = cumsum([0; nlons[1:end-1]])
    colat = FT.(RingGrids.get_colat(grid))
    npoints = sum(nlons)
    lon = FT[]; lat = FT[]; ring_of = Int32[]
    for j in 1:nlat, i in 1:nlons[j]
        push!(lon, FT(2π * (i - 1) / nlons[j])); push!(lat, FT(π / 2 - colat[j])); push!(ring_of, j)
    end
    w = RingGrids.get_quadrature_weights(grid)          # per ring, sum over hemisphere-rings… normalise below
    area = FT[]
    for j in 1:nlat, i in 1:nlons[j]
        push!(area, FT(w[j] * 2π / nlons[j]))
    end
    area .*= FT(4π / sum(Float64.(area)))
    A = ArrayType
    return SemiLagrangianGeometry(nlat, npoints, length(σ), A(colat), A(Int32.(starts)), A(Int32.(nlons)), A(FT.(σ)),
                      A(FT.(dσ)), A(area), A(lon), A(lat), A(ring_of), Float64(radius), A(FT.(dA)), A(FT.(dB)))
end

# ---------------------------------------------------------------------------------------------
# small device helpers
@inline function virtual_ring(r, nlat)
    # returns (physical ring, lon shift flag)
    if r < 1
        return 1 - r, true
    elseif r > nlat
        return 2nlat + 1 - r, true
    else
        return r, false
    end
end
@inline function virtual_colat(colat, r, nlat)
    if r < 1
        return -colat[1 - r]
    elseif r > nlat
        c = colat[2nlat + 1 - r]
        return 2 * oftype(c, π) - c
    else
        return colat[r]
    end
end
# ring r0 with colat(r0) ≤ θ < colat(r0+1), r0 ∈ 0:nlat
@inline function locate_ring(colat, θ, nlat)
    r = clamp(unsafe_trunc(Int, θ / π * nlat + oftype(θ, 0.5)), 0, nlat)
    while r > 0 && virtual_colat(colat, r, nlat) > θ
        r -= 1
    end
    while r < nlat && virtual_colat(colat, r + 1, nlat) <= θ
        r += 1
    end
    return r
end
@inline function locate_level(σ, s, Nz)
    # k0 with σ[k0] ≤ s < σ[k0+1], k0 ∈ 1:Nz-1 (s clamped by caller)
    lo, hi = 1, Nz
    while hi - lo > 1
        m = (lo + hi) >> 1
        if σ[m] <= s
            lo = m
        else
            hi = m
        end
    end
    return lo
end
@inline function lagrange4(x, x0, x1, x2, x3)
    w0 = (x - x1) * (x - x2) * (x - x3) / ((x0 - x1) * (x0 - x2) * (x0 - x3))
    w1 = (x - x0) * (x - x2) * (x - x3) / ((x1 - x0) * (x1 - x2) * (x1 - x3))
    w2 = (x - x0) * (x - x1) * (x - x3) / ((x2 - x0) * (x2 - x1) * (x2 - x3))
    w3 = (x - x0) * (x - x1) * (x - x2) / ((x3 - x0) * (x3 - x1) * (x3 - x2))
    return w0, w1, w2, w3
end
@inline function cubic_uniform(f)
    return (-f * (f - 1) * (f - 2) / 6, (f + 1) * (f - 1) * (f - 2) / 2, -(f + 1) * f * (f - 2) / 2, (f + 1) * f * (f - 1) / 6)
end
# longitude position on physical ring j: base offset, nlon, i0 (0-based), fraction
@inline function ring_lon(ring_start, nlon, j, λ, shift)
    n = nlon[j]
    λs = shift ? λ + oftype(λ, π) : λ
    x = λs * (n / (2 * oftype(λ, π)))
    x = x - n * floor(x / n)
    i0 = unsafe_trunc(Int, floor(x))
    f = x - i0
    return ring_start[j], n, i0, f
end
@inline idx(base, n, i) = base + mod(i, n) + 1

# ---------------------------------------------------------------------------------------------
"""Local (u ê_λ + v ê_φ) → Cartesian (x, y, z) at longitude λ, latitude φ (the one definition; review #10)."""
@inline function local_to_cartesian(u, v, λ, φ)
    sλ, cλ = sincos(λ); sφ, cφ = sincos(φ)
    return -u * sλ - v * sφ * cλ, u * cλ - v * sφ * sλ, v * cφ
end

"""Cartesian wind from (u, v) at each point: V = u ê_λ + v ê_φ (in rad/s units of the unit sphere)."""
@kernel inbounds = true function _cartesian_wind!(Vx, Vy, Vz, W, u1, v1, w1, u2, v2, w2, c1, c2, lon, lat, radius, npoints)
    I = @index(Global, Linear)
    i = (I - 1) % npoints + 1
    λ = lon[i]; φ = lat[i]
    u = (c1 * u1[I] + c2 * u2[I]) / radius
    v = (c1 * v1[I] + c2 * v2[I]) / radius
    Vx[I], Vy[I], Vz[I] = local_to_cartesian(u, v, λ, φ)
    W[I] = c1 * w1[I] + c2 * w2[I]
end
function cartesian_wind!(ws, g, u1, v1, w1, u2, v2, w2, c1, c2)
    be = get_backend(u1)
    _cartesian_wind!(be, 256)(ws.Vx, ws.Vy, ws.Vz, ws.W, u1, v1, w1, u2, v2, w2, eltype(u1)(c1), eltype(u1)(c2), g.lon, g.lat, eltype(u1)(g.radius), g.npoints; ndrange = length(u1))
end

# trilinear interpolation of up to 4 fields at (θ, λ, s)
@inline function trilinear4(F1, F2, F3, F4, g, θ, λ, s)
    nlat = g.nlat; Nz = g.Nz
    r = locate_ring(g.colat, θ, nlat)
    c0 = virtual_colat(g.colat, r, nlat); c1 = virtual_colat(g.colat, r + 1, nlat)
    β = (θ - c0) / (c1 - c0)
    sc = clamp(s, g.σ[1], g.σ[Nz])
    k = locate_level(g.σ, sc, Nz)
    γ = (sc - g.σ[k]) / (g.σ[k + 1] - g.σ[k])
    a1 = zero(β); a2 = zero(β); a3 = zero(β); a4 = zero(β)
    for (rr, wr) in ((r, 1 - β), (r + 1, β))
        j, sh = virtual_ring(rr, nlat)
        base, n, i0, f = ring_lon(g.ring_start, g.nlon, j, λ, sh)
        for (kk, wk) in ((k, 1 - γ), (k + 1, γ))
            o = (kk - 1) * g.npoints
            ia = idx(base, n, i0) + o; ib = idx(base, n, i0 + 1) + o
            w = wr * wk
            a1 += w * ((1 - f) * F1[ia] + f * F1[ib])
            a2 += w * ((1 - f) * F2[ia] + f * F2[ib])
            a3 += w * ((1 - f) * F3[ia] + f * F3[ib])
            a4 += w * ((1 - f) * F4[ia] + f * F4[ib])
        end
    end
    return a1, a2, a3, a4
end

@inline function xyz2colatlon(x, y, z)
    θ = atan(sqrt(x^2 + y^2), z)
    λ = atan(y, x)
    λ = λ < 0 ? λ + 2 * oftype(λ, π) : λ
    return θ, λ
end

"""
Departure points by midpoint iteration on the unit sphere (3-D Cartesian), shared by all tracers.
Wind (ws.Vx,Vy,Vz,W) must hold the midpoint-time wind (cartesian_wind!). Writes ws.θd, ws.λd, ws.sd.
"""
@kernel inbounds = true function _departure!(θd, λd, sd, Vx, Vy, Vz, W, g, Δt, niter, ktop_h, lid, surf)
    I = @index(Global, Linear)
    np = g.npoints
    i = (I - 1) % np + 1
    k = (I - 1) ÷ np + 1
    φ = g.lat[i]; λ = g.lon[i]
    sφ, cφ = sincos(φ); sλ, cλ = sincos(λ)
    xa = cφ * cλ; ya = cφ * sλ; za = sφ
    sa = g.σ[k]
    # first guess: arrival-point wind
    vx = Vx[I]; vy = Vy[I]; vz = Vz[I]; w = W[I]
    xm = xa; ym = ya; zm = za; sm = sa
    h = Δt / 2
    for it in 1:niter
        xm = xa - h * vx; ym = ya - h * vy; zm = za - h * vz
        nrm = 1 / sqrt(xm^2 + ym^2 + zm^2)
        xm *= nrm; ym *= nrm; zm *= nrm
        sm = sa - h * w
        θm, λm = xyz2colatlon(xm, ym, zm)
        vx, vy, vz, w = trilinear4(Vx, Vy, Vz, W, g, θm, λm, sm)
    end
    # departure point: chord from the arrival point with the midpoint wind, back on the sphere.
    # (Ritchie's reflection x_d = 2(x_a·x_m)x_m − x_a is exact only along great circles and is first-order
    #  for curved trajectories: a latitude-circle parcel drifts equatorward by tanφ u²Δt/(4a) per unit time.)
    xd = xa - Δt * vx; yd = ya - Δt * vy; zd = za - Δt * vz
    nrm = 1 / sqrt(xd^2 + yd^2 + zd^2)
    θ, λo = xyz2colatlon(xd * nrm, yd * nrm, zd * nrm)
    θd[I] = θ; λd[I] = λo
    σlo = lid ? zero(sa) : g.σ[1]                  # SL_LID_EXTRAP: the top boundary is the lid face σ = 0, not the top centre
    σhi = surf ? one(sa) : g.σ[g.Nz]               # SL_SURF_EXTRAP: the same at the ground face σ = 1 (diagnostic)
    sd[I] = k <= ktop_h ? sa : clamp(sa - Δt * w, σlo, σhi)   # geometry order: k = 1 at the TOP
end
# diagnostic (lid cooling): horizontal-only trajectories in the top SL_TOP_HORIZONTAL levels (sd = arrival σ). 0 = off.
const SL_TOP_HORIZONTAL = Ref(0)
# hsd remedy for the lid clamp: departures in the top half-layer (between the top centre and the lid) keep their σ, and
# the value is the edge-linear segment of the top two levels extended to it (at most half a level beyond, never a reflection).
# decision 60 (D29 σ-first): :sigma = on for σ grids, off on PLVD (whose default flip waits for its restart gap); true/false force it
const SL_LID_EXTRAP = Ref{Any}(:sigma)
const _SL_LID_ACTIVE = Ref(false)   # not state: a config flag re-resolved per model at the start of every SISL step, before any SL kernel reads it; # resolved per model at each step by the stepper
sl_lid_active(flag::Bool, grid) = flag
sl_lid_active(flag::Symbol, grid) = flag === :sigma ? !(grid isa PressureLevelGrid) : throw(ArgumentError("SL_LID_EXTRAP: true, false or :sigma"))
const SL_SURF_EXTRAP = Ref(false)   # the bottom counterpart (σ = 1 face, linear through the bottom half-layer); diagnostic
function departure_points!(ws, g, Δt; niter = 2)
    be = get_backend(ws.θd)
    _departure!(be, 256)(ws.θd, ws.λd, ws.sd, ws.Vx, ws.Vy, ws.Vz, ws.W, g, eltype(ws.θd)(Δt), niter, SL_TOP_HORIZONTAL[], _SL_LID_ACTIVE[], SL_SURF_EXTRAP[]; ndrange = g.npoints * g.Nz)
end

# ---------------------------------------------------------------------------------------------
# interpolation: one kernel, locate once, loop over tracers. Also accumulates (per tracer) the fixer sums
#   S1 = Σ m_old q_old (mass at n, own cell),  S2 = Σ m_new q_HO,  S3 = Σ m_new β,  β = |q_HO − q_lin| (p = 1: λ = d/S3 dimensionless, so branch choice is scale-invariant; review #2)
# with m = area*dσ*pˢ. Float64 workgroup reductions + one atomic per group and tracer.

@inline function horiz_ring_cubic(q, o, base, n, i0, f)
    w = cubic_uniform(f)
    return w[1] * q[idx(base, n, i0 - 1) + o] + w[2] * q[idx(base, n, i0) + o] + w[3] * q[idx(base, n, i0 + 1) + o] + w[4] * q[idx(base, n, i0 + 2) + o]
end
@inline horiz_ring_linear(q, o, base, n, i0, f) = (1 - f) * q[idx(base, n, i0) + o] + f * q[idx(base, n, i0 + 1) + o]

const WG = 256

# hsd (IFS quasi-cubic): next to the boundaries the vertical stencil is off-centred, and a one-sided cubic over/undershoots a
# curved profile (the SISL lid cooling, MIS flat). With SL_VERTICAL_EDGE_LINEAR the vertical is LINEAR wherever the 4-point
# stencil is not centred, and a departure point beyond the outer full levels takes the outer value (no extrapolation).
const SL_VERTICAL_EDGE_LINEAR = Ref(true)
@kernel inbounds = true function _interp!(qout, β, q, θd, λd, sd, g, ntr, scheme, limiter, edge, lid, surf)   # dispatch on the scheme type (review #11), resolved at compile time
    I = @index(Global, Linear)
    N = g.npoints * g.Nz
    np = g.npoints
    nlat = g.nlat; Nz = g.Nz
    valid = I <= N
    Ic = valid ? I : 1
    θ = θd[Ic]; λ = λd[Ic]; s = sd[Ic]
    # --- locate (shared by all tracers) ---
    r = locate_ring(g.colat, θ, nlat)
    kl = locate_level(g.σ, s, Nz)
    γ = (s - g.σ[kl]) / (g.σ[kl + 1] - g.σ[kl])
    edge && (γ = clamp(γ, (lid & (kl == 1)) ? (zero(γ) - g.σ[1]) / (g.σ[2] - g.σ[1]) : zero(γ), (surf & (kl == Nz - 1)) ? (one(γ) - g.σ[Nz - 1]) / (g.σ[Nz] - g.σ[Nz - 1]) : one(γ)))   # beyond the outer full levels: the outer value; with lid, linear to σ = 0 at the top
    c0 = virtual_colat(g.colat, r, nlat); c1 = virtual_colat(g.colat, r + 1, nlat)
    βl = (θ - c0) / (c1 - c0)
    # ring geometry for rings r-1..r+2
    j1, s1 = virtual_ring(r - 1, nlat); j2, s2 = virtual_ring(r, nlat); j3, s3 = virtual_ring(r + 1, nlat); j4, s4 = virtual_ring(r + 2, nlat)
    b1, n1, i1, f1 = ring_lon(g.ring_start, g.nlon, j1, λ, s1)
    b2, n2, i2, f2 = ring_lon(g.ring_start, g.nlon, j2, λ, s2)
    b3, n3, i3, f3 = ring_lon(g.ring_start, g.nlon, j3, λ, s3)
    b4, n4, i4, f4 = ring_lon(g.ring_start, g.nlon, j4, λ, s4)
    # latitude cubic weights (non-uniform)
    wy = lagrange4(θ, virtual_colat(g.colat, r - 1, nlat), c0, c1, virtual_colat(g.colat, r + 2, nlat))
    # vertical cubic stencil kb..kb+3 (off-centred near boundaries)
    kb = clamp(kl - 1, 1, max(Nz - 3, 1))
    wz = lagrange4(s, g.σ[kb], g.σ[kb + 1], g.σ[kb + 2], g.σ[kb + 3])   # Nz ≥ 4 enforced by SemiLagrangianGeometry

    for t in 1:ntr
        to = (t - 1) * N
        # --- trilinear (always: low-order value for limiter/fixer) ---
        ol = to + (kl - 1) * np; ou = ol + np
        a = horiz_ring_linear(q, ol, b2, n2, i2, f2); bb = horiz_ring_linear(q, ol, b3, n3, i3, f3)
        c = horiz_ring_linear(q, ou, b2, n2, i2, f2); d = horiz_ring_linear(q, ou, b3, n3, i3, f3)
        qlin = (1 - γ) * ((1 - βl) * a + βl * bb) + γ * ((1 - βl) * c + βl * d)
        qho = qlin
        if !(scheme isa LinearSemiLagrangian)
            if scheme isa VerticalLinearSemiLagrangian
                hl = wy[1] * horiz_ring_cubic(q, ol, b1, n1, i1, f1) + wy[2] * horiz_ring_cubic(q, ol, b2, n2, i2, f2) +
                     wy[3] * horiz_ring_cubic(q, ol, b3, n3, i3, f3) + wy[4] * horiz_ring_cubic(q, ol, b4, n4, i4, f4)
                hu = wy[1] * horiz_ring_cubic(q, ou, b1, n1, i1, f1) + wy[2] * horiz_ring_cubic(q, ou, b2, n2, i2, f2) +
                     wy[3] * horiz_ring_cubic(q, ou, b3, n3, i3, f3) + wy[4] * horiz_ring_cubic(q, ou, b4, n4, i4, f4)
                qho = (1 - γ) * hl + γ * hu
            elseif scheme isa HorizontalLinearSemiLagrangian
                acc = zero(qlin)
                for m in 0:3
                    o = to + (kb + m - 1) * np
                    acc += wz[m + 1] * ((1 - βl) * horiz_ring_linear(q, o, b2, n2, i2, f2) + βl * horiz_ring_linear(q, o, b3, n3, i3, f3))
                end
                qho = (edge && kb != kl - 1) ? qlin : acc   # off-centred at the boundaries: linear in the vertical, as the others
            else
                acc = zero(qlin)
                for m in 0:3
                    kk = kb + m
                    o = to + (kk - 1) * np
                    inner = (kk == kl) | (kk == kl + 1)
                    if scheme isa CubicSemiLagrangian || inner
                        h = wy[1] * (scheme isa CubicSemiLagrangian ? horiz_ring_cubic(q, o, b1, n1, i1, f1) : horiz_ring_linear(q, o, b1, n1, i1, f1)) +
                            wy[2] * horiz_ring_cubic(q, o, b2, n2, i2, f2) +
                            wy[3] * horiz_ring_cubic(q, o, b3, n3, i3, f3) +
                            wy[4] * (scheme isa CubicSemiLagrangian ? horiz_ring_cubic(q, o, b4, n4, i4, f4) : horiz_ring_linear(q, o, b4, n4, i4, f4))
                    else  # quasi-cubic outer levels: bilinear
                        h = (1 - βl) * horiz_ring_linear(q, o, b2, n2, i2, f2) + βl * horiz_ring_linear(q, o, b3, n3, i3, f3)
                    end
                    acc += wz[m + 1] * h
                end
                qho = acc
                if edge && kb != kl - 1                # off-centred stencil at the boundaries: linear in the vertical
                    ql = to + (kl - 1) * np; qu = ql + np
                    hl = wy[1] * horiz_ring_cubic(q, ql, b1, n1, i1, f1) + wy[2] * horiz_ring_cubic(q, ql, b2, n2, i2, f2) +
                         wy[3] * horiz_ring_cubic(q, ql, b3, n3, i3, f3) + wy[4] * horiz_ring_cubic(q, ql, b4, n4, i4, f4)
                    hu = wy[1] * horiz_ring_cubic(q, qu, b1, n1, i1, f1) + wy[2] * horiz_ring_cubic(q, qu, b2, n2, i2, f2) +
                         wy[3] * horiz_ring_cubic(q, qu, b3, n3, i3, f3) + wy[4] * horiz_ring_cubic(q, qu, b4, n4, i4, f4)
                    qho = (1 - γ) * hl + γ * hu
                end
            end
            if limiter   # Bermejo–Staniforth: clip to the 8 surrounding values
                # the 8 neighbours loaded once (review #10)
                qnb1 = q[idx(b2, n2, i2) + ol]; qnb2 = q[idx(b2, n2, i2 + 1) + ol]; qnb3 = q[idx(b3, n3, i3) + ol]; qnb4 = q[idx(b3, n3, i3 + 1) + ol]
                qnb5 = q[idx(b2, n2, i2) + ou]; qnb6 = q[idx(b2, n2, i2 + 1) + ou]; qnb7 = q[idx(b3, n3, i3) + ou]; qnb8 = q[idx(b3, n3, i3 + 1) + ou]
                lo = min(qnb1, qnb2, qnb3, qnb4, qnb5, qnb6, qnb7, qnb8)
                hi = max(qnb1, qnb2, qnb3, qnb4, qnb5, qnb6, qnb7, qnb8)
                qho = clamp(qho, lo, hi)
            end
        end
        bw = abs(qho - qlin)
        if scheme isa LinearSemiLagrangian
            bw = abs(qho)   # linear: no HO/LO difference — proportional fixer weight
        end
        if valid
            qout[I + to] = qho
            β[I + to] = bw
        end
    end
end


# fixer sums per tracer t: S1 = Σ m_old q_old, S2 = Σ m_new q_HO, S3 = Σ m_new β, S4 = Σ m_new min(β, q_HO⁺)  (Float64).
# Portable (review #10/#11): one thread per column writes its four column sums into colsums[i, 4(t−1)+j], then a device sum!
# over i (the same pattern as the SISL mass fixer). Replaces the GPU tree reduction + atomics and the separate CPU loop.
@kernel inbounds = true function _fixer_terms!(colsums, qout, β, q, psold, psnew, g, ntr)
    i = @index(Global, Linear)
    np = g.npoints; Nz = g.Nz; N = np * Nz
    a = Float64(g.area[i]); po = Float64(psold[i]); pn = Float64(psnew[i])
    for t in 1:ntr
        to = (t - 1) * N
        a1 = 0.0; a2 = 0.0; a3 = 0.0; a4 = 0.0
        for k in 1:Nz
            I = i + (k - 1) * np + to
            dA = Float64(g.dA[k]); dB = Float64(g.dB[k])
            mo = a * (dA + dB * po); mn = a * (dA + dB * pn)    # layer masses ΔA + ΔB pˢ (σ: dσ pˢ)
            a1 += mo * q[I]
            a2 += mn * qout[I]
            a3 += mn * β[I]
            a4 += mn * min(β[I], max(qout[I], zero(eltype(qout))))
        end
        colsums[i, 4(t - 1) + 1] = a1; colsums[i, 4(t - 1) + 2] = a2
        colsums[i, 4(t - 1) + 3] = a3; colsums[i, 4(t - 1) + 4] = a4
    end
end

@kernel inbounds = true function _fix!(qout, β, sums, N)
    # Bermejo–Conde with positivity: adding mass uses w = β; removing mass uses w = min(β, q⁺) so q + λw ≥ 0 when |λ| ≤ 1;
    # negative q (unlimited schemes) get w = 0 and stay unchanged, so mass is conserved exactly in every branch.
    I = @index(Global, Linear)
    t = (I - 1) ÷ N + 1
    d = sums[4(t - 1) + 1] - sums[4(t - 1) + 2]
    q = qout[I]
    s3 = sums[4(t - 1) + 3]; s4 = sums[4(t - 1) + 4]
    # if the HO−LO weights cannot absorb the deficit (smooth/constant fields: Σβ ≈ 0) fall back to proportional
    # scaling q·M_n/M̂, which keeps a constant field constant (to rounding) and positivity
    if (d >= 0 && s3 <= 10 * d) || (d < 0 && s4 <= -10 * d)
        S2 = sums[4(t - 1) + 2]
        qout[I] = S2 > 0 ? oftype(q, q * (sums[4(t - 1) + 1] / S2)) : q
    elseif d >= 0
        qout[I] = q + oftype(q, d / s3) * β[I]
    else
        qout[I] = q + oftype(q, d / s4) * min(β[I], max(q, zero(q)))   # no clip: |λ| < 0.1 keeps q ≥ 0 where q ≥ 0; a clip would add mass at negative (unlimited) values
    end
end


function semi_lagrangian_interpolate!(qout, q, ws, g, scheme::AbstractSemiLagrangianInterpolation, psold, psnew; limiter = true, fixer = true)
    be = get_backend(q)
    ntr = size(q, 3)
    # the kernels index the workspace with @inbounds: a workspace sized for fewer tracers would be written out of bounds
    size(ws.β, 3) >= ntr && size(ws.colsums, 2) >= 4ntr ||
        throw(ArgumentError("semi_lagrangian_interpolate!: workspace holds $(size(ws.β, 3)) tracers, interpolating $ntr"))
    N = g.npoints * g.Nz
    _interp!(be, WG)(qout, ws.β, q, ws.θd, ws.λd, ws.sd, g, ntr, scheme, limiter, SL_VERTICAL_EDGE_LINEAR[], _SL_LID_ACTIVE[], SL_SURF_EXTRAP[]; ndrange = cld(N, WG) * WG)
    if fixer
        _fixer_terms!(be, 256)(ws.colsums, qout, ws.β, q, psold, psnew, g, ntr; ndrange = g.npoints)
        sum!(view(ws.sums, 1:1, 1:4ntr), view(ws.colsums, :, 1:4ntr))   # sums is (1, 4 ntr_max); _fix! reads it linearly
    end
    fixer && _fix!(be, 256)(qout, ws.β, ws.sums, N; ndrange = N * ntr)
    return qout
end

struct SemiLagrangianWorkspace{A, A3, VD, A2D}
    Vx::A; Vy::A; Vz::A; W::A
    θd::A; λd::A; sd::A
    β::A3
    sums::VD
    colsums::A2D      # (npoints, 4 ntr) Float64 per-column fixer sums
end
function SemiLagrangianWorkspace(g, ntr; ArrayType = Array)
    FT = eltype(g.σ)
    z() = ArrayType(zeros(FT, g.npoints, g.Nz))
    SemiLagrangianWorkspace(z(), z(), z(), z(), z(), z(), z(), ArrayType(zeros(FT, g.npoints, g.Nz, ntr)), ArrayType(zeros(Float64, 1, 4max(ntr, 1))), ArrayType(zeros(Float64, g.npoints, 4max(ntr, 1))))
end


"""
    SemiLagrangianGeometry(grid::ColumnGrid; FT = eltype(grid), ArrayType = Array, radius = grid.radius)

Geometry of the semi-Lagrangian kernels for the columns of a spectral column grid. The points are in the order of
the grid's columns: RingGrids ring order, the same as `spectral_column_grid`. Levels follow the kernel convention,
k = 1 at the top, with σ the layer centres and dσ the layer thicknesses from the grid's σ faces. Breeze's own level
order (k = 1 at the ground) is reversed by the stepper when it packs and unpacks fields.
"""
function SemiLagrangianGeometry(grid::ColumnGrid; FT = eltype(grid), ArrayType = Array, radius = grid.radius,
                                σ_faces_ground_first = 1 .- collect(Float64, Array(Oceananigans.Grids.znodes(on_architecture(CPU(), grid), Face()))),
                                layer_AB = nothing)
    columns = grid.conformal_mapping
    spectral_grid = speedy_spectral_grid(CPU(), FT, columns, size(grid, 3))
    columns.octahedral || throw(ArgumentError("SemiLagrangianGeometry: only the octahedral Gaussian grid is supported"))
    σ_faces = reverse(collect(Float64, σ_faces_ground_first))  # top → ground
    σ = [(σ_faces[k] + σ_faces[k + 1]) / 2 for k in 1:length(σ_faces) - 1]
    dσ = diff(σ_faces)
    # layer_AB = (ΔA, ΔB) top → ground for hybrid grids, so the fixer conserves Σ (ΔA + ΔB pˢ) q
    dA, dB = isnothing(layer_AB) ? (zeros(length(dσ)), dσ) : layer_AB
    return SemiLagrangianGeometry(spectral_grid.grid.nlat_half, σ, dσ; ArrayType, FT, radius, dA, dB)
end
