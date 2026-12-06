#####
##### A batched spherical harmonic transform for the column grid
#####
##### The transform of SpeedyTransforms factored in its Legendre and Fourier parts, each one kernel for
##### all the columns (layers × fields) of a pass:
#####
#####   analysis  (grid → spectral):  a discrete Fourier transform of every ring (one thread per ring,
#####                                 order and column), then the Legendre quadrature (one thread per
#####                                 harmonic and column);
#####   synthesis (spectral → grid):  the Legendre sums (one thread per ring, order and column), then
#####                                 the Fourier sums (one thread per grid point and column).
#####
##### The rings are transformed with their discrete Fourier sums, truncated at the orders the Legendre
##### transform keeps, in place of FFTs: at the truncations of a climate model (T42–T127) a ring has
##### 20–400 points and the cost of launching an FFT per ring length exceeds that of the sums. The
##### arithmetic is that of SpeedyTransforms' `SpectralTransform` (same polynomials, quadrature weights
##### and truncation of the orders per ring), so that the two agree to rounding.
#####

using Oceananigans.Architectures: device

# Mutable for its scratch, which `ensure_columns!` widens when a pass has more columns
mutable struct BatchedSpectralTransform{FT, V, VC, VI, MI, M, MC, GT}
    npoints :: Int
    nlat_half :: Int
    nharmonics :: Int
    nrows :: Int                    # (ring, order) pairs of a hemisphere within the truncation
    max_columns :: Int
    lmax :: Int                     # 1-based last degree of the spectrum
    radius :: FT

    polynomials_transposed :: V     # Legendre polynomials, (ring, harmonic) flattened
    quadrature_polynomials :: M     # Legendre polynomials times the solid angle of a point, (harmonic, ring)
    synthesis_weights :: V          # per row: 1 for the zonal mean and the Nyquist order, else 2
    row_indices :: MI               # 5 × nrows, ordered by order then ring: ring, order, harmonic offset, degrees, Fourier row
    harmonic_indices :: MI          # 4 × nharmonics: order, parity sign, first row, last row
    point_rings :: VI               # the ring of each grid point
    ring_indices :: MI              # 5 × nlat: first point - 1, points, Fourier row offset, orders, twiddle offset
    fourier_rows :: MI              # 2 × 2nrows, ordered by ring then order: ring, order (0-based)
    quarter_points :: MI            # 2 × (npoints / 4 + nlat): ring, and point (0-based) of its first quarter
    folded :: Bool                  # whether every ring has a multiple of four points
    twiddles :: VC                  # exp(2πi t / nlon) of every northern ring
    coslat⁻¹ :: M                   # npoints × 1
    mean_polynomial :: FT           # the Legendre polynomial of the harmonic l = 0, the same on every ring
    gradients :: GT                 # recursion factors of the spectral derivatives, per harmonic
    degrees :: VI                   # 1-based degree of each harmonic
    orders :: VI                    # 1-based order of each harmonic

    fourier :: MC                   # scratch: 2nrows × max_columns (north, then south)
    spectral :: MC                  # nharmonics × max_columns
    spectral_work :: MC             # nharmonics × max_columns
    grid :: M                       # npoints × max_columns: the input of a pass, and the output of the stage passes
    derivatives :: M                # npoints × max_columns: the horizontal derivatives of the current state

    fourier_plans :: Any            # `FourierPlans` of the Fourier stage with FFTs, built at their first use, or nothing
    fourier_plans_failed :: Bool    # the FFT plans of the architecture could not be built: the Fourier sums are used
    water_fill_scalings :: Any      # per density of water, the steps whose fill has scaled all of it, or nothing
end

Base.summary(::BatchedSpectralTransform) = "BatchedSpectralTransform"
Adapt.adapt_structure(to, ::BatchedSpectralTransform) = nothing

"""
    ensure_columns!(T, ncolumns)

Widen the scratch of `T` to `ncolumns` columns if it has fewer: the passes of a model with water
transform two more fields of every layer per density of water, whose number the operator does not
know when it is built. The contents of the scratch are not kept.
"""
function ensure_columns!(T::BatchedSpectralTransform, ncolumns)
    ncolumns ≤ T.max_columns && return nothing
    widened(a) = fill!(similar(a, size(a, 1), ncolumns), 0)
    T.fourier = widened(T.fourier)
    T.spectral = widened(T.spectral)
    T.spectral_work = widened(T.spectral_work)
    T.grid = widened(T.grid)
    T.derivatives = widened(T.derivatives)
    T.fourier_plans = nothing
    T.max_columns = ncolumns
    return nothing
end

gradient_data(x::Array) = x
gradient_data(x) = Array(x.data)

function BatchedSpectralTransform(arch, FT, columns::SpectralColumns, max_columns; radius)
    spectral_grid = speedy_spectral_grid(CPU(), Float64, columns, 1)
    S = SpectralTransform(spectral_grid)

    nlat_half = S.grid.nlat_half
    nlat = S.nlat
    nlat == 2nlat_half || throw(ArgumentError("The batched spectral transform needs a grid with an even number of rings"))
    all(o -> o ≈ 1, S.lon_offsets) || throw(ArgumentError("The batched spectral transform needs rings that start at the prime meridian"))

    rings = S.rings
    nlons = S.nlons
    npoints = last(rings[end])
    l_indices = Array(S.spectrum.l_indices)
    m_indices = Array(S.spectrum.m_indices)
    nharmonics = length(l_indices)
    mmax = S.spectrum.mmax
    P = Array(S.legendre_polynomials.data)                      # nharmonics × nlat_half
    ΔΩ = Array(S.solid_angles)

    norders = S.mmax_truncation .+ 1                            # orders kept on each northern ring
    fourier_offsets = cumsum(norders) .- norders
    nrows = sum(norders)

    # Rows ordered by order then ring: neighbouring threads of the Legendre synthesis hold neighbouring rings
    row_indices = zeros(Int32, 5, nrows)
    synthesis_weights = zeros(Float64, nrows)
    first_row = zeros(Int32, mmax)
    last_row = fill(Int32(-1), mmax)
    r = 0
    for m in 1:mmax
        harmonics = findall(==(m), m_indices)
        first_row[m] = r + 1
        for j in 1:nlat_half
            m ≤ norders[j] || continue
            r += 1
            row_indices[:, r] .= (j, m, first(harmonics) - 1, length(harmonics), fourier_offsets[j] + m)
            nyquist = 2(m - 1) == nlons[j]
            synthesis_weights[r] = (m == 1 || nyquist) ? 1 : 2
        end
        last_row[m] = r
    end

    harmonic_indices = zeros(Int32, 4, nharmonics)
    for lm in 1:nharmonics
        l, m = l_indices[lm], m_indices[lm]
        harmonic_indices[:, lm] .= (m, iseven(l - m) ? 1 : -1, first_row[m], last_row[m])
    end

    twiddle_offsets = cumsum(nlons) .- nlons
    twiddles = zeros(ComplexF64, sum(nlons))
    for j in 1:nlat_half, t in 0:nlons[j]-1
        twiddles[twiddle_offsets[j] + t + 1] = cispi(2t / nlons[j])
    end

    point_rings = zeros(Int32, npoints)
    ring_indices = zeros(Int32, 5, nlat)
    fourier_rows = zeros(Int32, 2, 2nrows)
    coslat⁻¹ = zeros(Float64, npoints, 1)
    latd = RingGrids.get_latd(S.grid)
    for j in 1:nlat
        south = j > nlat_half
        jⁿ = south ? nlat - j + 1 : j
        length(rings[j]) == nlons[jⁿ] || error("The rings of the grid are not symmetric about the equator")
        offset = fourier_offsets[jⁿ] + (south ? nrows : 0)
        ring_indices[:, j] .= (first(rings[j]) - 1, nlons[jⁿ], offset, norders[jⁿ], twiddle_offsets[jⁿ])
        point_rings[rings[j]] .= j
        coslat⁻¹[rings[j]] .= inv(cosd(latd[j]))
        for m in 1:norders[jⁿ]
            fourier_rows[:, offset + m] .= (j, m - 1)
        end
    end

    # The first quarter of each ring, both ends included: the Fourier sums of the four points
    # ±λ and π ± λ share their cosines and sines up to signs
    folded = all(n -> n % 4 == 0, nlons)
    quarter_points = zeros(Int32, 2, folded ? sum(n -> n ÷ 4 + 1, nlons) * 2 : 0)
    if folded
        Q = 0
        for j in 1:nlat, i in 0:(length(rings[j]) ÷ 4)
            Q += 1
            quarter_points[:, Q] .= (j, i)
        end
    end

    quadrature_polynomials = P .* reshape(ΔΩ[1:nlat_half], 1, nlat_half)
    polynomials_transposed = vec(permutedims(P))

    G = S.gradients
    gradient_names = (:grad_x_vordiv, :grad_y_vordiv1, :grad_y_vordiv2, :grad_y1, :grad_y2,
                      :vordiv_to_uv_x, :vordiv_to_uv1, :vordiv_to_uv2)
    on_device(x) = on_architecture(arch, x)
    real_array(x) = on_device(FT.(x))
    gradients = NamedTuple{gradient_names}(Tuple(real_array(vec(gradient_data(getproperty(G, name)))) for name in gradient_names))

    CT = Complex{FT}
    return BatchedSpectralTransform(npoints, nlat_half, nharmonics, nrows, max_columns, S.spectrum.lmax, convert(FT, radius),
                                    real_array(polynomials_transposed), real_array(quadrature_polynomials),
                                    real_array(synthesis_weights), on_device(row_indices), on_device(harmonic_indices),
                                    on_device(point_rings), on_device(ring_indices), on_device(fourier_rows),
                                    on_device(quarter_points), folded,
                                    on_device(convert(Vector{CT}, twiddles)), real_array(coslat⁻¹), convert(FT, P[1, 1]), gradients,
                                    on_device(convert(Vector{Int32}, l_indices)), on_device(convert(Vector{Int32}, m_indices)),
                                    on_device(zeros(CT, 2nrows, max_columns)),
                                    on_device(zeros(CT, nharmonics, max_columns)),
                                    on_device(zeros(CT, nharmonics, max_columns)),
                                    on_device(zeros(FT, npoints, max_columns)),
                                    on_device(zeros(FT, npoints, max_columns)),
                                    nothing, false, nothing)
end

#####
##### The kernels of the transform
#####

@inline muladd_complex(x::Real, z::Complex, a::Complex) = Complex(muladd(x, real(z), real(a)), muladd(x, imag(z), imag(a)))

# One thread per (ring, order) of both hemispheres and column: the discrete Fourier sum of the ring
@kernel inbounds = true function _fourier_analysis!(F, f, fourier_rows, ring_indices, twiddles)
    R, c = @index(Global, NTuple)
    j = fourier_rows[1, R]
    m = fourier_rows[2, R]
    first_point = ring_indices[1, j]
    n = ring_indices[2, j]
    twiddle_offset = ring_indices[5, j]

    FT = eltype(f)
    a = zero(FT)
    b = zero(FT)
    t = zero(n)
    for i in 1:n
        w = twiddles[twiddle_offset + t + 1]
        x = f[first_point + i, c]
        a = muladd(x, real(w), a)
        b = muladd(x, imag(w), b)
        t += m
        t -= ifelse(t ≥ n, n, zero(n))
    end

    F[R, c] = Complex(a, -b)
end

# The same sum on a ring of 4q points, a quarter of the terms: the points i, n - i, n/2 - i and n/2 + i
# share cos(m λᵢ) and sin(m λᵢ) up to the parity of the order
@kernel inbounds = true function _folded_fourier_analysis!(F, f, fourier_rows, ring_indices, twiddles)
    R, c = @index(Global, NTuple)
    j = fourier_rows[1, R]
    m = fourier_rows[2, R]
    p₀ = ring_indices[1, j] + 1
    n = ring_indices[2, j]
    twiddle_offset = ring_indices[5, j]
    h = n >> 1
    q = n >> 2

    FT = eltype(f)
    s = ifelse(iseven(m), one(FT), -one(FT))
    a = f[p₀, c] + s * f[p₀ + h, c]
    b = zero(FT)
    t = zero(n)
    for i in 1:q-1
        t += m
        t -= ifelse(t ≥ n, n, zero(n))
        w = twiddles[twiddle_offset + t + 1]
        x₁ = f[p₀ + i, c]
        x₂ = f[p₀ + n - i, c]
        x₃ = f[p₀ + h - i, c]
        x₄ = f[p₀ + h + i, c]
        a = muladd((x₁ + x₂) + s * (x₃ + x₄), real(w), a)
        b = muladd((x₁ - x₂) - s * (x₃ - x₄), imag(w), b)
    end

    # The quarter points, of angle m π / 2
    t += m
    t -= ifelse(t ≥ n, n, zero(n))
    w = twiddles[twiddle_offset + t + 1]
    x₁ = f[p₀ + q, c]
    x₂ = f[p₀ + 3q, c]
    a = muladd(x₁ + x₂, real(w), a)
    b = muladd(x₁ - x₂, imag(w), b)

    F[R, c] = Complex(a, -b)
end

# One thread per harmonic and column: the Gaussian quadrature over the rings that keep its order
@kernel inbounds = true function _legendre_analysis!(spectral, F, quadrature_polynomials, harmonic_indices, row_indices, nrows)
    lm, c = @index(Global, NTuple)
    sign = convert(real(eltype(F)), harmonic_indices[2, lm])

    s = zero(eltype(spectral))
    for r in harmonic_indices[3, lm]:harmonic_indices[4, lm]
        j = row_indices[1, r]
        R = row_indices[5, r]
        z = muladd_complex(sign, F[R + nrows, c], F[R, c])
        s = muladd_complex(quadrature_polynomials[lm, j], z, s)
    end

    spectral[lm, c] = s
end

# One thread per (ring, order) of a hemisphere and column: the Legendre sums of the northern ring and
# of its mirror image, from the sums over the harmonics that are even and odd about the equator
@kernel inbounds = true function _legendre_synthesis!(g, spectral, polynomials_transposed, row_indices, synthesis_weights,
                                                      nlat_half, nrows)
    r, c = @index(Global, NTuple)
    j = row_indices[1, r]
    offset = row_indices[3, r]
    ndegrees = row_indices[4, r]
    R = row_indices[5, r]

    odd_length = isodd(ndegrees)
    npairs = ndegrees - odd_length

    even = zero(eltype(g))
    odd = zero(eltype(g))
    p = offset * nlat_half + j
    l = one(ndegrees)
    while l < npairs
        even = muladd_complex(polynomials_transposed[p], spectral[offset + l, c], even)
        odd = muladd_complex(polynomials_transposed[p + nlat_half], spectral[offset + l + 1, c], odd)
        p += 2nlat_half
        l += 2
    end

    if odd_length
        even = muladd_complex(polynomials_transposed[p], spectral[offset + ndegrees, c], even)
    end

    w = synthesis_weights[r]
    g[R, c] = w * (even + odd)
    g[R + nrows, c] = w * (even - odd)
end

# One thread per grid point and column: the Fourier sum over the orders its ring keeps
@kernel inbounds = true function _fourier_synthesis!(f, g, point_rings, ring_indices, twiddles)
    p, c = @index(Global, NTuple)
    j = point_rings[p]
    first_point = ring_indices[1, j]
    n = ring_indices[2, j]
    row_offset = ring_indices[3, j]
    norders = ring_indices[4, j]
    twiddle_offset = ring_indices[5, j]
    i = convert(typeof(n), p - 1) - first_point

    s = zero(eltype(f))
    t = zero(n)
    for m in 1:norders
        w = twiddles[twiddle_offset + t + 1]
        z = g[row_offset + m, c]
        s = muladd(real(z), real(w), s)
        s = muladd(-imag(z), imag(w), s)
        t += i
        t -= ifelse(t ≥ n, n, zero(n))
    end

    f[p, c] = s
end

# One thread per point of the first quarter of a ring and column: the Fourier sums of the four points
# i, n - i, n/2 - i and n/2 + i, from the sums over the even and the odd orders
@kernel inbounds = true function _folded_fourier_synthesis!(f, g, quarter_points, ring_indices, twiddles)
    Q, c = @index(Global, NTuple)
    j = quarter_points[1, Q]
    i = quarter_points[2, Q]
    p₀ = ring_indices[1, j] + 1
    n = ring_indices[2, j]
    row_offset = ring_indices[3, j]
    norders = ring_indices[4, j]
    twiddle_offset = ring_indices[5, j]
    h = n >> 1

    FT = eltype(f)
    Aᵉ = zero(FT)
    Aᵒ = zero(FT)
    Bᵉ = zero(FT)
    Bᵒ = zero(FT)
    t = zero(n)
    m = one(norders)
    while m < norders
        w = twiddles[twiddle_offset + t + 1]
        z = g[row_offset + m, c]
        Aᵉ = muladd(real(z), real(w), Aᵉ)
        Bᵉ = muladd(imag(z), imag(w), Bᵉ)
        t += i
        t -= ifelse(t ≥ n, n, zero(n))

        w = twiddles[twiddle_offset + t + 1]
        z = g[row_offset + m + 1, c]
        Aᵒ = muladd(real(z), real(w), Aᵒ)
        Bᵒ = muladd(imag(z), imag(w), Bᵒ)
        t += i
        t -= ifelse(t ≥ n, n, zero(n))
        m += 2
    end

    if isodd(norders)
        w = twiddles[twiddle_offset + t + 1]
        z = g[row_offset + norders, c]
        Aᵉ = muladd(real(z), real(w), Aᵉ)
        Bᵉ = muladd(imag(z), imag(w), Bᵉ)
    end

    A⁺ = Aᵉ + Aᵒ
    A⁻ = Aᵉ - Aᵒ
    B⁺ = Bᵉ + Bᵒ
    B⁻ = Bᵉ - Bᵒ
    f[p₀ + i, c] = A⁺ - B⁺
    f[p₀ + ifelse(i == 0, zero(n), n - i), c] = A⁺ + B⁺
    f[p₀ + h - i, c] = A⁻ + B⁻
    f[p₀ + h + i, c] = A⁻ - B⁻
end

const transform_workgroup = 256

launch_transform_kernel!(arch, kernel!, ndrange, args...) =
    (kernel!(device(arch), transform_workgroup)(args...; ndrange); nothing)

#####
##### The Fourier stage with FFTs, for high truncations
#####
##### The Fourier sums of the kernels above cost O(points × orders) per column, the FFT of a ring
##### O(points log points), but the FFTs need one plan per ring length and each plan one launch for all
##### the columns of its two rings: the sums win where the launches dominate (to about T170 with the
##### fields of 49 layers on an H100, measured), the FFTs above. The rings are gathered into one buffer
##### and the kept orders scattered from another by one kernel each.
#####

const AbstractFFTs = SpeedyWeather.SpeedyTransforms.AbstractFFTs

# Internal benchmarking switch (not public API): the Fourier stage of the batched transform is :dft (the
# Fourier sums), :fft, or :auto, which takes the faster of the two for the truncation and the number of
# columns of a pass (`uses_fourier_plans`)
const FOURIER_STAGE = Ref(:auto)

mutable struct FourierPlans{R, C, RB, CB, PF, PB, MI, MO}
    columns :: Int          # the columns of a hemisphere in a block: the plans transform them all
    real :: R               # the rings: for each ring length a block of points × 2columns (north, then south)
    complex :: C            # their orders: for each ring length a block of (points ÷ 2 + 1) × 2columns
    real_blocks :: RB       # the blocks, as matrices that share the memory of `real` and `complex`
    complex_blocks :: CB
    forward :: PF           # a real-to-complex plan per ring length
    backward :: PB          # a complex-to-real plan per ring length
    block_offsets :: MI     # 2 × nlat_half: the offsets of the blocks in `real` and in `complex`
    order_indices :: MO     # 2 × orders of all blocks of a column: northern ring, order (0-based)
end

function FourierPlans(T::BatchedSpectralTransform, columns)
    ring_indices = Array(T.ring_indices)
    nlons = [Int(ring_indices[2, j]) for j in 1:T.nlat_half]
    nfreqs = nlons .÷ 2 .+ 1
    real_lengths = nlons .* 2columns
    complex_lengths = nfreqs .* 2columns
    real_offsets = cumsum(real_lengths) .- real_lengths
    complex_offsets = cumsum(complex_lengths) .- complex_lengths

    real = fill!(similar(T.grid, sum(real_lengths)), 0)
    complex = fill!(similar(T.fourier, sum(complex_lengths)), 0)
    block(a, offset, n) = reshape(view(a, offset+1:offset+n*2columns), n, 2columns)
    real_blocks = [block(real, real_offsets[j], nlons[j]) for j in 1:T.nlat_half]
    complex_blocks = [block(complex, complex_offsets[j], nfreqs[j]) for j in 1:T.nlat_half]
    forward = [AbstractFFTs.plan_rfft(b, 1) for b in real_blocks]
    backward = [AbstractFFTs.plan_brfft(b, n, 1) for (b, n) in zip(complex_blocks, nlons)]

    block_offsets = permutedims(hcat(real_offsets, complex_offsets))
    order_indices = zeros(Int32, 2, sum(nfreqs))
    q = 0
    for j in 1:T.nlat_half, m in 0:nfreqs[j]-1
        q += 1
        order_indices[:, q] .= (j, m)
    end

    on_device(x) = copyto!(similar(T.ring_indices, eltype(x), size(x)), x)
    return FourierPlans(columns, real, complex, real_blocks, complex_blocks, forward, backward,
                        on_device(block_offsets), on_device(order_indices))
end

# Seconds on an H100 (measured at T255 and T341 with 392 columns): the Fourier sums of a column, which
# grow as the cube of the truncation, against a launch per ring length and the gather and the scatter
function uses_fourier_plans(T, arch, ncolumns)
    kind = FOURIER_STAGE[]
    kind === :dft && return false
    kind === :fft && return true
    kind === :auto || throw(ArgumentError("FOURIER_STAGE must be :auto, :dft or :fft, got :$kind"))
    arch isa CPU && return false
    sums = 2.2e-5 * (T.nlat_half / 192)^3 * ncolumns
    plans = 1.2e-5 * T.nlat_half + 3e-4
    return sums > plans
end

# The plans of the transform, or nothing where the Fourier sums are to be used
function fourier_plans(T, arch, ncolumns)
    (T.fourier_plans_failed || !uses_fourier_plans(T, arch, ncolumns)) && return nothing
    plans = T.fourier_plans
    if isnothing(plans)
        try
            plans = FourierPlans(T, T.max_columns)
        catch err
            # No FFT of the arrays of the architecture (on a GPU, its FFT package is not loaded)
            @warn "The batched spectral transform could not plan FFTs and uses its Fourier sums" exception = err maxlog = 1
            T.fourier_plans_failed = true
            return nothing
        end
        T.fourier_plans = plans
    end
    return plans
end

# The northern ring of the ring length of ring j, and whether j is in the southern hemisphere
@inline function block_position(j, nlat, ring_indices)
    south = j > nlat ÷ 2
    return ifelse(south, nlat + 1 - j, j), south
end

# One thread per grid point and column: the point to its place in the block of its ring length
@kernel inbounds = true function _gather_rings!(B, f, point_rings, ring_indices, block_offsets, nlat, C)
    p, c = @index(Global, NTuple)
    j = Int(point_rings[p])
    jⁿ, south = block_position(j, nlat, ring_indices)
    n = Int(ring_indices[2, j])
    i = p - 1 - Int(ring_indices[1, j])
    column = c - 1 + ifelse(south, C, 0)
    B[block_offsets[1, jⁿ] + column * n + i + 1] = f[p, c]
end

@kernel inbounds = true function _scatter_rings!(f, B, point_rings, ring_indices, block_offsets, nlat, C)
    p, c = @index(Global, NTuple)
    j = Int(point_rings[p])
    jⁿ, south = block_position(j, nlat, ring_indices)
    n = Int(ring_indices[2, j])
    i = p - 1 - Int(ring_indices[1, j])
    column = c - 1 + ifelse(south, C, 0)
    f[p, c] = B[block_offsets[1, jⁿ] + column * n + i + 1]
end

# One thread per (ring, order) of both hemispheres and column: the orders that the ring keeps
@kernel inbounds = true function _scatter_orders!(F, Z, fourier_rows, ring_indices, block_offsets, nlat, C)
    R, c = @index(Global, NTuple)
    j = Int(fourier_rows[1, R])
    m = Int(fourier_rows[2, R])
    jⁿ, south = block_position(j, nlat, ring_indices)
    nfreq = Int(ring_indices[2, j]) ÷ 2 + 1
    column = c - 1 + ifelse(south, C, 0)
    F[R, c] = Z[block_offsets[2, jⁿ] + column * nfreq + m + 1]
end

# One thread per order of a ring length and column, for its two rings: the coefficients of the
# complex-to-real transform, which sums both signs of an order, from those of the Fourier sum of the
# synthesis, which carry the weight 2 of the orders that are neither the mean nor the Nyquist order
@kernel inbounds = true function _gather_orders!(Z, g, order_indices, ring_indices, block_offsets, nlat, C)
    q, c = @index(Global, NTuple)
    jⁿ = Int(order_indices[1, q])
    m = Int(order_indices[2, q])
    n = Int(ring_indices[2, jⁿ])
    nfreq = n ÷ 2 + 1
    kept = m < ring_indices[4, jⁿ]
    unpaired = (m == 0) | (2m == n)
    for hemisphere in 0:1
        j = ifelse(hemisphere == 0, jⁿ, nlat + 1 - jⁿ)
        row = ifelse(kept, Int(ring_indices[3, j]) + m + 1, 1)
        z = g[row, c]
        z = ifelse(unpaired, Complex(real(z), zero(real(z))), z / 2)
        column = c - 1 + hemisphere * C
        Z[block_offsets[2, jⁿ] + column * nfreq + m + 1] = ifelse(kept, z, zero(z))
    end
end

function fourier_analysis!(F, f, T, plans::FourierPlans, arch, ncolumns)
    nlat = 2T.nlat_half
    launch_transform_kernel!(arch, _gather_rings!, (T.npoints, ncolumns),
                             plans.real, f, T.point_rings, T.ring_indices, plans.block_offsets, nlat, plans.columns)
    for j in 1:T.nlat_half
        SpeedyWeather.LinearAlgebra.mul!(plans.complex_blocks[j], plans.forward[j], plans.real_blocks[j])
    end
    launch_transform_kernel!(arch, _scatter_orders!, (2T.nrows, ncolumns),
                             F, plans.complex, T.fourier_rows, T.ring_indices, plans.block_offsets, nlat, plans.columns)
    return nothing
end

function fourier_analysis!(F, f, T, ::Nothing, arch, ncolumns)
    kernel! = T.folded ? _folded_fourier_analysis! : _fourier_analysis!
    launch_transform_kernel!(arch, kernel!, (2T.nrows, ncolumns), F, f, T.fourier_rows, T.ring_indices, T.twiddles)
    return nothing
end

function fourier_synthesis!(f, F, T, plans::FourierPlans, arch, ncolumns)
    nlat = 2T.nlat_half
    launch_transform_kernel!(arch, _gather_orders!, (size(plans.order_indices, 2), ncolumns),
                             plans.complex, F, plans.order_indices, T.ring_indices, plans.block_offsets, nlat, plans.columns)
    for j in 1:T.nlat_half
        SpeedyWeather.LinearAlgebra.mul!(plans.real_blocks[j], plans.backward[j], plans.complex_blocks[j])
    end
    launch_transform_kernel!(arch, _scatter_rings!, (T.npoints, ncolumns),
                             f, plans.real, T.point_rings, T.ring_indices, plans.block_offsets, nlat, plans.columns)
    return nothing
end

function fourier_synthesis!(f, F, T, ::Nothing, arch, ncolumns)
    if T.folded
        launch_transform_kernel!(arch, _folded_fourier_synthesis!, (size(T.quarter_points, 2), ncolumns),
                                 f, F, T.quarter_points, T.ring_indices, T.twiddles)
    else
        launch_transform_kernel!(arch, _fourier_synthesis!, (T.npoints, ncolumns),
                                 f, F, T.point_rings, T.ring_indices, T.twiddles)
    end
    return nothing
end

"""
    analysis!(spectral, f, T, arch, ncolumns)

Transform the first `ncolumns` columns of the grid values `f` (points × columns) to the spherical
harmonic coefficients `spectral` (harmonics × columns).
"""
function analysis!(spectral, f, T::BatchedSpectralTransform, arch, ncolumns)
    fourier_analysis!(T.fourier, f, T, fourier_plans(T, arch, ncolumns), arch, ncolumns)
    launch_transform_kernel!(arch, _legendre_analysis!, (T.nharmonics, ncolumns),
                             spectral, T.fourier, T.quadrature_polynomials, T.harmonic_indices, T.row_indices, T.nrows)
    return nothing
end

"""
    synthesis!(f, spectral, T, arch, ncolumns)

Transform the first `ncolumns` columns of the spherical harmonic coefficients `spectral` to the grid
values `f`.
"""
function synthesis!(f, spectral, T::BatchedSpectralTransform, arch, ncolumns)
    launch_transform_kernel!(arch, _legendre_synthesis!, (T.nrows, ncolumns),
                             T.fourier, spectral, T.polynomials_transposed, T.row_indices, T.synthesis_weights,
                             T.nlat_half, T.nrows)
    fourier_synthesis!(f, T.fourier, T, fourier_plans(T, arch, ncolumns), arch, ncolumns)
    return nothing
end

#####
##### The spectral derivatives of SpeedyTransforms, harmonic by harmonic
#####

# The neighbours of a harmonic in degree, wrapped at the ends of the spectrum, where their factors vanish
@inline previous_harmonic(lm, nharmonics) = ifelse(lm == 1, nharmonics, lm - 1)
@inline next_harmonic(lm, nharmonics) = ifelse(lm == nharmonics, one(lm), lm + 1)

# The terms of the divergence and the curl of the vector whose components over cos φ have the
# coefficients u and v, in the columns cu and cv: i m u, and the two terms of the meridional derivative of v
@inline function vector_derivative_terms(u, v, lm, cu, cv, G, nharmonics)
    first_harmonic = lm == 1
    @inbounds begin
        z = u[lm, cu]
        m = G.grad_x_vordiv[lm]
        ∂λ = Complex(-m * imag(z), m * real(z))
        ∂θ⁻ = G.grad_y_vordiv1[lm] * v[previous_harmonic(lm, nharmonics), cv]
        ∂θ⁺ = G.grad_y_vordiv2[lm] * v[next_harmonic(lm, nharmonics), cv]
    end
    ∂λ = ifelse(first_harmonic, zero(∂λ), ∂λ)
    ∂θ⁻ = ifelse(first_harmonic, zero(∂θ⁻), ∂θ⁻)
    return ∂λ, ∂θ⁻, ∂θ⁺
end

@inline function spectral_divergence(u, v, lm, cu, cv, G, nharmonics)
    ∂λ, ∂θ⁻, ∂θ⁺ = vector_derivative_terms(u, v, lm, cu, cv, G, nharmonics)
    return ifelse(lm == nharmonics, zero(∂λ), ∂λ - ∂θ⁻ + ∂θ⁺)
end

@inline function spectral_curl(u, v, lm, cu, cv, G, nharmonics)
    ∂λ, ∂θ⁻, ∂θ⁺ = vector_derivative_terms(v, u, lm, cv, cu, G, nharmonics)
    return ifelse(lm == nharmonics, zero(∂λ), ∂λ + ∂θ⁻ - ∂θ⁺)
end

# A scalar below the last degree of the spectrum (see `truncate_last_degree!`)
@inline truncated_scalar(p, lm, c, degrees, lmax) = @inbounds ifelse(degrees[lm] < lmax, p[lm, c], zero(eltype(p)))

# The gradient of the scalar in column c, kept below the last degree
@inline function spectral_gradient(p, lm, c, G, degrees, orders, lmax, nharmonics)
    FT = real(eltype(p))
    lm⁻ = previous_harmonic(lm, nharmonics)
    lm⁺ = next_harmonic(lm, nharmonics)
    @inbounds begin
        m = convert(FT, orders[lm] - 1)
        z = truncated_scalar(p, lm, c, degrees, lmax)
        ∂λ = Complex(-m * imag(z), m * real(z))
        ∂θ⁻ = G.grad_y1[lm] * truncated_scalar(p, lm⁻, c, degrees, lmax)
        ∂θ⁺ = G.grad_y2[lm] * truncated_scalar(p, lm⁺, c, degrees, lmax)
    end
    ∂θ⁻ = ifelse(lm == 1, zero(∂θ⁻), ∂θ⁻)
    ∂θ⁺ = ifelse(lm == nharmonics, zero(∂θ⁺), ∂θ⁺)
    return ∂λ, ∂θ⁻ + ∂θ⁺
end

# The coefficients of (u, v) cos φ of the flow whose vorticity and divergence are given at the
# harmonic and at its neighbours in degree (`UV_from_vordiv!`), on the unit sphere
@inline function velocity_from_vorticity_divergence(ζ⁻, ζ, ζ⁺, δ⁻, δ, δ⁺, lm, G, degrees, lmax)
    @inbounds begin
        l = degrees[lm]
        first_harmonic = lm == 1
        second_last_row = (l == lmax - 1) & !first_harmonic
        last_row = (l == lmax) & !first_harmonic

        a = G.vordiv_to_uv1[lm]
        a = ifelse(first_harmonic, zero(a), a)
        b = G.vordiv_to_uv2[lm]
        b = ifelse(second_last_row | last_row, zero(b), b)
        x = G.vordiv_to_uv_x[lm]
        x = ifelse(last_row, zero(x), x)
    end

    ∂ζθ = muladd(b, ζ⁺, -a * ζ⁻)
    ∂δθ = muladd(a, δ⁻, -b * δ⁺)
    U = Complex(-x * imag(δ), x * real(δ)) + ∂ζθ
    V = Complex(-x * imag(ζ), x * real(ζ)) + ∂δθ
    return U, V
end
