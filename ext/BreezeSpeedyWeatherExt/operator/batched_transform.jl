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

"""
    BatchedSpectralTransform

The spherical harmonic transform of the spectral dynamics: SpeedyTransforms' transform factored in its
Fourier and Legendre parts, each one kernel for all the layers and fields of a pass. It is the
`transform` of the horizontal operator of a model (`model.dynamics.horizontal_operator.transform`).

It can be passed wherever a SpeedyWeather transform is expected in `SpeedyTransforms.transform!`
(spectral → grid and grid → spectral, with or without explicit scratch memory) and `transform`: those
calls go to the plain `SpeedyTransforms.SpectralTransform` it was built for (see
[`speedy_transform`](@ref)), built the first time it is needed and kept.
"""
BatchedSpectralTransform

# The scratch of a transform, mutable so that `ensure_columns!` can widen it when a pass has more columns
mutable struct BatchedTransformScratch{M, MC, FP, MS, W}
    max_columns :: Int
    fourier :: MC                   # 2nrows × max_columns (north, then south)
    spectral :: MC                  # nharmonics × max_columns
    spectral_work :: MC             # nharmonics × max_columns
    grid :: M                       # npoints × max_columns: the input of a pass, and the output of the stage passes
    derivatives :: M                # npoints × max_columns: the horizontal derivatives of the current state
    fourier_plans :: FP             # `FourierPlans`, of max_columns columns where a pass uses them, or nothing (`planned_fourier_stage`)
    water_fill_scalings :: MS       # 1 × densities of water: the steps whose fill has scaled all the water of each
    workspaces :: W                 # `EndOfStepWorkspaces`: small device arrays of the end of a step, kept so that a step allocates none
end


struct BatchedSpectralTransform{FT, V, VC, VI, MI, M, GT, S, SG}
    npoints :: Int
    nlat_half :: Int
    nharmonics :: Int
    nrows :: Int                    # (ring, order) pairs of a hemisphere within the truncation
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
    gradients :: GT                 # recursion factors of the spectral derivatives, per harmonic
    degrees :: VI                   # 1-based degree of each harmonic
    orders :: VI                    # 1-based order of each harmonic

    fourier_stage :: Symbol         # :dft, :fft or :auto (see `FOURIER_STAGE`), fixed when the transform is built
    scratch :: S

    for_spectral_grid :: SG         # the SpectralGrid of SpeedyWeather the transform is for
    speedy :: Base.RefValue{Any}    # its `SpectralTransform`, built when first needed (`speedy_transform`)
end

Base.summary(::BatchedSpectralTransform) = "BatchedSpectralTransform"
Adapt.adapt_structure(to, ::BatchedSpectralTransform) = nothing

# The device arrays of the end of a step (fused mass fixer, dry-air carry, water fill, projection means),
# one concretely typed field per use. Their sizes depend on the number of levels and of transported
# densities, which the transform does not know when it is built: each field starts empty and is sized
# by `workspace` at its first use (then the same array every step), as `ensure_columns!` widens the scratch.
mutable struct EndOfStepWorkspaces{FT, M2, M3}
    projection_mean :: M2
    projection_mean_weighted :: M2
    surface_mean :: M2
    surface_mean_weighted :: M2
    area_mean :: M2
    area_mean_weighted :: M2
    area_total :: M2
    level_mean_weighted :: M2
    level_mean_sums :: M2
    scalar_mean_weighted :: M2
    scalar_means :: M2
    area_sum :: FT                  # zero until first computed
    fixer_rows_before :: M3
    fixer_blocks_before :: M3
    fixer_sums_before :: M3
    fixer_rows_after :: M3
    fixer_blocks_after :: M3
    fixer_sums_after :: M3
    fixer_blocks :: M3
    fixer_sums :: M3
    fixer_corrections :: M2
    carry_rows :: M3
    carry_blocks :: M3
    carry_sums :: M3
    fill_left :: M2
    fill_totals :: M2
end

function EndOfStepWorkspaces(like::AbstractMatrix{FT}) where FT
    m2() = similar(like, FT, 0, 0)
    m3() = similar(like, FT, 0, 0, 0)
    return EndOfStepWorkspaces(m2(), m2(), m2(), m2(), m2(), m2(), m2(), m2(), m2(), m2(), m2(), zero(FT),
                               m3(), m3(), m3(), m3(), m3(), m3(), m3(), m3(), m2(), m3(), m3(), m3(), m2(), m2())
end

# The device array `key` of the workspaces of `T`, of element type `FT` and size `dims`: allocated (like
# `like`) the first time, or when its size changes, and otherwise the same array. Its contents are not
# kept between uses that differ in size. An array of another type than the field is allocated and not kept.
function workspace(T::BatchedSpectralTransform, key::Symbol, like, ::Type{FT}, dims::Vararg{Int, N}) where {FT, N}
    ws = T.scratch.workspaces
    w = getfield(ws, key)
    (w isa AbstractArray{FT, N} && size(w) == dims) && return w
    a = similar(like, FT, dims)
    a isa fieldtype(typeof(ws), key) && setfield!(ws, key, a)
    return a
end
workspace(T, key, like, ::Type{FT}, dims::Vararg{Int}) where FT = similar(like, FT, dims)

# Widen the scratch of `T` to `ncolumns` columns if it has fewer: the passes of a model with water transform
# two more fields of every layer per transported density, whose number the operator does not know when it
# is built. The contents of the scratch are not kept. A comparison of two integers once the scratch is wide
# enough, which it is from the first step of a model on.
function ensure_columns!(T::BatchedSpectralTransform, ncolumns)
    scratch = T.scratch
    ncolumns ≤ scratch.max_columns && return nothing
    widened(a) = fill!(similar(a, size(a, 1), ncolumns), 0)
    scratch.fourier = widened(scratch.fourier)
    scratch.spectral = widened(scratch.spectral)
    scratch.spectral_work = widened(scratch.spectral_work)
    scratch.grid = widened(scratch.grid)
    scratch.derivatives = widened(scratch.derivatives)
    scratch.fourier_plans = widened_plans(scratch.fourier_plans, T, scratch.fourier, ncolumns)
    scratch.max_columns = ncolumns
    return nothing
end

gradient_data(x::Array) = x
gradient_data(x) = Array(x.data)

# `fourier_stage` is not a public option: the default of the internal switch, read here once, is what a
# model gets, and the tests and benchmarks of the stage build their transforms with the other values
function BatchedSpectralTransform(arch, FT, columns::SpectralColumns, max_columns; radius, fourier_stage = FOURIER_STAGE[],
                                  for_spectral_grid = nothing)
    fourier_stage ∈ (:auto, :dft, :fft) ||
        throw(ArgumentError("The Fourier stage must be :auto, :dft or :fft, got :$fourier_stage"))

    spectral_grid = speedy_spectral_grid(CPU(), Float64, columns, 1)
    S = SpeedyTransforms.SpectralTransform(spectral_grid)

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
    device_ring_indices = on_device(ring_indices)
    fourier = on_device(zeros(CT, 2nrows, max_columns))
    plans = planned_fourier_stage(fourier_stage, arch, device_ring_indices, nlat_half, fourier, max_columns)
    scratch = BatchedTransformScratch(max_columns, fourier,
                                      on_device(zeros(CT, nharmonics, max_columns)),
                                      on_device(zeros(CT, nharmonics, max_columns)),
                                      on_device(zeros(FT, npoints, max_columns)),
                                      on_device(zeros(FT, npoints, max_columns)),
                                      plans, on_device(zeros(Int32, 1, 0)), EndOfStepWorkspaces(on_device(zeros(FT, 0, 0))))

    return BatchedSpectralTransform(npoints, nlat_half, nharmonics, nrows, S.spectrum.lmax, convert(FT, radius),
                                    real_array(polynomials_transposed), real_array(quadrature_polynomials),
                                    real_array(synthesis_weights), on_device(row_indices), on_device(harmonic_indices),
                                    on_device(point_rings), device_ring_indices, on_device(fourier_rows),
                                    on_device(quarter_points), folded,
                                    on_device(convert(Vector{CT}, twiddles)), real_array(coslat⁻¹), gradients,
                                    on_device(convert(Vector{Int32}, l_indices)), on_device(convert(Vector{Int32}, m_indices)),
                                    fourier_stage, scratch,
                                    something(for_spectral_grid, spectral_grid), Ref{Any}(nothing))
end

"""
    speedy_transform(T::BatchedSpectralTransform)

The `SpeedyTransforms.SpectralTransform` of the grid that `T` transforms: the transform that a
`:fft` model has in its place, which SpeedyWeather's functions take. Built on the first call, and kept.
"""
function speedy_transform(T::BatchedSpectralTransform)
    isnothing(T.speedy[]) && (T.speedy[] = SpeedyTransforms.SpectralTransform(T.for_spectral_grid))
    return T.speedy[]
end

# SpeedyWeather's transforms, with a batched transform in place of theirs: the same calls on `speedy_transform`
SpeedyTransforms.transform!(field::RingGrids.AbstractField, coeffs::LowerTriangularArray, T::BatchedSpectralTransform; kwargs...) =
    transform!(field, coeffs, speedy_transform(T); kwargs...)
SpeedyTransforms.transform!(coeffs::LowerTriangularArray, field::RingGrids.AbstractField, T::BatchedSpectralTransform) =
    transform!(coeffs, field, speedy_transform(T))
SpeedyTransforms.transform!(field::RingGrids.AbstractField, coeffs::LowerTriangularArray, scratch_memory, T::BatchedSpectralTransform; kwargs...) =
    transform!(field, coeffs, scratch_memory, speedy_transform(T); kwargs...)
SpeedyTransforms.transform!(coeffs::LowerTriangularArray, field::RingGrids.AbstractField, scratch_memory, T::BatchedSpectralTransform) =
    transform!(coeffs, field, scratch_memory, speedy_transform(T))
SpeedyTransforms.transform(x, T::BatchedSpectralTransform; kwargs...) = SpeedyTransforms.transform(x, speedy_transform(T); kwargs...)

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

# The kernels of the transform and of the spectral work of a pass range over (rows, harmonics or points) ×
# columns, not over the cells of a grid, and the transform is built and used without a grid (from the
# `SpectralColumns` alone, as the tests of the transform do): they are launched on the device of the
# architecture directly rather than with `launch!`, which lays out the work of a kernel from a grid.
# The work group is not tuned: 256 is the size the kernels were first written with, and no other was measured.
const transform_workgroup = 256

launch_transform_kernel!(arch, kernel!, ndrange, args...) =
    (kernel!(device(arch), transform_workgroup)(args...; ndrange); nothing)

#####
##### The Fourier stage with FFTs, for high truncations
#####
##### The Fourier sums of the kernels above cost O(points × orders) per column, the FFT of a ring
##### O(points log points), but an FFT plan transforms sequences of one length and costs at least one
##### launch whatever it transforms: the sums win where the launches dominate (to about T170 with the
##### fields of 49 layers on an H100, measured), the FFTs above. The launches are kept few in three ways:
#####
#####   - the two rings of a ring length are one complex sequence, north + i south: the plans are complex
#####     to complex and their batch is the columns. A real transform would take a kernel before or after
#####     the FFT, and the FFT packages copy the input of a complex-to-real transform, which they destroy;
#####   - a ring of n points is transformed with the plan of a ring of N = 2ᵏ n points where the grid has
#####     one, its points at every 2ᵏ-th place of a sequence of zeros: the transform of length N of that
#####     sequence is the transform of length n of the ring, periodic in the order, and the synthesis of
#####     length N of the orders of the ring is the ring at every 2ᵏ-th point. Both are exact. On the
#####     octahedral grid, whose rings have 4 more points each, the longer half of the ring lengths
#####     transforms the shorter half with it;
#####   - the rings are gathered into one buffer and the kept orders scattered from another by one kernel
#####     each, for all the ring lengths.
#####

# TODO: AbstractFFTs is reached through SpeedyTransforms, which plans its own FFTs with it, because it is
# not a dependency of Breeze. Depend on it directly (a new entry of [weakdeps], which is not ours to add)
# when the extension is given one.
const AbstractFFTs = SpeedyWeather.SpeedyTransforms.AbstractFFTs

# Internal benchmarking switch (not public API): the Fourier stage of the batched transforms built from now
# on is :dft (the Fourier sums), :fft, or :auto, which takes the faster of the two for the truncation and
# the number of columns of a pass (`uses_fourier_plans`). A transform keeps the stage it was built with.
const FOURIER_STAGE = Ref(:auto)

struct FourierPlans{Z, ZB, PF, PB, MB, MS}
    columns :: Int          # the columns of a block: the plans transform them all
    input :: Z              # for each plan a block of length × (rings × columns) sequences, north + i south
    output :: Z
    input_blocks :: ZB      # the blocks, as matrices that share the memory of `input` and `output`
    output_blocks :: ZB
    forward :: PF           # a complex-to-complex plan per block
    backward :: PB          # its unnormalized inverse
    ring_blocks :: MB       # 4 × nlat_half: offset of the block of the ring, its length N, its rings, the place of the ring among them (0-based)
    sequence_slots :: MS    # 2 × slots of all the sequences of a column: northern ring, place in the sequence (0-based)
end

# The length of the plan that transforms the rings of n points: the longest 2ᵏ n among the ring lengths
function plan_length(n, lengths)
    while 2n ∈ lengths
        n = 2n
    end
    return n
end

# The plans of `columns` columns for the rings of `device_ring_indices`, with buffers like `fourier`, or
# nothing where the arrays of the architecture have no FFT (`plan_blocks`)
function build_fourier_plans(device_ring_indices, nlat_half, fourier, columns)
    ring_indices = Array(device_ring_indices)
    nlons = [Int(ring_indices[2, j]) for j in 1:nlat_half]
    lengths = Set(nlons)
    ring_lengths = [plan_length(n, lengths) for n in nlons]
    plan_lengths = sort(unique(ring_lengths))
    members = [findall(==(N), ring_lengths) for N in plan_lengths]
    block_lengths = [N * length(rings) * columns for (N, rings) in zip(plan_lengths, members)]
    block_offsets = cumsum(block_lengths) .- block_lengths

    input = fill!(similar(fourier, sum(block_lengths)), 0)
    output = fill!(similar(fourier, sum(block_lengths)), 0)
    block(a, h) = reshape(view(a, block_offsets[h]+1:block_offsets[h]+block_lengths[h]), plan_lengths[h], :)
    input_blocks = [block(input, h) for h in eachindex(plan_lengths)]
    output_blocks = [block(output, h) for h in eachindex(plan_lengths)]
    forward, backward = plan_blocks(input_blocks)
    isnothing(forward) && return nothing

    ring_blocks = zeros(Int, 4, nlat_half)
    for (h, rings) in enumerate(members), (r, j) in enumerate(rings)
        ring_blocks[:, j] .= (block_offsets[h], plan_lengths[h], length(rings), r - 1)
    end
    sequence_slots = zeros(Int32, 2, sum(ring_lengths))
    q = 0
    for j in 1:nlat_half, i in 0:ring_lengths[j]-1
        q += 1
        sequence_slots[:, q] .= (j, i)
    end

    on_device(x) = copyto!(similar(device_ring_indices, eltype(x), size(x)), x)
    return FourierPlans(columns, input, output, input_blocks, output_blocks, forward, backward,
                        on_device(ring_blocks), on_device(sequence_slots))
end

# The complex-to-complex plans of the blocks and their unnormalized inverses, or nothing where the arrays
# of the architecture have no FFT (its FFT package is not loaded): only the method error of the planning
# call itself is taken for that
function plan_blocks(blocks)
    try
        return [AbstractFFTs.plan_fft(b, 1) for b in blocks], [AbstractFFTs.plan_bfft(b, 1) for b in blocks]
    catch err
        (err isa MethodError && (err.f === AbstractFFTs.plan_fft || err.f === AbstractFFTs.plan_bfft)) || rethrow()
        @warn "The batched spectral transform could not plan FFTs and uses its Fourier sums" exception = err
        return nothing, nothing
    end
end

# The columns of the plans of a scratch of `ncolumns` columns: all of them where a pass can take the plans
# (the :fft stage, and the :auto stage where they are faster for the widest pass), else one. Plans of one
# column are never used (`uses_fourier_plans`): they hold the place, and the concrete type, of the plans
# that a wider scratch may need, for about the memory of one field of one layer, where plans of all the
# columns would take that of the Fourier scratch twice over.
planned_columns(stage, nlat_half, ncolumns) =
    (stage === :fft || plans_are_faster(nlat_half, ncolumns)) ? ncolumns : 1

# The plans of a transform, built with it, or nothing for one that never uses them: the stage of Fourier
# sums, and the :auto stage on a CPU, where the sums of the kernels are always taken
function planned_fourier_stage(stage, arch, ring_indices, nlat_half, fourier, ncolumns)
    (stage === :dft || (stage === :auto && arch isa CPU)) && return nothing
    return build_fourier_plans(ring_indices, nlat_half, fourier, planned_columns(stage, nlat_half, ncolumns))
end

# The plans of a widened scratch: rebuilt where its passes can take them, else left as they are
widened_plans(::Nothing, T, fourier, ncolumns) = nothing

function widened_plans(plans::FourierPlans, T, fourier, ncolumns)
    columns = planned_columns(T.fourier_stage, T.nlat_half, ncolumns)
    return columns == plans.columns ? plans : build_fourier_plans(T.ring_indices, T.nlat_half, fourier, columns)
end

# The cost model of the :auto stage, in seconds on an H100 at T255, which has 192 rings per hemisphere
# (measured at T127 and T255 with 1 to 392 columns): the Fourier sums of a column grow as the cube of the
# truncation; the plans cost their launches, which do not depend on the columns, and the gather, the
# transforms and the scatter of a column
const reference_nlat_half = 192
const fourier_sum_seconds_per_column = 2.2e-5
const fourier_plan_launch_seconds = 1.1e-3
const fourier_plan_seconds_per_column = 1.5e-6

function plans_are_faster(nlat_half, ncolumns)
    resolution = nlat_half / reference_nlat_half
    sums = fourier_sum_seconds_per_column * resolution^3 * ncolumns
    plans = fourier_plan_launch_seconds * resolution^1.5 + fourier_plan_seconds_per_column * resolution^2 * ncolumns
    return sums > plans
end

# Whether a pass of `ncolumns` columns takes the plans of the transform
uses_fourier_plans(T, ::Nothing, ncolumns) = false
uses_fourier_plans(T, plans::FourierPlans, ncolumns) =
    ncolumns ≤ plans.columns && (T.fourier_stage === :fft || plans_are_faster(T.nlat_half, ncolumns))

# The plans of the transform for a pass, or nothing where it takes the Fourier sums
function fourier_plans(T, ncolumns)
    plans = T.scratch.fourier_plans
    return uses_fourier_plans(T, plans, ncolumns) ? plans : nothing
end

# Where place i of the sequence of northern ring jⁿ and column c is in the buffers
@inline function sequence_address(ring_blocks, jⁿ, c, i)
    N = ring_blocks[2, jⁿ]
    return ring_blocks[1, jⁿ] + ((c - 1) * ring_blocks[3, jⁿ] + ring_blocks[4, jⁿ]) * N + i + 1
end

# One thread per place of the sequences and column: the points of the two rings of a ring length as
# north + i south at every (N ÷ n)-th place, and zero between them
@kernel inbounds = true function _gather_rings!(Z, f, sequence_slots, ring_indices, ring_blocks, nlat)
    s, c = @index(Global, NTuple)
    jⁿ = Int(sequence_slots[1, s])
    i = Int(sequence_slots[2, s])
    stride = ring_blocks[2, jⁿ] ÷ Int(ring_indices[2, jⁿ])
    point = i ÷ stride
    on_ring = point * stride == i
    north = Int(ring_indices[1, jⁿ]) + point + 1
    south = Int(ring_indices[1, nlat + 1 - jⁿ]) + point + 1
    z = Complex(f[ifelse(on_ring, north, 1), c], f[ifelse(on_ring, south, 1), c])
    Z[sequence_address(ring_blocks, jⁿ, c, i)] = ifelse(on_ring, z, zero(z))
end

# One thread per point of the northern hemisphere and column: its value and that of the same point of
# the southern ring, the real and imaginary parts of every (N ÷ n)-th place
@kernel inbounds = true function _scatter_rings!(f, Z, point_rings, ring_indices, ring_blocks, nlat)
    p, c = @index(Global, NTuple)
    jⁿ = Int(point_rings[p])
    point = p - 1 - Int(ring_indices[1, jⁿ])
    stride = ring_blocks[2, jⁿ] ÷ Int(ring_indices[2, jⁿ])
    z = Z[sequence_address(ring_blocks, jⁿ, c, point * stride)]
    f[p, c] = real(z)
    f[Int(ring_indices[1, nlat + 1 - jⁿ]) + point + 1, c] = imag(z)
end

# One thread per (ring, order) of both hemispheres and column: with Z the transform of north + i south,
# the transform of the northern ring is (Z(m) + Z̄(-m)) / 2 and that of the southern (Z(m) - Z̄(-m)) / 2i
@kernel inbounds = true function _scatter_orders!(F, Z, fourier_rows, ring_blocks, nlat)
    R, c = @index(Global, NTuple)
    j = Int(fourier_rows[1, R])
    m = Int(fourier_rows[2, R])
    south = j > nlat ÷ 2
    jⁿ = ifelse(south, nlat + 1 - j, j)
    N = ring_blocks[2, jⁿ]
    z⁺ = Z[sequence_address(ring_blocks, jⁿ, c, m)]
    z⁻ = conj(Z[sequence_address(ring_blocks, jⁿ, c, ifelse(m == 0, 0, N - m))])
    Δ = z⁺ - z⁻
    F[R, c] = ifelse(south, Complex(imag(Δ), -real(Δ)), z⁺ + z⁻) / 2
end

# One thread per place of the sequences and column: the coefficients of the two rings of a ring length
# for the inverse transform of length N, which sums the orders of both signs. Those of the Fourier sum of
# the synthesis carry the weight 2 of the orders that are neither the mean nor the Nyquist order of the
# ring; the order -m takes the conjugate, and the orders that the ring does not keep are zero
@kernel inbounds = true function _gather_orders!(Z, g, sequence_slots, ring_indices, ring_blocks, nlat)
    s, c = @index(Global, NTuple)
    jⁿ = Int(sequence_slots[1, s])
    μ = Int(sequence_slots[2, s])
    N = ring_blocks[2, jⁿ]
    n = Int(ring_indices[2, jⁿ])
    negative = 2μ > N
    m = ifelse(negative, N - μ, μ)
    kept = m < ring_indices[4, jⁿ]
    zⁿ = g[ifelse(kept, Int(ring_indices[3, jⁿ]) + m + 1, 1), c]
    zˢ = g[ifelse(kept, Int(ring_indices[3, nlat + 1 - jⁿ]) + m + 1, 1), c]
    # The mean is alone; the Nyquist order of the ring is real, alone where it is that of the plan too
    real_order = (m == 0) | (2m == n)
    weight = ifelse((m == 0) | (2m == N), one(real(zⁿ)), one(real(zⁿ)) / 2)
    zⁿ = ifelse(real_order, Complex(real(zⁿ), zero(real(zⁿ))), ifelse(negative, conj(zⁿ), zⁿ)) * weight
    zˢ = ifelse(real_order, Complex(real(zˢ), zero(real(zˢ))), ifelse(negative, conj(zˢ), zˢ)) * weight
    z = Complex(real(zⁿ) - imag(zˢ), imag(zⁿ) + real(zˢ))
    Z[sequence_address(ring_blocks, jⁿ, c, μ)] = ifelse(kept, z, zero(z))
end

function fourier_analysis!(F, f, T, plans::FourierPlans, arch, ncolumns)
    nlat = 2T.nlat_half
    launch_transform_kernel!(arch, _gather_rings!, (size(plans.sequence_slots, 2), ncolumns),
                             plans.input, f, plans.sequence_slots, T.ring_indices, plans.ring_blocks, nlat)
    for h in eachindex(plans.forward)
        mul!(plans.output_blocks[h], plans.forward[h], plans.input_blocks[h])
    end
    launch_transform_kernel!(arch, _scatter_orders!, (2T.nrows, ncolumns),
                             F, plans.output, T.fourier_rows, plans.ring_blocks, nlat)
    return nothing
end

function fourier_analysis!(F, f, T, ::Nothing, arch, ncolumns)
    kernel! = T.folded ? _folded_fourier_analysis! : _fourier_analysis!
    launch_transform_kernel!(arch, kernel!, (2T.nrows, ncolumns), F, f, T.fourier_rows, T.ring_indices, T.twiddles)
    return nothing
end

function fourier_synthesis!(f, F, T, plans::FourierPlans, arch, ncolumns)
    nlat = 2T.nlat_half
    launch_transform_kernel!(arch, _gather_orders!, (size(plans.sequence_slots, 2), ncolumns),
                             plans.input, F, plans.sequence_slots, T.ring_indices, plans.ring_blocks, nlat)
    for h in eachindex(plans.backward)
        mul!(plans.output_blocks[h], plans.backward[h], plans.input_blocks[h])
    end
    launch_transform_kernel!(arch, _scatter_rings!, (T.npoints ÷ 2, ncolumns),
                             f, plans.output, T.point_rings, T.ring_indices, plans.ring_blocks, nlat)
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

# Transform the first `ncolumns` columns of the grid values `f` (points × columns) to the spherical
# harmonic coefficients `spectral` (harmonics × columns)
function analysis!(spectral, f, T::BatchedSpectralTransform, arch, ncolumns)
    fourier_analysis!(T.scratch.fourier, f, T, fourier_plans(T, ncolumns), arch, ncolumns)
    launch_transform_kernel!(arch, _legendre_analysis!, (T.nharmonics, ncolumns),
                             spectral, T.scratch.fourier, T.quadrature_polynomials, T.harmonic_indices, T.row_indices, T.nrows)
    return nothing
end

# Transform the first `ncolumns` columns of the spherical harmonic coefficients `spectral` to the grid
# values `f`
function synthesis!(f, spectral, T::BatchedSpectralTransform, arch, ncolumns)
    launch_transform_kernel!(arch, _legendre_synthesis!, (T.nrows, ncolumns),
                             T.scratch.fourier, spectral, T.polynomials_transposed, T.row_indices, T.synthesis_weights,
                             T.nlat_half, T.nrows)
    fourier_synthesis!(f, T.scratch.fourier, T, fourier_plans(T, ncolumns), arch, ncolumns)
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
