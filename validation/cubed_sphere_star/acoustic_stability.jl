# Linear stability of the split-explicit acoustic substep with the star mass flux M = S m, where m = ρu is the
# prognostic line-mean momentum. Before the port: the operators are those of Oceananigans a3633e948, probed into
# sparse matrices, and the substep is transcribed from Breeze (forward horizontal momentum, off-centred
# Crank-Nicolson vertically, thermal divergence damping). S = I is the present discretization.
#
# usage: julia acoustic_stability.jl horizontal N [H.jls...]  |  column N Nz [H.jls...]
#
# Each H.jls is a serialized symmetric sparse matrix of size 12N^2 that takes circulations u Δline to volume
# fluxes (its stencil is free). Faces are numbered i + N (j-1) + N^2 (d-1) + 2N^2 (p-1), d = 1 for x faces,
# 2 for y faces, p the panel, and i, j the interior indices.
using Oceananigans, LinearAlgebra, SparseArrays, Printf, Serialization
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.MultiRegion: StarVolumeFlux, compute_face_normal_velocities!
using Oceananigans.Operators: Δxᶠᶜᶜ, Δyᶜᶠᶜ, Δyᶠᶜᶜ, Δxᶜᶠᶜ, Azᶜᶜᶜ
using Oceananigans.Utils: getregion

const R = Oceananigans.defaults.planet_radius

function operators(N)
    grid = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, 1), z = (-1, 0), horizontal_direction_halo = 6,
                                    non_uniform_conformal_mapping = true, volume_flux_operator = StarVolumeFlux())
    nc, nf = 6N^2, 12N^2
    cell(i, j, p) = i + N * (j - 1) + N^2 * (p - 1)
    face(i, j, d, p) = i + N * (j - 1) + N^2 * (d - 1) + 2N^2 * (p - 1)
    u, v, ũ, ṽ = XFaceField(grid), YFaceField(grid), XFaceField(grid), YFaceField(grid)
    c = CenterField(grid)
    panel(f, p) = getregion(f, p)
    Δx = zeros(nf); width = zeros(nf); V = zeros(nc); position = Vector{NTuple{3, Float64}}(undef, nc)
    for p in 1:6
        g = getregion(grid, p)
        for j in 1:N, i in 1:N
            Δx[face(i, j, 1, p)] = Δxᶠᶜᶜ(i, j, 1, g); Δx[face(i, j, 2, p)] = Δyᶜᶠᶜ(i, j, 1, g)
            width[face(i, j, 1, p)] = Δyᶠᶜᶜ(i, j, 1, g); width[face(i, j, 2, p)] = Δxᶜᶠᶜ(i, j, 1, g)
            V[cell(i, j, p)] = Azᶜᶜᶜ(i, j, 1, g)
            λ, φ = g.λᶜᶜᵃ[i, j], g.φᶜᶜᵃ[i, j]
            position[cell(i, j, p)] = (cosd(φ)cosd(λ), cosd(φ)sind(λ), sind(φ))
        end
    end

    # G: line differences of a cell field over the distance between centres
    GI, GJ, GV = Int[], Int[], Float64[]
    for q in 1:6, jj in 1:N, ii in 1:N
        n = cell(ii, jj, q)
        for p in 1:6; interior(panel(c, p)) .= 0; end
        panel(c, q)[ii, jj, 1] = 1
        fill_halo_regions!(c)
        for p in 1:6
            a = panel(c, p)
            for j in 1:N, i in 1:N
                for (f, δ) in ((face(i, j, 1, p), a[i, j, 1] - a[i-1, j, 1]), (face(i, j, 2, p), a[i, j, 1] - a[i, j-1, 1]))
                    δ != 0 && (push!(GI, f); push!(GJ, n); push!(GV, δ / Δx[f]))
                end
            end
        end
    end
    G = sparse(GI, GJ, GV, nf, nc)

    # S: normal velocities from line means. Dv: divergence of normal velocities
    SI, SJ, SV = Int[], Int[], Float64[]
    DI, DJ, DV = Int[], Int[], Float64[]
    for q in 1:6, d in 1:2, jj in 1:N, ii in 1:N
        m = face(ii, jj, d, q)
        for p in 1:6; interior(panel(u, p)) .= 0; interior(panel(v, p)) .= 0; end
        panel((u, v)[d], q)[ii, jj, 1] = 1
        fill_halo_regions!((u, v))
        compute_face_normal_velocities!(ũ, ṽ, u, v)
        for p in 1:6
            for j in 1:N, i in 1:N
                for (f, x) in ((face(i, j, 1, p), panel(ũ, p)[i, j, 1]), (face(i, j, 2, p), panel(ṽ, p)[i, j, 1]))
                    abs(x) > 1e-14 && (push!(SI, f); push!(SJ, m); push!(SV, x))
                end
            end
            # the unit vector on every face of the cells of panel p, halo copies included
            a, b, g = panel(u, p), panel(v, p), getregion(grid, p)
            for j in 1:N, i in 1:N
                flux = Δyᶠᶜᶜ(i+1, j, 1, g) * a[i+1, j, 1] - Δyᶠᶜᶜ(i, j, 1, g) * a[i, j, 1] +
                       Δxᶜᶠᶜ(i, j+1, 1, g) * b[i, j+1, 1] - Δxᶜᶠᶜ(i, j, 1, g) * b[i, j, 1]
                flux != 0 && (push!(DI, cell(i, j, p)); push!(DJ, m); push!(DV, flux / V[cell(i, j, p)]))
            end
        end
    end
    S = sparse(SI, SJ, SV, nf, nf)
    Dv = sparse(DI, DJ, DV, nc, nf)
    return (; N, nc, nf, G, S, Dv, Δx, width, V, position)
end

spacing_minimum(o) = min(minimum(o.Δx), minimum(o.width))

##### Horizontal: adjointness and the spectrum of D S G
# The operator from line-mean momenta to face-normal ones, for the present H and any given one
function star_variants(o, files)
    given = [(basename(file), Diagonal(1 ./ o.width) * sparse(deserialize(file)) * Diagonal(o.Δx)) for file in files]
    return vcat(Any[("present (S = I)", I), ("star", o.S)], given)
end

function horizontal(N, files)
    o = operators(N)
    H = Diagonal(o.width) * o.S * Diagonal(1 ./ o.Δx)          # circulation → volume flux
    # volume flux balance: V Dv = -B' diag(width), G = diag(1/Δx) B with B the incidence of faces on cells
    B = Diagonal(o.Δx) * o.G
    incidence = Diagonal(o.V) * o.Dv + B' * Diagonal(o.width)
    @printf("H N=%d: |H - H'|/|H| = %.2e, incidence identity %.2e, smallest eigenvalue of H %.3e\n",
            N, norm(H - H') / norm(H), norm(incidence) / norm(B' * Diagonal(o.width)),
            minimum(eigvals(Symmetric(Matrix((H + H') / 2)))))
    V½ = Diagonal(sqrt.(o.V))
    Δ = spacing_minimum(o)
    for (name, S) in star_variants(o, files)
        L = Matrix(V½ * (o.Dv * (S * o.G)) * inv(V½))
        asymmetry = norm(L - L') / norm(L)
        λ = eigvals(L)
        largest = maximum(x -> -real(x), λ)
        @printf("SPECTRUM N=%d %-16s asymmetry in the volume inner product %.2e, max Re %.3e, max |Im| %.3e, largest -λ Δmin² = %.4f, stable cΔτ/Δmin < %.4f, zero modes %d\n",
                N, name, asymmetry, maximum(real, λ) * Δ^2, maximum(abs ∘ imag, λ) * Δ^2, largest * Δ^2, 2 / sqrt(largest) / Δ,
                count(x -> abs(x) * Δ^2 < 1e-8, λ))
    end
end

##### Column: the full linearized substep about a state at rest, terrain-following levels
const g₀ = 9.81; const Rᵈ = 287.0; const γ = 1.4; const T₀ = 250.0; const Hˢ = Rᵈ * T₀ / g₀

function substep_matrix(o, S; Nz = 6, top = 18e3, h₀ = 0.0, warm = 0.0, α = 0.1, courant = 0.5, ω = 0.65,
                        metric = :face, projection = :star)
    (; nc, nf, G, Dv, Δx, V, position) = o
    Δr = top / Nz
    corner = (1.0, 1.0, 1.0) ./ sqrt(3)
    width = 2 * (π / 2 / o.N)
    h = [h₀ * exp(-(acos(clamp(sum(p .* corner), -1, 1)) / width)^2) for p in position]
    J = 1 .- h ./ top
    latitude = [asin(p[3]) for p in position]

    # cell ↔ face maps
    A = abs.(Diagonal(Δx) * G)                        # 1 on the two cells of a face
    F̄ = A ./ 2                                        # two-point mean, cells to faces
    J_f = F̄ * J
    δh = Diagonal(Δx) * G * h                          # h difference across each face
    zcenter(k) = [(k - 1/2) * Δr + h[i] * (1 - (k - 1/2) * Δr / top) for i in 1:nc]
    zface(k) = [(k - 1) * Δr + h[i] * (1 - (k - 1) * Δr / top) for i in 1:nc]
    ρ̄(z) = 1.2 * exp(-z / Hˢ)
    θ̄(z, φ) = T₀ * exp((γ - 1) / γ * z / Hˢ) * (1 + warm * cos(φ)^2)
    θ = [θ̄.(zcenter(k), latitude) for k in 1:Nz]
    θw = [θ̄.(zface(k), latitude) for k in 1:Nz+1]
    C = [γ * Rᵈ * T₀ ./ θ̄.(zcenter(k), 0.0) for k in 1:Nz]

    block(n, m) = spzeros(n, m)
    Nw = Nz - 1
    Ic = sparse(1.0I, nc, nc)
    # kron-like assembly over levels
    levels(f, n, m, K, L) = (M = [block(n, m) for k in 1:K, l in 1:L]; f(M); reduce(vcat, [reduce(hcat, M[k, :]) for k in 1:K]))
    Gp = levels(M -> for k in 1:Nz; M[k, k] = G * Diagonal(C[k]); end, nf, nc, Nz, Nz)                 # ∂x p′ along levels, from Θ′
    # ∂r p′ / J at w faces (interior), from Θ′
    ∂rp = levels(M -> for k in 2:Nz; M[k-1, k] = Diagonal(C[k] ./ (Δr .* J)); M[k-1, k-1] = -Diagonal(C[k-1] ./ (Δr .* J)); end, nc, nc, Nw, Nz)
    ∂rp_c = levels(M -> for k in 1:Nz; k > 1 && (M[k, k-1] = Ic / 2); k < Nz && (M[k, k] = Ic / 2); end, nc, nc, Nz, Nw) * ∂rp   # at centres
    slope = [Diagonal((δh ./ Δx) .* (1 - (k - 1/2) * Δr / top)) * F̄ for k in 1:Nz]
    Sx = levels(M -> for k in 1:Nz; M[k, k] = slope[k]; end, nf, nc, Nz, Nz)
    PGF = Gp - Sx * ∂rp_c                                                                            # at fixed height

    # horizontal mass fluxes per level: M = J_f (S m), or symmetrically split √J_f S (√J_f m)
    Sl = sparse(S isa UniformScaling ? sparse(1.0I, nf, nf) : S)
    # H_fg sqrt(a_f a_g) (:split, a = J; :splitθ, a = J θ) is symmetric; :face and :mean are not, unless a is uniform
    function level_flux(k)
        metric === :face && return Diagonal(J_f) * Sl
        metric === :mean && return (Diagonal(J_f) * Sl + Sl * Diagonal(J_f)) / 2
        metric === :split && return Diagonal(sqrt.(J_f)) * Sl * Diagonal(sqrt.(J_f))
        θf = F̄ * θ[k]
        return Diagonal(1 ./ θf) * Diagonal(sqrt.(J_f .* θf)) * Sl * Diagonal(sqrt.(J_f .* θf))
    end
    F = [level_flux(k) for k in 1:Nz]
    flux = levels(M -> for k in 1:Nz; M[k, k] = F[k]; end, nf, nf, Nz, Nz)
    flux_θ = levels(M -> for k in 1:Nz; M[k, k] = Diagonal(F̄ * θ[k]) * F[k]; end, nf, nf, Nz, Nz)
    Dh = levels(M -> for k in 1:Nz; M[k, k] = Dv; end, nc, nf, Nz, Nz)
    J⁻¹ = Diagonal(repeat(1 ./ J, Nz))

    # the part of the contravariant vertical flux that the horizontal momentum makes, at interior w faces:
    # ρw̃ = ρw - T(flux), with T the sum over the faces of a cell of (flux × width × δh) / (2 area)
    T₁ = Diagonal(1 ./ (2 .* V)) * A' * Diagonal(o.width .* δh)
    Fp = projection === :star ? F : [Diagonal(J_f) for k in 1:Nz]   # :unpaired projects the momentum itself
    T = levels(M -> for k in 2:Nz
                   a = (1 - (k - 1) * Δr / top) / 2
                   M[k-1, k] = a * T₁ * Fp[k]; M[k-1, k-1] = a * T₁ * Fp[k-1]
               end, nc, nf, Nw, Nz)

    δr(weights) = levels(M -> for k in 1:Nz
                             k > 1  && (M[k, k-1] = -Diagonal(weights[k] ./ Δr))
                             k < Nz && (M[k, k]   =  Diagonal(weights[k+1] ./ Δr))
                         end, nc, nc, Nz, Nw)
    δρ = δr([ones(nc) for k in 1:Nz+1])
    δΘ = δr(θw)
    g_w = levels(M -> for k in 2:Nz; M[k-1, k] = g₀ / 2 * Ic; M[k-1, k-1] = g₀ / 2 * Ic; end, nc, nc, Nw, Nz)

    cₛ = sqrt(γ * Rᵈ * T₀)
    Δτ = courant * spacing_minimum(o) / cₛ
    δτ⁺, δτ⁻ = ω * Δτ, (1 - ω) * Δτ
    ℓ² = min.(Δx, o.width) .^ 2
    Θf = zeros(nf * Nz)
    for k in 1:Nz; Θf[(k-1)*nf+1:k*nf] .= 1 ./ (F̄ * θ[k]); end
    damping = Diagonal(repeat(α .* ℓ² ./ Δτ, Nz) .* Θf) * levels(M -> for k in 1:Nz; M[k, k] = G; end, nf, nc, Nz, Nz)

    nρ, nm, nw = nc * Nz, nf * Nz, nc * Nw
    n = 2nρ + nm + nw
    X = Matrix{Float64}(I, n, n)
    ρ = X[1:nρ, :]; Θ = X[nρ+1:2nρ, :]; m = X[2nρ+1:2nρ+nm, :]; w = X[2nρ+nm+1:end, :]      # w is ρw, not ρw̃
    X = nothing

    m⁺ = m - Δτ * (PGF * Θ)
    w̃ = w - T * m                                          # old contravariant flux
    horizontal_ρ = J⁻¹ * (Dh * (flux * m⁺))
    horizontal_Θ = J⁻¹ * (Dh * (flux_θ * m⁺))
    Tm⁺ = T * m⁺
    # old vertical part explicit, new vertical part implicit in ρw
    ρ★ = ρ - Δτ * horizontal_ρ - δτ⁻ * (J⁻¹ * (δρ * w̃))
    Θ★ = Θ - Δτ * horizontal_Θ - δτ⁻ * (J⁻¹ * (δΘ * w̃))
    # ρ′⁺ = ρ★ - δτ⁺ J⁻¹ δρ (w⁺ - T m⁺), likewise Θ′
    ρᵖ = ρ★ + δτ⁺ * (J⁻¹ * (δρ * Tm⁺))
    Θᵖ = Θ★ + δτ⁺ * (J⁻¹ * (δΘ * Tm⁺))
    rhs = w - δτ⁻ * (∂rp * Θ) - δτ⁺ * (∂rp * Θᵖ) - g_w * (δτ⁻ * ρ + δτ⁺ * ρᵖ)
    Aw = sparse(1.0I, nw, nw) - δτ⁺^2 * (∂rp * (J⁻¹ * δΘ) + g_w * (J⁻¹ * δρ))
    w⁺ = lu(Aw) \ rhs
    ρ⁺ = ρᵖ - δτ⁺ * (J⁻¹ * (δρ * w⁺))
    Θ⁺ = Θᵖ - δτ⁺ * (J⁻¹ * (δΘ * w⁺))
    m⁺ -= damping * (Θ⁺ - Θ)

    return vcat(ρ⁺, Θ⁺, m⁺, w⁺), Δτ
end

function column(N, files; Nz = 6)
    o = operators(N)
    cases = (("flat", (;)), ("flat, 10% warmer equator", (; warm = 0.1)), ("1 km mountain on a vertex", (; h₀ = 1e3)),
             ("4 km mountain on a vertex", (; h₀ = 4e3)))
    for (case, kw) in cases, α in (0.1, 0.0)
        variants = Any[(name, S, (;)) for (name, S) in star_variants(o, files)]
        haskey(kw, :h₀) && α == 0.1 && append!(variants, [("star, √J pair", o.S, (; metric = :split)),
                                                          ("star, √(Jθ) pair", o.S, (; metric = :splitθ)),
                                                          ("star, mean J pair", o.S, (; metric = :mean)),
                                                          ("star, unpaired slope flux", o.S, (; projection = :unpaired))])
        for (name, S, extra) in variants
            t = @elapsed begin
                A, Δτ = substep_matrix(o, S; Nz, α, kw..., extra...)
                λ = eigvals!(A)
            end
            ρmax = maximum(abs, λ)
            @printf("COLUMN N=%d Nz=%d %-28s α=%.2f %-27s max|λ| - 1 = %+.3e, e-folding %s, modes with |λ| > 1+1e-9: %d of %d (Δτ %.1f s, %.0f s)\n",
                    N, Nz, case, α, name, ρmax - 1, ρmax > 1 + 1e-9 ? @sprintf("%.2f days", Δτ / log(ρmax) / 86400) : "none",
                    count(x -> abs(x) > 1 + 1e-9, λ), length(λ), Δτ, t)
            flush(stdout)
        end
    end
end

BLAS.set_num_threads(Threads.nthreads())
if ARGS[1] == "horizontal"
    horizontal(parse(Int, ARGS[2]), ARGS[3:end]); flush(stdout)
else
    column(parse(Int, ARGS[2]), ARGS[4:end]; Nz = parse(Int, ARGS[3]))
end
