#####
##### The centered Lamb pair of CompressibleVectorInvariant on the conformal cubed sphere: the three panels
##### that meet at a cube vertex must give it one density, and the work of the paired u and v tendencies,
##### summed per physical vertex, must cancel with a variable density.
#####

using Breeze
using Oceananigans
using Oceananigans.Advection: EnergyConserving, materialize_advection
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Operators: Vᶠᶜᶜ, Vᶜᶠᶜ, Axᶠᶜᶜ, Ayᶜᶠᶜ, ζ₃ᶠᶠᶜ, ℑxyᶠᶠᵃ
using Oceananigans.Utils: getregion
using Random
using Test

const A = Breeze.Advection
const AM = Breeze.AtmosphereModels

cartesian(λ, φ) = (cosd(φ) * cosd(λ), cosd(φ) * sind(λ), sind(φ))

function cubed_sphere_state(N)
    grid = ConformalCubedSphereGrid(CPU(), Float64; panel_size = (N, N, 1), z = (-1, 0), radius = 1,
                                    horizontal_direction_halo = 4)
    ρ, u, v = CenterField(grid), XFaceField(grid), YFaceField(grid)
    Random.seed!(17)

    for region in 1:6
        panel = getregion(grid, region)
        ρp, up, vp = getregion(ρ, region), getregion(u, region), getregion(v, region)

        for j in 1:N, i in 1:N
            x, y, z = cartesian(panel.λᶜᶜᵃ[i, j], panel.φᶜᶜᵃ[i, j])
            ρp[i, j, 1] = 1 + 0.28x + 0.11y + 0.17z + 0.04x * y
            up[i, j, 1] = randn()
            vp[i, j, 1] = randn()
        end
    end

    fill_halo_regions!(ρ)
    fill_halo_regions!((u, v))

    return grid, ρ, u, v
end

# The corner products of the u and v equations, whose interpolations to the faces are the Lamb terms
u_corner_product(i, j, grid, scheme, ρ, u, v) =
    A.ρζᵛ_Px_Δx_vᶠᶠᶜ(i, j, 1, grid, scheme, ρ, u, v) - A.ρζᵘ_ℑx_Δx_vᶠᶠᶜ(i, j, 1, grid, scheme, ρ, u, v)

v_corner_product(i, j, grid, scheme, ρ, u, v) =
    A.ρζᵛ_ℑy_Δy_uᶠᶠᶜ(i, j, 1, grid, scheme, ρ, u, v) - A.ρζᵘ_Py_Δy_uᶠᶠᶜ(i, j, 1, grid, scheme, ρ, u, v)

# Work at each cube vertex of the Lamb terms of its three faces, keyed by the position of the vertex.
# `density_factor(i, j, grid, ρ)` rescales the density of the corner product, to measure other choices.
function vertex_work(N, grid, ρ, u, v; density_factor = (i, j, grid, ρ) -> 1)
    work = Dict{NTuple{3, Float64}, Vector{Float64}}()
    global_work, global_magnitude = 0.0, 0.0
    face_error = 0.0

    for region in 1:6
        panel = getregion(grid, region)
        ρp, up, vp = getregion(ρ, region).data, getregion(u, region).data, getregion(v, region).data
        scheme = materialize_advection(CompressibleVectorInvariant(core_order = 2), panel)

        corner(i, j) = (i in (1, N+1)) && (j in (1, N+1))
        key(i, j) = round.(cartesian(panel.λᶠᶠᵃ[i, j], panel.φᶠᶠᵃ[i, j]), digits = 8) .+ 0.0
        record!(i, j, w) = push!(get!(work, key(i, j), Float64[]), w * density_factor(i, j, panel, ρp))

        for j in 1:N, i in 1:N
            x_lamb = A.x_lamb_term(i, j, 1, panel, scheme, ρp, up, vp)
            y_lamb = A.y_lamb_term(i, j, 1, panel, scheme, ρp, up, vp)

            wu = up[i, j, 1] * Vᶠᶜᶜ(i, j, 1, panel) * x_lamb
            wv = vp[i, j, 1] * Vᶜᶠᶜ(i, j, 1, panel) * y_lamb
            global_work += wu + wv
            global_magnitude += abs(wu) + abs(wv)

            # the face terms are the two-point averages of the corner products
            Ax_2V = Axᶠᶜᶜ(i, j, 1, panel) / Vᶠᶜᶜ(i, j, 1, panel) / 2
            Ay_2V = Ayᶜᶠᶜ(i, j, 1, panel) / Vᶜᶠᶜ(i, j, 1, panel) / 2
            x_sum = Ax_2V * (u_corner_product(i, j, panel, scheme, ρp, up, vp) + u_corner_product(i, j+1, panel, scheme, ρp, up, vp))
            y_sum = - Ay_2V * (v_corner_product(i, j, panel, scheme, ρp, up, vp) + v_corner_product(i+1, j, panel, scheme, ρp, up, vp))
            face_error = max(face_error, abs(x_lamb - x_sum), abs(y_lamb - y_sum))

            for jᵛ in (j, j+1)
                corner(i, jᵛ) && record!(i, jᵛ, up[i, j, 1] * Axᶠᶜᶜ(i, j, 1, panel) *
                                                 u_corner_product(i, jᵛ, panel, scheme, ρp, up, vp) / 2)
            end

            for iᵛ in (i, i+1)
                corner(iᵛ, j) && record!(iᵛ, j, - vp[i, j, 1] * Ayᶜᶠᶜ(i, j, 1, panel) *
                                                 v_corner_product(iᵛ, j, panel, scheme, ρp, up, vp) / 2)
            end
        end
    end

    return work, global_work / global_magnitude, face_error
end

normalized_vertex_work(work) = sum(w -> abs(sum(w)), values(work)) / sum(w -> sum(abs, w), values(work))

@testset "CompressibleVectorInvariant at the cube vertices" begin
    for N in (8, 24)
        grid, ρ, u, v = cubed_sphere_state(N)

        densities = Dict{NTuple{3, Float64}, Vector{NTuple{3, Float64}}}()
        ordinary_error = 0.0

        for region in 1:6
            panel = getregion(grid, region)
            ρp, up, vp = getregion(ρ, region).data, getregion(u, region).data, getregion(v, region).data

            for j in 1:N+1, i in 1:N+1
                ρᵛ = A.vertex_densityᶠᶠᶜ(i, j, 1, panel, ρp)
                if (i in (1, N+1)) && (j in (1, N+1))
                    k = round.(cartesian(panel.λᶠᶠᵃ[i, j], panel.φᶠᶠᵃ[i, j]), digits = 8) .+ 0.0
                    push!(get!(densities, k, NTuple{3, Float64}[]),
                          (ρᵛ, ℑxyᶠᶠᵃ(i, j, 1, panel, ρp), ζ₃ᶠᶠᶜ(i, j, 1, panel, up, vp)))
                else
                    ordinary_error = max(ordinary_error, abs(ρᵛ - ℑxyᶠᶠᵃ(i, j, 1, panel, ρp)))
                end
            end
        end

        spread(copies, n) = maximum(c[n] for c in copies) - minimum(c[n] for c in copies)

        @test length(densities) == 8
        @test all(length(copies) == 3 for copies in values(densities))
        @test ordinary_error == 0

        density_spread = maximum(spread(c, 1) for c in values(densities))
        nested_spread = maximum(spread(c, 2) for c in values(densities))
        curl_spread = maximum(spread(c, 3) / maximum(abs(x[3]) for x in c) for c in values(densities))

        @test density_spread < 1e-14
        @test nested_spread > 1e-4 # the two-point interpolation differs between the panels
        @test curl_spread < 1e-12

        work, global_work, face_error = vertex_work(N, grid, ρ, u, v)
        nested_factor(i, j, panel, ρp) = ℑxyᶠᶠᵃ(i, j, 1, panel, ρp) / A.vertex_densityᶠᶠᶜ(i, j, 1, panel, ρp)
        nested_work, _, _ = vertex_work(N, grid, ρ, u, v; density_factor = nested_factor)

        fixed, nested = normalized_vertex_work(work), normalized_vertex_work(nested_work)
        @info "Cube vertex work" N density_spread nested_spread curl_spread fixed nested global_work face_error

        @test all(length(w) == 3 for w in values(work)) # one share from each of the three faces
        @test face_error < 1e-10
        @test fixed < 1e-11
        @test nested > 1e-5
        @test abs(global_work) < 1e-12 # the whole centered pair does no work on the sphere

        # The upwind pairing gives the deviations no weight at a cube vertex
        panel = getregion(grid, 1)
        ρp, up, vp = getregion(ρ, 1).data, getregion(u, 1).data, getregion(v, 1).data
        weno = materialize_advection(CompressibleWENOVectorInvariant(order = 5, core_order = 2), panel)
        @test A.ρwʸ_ℑx_Δx_vᶠᶠᶜ(1, 1, 1, panel, weno, ρp, up, vp) == 0
        @test A.ρwˣ_ℑy_Δy_uᶠᶠᶜ(1, 1, 1, panel, weno, ρp, up, vp) == 0
    end
end

#####
##### The upwind pairing: the side of a reconstruction is taken from a transport that can cancel exactly, so the
##### tendencies must be continuous where it changes sign, at every corner of every panel
#####

# Lamb terms of both equations on all six panels, with the vorticity deviations stored (and exchanged between
# the panels) by the function the model calls
function lamb_terms(grid, ρ, u, v, scheme_constructor)
    scheme = AM.validate_momentum_advection(materialize_advection(scheme_constructor(), grid), grid)
    fill_halo_regions!((u, v))
    AM.update_advection_auxiliaries!(scheme, grid, (; u, v), (; ρu = u, ρv = v))
    return map(1:6) do region
        panel = getregion(grid, region)
        ρp, up, vp = getregion(ρ, region).data, getregion(u, region).data, getregion(v, region).data
        s = getregion(scheme, region)
        N = panel.Nx
        ([A.x_lamb_term(i, j, 1, panel, s, ρp, up, vp) for i in 1:N, j in 1:N],
         [A.y_lamb_term(i, j, 1, panel, s, ρp, up, vp) for i in 1:N, j in 1:N])
    end
end

largest(terms) = maximum(t -> max(maximum(abs, t[1]), maximum(abs, t[2])), terms)
largest_difference(a, b) = maximum(n -> max(maximum(abs, a[n][1] - b[n][1]), maximum(abs, a[n][2] - b[n][2])), 1:6)

global_work(grid, u, v, terms) = begin
    work, magnitude = 0.0, 0.0
    for region in 1:6
        panel = getregion(grid, region)
        up, vp = getregion(u, region).data, getregion(v, region).data
        for j in 1:panel.Ny, i in 1:panel.Nx
            wu = up[i, j, 1] * Vᶠᶜᶜ(i, j, 1, panel) * terms[region][1][i, j]
            wv = vp[i, j, 1] * Vᶜᶠᶜ(i, j, 1, panel) * terms[region][2][i, j]
            work += wu + wv
            magnitude += abs(wu) + abs(wv)
        end
    end
    work / magnitude
end

weno_pairing() = CompressibleWENOVectorInvariant(order = 5, core_order = 2)

# The transport that biases the deviation of the point (i, j) in the direction `d`
bias_transport(::Val{:x}, i, j, panel, scheme, up, vp) = A.x_bias_transportᶜᶠᶜ(i, j, 1, panel, scheme, up, vp)
bias_transport(::Val{:y}, i, j, panel, scheme, up, vp) = A.y_bias_transportᶠᶜᶜ(i, j, 1, panel, scheme, up, vp)

# Change one velocity sample next to the point until its bias transport is `target`. The x deviation at a v
# point is biased by u, the y deviation at a u point by v; the sample is inside the panel, so that only
# its halo copies have to follow.
function set_bias_transport!(dir, region, i, j, target, grid, u, v)
    panel = getregion(grid, region)
    scheme = materialize_advection(weno_pairing(), panel)
    N = panel.Nx
    field = dir === Val(:x) ? u : v
    iₛ, jₛ = dir === Val(:x) ? (clamp(i + (i == 1), 2, N), j) : (i, clamp(j + (j == 1), 2, N))
    original = getregion(field, region).data[iₛ, jₛ, 1]

    function residual(value)
        getregion(field, region).data[iₛ, jₛ, 1] = value
        fill_halo_regions!((u, v))
        return bias_transport(dir, i, j, panel, scheme, getregion(u, region).data, getregion(v, region).data) - target
    end

    a, b = original - 50, original + 50
    ra, rb = residual(a), residual(b)
    @assert ra * rb < 0
    for _ in 1:100
        c = (a + b) / 2
        rc = residual(c)
        (ra * rc <= 0) ? (b = c; rb = rc) : (a = c; ra = rc)
        (b - a) < eps(abs(c) + 1) && break
    end
    return iₛ, jₛ, (a + b) / 2
end

# The points within two cells of each of the four corners of a panel
corner_points(N) = [(i, j) for (I, J) in ((1:2, 1:2), (N-1:N, 1:2), (N-1:N, N-1:N), (1:2, N-1:N)) for j in J, i in I]

@testset "CompressibleWENOVectorInvariant: upwind pairing at the cube corners" begin
    N = 8
    grid, ρ, u, v = cubed_sphere_state(N)

    @testset "the bias transport is the multiplier's" begin
        error = 0.0
        for region in 1:6
            panel = getregion(grid, region)
            up, vp = getregion(u, region).data, getregion(v, region).data
            ρ₁ = fill!(similar(getregion(ρ, region).data), 1)
            scheme = materialize_advection(weno_pairing(), panel)

            for j in 1:N, i in 1:N
                # sum of the weights of the two corners, without the cube vertex
                W(a, b, w) = !A.at_cube_vertex(a, b, panel) * w(a, b, 1, panel, up, vp)
                Wˣ = W(i, j, A.x_deviation_weightᶠᶠᶜ) + W(i+1, j, A.x_deviation_weightᶠᶠᶜ)
                Wʸ = W(i, j, A.y_deviation_weightᶠᶠᶜ) + W(i, j+1, A.y_deviation_weightᶠᶠᶜ)
                Mˣ = sum(a -> A.ρwˣ_ℑy_Δy_uᶠᶠᶜ(a, j, 1, panel, scheme, ρ₁, up, vp), (i, i+1)) / Wˣ
                Mʸ = sum(b -> A.ρwʸ_ℑx_Δx_vᶠᶠᶜ(i, b, 1, panel, scheme, ρ₁, up, vp), (j, j+1)) / Wʸ
                error = max(error, abs(Mˣ - bias_transport(Val(:x), i, j, panel, scheme, up, vp)),
                                   abs(Mʸ - bias_transport(Val(:y), i, j, panel, scheme, up, vp)))
            end
        end
        @test error < 1e-13
    end

    @testset "the pairing does no work on the sphere" begin
        for M in (8, 24)
            gridᴹ, ρᴹ, uᴹ, vᴹ = cubed_sphere_state(M)
            work = global_work(gridᴹ, uᴹ, vᴹ, lamb_terms(gridᴹ, ρᴹ, uᴹ, vᴹ, weno_pairing))
            @info "Upwind pairing work" M work
            @test abs(work) < 1e-13
        end
    end

    @testset "continuity where the bias changes side, all corners of all panels" begin
        worst = 0.0
        cases = 0
        for region in 1:6, (i, j) in corner_points(N), dir in (Val(:x), Val(:y))
            grid, ρ, u, v = cubed_sphere_state(N)
            iₛ, jₛ, root = set_bias_transport!(dir, region, i, j, 0.0, grid, u, v)
            field = dir === Val(:x) ? u : v
            side(δ) = begin
                getregion(field, region).data[iₛ, jₛ, 1] = root + δ
                fill_halo_regions!((u, v))
                lamb_terms(grid, ρ, u, v, weno_pairing)
            end
            below, above = side(-1e-9), side(+1e-9)
            worst = max(worst, largest_difference(below, above) / largest(above))
            cases += 1
        end
        @info "Jump of the Lamb terms across a change of bias" cases worst
        @test cases == 6 * 16 * 2
        @test worst < 1e-7
    end
end

# In Float32 a share computed as one minus the other rounds to zero for flow along a panel axis, and the bias
# transport, normalized by the sum of two shares, would be 0/0
@testset "CompressibleWENOVectorInvariant: Float32 flow close to a panel axis" begin
    N = 12
    grid = ConformalCubedSphereGrid(CPU(), Float32; panel_size = (N, N, 1), z = (-1, 0), radius = 6371e3,
                                    horizontal_direction_halo = 4)
    ρ, u, v = CenterField(grid), XFaceField(grid), YFaceField(grid)

    for slow in (0f0, 1f-4, 1f-3), (U, V) in ((20f0, slow), (slow, 20f0)), region in 1:6
        panel = getregion(grid, region)
        ρp, up, vp = getregion(ρ, region).data, getregion(u, region).data, getregion(v, region).data
        fill!(ρp, 1); fill!(up, U); fill!(vp, V) # constant panel components, halos included
        scheme = materialize_advection(CompressibleWENOVectorInvariant(Float32; order = 5, core_order = 2), panel)

        finite = true
        for (i, j) in vcat(corner_points(N), [(6, 6)])
            finite &= isfinite(A.x_bias_transportᶜᶠᶜ(i, j, 1, panel, scheme, up, vp))
            finite &= isfinite(A.y_bias_transportᶠᶜᶜ(i, j, 1, panel, scheme, up, vp))
            finite &= isfinite(A.x_deviation_taperᶜᶠᶜ(i, j, 1, panel, scheme, up, vp))
            finite &= isfinite(A.y_deviation_taperᶠᶜᶜ(i, j, 1, panel, scheme, up, vp))
        end
        terms = lamb_terms(grid, ρ, u, v, () -> CompressibleWENOVectorInvariant(Float32; order = 5, core_order = 2))
        finite &= all(isfinite, terms[region][1]) && all(isfinite, terms[region][2])
        @test finite
    end
end

# The corner vorticity stored in fields and the inline one give the same Lamb terms, cube vertices included
@testset "Stored corner vorticity on cube panels" begin
    N = 8
    grid, ρ, u, v = cubed_sphere_state(N)

    schemes = (CompressibleVectorInvariant(core_order = 2), CompressibleVectorInvariant(),
               CompressibleWENOVectorInvariant(order = 5),
               CompressibleWENOVectorInvariant(order = 5, vorticity_pairing = A.UpwindVorticityPairing(self_part = false)))

    for region in 1:6, description in schemes
        panel = getregion(grid, region)
        ρp, up, vp = getregion(ρ, region), getregion(u, region), getregion(v, region)
        inline = materialize_advection(description, panel)
        stored = AM.validate_momentum_advection(inline, panel)
        @test stored.vorticity_fields isa NamedTuple
        AM.update_advection_auxiliaries!(stored, panel, (; u = up, v = vp), (; ρu = up, ρv = vp))
        # the deviations too are stored by `stored` only
        for lamb in (A.x_lamb_term, A.y_lamb_term)
            a = [lamb(i, j, 1, panel, inline, ρp, up, vp) for i in 1:N, j in 1:N]
            b = [lamb(i, j, 1, panel, stored, ρp, up, vp) for i in 1:N, j in 1:N]
            @test maximum(abs, a .- b) ≤ 1e-12 * maximum(abs, a)
        end
    end
end

# The stored vorticity needs no momentum: a velocity-form scheme takes the full vorticity from the same fields
@testset "Full corner vorticity from the velocities" begin
    N = 8
    grid, ρ, u, v = cubed_sphere_state(N)
    ζ = A.corner_vorticity_fields(grid)
    A.update_corner_vorticity!(ζ, grid, u, v)

    for region in 1:6
        panel = getregion(grid, region)
        up, vp, ζp = getregion(u, region), getregion(v, region), getregion(ζ.ζ, region)
        inline = [ζ₃ᶠᶠᶜ(i, j, 1, panel, up, vp) for i in 1:N+1, j in 1:N+1]
        stored = [ζp[i, j, 1] for i in 1:N+1, j in 1:N+1]
        @test maximum(abs, inline .- stored) ≤ 1e-12 * maximum(abs, inline)
    end
end

