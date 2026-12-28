#####
##### The centered Lamb pair of CompressibleVectorInvariant on the conformal cubed sphere: the three panels
##### that meet at a cube vertex must give it one density, and the work of the paired u and v tendencies,
##### summed per physical vertex, must cancel with a variable density.
#####

using Breeze
using Oceananigans
using Oceananigans.Advection: materialize_advection
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Operators: Vᶠᶜᶜ, Vᶜᶠᶜ, Axᶠᶜᶜ, Ayᶜᶠᶜ, ζ₃ᶠᶠᶜ, ℑxyᶠᶠᵃ
using Oceananigans.Utils: getregion
using Random
using Test

const A = Breeze.Advection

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
