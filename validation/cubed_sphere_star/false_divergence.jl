# Divergence of the StarVolumeFlux transport for non-divergent winds, whose exact value is zero, and what it
# means for an air column. Operators: Oceananigans a3633e948. One horizontal layer; the operator is linear and
# level-independent, so a column with wind profile U(z) has divergence δ₁ U(z) / U₀.
using Oceananigans, Printf
using Oceananigans.MultiRegion: StarVolumeFlux, set_line_mean_velocity!, compute_face_normal_velocities!
using Oceananigans.Operators: Δxᶜᶠᶜ, Δyᶠᶜᶜ, Azᶜᶜᶜ
using Oceananigans.Utils: getregion

const R = Oceananigans.defaults.planet_radius
cross³(a, b) = (a[2]b[3] - a[3]b[2], a[3]b[1] - a[1]b[3], a[1]b[2] - a[2]b[1])
dot³(a, b) = a[1]b[1] + a[2]b[2] + a[3]b[3]
unit³(a) = a ./ sqrt(dot³(a, a))

# flows with unit maximum speed (m/s) and their vorticity scale
rotation(axis) = r -> cross³(axis, r)
# zonal jet sin²(2φ): zonal speed as a function of the unit position vector
jet(r) = (s = 4 * r[3]^2; s .* (-r[2], r[1], 0.0) .* sqrt(max(0, 1 - r[3]^2)))     # sin²2φ / cos φ = 4 sin²φ cos φ
rh(r) = (w = complex(r[1], r[2])^3; (4r[3] * real(w), -4r[3] * imag(w), -1 + real(w * complex(r[1], r[2]))))
wave4(r) = cross³(r, rh(r))

const FLOWS = (("rotation, axis in the equator", rotation(unit³((1.0, -1.0, 0.0)))),
               ("rotation, tilted axis",         rotation(unit³((0.4, -0.3, 0.7)))),
               ("zonal sheared jet sin²2φ",      jet),
               ("wave 4",                        wave4))

# maximum speed, sampled
sphere = [(cosd(φ)cosd(λ), cosd(φ)sind(λ), sind(φ)) for λ in -180:1:180, φ in -90:0.5:90]
speed_maximum(U) = maximum(r -> sqrt(dot³(U(r), U(r))), sphere)

# largest |∇ × U| per unit radius, by centered differences on the sphere
function vorticity_maximum(U)
    h = 1e-5
    ζ(r) = begin
        e₁ = unit³(cross³(abs(r[3]) < 0.9 ? (0.0, 0.0, 1.0) : (1.0, 0.0, 0.0), r)); e₂ = cross³(r, e₁)
        ∂(a, b) = (dot³(U(unit³(r .+ h .* a)), b) - dot³(U(unit³(r .- h .* a)), b)) / 2h
        ∂(e₁, e₂) - ∂(e₂, e₁)
    end
    return maximum(r -> abs(ζ(r)), sphere) / R
end

const RINGS = ((0, 0), (1, 1), (2, 2), (3, 5), (6, 12), (13, 10^6))

# star divergence (1/s) per unit wind speed, [i, j, p]
function star_divergence(grid, U)
    N = size(grid.region_grids[1], 1)
    velocities = (u = XFaceField(grid), v = YFaceField(grid))
    set_line_mean_velocity!(velocities, U)
    ũ, ṽ = XFaceField(grid), YFaceField(grid)
    compute_face_normal_velocities!(ũ, ṽ, velocities.u, velocities.v)
    D = zeros(N, N, 6)
    for p in 1:6
        g = getregion(grid, p); a = getregion(ũ, p); b = getregion(ṽ, p)
        for j in 1:N, i in 1:N
            D[i, j, p] = (Δyᶠᶜᶜ(i+1, j, 1, g) * a[i+1, j, 1] - Δyᶠᶜᶜ(i, j, 1, g) * a[i, j, 1] +
                          Δxᶜᶠᶜ(i, j+1, 1, g) * b[i, j+1, 1] - Δxᶜᶠᶜ(i, j, 1, g) * b[i, j, 1]) / Azᶜᶜᶜ(i, j, 1, g)
        end
    end
    return D
end

results = Dict{Tuple{String, Int}, Any}()
for N in (24, 48, 96, 180)
    grid = ConformalCubedSphereGrid(CPU(); panel_size = (N, N, 1), z = (-1, 0), horizontal_direction_halo = 6,
                                    non_uniform_conformal_mapping = true, volume_flux_operator = StarVolumeFlux())
    ring = [min(i-1, N-i) + min(j-1, N-j) for i in 1:N, j in 1:N]
    area = [Azᶜᶜᶜ(i, j, 1, getregion(grid, p)) for i in 1:N, j in 1:N, p in 1:6]
    for (name, shape) in FLOWS
        scale = speed_maximum(shape)
        U = r -> shape(r) ./ scale
        D = star_divergence(grid, U)
        ζ = vorticity_maximum(U)
        peaks = [(s = [D[i, j, p] for i in 1:N, j in 1:N, p in 1:6 if lo <= ring[i, j] <= hi]; isempty(s) ? 0.0 : maximum(abs, s)) for (lo, hi) in RINGS]
        rms = sqrt(sum(abs2.(D) .* area) / sum(area))
        corner = argmax(abs.(D))
        @printf("DIV N=%d %-30s |div|max/|zeta|max by ring 0,1,2,3-5,6-12,13+: %s  rms %.5f  peak ring %d  per 1 m/s: %.4e 1/s, zeta %.4e 1/s\n",
                N, name, join((@sprintf("%.4f", q / ζ) for q in peaks), " "), rms / ζ, ring[corner[1], corner[2]], maximum(abs, D), ζ)
        results[(name, N)] = (; peak = maximum(abs, D), ring1 = peaks[2], far = peaks[end])
    end
end

##### A dry and a moist column on the worst cell
const g₀ = 9.81
ρ(z) = 1.2 * exp(-z / 8e3)
qv(z) = 0.016 * exp(-z / 2.5e3)
jet_profile(z) = z < 10e3 ? sinpi(z / 20e3) : max(0, 1 - (z - 10e3) / 15e3)   # unit peak at 10 km
low_profile(z) = 1 - min(z, 10e3) / 20e3                                          # unit at the ground
integral(f, a, b; n = 4000) = (h = (b - a) / n; h * sum(f(a + (k - 1/2) * h) for k in 1:n))

for N in (24, 48, 96, 180), (name, _) in FLOWS, (label, speed, profile) in (("jet 30 m/s", 30, jet_profile), ("jet 60 m/s", 60, jet_profile),
                                                                          ("wind 15 m/s at ground", 15, low_profile))
    δ = results[(name, N)].peak * speed          # worst cell
    column = integral(z -> ρ(z) * profile(z), 0, 30e3)
    dpsdt = g₀ * δ * column * 86400 / 100        # hPa/day if nothing compensated it
    w(z) = δ * integral(ζ -> ρ(ζ) * profile(ζ), 0, z) / ρ(z) * 1000     # mm/s
    moisture = δ * integral(z -> ρ(z) * qv(z) * profile(z), 0, 30e3) * 86400     # kg m⁻² day⁻¹ = mm/day
    @printf("AIR N=%d %-30s %-22s worst cell: |div| %.2e 1/s, false w at 2/5/10 km %.1f %.1f %.1f mm/s, uncompensated ps tendency %.2f hPa/day, moisture convergence %.2f mm/day\n",
            N, name, label, δ, w(2e3), w(5e3), w(10e3), dpsdt, moisture)
end
