#####
##### Fields of the column grid as N × Nz arrays, and the transforms of the grid variables
#####

columns(f) = view(interior(f), :, 1, :)
surface(f) = view(interior(f), :, 1, 1:1)
grid_data(g) = g.data

to_spectral!(s, g, op) = transform!(s, g, op.transform)
to_grid!(g, s, op; unscale_coslat = false) = transform!(g, s, op.transform; unscale_coslat)

# The last degree of the spectrum (lmax) exists only for the recursions of vector quantities: ζ and δ
# vanish there and the gradient of a scalar's coefficients there is not a gradient. Scalars are kept
# below it, or the pressure gradient force of their last degree feeds a growing mode (l = 61–63 at T63).
truncate_last_degree!(s) = (s.data .*= (s.spectrum.l_indices .< s.spectrum.lmax); nothing)

# Horizontal divergence, in grid space, of the vector field whose components divided by cos φ are
# in the grid variables U and V. The divergence of a flux is a tendency of a scalar and is kept below
# the last degree as the scalars are: the mass flux divergence, hence the tendency of the surface
# pressure and the vertical mass flux, and the flux divergence of every scalar take the same linear
# truncation, so that the flux of a uniform mass fraction q stays q times the mass flux, and the
# dynamics leaves the surface pressure on the harmonics that the end-of-step projection keeps.
function grid_divergence!(out, U, V, op)
    S = op.spectral_scratch
    to_spectral!(S.a, U, op)
    to_spectral!(S.b, V, op)
    divergence!(S.c, S.a, S.b, op.transform; radius = op.radius)
    truncate_last_degree!(S.c)
    to_grid!(out, S.c, op)
    return nothing
end

# Horizontal gradient, in grid space, of the field in the grid variable `work`
function grid_gradient!(outˣ, outʸ, work, op)
    S = op.spectral_scratch
    to_spectral!(S.a, work, op)
    truncate_last_degree!(S.a)
    ∇!(S.b, S.c, S.a, op.transform; radius = op.radius)
    to_grid!(outˣ, S.b, op; unscale_coslat = true)
    to_grid!(outʸ, S.c, op; unscale_coslat = true)
    return nothing
end

keep_last_degree!(s) = (s.data .*= (s.spectrum.l_indices .== s.spectrum.lmax); nothing)
