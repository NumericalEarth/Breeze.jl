#####
##### Fields of the column grid as N × Nz arrays
#####

columns(f) = view(interior(f), :, 1, :)
surface(f) = view(interior(f), :, 1, 1:1)
grid_data(g) = g.data
