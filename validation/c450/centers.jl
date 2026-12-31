# East/north normal faces on the last local row come from a connected panel.
function centered!(stats,residuals,grid)
    n = size(residuals,1)
    for panel in 1:6
        g = getregion(grid,panel)
        for j in 1:n, i in 1:n
            u = residuals[i,j,1,panel]
            v = residuals[i,j,2,panel]
            east = i<n ? residuals[i+1,j,1,panel] :
                   isodd(panel) ? residuals[1,j,1,panel+1] : residuals[n+1-j,1,2,mod1(panel+2,6)]
            north = j<n ? residuals[i,j+1,2,panel] :
                    iseven(panel) ? residuals[i,1,2,mod1(panel+1,6)] : residuals[1,n+1-i,1,mod1(panel+2,6)]
            dx,dy = min(i-1,n-i), min(j-1,n-j)
            zone = max(dx,dy)<4 ? 6 : min(dx,dy)<4 ? 7 : 8
            for t in eachindex(terms)
                error = hypot(u[t]+east[t],v[t]+north[t])/2
                for z in (5,zone)
                    record!(stats[t,z],error,g.Azᶜᶜᵃ[i,j],(panel,i,j,0))
                end
            end
        end
    end
end
