# Independent pressure-work check of the alternative CPU algorithms.
include("cost_study.jl")
include("work.jl")
direct_project!(args...) = solve_wall!(factorization[],args...)
@testset "Work identity with cached geometry and direct ground solve" begin
    for n in (64,128)
        g=terrain_grid(n, x->250exp(-(x/4000)^2)*cospi(x/4000)^2)
        coefficients[]=cache_geometry(g)
        factorization[]=wall_factor(g)
        for s in (:original,:direct,:cached,:both)
            mode[]=s
            project! = s in (:direct,:both) ? direct_project! : CE.project_ground!
            work("$(n)-$(s)",LinearDecay(),g;project!)
        end
    end
end
