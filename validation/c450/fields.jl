using StaticArrays: SVector
using LinearAlgebra: cross, dot, normalize, norm
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Advection: materialize_advection, AdaptiveVerticallyImplicitDiscretization
using Oceananigans.Coriolis: x_f_cross_U, y_f_cross_U
using Test, Printf
const AM = Breeze.AtmosphereModels
const BA = Breeze.Advection
const CE = Breeze.CompressibleEquations
const TF = Breeze.TerrainFollowingDiscretization
const axis = SVector(-sind(45.0), 0.0, cosd(45.0))
const rotation_speed = 2π * 6371220 / (12 * 86400)
const ω = 7.848e-6
point(λ, φ) = SVector(cosd(φ)*cosd(λ), cosd(φ)*sind(λ), sind(φ))
center(g,i,j) = point(Float64(g.λᶜᶜᵃ[i,j]), Float64(g.φᶜᶜᵃ[i,j]))

# Tangent along the oriented dual arc at the native face.
function face(g,i,j,x)
    a = center(g,i-x,j-(!x))
    b = center(g,i,j)
    r = x ? point(Float64(g.λᶠᶜᵃ[i,j]), Float64(g.φᶠᶜᵃ[i,j])) :
            point(Float64(g.λᶜᶠᵃ[i,j]), Float64(g.φᶜᶠᵃ[i,j]))
    return r, normalize(cross(cross(a,b),r))
end

velocity(::Val{:tilt}, r, radius) = rotation_speed * cross(axis,r)
pressure(::Val{:tilt}, r, radius, Ω) = -(radius*Ω + rotation_speed/2)*rotation_speed*dot(axis,r)^2

# R=4, K=ω. Cartesian form of r × ∇ψ avoids chart singularities at the poles.
function velocity(::Val{:rh4}, r, radius)
    x,y,z = r
    w = complex(x,y)
    return radius*ω*cross(r,SVector(4z*real(w^3), -4z*imag(w^3), real(w^4)-1))
end

function pressure(::Val{:rh4}, r, radius, Ω)
    x,y,z = r
    t = x*x + y*y
    w = complex(x,y)
    A = ω/2*(2Ω+ω)*t + ω^2/4*t^3*(5t^2 + 26t - 32)
    B = 2ω*(Ω+ω)/30*(22-25t)*real(w^4)
    C = ω^2/4*(5t-6)*real(w^8)
    return radius^2*(A+B+C)
end

# Independent continuum directional derivatives on the unit sphere. The tilted velocity
# axis differs from the geographic spin axis, so the exact total tendency need not vanish.
function exact(case,r,e,radius,Ω,h=1e-5)
    U = velocity(case,r,radius)
    d = iszero(norm(U)) ? e : normalize(U)
    step(t,s) = cos(h)*r + s*sin(h)*t
    advection = norm(U)*dot(e,velocity(case,step(d,1),radius)-velocity(case,step(d,-1),radius))/(2h*radius)
    ke = (sum(abs2,velocity(case,step(e,1),radius))-sum(abs2,velocity(case,step(e,-1),radius)))/(4h*radius)
    coriolis = 2Ω*r[3]*dot(e,cross(r,U))
    gradient = (pressure(case,step(e,1),radius,Ω)-pressure(case,step(e,-1),radius,Ω))/(2h*radius)
    return SVector(ke,advection-ke,0.0,advection,coriolis,gradient,advection+coriolis+gradient)
end

function schemes(FT)
    td = AdaptiveVerticallyImplicitDiscretization(FT; cfl=FT(0.5))
    td.Δt[] = FT(240)
    make(;kw...) = Breeze.MomentumCoupledVelocityWENOVectorInvariant(FT; order=5,time_discretization=td,kw...)
    cross_scheme = Oceananigans.Centered(FT; order=2)
    current = make(;cross_scheme,divergence_split=BA.VelocityDifference(BA.SelfUpwindedCornerDivergence()))
    return (; current, old=make(), momentum=make(;cross_scheme,divergence_split=BA.MomentumDifference()))
end

function initialize(grid,case,Ω)
    u,v,w = XFaceField(grid),YFaceField(grid),ZFaceField(grid)
    ρ,p,base = CenterField(grid),CenterField(grid),CenterField(grid)
    for f in (ρ,w)
        for panel in 1:6
            fill!(parent(getregion(f,panel)),f === ρ ? 1 : 0)
        end
    end
    for panel in 1:6
        g = getregion(grid,panel)
        U,V,P,B = map(f->getregion(f,panel),(u,v,p,base))
        radius = Float64(g.radius)
        for j in 1:g.Ny, i in 1:g.Nx
            potential = pressure(case,center(g,i,j),radius,Ω)
            for (x,f) in ((true,U),(false,V))
                r,e = face(g,i,j,x)
                speed = dot(e,velocity(case,r,radius))
                for k in 1:g.Nz
                    f[i,j,k] = speed
                end
            end
            for k in 1:g.Nz
                B[i,j,k] = 100000 - 981*(k-0.5)
                P[i,j,k] = B[i,j,k]+potential
            end
        end
    end
    fill_halo_regions!((u,v))
    foreach(fill_halo_regions!, (p,base))
    return (;u,v,w,ρ,p,base)
end

function state(fields,panel,FT)
    u,v,w,ρ,p,base = map(f->getregion(f,panel),values(fields))
    metrics = TF.TerrainMetrics(nothing,nothing,nothing,FT(1000),TF.SlopeOutsideInterpolation())
    ref = CE.ExnerReferenceState(FT(1e5),FT(1e5),FT(1),FT(300),FT(1e5),base,ρ,nothing)
    dynamics = Breeze.CompressibleDynamics(nothing,ρ,ρ,p,FT(1e5),FT(1e5),ref,metrics,w,w,nothing,nothing)
    return (;u,v,w), (;ρu=u,ρv=v,ρw=w), dynamics
end
