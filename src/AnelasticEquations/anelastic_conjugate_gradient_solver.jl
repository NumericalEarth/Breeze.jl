#####
##### Preconditioned conjugate-gradient anelastic pressure solver for immersed boundaries
#####
##### On an ImmersedBoundaryGrid the default Fourier–tridiagonal solve ignores the immersed
##### boundary, so the projected momentum is divergent in cells next to it and mass leaks
##### through solid faces. This solver iterates on the operator of the masked grid instead,
#####
#####     V ∇·(ρᵣ ∇φ) = V ∇·(ρŨ) / Δt,
#####
##### with the gradient zeroed across immersed faces by the ImmersedBoundaryGrid operators
##### (homogeneous Neumann on the body). It is preconditioned by the Fourier–tridiagonal
##### anelastic solve on the underlying grid. φ = αᵣp′ is the kinematic pressure that
##### `make_pressure_correction!` applies as ρu -= Δt ρᵣ ∇φ.
#####
##### The solver is Oceananigans' `ConjugateGradientPoissonSolver` with the anelastic operator as its
##### linear operation; the operator's type identifies it as the anelastic solver. (Oceananigans' fused
##### kernels assume the constant-coefficient Laplacian, so it takes the generic iteration.)
#####

struct AnelasticConjugateGradientSolver{FT, T, I}
    reltol :: T
    abstol :: T
    maxiter :: I
    AnelasticConjugateGradientSolver{FT}(reltol::T, abstol::T, maxiter::I) where {FT, T, I} = new{FT, T, I}(reltol, abstol, maxiter)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Settings for the conjugate-gradient anelastic pressure solve, preconditioned by the
Fourier–tridiagonal solve, which replace this object when the model is built. It is what
the default becomes on an `ImmersedBoundaryGrid`, and can be passed on any
grid as `AnelasticDynamics(reference_state; pressure_solver=...)`. `reltol` and `abstol` apply to
the volume-normalized residual; `maxiter` caps the iterations per solve. The Fourier–tridiagonal
preconditioner takes the `pressure_solver_float_type` of `AnelasticDynamics`.
"""
AnelasticConjugateGradientSolver(; reltol=1e-8, abstol=1e-10, maxiter=100) =
    AnelasticConjugateGradientSolver{Nothing}(promote(reltol, abstol)..., maxiter)

pressure_solver_specification(s::AnelasticConjugateGradientSolver, FT) =
    AnelasticConjugateGradientSolver{FT}(s.reltol, s.abstol, s.maxiter)

Base.summary(s::AnelasticConjugateGradientSolver{FT}) where FT =
    string("AnelasticConjugateGradientSolver(reltol=", s.reltol, ", maxiter=", s.maxiter, ")")

#####
##### Operator: V ∇·(ρᵣ ∇φ)
#####

# No flux through faces on or inside the immersed boundary (the same faces whose velocity is masked)
@inline open_face(i, j, k, grid, ℓx, ℓy, ℓz) = !peripheral_node(i, j, k, grid, ℓx, ℓy, ℓz)

@inline ρAx_∂x(i, j, k, grid, ρᵣ, φ) =
    @inbounds open_face(i, j, k, grid, Face(), Center(), Center()) * ρᵣ[i, j, k] * Axᶠᶜᶜ(i, j, k, grid) * ∂xᶠᶜᶜ(i, j, k, grid, φ)
@inline ρAy_∂y(i, j, k, grid, ρᵣ, φ) =
    @inbounds open_face(i, j, k, grid, Center(), Face(), Center()) * ρᵣ[i, j, k] * Ayᶜᶠᶜ(i, j, k, grid) * ∂yᶜᶠᶜ(i, j, k, grid, φ)
@inline ρAz_∂z(i, j, k, grid, ρᵣ, φ) =
    open_face(i, j, k, grid, Center(), Center(), Face()) * ℑzᵃᵃᶠ(i, j, k, grid, ρᵣ) * Azᶜᶜᶠ(i, j, k, grid) * ∂zᶜᶜᶠ(i, j, k, grid, φ)

@inline anelastic_V_divergence_of_gradient(i, j, k, grid, ρᵣ, φ) =
    δxᶜᵃᵃ(i, j, k, grid, ρAx_∂x, ρᵣ, φ) +
    δyᵃᶜᵃ(i, j, k, grid, ρAy_∂y, ρᵣ, φ) +
    δzᵃᵃᶜ(i, j, k, grid, ρAz_∂z, ρᵣ, φ)

@kernel function _anelastic_operator!(Aφ, grid, ρᵣ, φ)
    i, j, k = @index(Global, NTuple)
    active = !inactive_cell(i, j, k, grid)
    @inbounds Aφ[i, j, k] = active * anelastic_V_divergence_of_gradient(i, j, k, grid, ρᵣ, φ)
end

# The linear operation of Oceananigans' ConjugateGradientSolver, called as linear_operation!(Aφ, φ)
struct AnelasticOperator{R}
    reference_density :: R
end

function (operator::AnelasticOperator)(Aφ, φ)
    grid = φ.grid
    fill_halo_regions!(φ)
    launch!(architecture(grid), grid, :xyz, _anelastic_operator!, Aφ, grid, operator.reference_density, φ)
    return nothing
end

Base.summary(::AnelasticOperator) = "AnelasticOperator"

const AnelasticConjugateGradientPoissonSolver =
    ConjugateGradientPoissonSolver{<:Any, <:Any, <:ConjugateGradientSolver{<:Any, <:Any, <:AnelasticOperator}}

#####
##### Preconditioner: the Fourier–tridiagonal anelastic solve on the underlying grid
#####

struct AnelasticFourierPreconditioner{S}
    fourier_solver :: S
end

Base.summary(::AnelasticFourierPreconditioner) = "AnelasticFourierPreconditioner"

# The CG residual r is volume-weighted (V × source). The Fourier–tridiagonal source term is Δz × source,
# so it is r / (Δx Δy) = r Δz / V.
@kernel function _volume_to_fourier_source!(rhs, grid, r)
    i, j, k = @index(Global, NTuple)
    @inbounds rhs[i, j, k] = r[i, j, k] * Δzᶜᶜᶜ(i, j, k, grid) * V⁻¹ᶜᶜᶜ(i, j, k, grid)
end

function Solvers.precondition!(z, preconditioner::AnelasticFourierPreconditioner, r, args...)
    solver = preconditioner.fourier_solver
    grid = solver.grid
    launch!(architecture(grid), grid, :xyz, _volume_to_fourier_source!, solver.source_term, grid, r)
    fill!(solver.storage, 0)
    solve!(z, solver)
    mask_immersed_field!(z, zero(eltype(z)))
    return z
end

#####
##### Construction and solve
#####

function materialize_pressure_solver(method::AnelasticConjugateGradientSolver{FT}, reference_state, grid) where FT
    ρᵣ = reference_state.density
    fourier_solver = anelastic_pressure_solver(FT, pressure_solver_grid(grid), ρᵣ)
    preconditioner = AnelasticFourierPreconditioner(fourier_solver)
    rhs = CenterField(grid)

    conjugate_gradient_solver = ConjugateGradientSolver(AnelasticOperator(ρᵣ);
                                                        template_field = rhs,
                                                        reltol = method.reltol,
                                                        abstol = method.abstol,
                                                        maxiter = method.maxiter,
                                                        preconditioner,
                                                        enforce_gauge_condition! = ZeroMeanGaugeCondition(grid),
                                                        residual_norm = VolumeInverseNorm(grid))

    return ConjugateGradientPoissonSolver(grid, rhs, conjugate_gradient_solver)
end

AtmosphereModels.update_pressure_solver!(solver::AnelasticConjugateGradientPoissonSolver, dynamics::AnelasticDynamics) =
    AtmosphereModels.update_pressure_solver!(solver.conjugate_gradient_solver.preconditioner.fourier_solver, dynamics)

@kernel function _volume_weighted_anelastic_source!(rhs, grid, ρŨ, Δt)
    i, j, k = @index(Global, NTuple)
    active = !inactive_cell(i, j, k, grid)
    ρu, ρv, ρw = ρŨ
    @inbounds rhs[i, j, k] = active * Vᶜᶜᶜ(i, j, k, grid) * divᶜᶜᶜ(i, j, k, grid, ρu, ρv, ρw) / Δt
end

function solve_for_anelastic_pressure!(φ, solver::AnelasticConjugateGradientPoissonSolver, ρŨ, Δt)
    grid = solver.grid
    arch = architecture(grid)
    kernel_Δt = kernel_time_step(arch, grid, Δt)
    launch!(arch, grid, :xyz, _volume_weighted_anelastic_source!, solver.right_hand_side, grid, ρŨ, kernel_Δt)
    # Warm-started from the previous pressure φ
    solve!(φ, solver.conjugate_gradient_solver, solver.right_hand_side)
    return φ
end
