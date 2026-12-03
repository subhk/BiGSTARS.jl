# ==============================================================================
# results.jl — eigenproblem result types + spectral post-processing shared by the
# SLEPc solve path and by reconstruction. (Was eig_solver.jl; the serial
# machinery was removed when SLEPc/PETSc became the sole eigensolver.)
# ==============================================================================

"""
    ConvergenceHistory

Tracks adaptive-shift convergence information during an eigenvalue solve.
"""
mutable struct ConvergenceHistory
    attempts::Vector{Float64}           # shift values attempted
    converged::Vector{Bool}             # whether each attempt converged
    eigenvalues::Vector{ComplexF64}     # λ₁ found at each attempt
    errors::Vector{String}              # message for failed attempts
    final_shift::Float64                # final accepted shift
    total_iterations::Int               # reserved (kept for layout compatibility)

    ConvergenceHistory() = new(Float64[], Bool[], ComplexF64[], String[], 0.0, 0)
end

"""
    SolverResults

Computed eigenpairs plus metadata for one eigenproblem.

# Fields
- `eigenvalues::Vector{ComplexF64}`
- `eigenvectors::Matrix{ComplexF64}`
- `converged::Bool`
- `method_used::Symbol`
- `final_shift::Float64`
- `iterations::Int`
- `solve_time::Float64`
- `history::ConvergenceHistory`
"""
struct SolverResults
    eigenvalues::Vector{ComplexF64}
    eigenvectors::Matrix{ComplexF64}
    converged::Bool
    method_used::Symbol
    final_shift::Float64
    iterations::Int
    solve_time::Float64
    history::ConvergenceHistory
end

"""
    sort_eigenvalues!(λ, Χ, by; rev=true, σ=nothing) -> (λ, Χ)

Return reordered copies. `:nearest` sorts by ascending `|λ - σ|` (requires `σ`),
the mode shift-and-invert targets, so `[1]` is the mode at the shift. `:R`/`:I`/`:M`
sort by real/imaginary part / magnitude.
"""
function sort_eigenvalues!(λ::Vector, Χ::Matrix, by::Symbol; rev::Bool=true,
                           σ::Union{Real,Nothing}=nothing)
    if by === :nearest
        σ === nothing && throw(ArgumentError("sortby=:nearest requires the shift σ"))
        idx = sortperm(λ, by = x -> abs(x - σ))      # ascending: nearest the shift first
    else
        sortfun = by == :R ? real : by == :I ? imag : abs
        idx = sortperm(λ, by=sortfun, rev=rev)
    end
    return λ[idx], Χ[:, idx]
end

# Validate each finite eigenpair against its own images under A and B. A small
# mass can simply reflect equation units. Scaling by max(1, |λ|) treats near-zero
# eigenvalues with an absolute tolerance and limits overflow for large λ.
function _mode_residual_norms(λ, ax, bx)
    scale = max(1.0, abs(λ))
    residual = 0.0
    for i in eachindex(ax, bx)
        residual = max(residual, abs(ax[i] / scale - (λ / scale) * bx[i]))
    end
    return [residual, maximum(abs, ax; init=0.0) / scale, maximum(abs, bx; init=0.0)]
end

function _is_finite_mode(λ, norms, tol)
    residual, scaled_a, mass = norms
    return isfinite(λ) && all(isfinite, norms) && mass > 0 &&
           residual <= max(sqrt(tol), sqrt(eps(Float64))) * (scaled_a + mass)
end

"""
    print_summary(r::SolverResults)

Print a compact summary of one solve result.
"""
function print_summary(r::SolverResults)
    println("Eigenvalue Solver Results")
    println("   Method: $(r.method_used)")
    println("   Converged: $(r.converged ? "✅ Yes" : "❌ No")")
    println("   Final shift: $(r.final_shift)")
    @printf("   Total time: %.3fs\n", r.solve_time)
    println("   Attempts: $(length(r.history.attempts))")
    if r.converged && !isempty(r.eigenvalues)
        for (i, λ) in enumerate(r.eigenvalues)
            @printf("   [%d] % .6f %+.6fi\n", i, real(λ), imag(λ))
        end
    end
    return nothing
end
