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

# Keep ordinary distances at full precision, including subnormals. For
# distances exceeding floatmax, compare quarter distances after all the
# representable ones. Scaling before subtraction leaves room for both
# complex components even at opposite ends of the floating-point range.
function _target_distance_key(λ, σ)
    d = abs(λ - σ)
    return isfinite(d) ? (false, d) : (true, abs(λ / 4 - σ / 4))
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
        idx = sortperm(λ, by = x -> _target_distance_key(x, σ))
    else
        sortfun = by == :R ? real : by == :I ? imag : abs
        idx = sortperm(λ, by=sortfun, rev=rev)
    end
    return λ[idx], Χ[:, idx]
end

# A shift-and-invert solve cannot factor A - σB at a known eigenvalue.
# Recovering λ from a shifted solve can lose digits near zero. Bound this
# cancellation by the rounding scale of the source shift. A fixed absolute
# tolerance would mark every nearby shift as singular in small units.
function _at_shift(λ, σ, tol, source_shift=σ)
    scale = max(_component_max(λ), abs(σ))
    roundoff = 64eps(max(scale, abs(source_shift)))
    return abs(λ-σ) <= max(roundoff, tol * scale)
end

# A numeric ϵ is an absolute tolerance in the caller's eigenvalue units.
# With the default, compare relative distances in safe common units.
function _stable_leads(a, b, ϵ)
    isnothing(ϵ) || return abs(a - b) < ϵ
    scale = max(_component_max(a), _component_max(b))
    iszero(scale) && return true
    x, y = a / scale, b / scale
    return abs(x-y) < 1e-5 * max(abs(x), abs(y))
end

# Compare complete, residual-checked batches in order of distance from the
# requested target. Do not splice together different bases of a repeated
# eigenspace. Within solver precision retain the earlier attempt unless the
# new one supplies a closer subsequent mode or fills a missing requested mode.
function _prefer_target_batch(candidate, best, target, nev, tol)
    for i in 1:min(nev, length(candidate), length(best))
        a, b = candidate[i], best[i]
        # Compare in common units, including when the whole spectrum is
        # much smaller than one. Scaling first also avoids overflow in a-σ.
        scale = max(abs(target), _component_max(a), _component_max(b))
        iszero(scale) && continue
        σ = target / scale
        da, db = abs(a / scale - σ), abs(b / scale - σ)
        abs(da - db) <= max(tol, 8eps(Float64)) && continue
        return da < db
    end
    return min(length(candidate), nev) > min(length(best), nev)
end

# Validate each finite eigenpair against its own images under A and B. A small
# mass can simply reflect equation units. Use the largest real or imaginary
# component throughout. A complex number can have two finite components but
# an infinite magnitude, which would zero out the normalized residual.
function _mode_residual_norms(λ, ax, bx)
    scale = max(1.0, _component_max(λ))
    normalized = λ / scale
    residual = scaled_a = mass = 0.0
    for i in eachindex(ax, bx)
        a, b = ax[i] / scale, bx[i]
        residual = max(residual, _component_max(a - normalized * b))
        scaled_a = max(scaled_a, _component_max(a))
        mass = max(mass, _component_max(b))
    end
    return [residual, scaled_a, mass]
end

function _is_finite_mode(λ, norms, tol)
    residual, scaled_a, mass = norms
    isfinite(λ) && all(isfinite, norms) && mass > 0 || return false
    # The sum of two finite norms can exceed floatmax.
    scale = max(scaled_a, mass)
    return residual / scale <= max(sqrt(tol), sqrt(eps(Float64))) *
                               (scaled_a / scale + mass / scale)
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
