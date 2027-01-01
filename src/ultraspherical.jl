#══════════════════════════════════════════════════════════════════════════════#
#                    ULTRASPHERICAL SPECTRAL OPERATORS                         #
#                                                                              #
#  Sparse differentiation, conversion, and multiplication operators for the    #
#  ultraspherical spectral method (Olver & Townsend, 2013).                    #
#                                                                              #
#  Key references:                                                             #
#    S. Olver & A. Townsend, "A fast and well-conditioned spectral method,"    #
#    SIAM Review 55(3), 462-489, 2013.                                         #
#══════════════════════════════════════════════════════════════════════════════#

#──────────────────────────────────────────────────────────────────────────────#
#  1. Conversion operator  S_p : C^(p) -> C^(p+1)                             #
#──────────────────────────────────────────────────────────────────────────────#

"""
    conversion_operator(p, N) -> SparseMatrixCSC

Build the N x N sparse conversion matrix S_p that converts expansions in
the C^(p) ultraspherical basis to the C^(p+1) basis.

For p = 0 (Chebyshev T -> C^(1)):
  S_0[1,1] = 1
  S_0[n,n] = 1/2         for n >= 2
  S_0[n-2,n] = -1/2      for n >= 3

For p >= 1 (C^(p) -> C^(p+1)):
  S_p[1,1] = 1
  S_p[n,n] = p/(n-1+p)   for n >= 2
  S_p[n-2,n] = -p/(n-1+p)  for n >= 3

Returns an N x N sparse matrix.
"""
function conversion_operator(p::Int, N::Int)
    @assert p >= 0 "Order p must be non-negative"
    @assert N >= 1 "Size N must be at least 1"

    diagonal = p == 0 ? fill(0.5, N) : [p / (n + p) for n in 0:N-1]
    diagonal[1] = 1.0
    N <= 2 && return spdiagm(0 => diagonal)
    return spdiagm(0 => diagonal, 2 => -view(diagonal, 3:N))
end


#──────────────────────────────────────────────────────────────────────────────#
#  2. Differentiation operator  D_p : C^(p) -> C^(p+1)                        #
#──────────────────────────────────────────────────────────────────────────────#

"""
    differentiation_operator(p, N) -> SparseMatrixCSC

Build the N x N sparse differentiation matrix D_p that differentiates
expansions in the C^(p) basis and expresses the result in the C^(p+1) basis.

For p = 0 (d/dx in T -> C^(1)):
  D_0[n,n+1] = n   for n >= 1   (1-indexed, from d/dx T_n = n*C^(1)_{n-1})

For p >= 1 (d/dx in C^(p) -> C^(p+1)):
  D_p[n,n+1] = 2p   for all n >= 1   (constant superdiagonal)

Returns an N x N sparse matrix (superdiagonal, bandwidth 1).

Note: The output has N rows and N columns. The last row is always zero since
differentiating an (N-1)-degree polynomial yields an (N-2)-degree polynomial.
"""
function differentiation_operator(p::Int, N::Int)
    @assert p >= 0 "Order p must be non-negative"
    @assert N >= 2 "Size N must be at least 2"

    # dT_n/dx = n C^(1)_{n-1}, and dC^(p)_n/dx = 2p C^(p+1)_{n-1}.
    weights = p == 0 ? Float64.(1:N-1) : fill(2.0 * p, N-1)
    return spdiagm(1 => weights)
end


#──────────────────────────────────────────────────────────────────────────────#
#  3. Multiplication operator  M_f in Chebyshev T basis                        #
#──────────────────────────────────────────────────────────────────────────────#

# A finite complex value can have a magnitude larger than floatmax.
_component_max(z) = max(abs(real(z)), abs(imag(z)))

# Use one reference scale for the entire field, including all Fourier blocks.
# Removing roundoff must be invariant under a change of physical units.
function _field_cutoff(c, rtol)
    scale = maximum(abs, c; init=0.0)
    tol = Float64(rtol * scale)
    if !isfinite(scale) && all(isfinite, c)
        tol = maximum(z -> abs(z * rtol), c; init=0.0)
    end
    isfinite(tol) || throw(ArgumentError("Nonfinite spectral coefficient or cutoff"))
    return tol
end

function _check_multiplier(coeffs, tol)
    isfinite(tol) && tol >= 0 || throw(ArgumentError("Expected a finite, nonnegative cutoff"))
    all(x -> x isa Number && isfinite(ComplexF64(x)), coeffs) ||
        throw(ArgumentError("Expected finite numeric multiplication coefficients"))
end

# Both an explicit multiplication operator and a computed field product use
# the same coefficient cutoff and T_m*T_n = (T_{|m-n|} + T_{m+n})/2.
function _chebyshev_terms!(terms, coeffs, tol)
    empty!(terms)
    for (k, fk) in enumerate(coeffs)
        abs(fk) <= tol || push!(terms, (k - 1, fk))
    end
    return terms
end

function _chebyshev_column!(dest, terms, j, N)
    n = j - 1
    for (m, fk) in terms
        lo, hi = abs(m - n) + 1, m + n + 1
        if lo == hi
            lo <= N && _add_entry!(dest, j, lo, fk)
        else
            lo <= N && _add_entry!(dest, j, lo, fk / 2)
            hi <= N && _add_entry!(dest, j, hi, fk / 2)
        end
    end
    return nothing
end

"""
    multiplication_operator(f_coeffs, N; tol=1e-14 * maximum(abs, f_coeffs)) -> SparseMatrixCSC

Build the N x N sparse multiplication operator M_f in the Chebyshev T basis,
such that M_f * c gives the Chebyshev coefficients of f(x) * g(x) where c
are the Chebyshev coefficients of g(x).

Uses the linearisation identity:
  T_m(x) * T_n(x) = (T_{|m-n|}(x) + T_{m+n}(x)) / 2

The matrix is constructed column by column: column j corresponds to multiplying
f(x) by T_{j-1}(x), and the result is expressed in the T basis.

`f_coeffs` should be a vector of Chebyshev coefficients of f(x), i.e.,
f(x) = f_coeffs[1]*T_0 + f_coeffs[2]*T_1 + f_coeffs[3]*T_2 + ...

Entries below `tol` in magnitude are dropped.
"""
function multiplication_operator(f_coeffs::AbstractVector, N::Int; tol::Float64=_field_cutoff(f_coeffs, 1e-14))
    @assert N >= 1 "Size N must be at least 1"
    _check_multiplier(f_coeffs, tol)

    T = eltype(f_coeffs) <: Complex ? ComplexF64 : Float64
    nzc = _chebyshev_terms!(Tuple{Int,T}[], f_coeffs, tol)

    # The two contributions can coincide. Sum them before applying the
    # entry cutoff, just as for overlapping terms in the full pencil.
    M = _build_columns(N, _column_workspace(N, T)) do dest, j
        _chebyshev_column!(dest, nzc, j, N)
    end
    _check_entries(nonzeros(M))
    droptol!(M, tol)
    return M
end


#──────────────────────────────────────────────────────────────────────────────#
#  3b. Banded multiplication operator in the C^(λ) ultraspherical basis         #
#──────────────────────────────────────────────────────────────────────────────#

# Off-diagonals of the multiplication-by-x Jacobi operator. Column j
# represents x C^(λ)_{j-1} in the two neighboring ultraspherical modes.
function _jacobi_diagonals(n, λ)
    lower = [j / (2 * (j - 1 + λ)) for j in 1:n-1]
    upper = [(j + 2λ - 1) / (2 * (j + λ)) for j in 1:n-1]
    return lower, upper
end

"""
    ultraspherical_multiplication_operator(f_coeffs, N, λ; tol=1e-13 * maximum(abs, f_coeffs)) -> SparseMatrixCSC

Build the N×N multiplication operator M_λ[f] acting on coefficients in the
ultraspherical C^(λ) basis (λ ≥ 1), where `f_coeffs` are the Chebyshev T
coefficients of f.

Unlike the T-basis operator (Toeplitz + Hankel, not banded), the C^(λ)
multiplication operator is **banded** with bandwidth equal to the degree of f
(Olver & Townsend, 2013) — the key to keeping variable-coefficient problems
sparse.

Constructed as M = Σ_m f_coeffs[m] · T_{m-1}(J_λ), where J_λ is the tridiagonal
multiply-by-x operator in C^(λ) and T_k is applied via the Chebyshev recurrence
`T_{k+1} = 2 J T_k - T_{k-1}`. The recurrence runs on a padded operator so that
finite-N truncation never reaches the returned top-left N×N block.
"""
function ultraspherical_multiplication_operator(f_coeffs::AbstractVector, N::Int, λ::Int;
                                                tol::Float64=_field_cutoff(f_coeffs, 1e-13))
    @assert N >= 1 "Size N must be at least 1"
    @assert λ >= 1 "Ultraspherical multiplication requires λ ≥ 1 (use multiplication_operator for the T basis)"
    _check_multiplier(f_coeffs, tol)
    isempty(f_coeffs) && throw(ArgumentError("At least one multiplication coefficient is required"))

    # Trim trailing negligible coefficients → true polynomial degree d-1.
    last = length(f_coeffs)
    while last > 1 && abs(f_coeffs[last]) <= tol
        last -= 1
    end
    d = last  # keep the degree immutable in the column visitor
    a = f_coeffs

    T = eltype(a) <: Complex ? ComplexF64 : Float64

    if d == 1
        return abs(a[1]) <= tol ? spzeros(T, N, N) : spdiagm(0 => fill(T(a[1]), N))
    end

    # Apply T_q(J) to one column of the identity at a time. Two real
    # vectors suffice for the recurrence, even for complex coefficients.
    # Keep the padded tail through degree d-1 before truncating to N rows.
    padded = N + d + 1
    lower, upper = _jacobi_diagonals(padded, λ)
    buffers = (zeros(padded), zeros(padded))
    M = _build_columns(N, _column_workspace(N, T)) do dest, col
        previous, current = buffers
        band = max(1, col - d):col+d
        fill!(view(previous, band), 0)
        fill!(view(current, band), 0)
        current[col] = 1.0
        _add_entry!(dest, col, col, a[1])
        for q in 1:d-1
            # T₁(J) = J. Subsequent steps are 2J T_q(J) - T_{q-1}(J).
            factor = q == 1 ? 1.0 : 2.0
            weight = a[q + 1]
            keep = q == 1 || abs(weight) > tol
            for row in max(1, col - q):col+q
                x = row == 1 ? 0.0 : lower[row - 1] * current[row - 1]
                x += upper[row] * current[row + 1]
                value = factor * x - previous[row]
                previous[row] = value
                if keep && row <= N && !iszero(value)
                    _add_entry!(dest, col, row, weight * value)
                end
            end
            previous, current = current, previous
        end
    end
    _check_entries(nonzeros(M))
    return droptol!(M, tol)
end


#──────────────────────────────────────────────────────────────────────────────#
#  4. Chebyshev-Gauss-Lobatto points                                           #
#──────────────────────────────────────────────────────────────────────────────#

"""
    chebyshev_points(N, a=-1.0, b=1.0) -> Vector{Float64}

Compute N Chebyshev-Gauss-Lobatto points on the interval [a, b].

On [-1,1]:  x_j = cos(j * pi / (N-1))  for j = 0, ..., N-1

These are then linearly mapped to [a, b].
"""
function chebyshev_points(N::Int, a::Float64=-1.0, b::Float64=1.0)
    @assert N >= 2 "Need at least 2 points"
    @assert a < b "Require a < b"
    _interval(a, b)

    # Points on [-1,1]
    x_ref = [cos(j * pi / (N - 1)) for j in 0:(N - 1)]

    # Map to [a, b]:  x = (b-a)/2 * (x_ref + 1) + a
    x = @. (b - a) / 2.0 * (x_ref + 1.0) + a

    return x
end


#──────────────────────────────────────────────────────────────────────────────#
#  5. Chebyshev coefficients via DCT-I                                         #
#──────────────────────────────────────────────────────────────────────────────#

# A sampled field reuses one native FFTW plan across many Fourier modes.
# Keep a few recent sizes so resolution sweeps can release old plans.
const _DCT1_PLAN_LIMIT = 8
const _dct1_plan_cache = Pair{Int, FFTW.r2rFFTWPlan{Float64}}[]
const _dct1_plan_lock = ReentrantLock()

function _dct1_plan(N::Int)
    # Only plan lookup and creation need the lock. Each transform uses its
    # own input and output and holds a reference to its plan during execution.
    Base.@lock _dct1_plan_lock begin
        for (n, plan) in Iterators.reverse(_dct1_plan_cache)
            n == N && return plan
        end
        plan = FFTW.plan_r2r(Vector{Float64}(undef, N), FFTW.REDFT00)
        length(_dct1_plan_cache) == _DCT1_PLAN_LIMIT && popfirst!(_dct1_plan_cache)
        push!(_dct1_plan_cache, N => plan)
        return plan
    end
end

"""
    chebyshev_coefficients(f_values) -> Vector{Float64}

Compute Chebyshev expansion coefficients from function values at
Chebyshev-Gauss-Lobatto points (in the ordering from `chebyshev_points`,
i.e., from x=1 down to x=-1).

Uses the DCT-I (type 1) relation. Given N function values at the CGL points
x_j = cos(j*pi/(N-1)), j=0,...,N-1, the Chebyshev coefficients are:

  c_k = (2 / (N-1)) * sum_{j=0}^{N-1} '' f(x_j) * cos(k*j*pi/(N-1))

where '' means the first and last terms are halved.

The returned vector has length N, where c[k] is the coefficient of T_{k-1}.
"""
function chebyshev_coefficients(f_values::AbstractVector)
    N = length(f_values)
    @assert N >= 2 "Need at least 2 values"

    # DCT-I via FFTW REDFT00.
    # REDFT00 on a length-N input computes:
    #   Y_k = X_0 + (-1)^k X_{N-1} + 2 sum_{j=1}^{N-2} X_j cos(pi*j*k/(N-1))
    # The Chebyshev coefficient c_k (double-prime sum) satisfies:
    #   c_k = Y_k / (N-1), with c_0 and c_{N-1} halved.
    n = N - 1
    x = convert(Vector{Float64}, f_values)
    if isfinite(first(x)) && allequal(x)
        coeffs = zeros(N)
        coeffs[1] = first(x)
        return coeffs
    end
    plan = _dct1_plan(N)
    coeffs = plan * x   # out-of-place: x is not mutated
    scale = 1.0
    if !all(isfinite, coeffs)
        # The unnormalized DCT-I can overflow while its coefficients fit.
        scale = maximum(abs, x)
        isfinite(scale) || throw(ArgumentError("Nonfinite Chebyshev samples"))
        coeffs = plan * (x ./ scale)
    end

    coeffs ./= n
    coeffs[1] /= 2.0
    coeffs[N] /= 2.0
    isone(scale) || (coeffs .*= scale)

    all(isfinite, coeffs) || throw(ArgumentError("Nonfinite Chebyshev transform"))
    return coeffs
end

function chebyshev_coefficients(f::AbstractVector{<:Complex})
    return complex.(chebyshev_coefficients(real.(f)), chebyshev_coefficients(imag.(f)))
end
