#══════════════════════════════════════════════════════════════════════════════#
#                  FOURIER COEFFICIENT-SPACE OPERATORS                          #
#                                                                              #
#  Sparse differentiation and multiplication operators for Fourier directions  #
#  operating entirely in spectral coefficient space.                           #
#══════════════════════════════════════════════════════════════════════════════#

# ──────────────────────────────────────────────────────────────────────────────
#  1. Differentiation operator (diagonal in Fourier space)
# ──────────────────────────────────────────────────────────────────────────────

"""
    fourier_diff_operator(N, L, p) -> SparseMatrixCSC{ComplexF64}

Build the N×N sparse diagonal differentiation matrix for the p-th derivative
in Fourier coefficient space on domain [0, L).

Wavenumbers: m = fftfreq(N, N) = [0, 1, ..., N/2-1, -N/2, -N/2+1, ..., -1]
Entry (j,j) = (im * m_j * 2π / L)^p
"""
function fourier_diff_operator(N::Int, L::Float64, p::Int)
    return spdiagm(0 => _fourier_diagonal(N, L, p))
end

function _fourier_diagonal(N::Int, L::Float64, p::Int)
    @assert N >= 1 "N must be positive"
    @assert L > 0 "L must be positive"
    isfinite(L) && isfinite(2π/L) || throw(ArgumentError("Expected a finite Fourier period and scale"))
    @assert p >= 0 "Derivative order must be non-negative"

    wavenumbers = fftfreq(N, N)  # [0, 1, ..., N/2-1, -N/2, ..., -1]
    factors = [(im * m * 2π / L)^p for m in wavenumbers]
    all(isfinite, factors) || throw(ArgumentError("Nonfinite Fourier derivative weights"))
    return factors
end

# ──────────────────────────────────────────────────────────────────────────────
#  2. Multiplication operator (circulant in Fourier space)
# ──────────────────────────────────────────────────────────────────────────────

"""
    fourier_multiply_operator(f_hat, N; tol=1e-14 * maximum(abs, f_hat)) -> SparseMatrixCSC{ComplexF64}

Build the N×N sparse circulant multiplication matrix in Fourier coefficient space.

Given (scaled) FFT coefficients `f_hat` of a function f(x), constructs M_f such that
M_f * g_hat gives the FFT coefficients of f(x)*g(x).

In Fourier space, pointwise multiplication becomes circular convolution:
  (f*g)_m = Σ_k f_k * g_{m-k (mod N)}

`f_hat` should be the FFT of f divided by N (i.e., the spectral coefficients).
"""
function fourier_multiply_operator(f_hat::AbstractVector, N::Int; tol::Float64=_field_cutoff(f_hat, 1e-14))
    @assert length(f_hat) >= 1
    _check_multiplier(f_hat, tol)

    # Each retained Fourier shift contributes exactly one entry per column.
    # Start at the wrap point to emit the circulant rows in ascending order.
    shifts = [k - 1 for k in 1:min(N, length(f_hat)) if abs(f_hat[k]) > tol]
    ptr = Vector{Int}(undef, N + 1)
    rows = Vector{Int}(undef, N * length(shifts))
    vals = Vector{ComplexF64}(undef, length(rows))
    pos = 1
    ptr[1] = pos
    for col in 1:N
        split = searchsortedfirst(shifts, N - col + 1)
        for group in (split:length(shifts), 1:split-1), i in group
            shift = shifts[i]
            rows[pos] = mod(col - 1 + shift, N) + 1
            vals[pos] = f_hat[shift + 1]
            pos += 1
        end
        ptr[col + 1] = pos
    end
    return SparseMatrixCSC(N, N, ptr, rows, vals)
end

# ──────────────────────────────────────────────────────────────────────────────
#  3. Fourier grid points
# ──────────────────────────────────────────────────────────────────────────────

"""
    fourier_points(N, L) -> Vector{Float64}

Return N equally-spaced points on [0, L), excluding the right endpoint.
"""
function fourier_points(N::Int, L::Float64)
    @assert N >= 1 && L > 0
    isfinite(L) || throw(ArgumentError("Expected a finite period"))
    L > floatmax(Float64) / N && return [(j / N) * L for j in 0:N-1]
    return [j * L / N for j in 0:N-1]
end
