#══════════════════════════════════════════════════════════════════════════════#
#  Physical-space ↔ coefficient-space transforms and evaluation               #
#══════════════════════════════════════════════════════════════════════════════#

"""
    chebyshev_evaluate(c, x) -> Vector

Evaluate a Chebyshev expansion with coefficients `c` at points `x` ∈ [-1, 1].
Both vectors must use one-based indexing and `c` must be nonempty.
Uses Clenshaw's algorithm for numerical stability. The output element type is
promoted from `c` (so complex coefficients — e.g. reconstructed eigenfunctions —
give a complex result rather than throwing).
"""
function chebyshev_evaluate(c::AbstractVector, x::AbstractVector)
    isempty(c) && throw(ArgumentError("At least one Chebyshev coefficient is required"))
    Base.require_one_based_indexing(c, x)
    N = length(c)
    T = promote_type(eltype(c), eltype(x), Float64)
    result = similar(x, T)
    @inbounds for (i, xi) in enumerate(x)
        # Clenshaw recurrence for T polynomials
        b_kp1 = zero(T)
        b_kp2 = zero(T)
        for k in N:-1:2
            b_temp = c[k] + 2xi * b_kp1 - b_kp2
            b_kp2 = b_kp1
            b_kp1 = b_temp
        end
        result[i] = c[1] + xi * b_kp1 - b_kp2
    end
    return result
end

# Normalize only the transformed axes. If FFTW overflows while summing,
# repeat in units of the largest component and restore units after division.
function _normalized_fft(samples, dims=1:ndims(samples))
    samples isa StridedArray || (samples = Array(samples))
    n = prod(i -> size(samples, i), dims)
    if n > 0 && n == length(samples) && isfinite(first(samples)) && allequal(samples)
        # Avoid turning roundoff in the transform of a constant into
        # spurious high-frequency derivatives, especially at large scales.
        coeffs = zeros(complex(float(eltype(samples))), size(samples))
        coeffs[1] = first(samples)
        return coeffs
    end
    coeffs = fft(samples, dims)
    if all(isfinite, coeffs)
        coeffs ./= n
    else
        scale = maximum(_component_max, samples)
        isfinite(scale) || throw(ArgumentError("Nonfinite Fourier samples"))
        coeffs = fft(samples ./ scale, dims)
        @. coeffs = (coeffs / n) * scale
        all(isfinite, coeffs) || throw(ArgumentError("Nonfinite Fourier coefficients"))
    end
    return coeffs
end

"""
    differentiate(f, domain, coord; order=1, filter=:none) -> Vector

Spectrally differentiate a function given as physical-space values on the grid.

**Chebyshev** directions: converts to T coefficients, applies the differentiation
operator chain D_{order-1} * ⋯ * D_0, converts the C^(order) result back to
physical space. Chebyshev methods do not suffer from Gibbs ringing for smooth
non-periodic functions.

**Fourier** directions: applies `(ik)^order` in Fourier space. An optional spectral
filter can suppress Gibbs ringing from under-resolved gradients:

- `:none` — no filter (default; exact for smooth periodic functions)
- `:exp`  — exponential filter `exp(-α(|k|/k_max)^p)` with α=36, p=36
            (sharp cutoff that preserves well-resolved modes)
- `Symbol("2/3")` — 2/3 dealiasing rule (zeros out the top 1/3 of modes)
- A `Function` — custom filter `σ(k, k_max)` applied as multiplier

# Examples
```julia
domain = Domain(z = Chebyshev(N=64, lower=0.0, upper=1.0))
z = gridpoints(domain, :z)
U = @. z^2
dUdz = differentiate(U, domain, :z)            # ≈ 2z
d2Udz2 = differentiate(U, domain, :z; order=2) # ≈ 2

domain_y = Domain(y = Fourier(N=64, L=2π))
y = gridpoints(domain_y, :y)
g = sin.(y)
dgdy = differentiate(g, domain_y, :y)                  # cos(y), no filter
dgdy = differentiate(g, domain_y, :y; filter=:exp)     # cos(y), filtered
dgdy = differentiate(g, domain_y, :y; filter=Symbol("2/3"))  # cos(y), dealiased
```
"""
function differentiate(f::AbstractVector, domain::Domain, coord::Symbol;
                       order::Int=1, filter::Union{Symbol,Function}=:none)
    @assert order >= 1 "Derivative order must be ≥ 1"
    spec = domain.coords[coord]
    if spec isa ChebyshevBasisSpec && eltype(f) <: Complex
        # Differentiation is linear — handle real & imaginary parts separately so complex
        # inputs (e.g. reconstructed eigenfunctions) keep their imaginary part instead of
        # throwing InexactError / being dropped in the Float64 paths below.
        dr = differentiate(real.(f), domain, coord; order=order, filter=filter)
        di = differentiate(imag.(f), domain, coord; order=order, filter=filter)
        return complex.(dr, di)
    end

    if spec isa ChebyshevBasisSpec
        N = spec.N
        @assert length(f) == N "Input length ($(length(f))) must match grid size ($N)"

        scale = 2.0 / (spec.upper - spec.lower)

        # Physical values → T coefficients (conversion handled inside)
        x_ref = chebyshev_points(N)
        dc = chebyshev_coefficients(f)

        # Apply differentiation chain: D_{order-1} * ⋯ * D_0 (each scaled)
        for p in 0:order-1
            D = differentiation_operator(p, N)
            dc = scale .* (D * dc)
        end

        # dc is now in C^(order) basis — convert back to T via S_{0→order}^{-1}.
        # S is upper triangular (bandwidth 2·order): back-substitution, no dense LU.
        S = get_conversion_operator(domain, coord, 0, order)
        c_T = UpperTriangular(S) \ dc
        result = chebyshev_evaluate(c_T, x_ref)
        all(isfinite, result) || throw(ArgumentError("Nonfinite Chebyshev derivative"))
        return result

    elseif spec isa FourierBasisSpec
        N = spec.N
        @assert length(f) == N "Input length ($(length(f))) must match grid size ($N)"
        f_hat = _normalized_fft(f)

        # Apply spectral filter before differentiation
        if filter !== :none
            k = fftfreq(N, N)   # wavenumber indices
            k_max = N ÷ 2
            σ = _fourier_filter(filter, k, k_max)
            f_hat = f_hat .* σ
        end

        D = fourier_diff_operator(N, spec.L, order)
        result = bfft(D * f_hat)
        all(isfinite, result) || throw(ArgumentError("Nonfinite Fourier derivative"))
        # Real input → real derivative (drop FFT round-off imag). Complex input
        # (e.g. a reconstructed eigenfunction) → keep the full complex derivative.
        return eltype(f) <: Real ? real.(result) : result

    else
        error("Cannot differentiate in FourierTransformed direction :$coord (no grid)")
    end
end

"""Build the spectral filter vector for Fourier modes."""
function _fourier_filter(filter, k, k_max)
    if filter === :exp
        # A one-point grid contains only the unattenuated constant mode.
        iszero(k_max) && return ones(Float64, length(k))
        # Exponential filter: preserves low modes, sharply damps near Nyquist
        # exp(-α * (|k|/k_max)^p) with α=36, p=36 (Vandeven 1991)
        return @. exp(-36.0 * (abs(k) / k_max)^36)
    elseif filter === Symbol("2/3")
        # 2/3 dealiasing: zero out top 1/3 of modes
        return @. Float64(abs(k) ≤ 2 * k_max / 3)
    elseif filter isa Function
        return @. filter(k, k_max)
    else
        error("Unknown filter: $filter. Use :none, :exp, Symbol(\"2/3\"), or a Function(k, k_max)")
    end
end

"""
    to_coefficients(f_physical, coord_type) -> Vector

Transform real or complex physical-space values to spectral coefficients.

- `:chebyshev` → Chebyshev T coefficients via DCT
- `:fourier` → Fourier coefficients via FFT (scaled by 1/N)
"""
function to_coefficients(f::AbstractVector, coord_type::Symbol)
    if coord_type == :chebyshev
        return chebyshev_coefficients(f)
    elseif coord_type == :fourier
        return _normalized_fft(f)
    else
        error("Unknown coordinate type: $coord_type. Expected :chebyshev or :fourier")
    end
end

"""
    to_physical(c, coord_type; x=nothing) -> Vector

Transform spectral coefficients back to physical-space values.

- `:chebyshev` → evaluate Chebyshev expansion at points x
- `:fourier` → inverse FFT
"""
function to_physical(c::AbstractVector, coord_type::Symbol;
                     x::Union{AbstractVector, Nothing}=nothing)
    if coord_type == :chebyshev
        isnothing(x) && error("Must provide evaluation points x for Chebyshev transform")
        return chebyshev_evaluate(c, x)
    elseif coord_type == :fourier
        N = length(c)
        # A real-valued coefficient array can still describe a complex
        # physical field (e.g. a single positive-frequency mode).
        # The unnormalized inverse already has the right scale. Multiplying
        # coefficients by N first can overflow even for a finite constant.
        result = bfft(c)
        all(isfinite, result) || throw(ArgumentError("Nonfinite inverse Fourier transform"))
        if eltype(c) <: Real && all(j -> c[1+j] == c[1+N-j], 1:((N-1) ÷ 2))
            return real.(result)  # Hermitian-symmetric real inputs give a real field
        end
        return result
    else
        error("Unknown coordinate type: $coord_type")
    end
end

"""
    to_physical(c, domain, coord; x=nothing) -> Vector

Domain-aware evaluation of spectral coefficients. Unlike the `coord_type` method
(whose `x` must be reference coordinates ∈ [-1, 1]), this overload maps the supplied
**physical** points to reference coordinates using `domain`'s bounds before evaluating —
so you can pass `x = gridpoints(domain, coord)` directly.

- Chebyshev `coord`: maps `x ∈ [lower, upper]` → `[-1, 1]`, then evaluates the expansion.
- Fourier `coord`: inverse-FFTs (the `x` argument is ignored; the FFT grid is implied).
"""
function to_physical(c::AbstractVector, domain::Domain, coord::Symbol;
                     x::Union{AbstractVector, Nothing}=nothing)
    spec = domain.coords[coord]
    if spec isa ChebyshevBasisSpec
        isnothing(x) && error("Must provide evaluation points x for Chebyshev transform")
        # Physical [lower,upper] → reference [-1,1] (inverse of chebyshev_points' map)
        x_ref = @. 2.0 * ((x - spec.lower) / (spec.upper - spec.lower)) - 1.0
        return chebyshev_evaluate(c, x_ref)
    elseif spec isa FourierBasisSpec
        return to_physical(c, :fourier)
    else
        error("Cannot evaluate to physical space in direction :$coord (no spectral grid)")
    end
end
