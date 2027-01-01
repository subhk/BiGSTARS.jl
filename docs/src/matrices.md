# Spectral Operators

BiGSTARS.jl builds sparse generalized eigenvalue matrices in spectral coefficient
space. Individual basis conversions and the legacy inverse for a derived
variable can require dense intermediate matrices.

## Chebyshev Direction: Ultraspherical Method

For non-periodic (bounded) directions, BiGSTARS uses the ultraspherical spectral method [olver2013fast](@cite). The solution is represented in Chebyshev T polynomials, and differentiation maps into a hierarchy of ultraspherical (Gegenbauer) bases: T -> C^(1) -> C^(2) -> ...

### Key Operators

**Differentiation** `D_p`: maps from C^(p) to C^(p+1) basis.
- `D_0`: T -> C^(1). Superdiagonal entries: `D_0[n, n+1] = n` (from d/dx T_n = n * U_{n-1})
- `D_p` (p >= 1): C^(p) -> C^(p+1). Constant superdiagonal: `D_p[n, n+1] = 2p`

**Conversion** `S_p`: converts from C^(p) to C^(p+1) basis (same function, different basis).
- `S_0`: T -> C^(1). Diagonal + super-diagonal (bandwidth 2)
- `S_p` (p >= 1): `S_p[n,n] = p/(n-1+p)`, `S_p[n-2,n] = -p/(n-1+p)`

**Multiplication** `M_f`: multiply by a function f(x) in Chebyshev T basis.
- Uses the identity: T_m * T_n = (T_{|m-n|} + T_{m+n})/2
- Almost-banded: banded when f is smooth (coefficients decay rapidly)

By default the cutoff for negligible multiplication coefficients scales with
the field magnitude. An explicit `tol` on a low-level multiplication operator
is an absolute threshold.

### Equation Assembly

For a 2nd-order equation `a(z)*d2psi/dz2 + b(z)*dpsi/dz + c(z)*psi = sigma*psi`:
- Highest derivative order p = 2, so the equation lives in C^(2) basis
- 2nd derivative term: `M_a^(2) * D_1 * D_0` (already in C^(2))
- 1st derivative term: `M_b^(2) * S_1 * D_0` (convert result to C^(2))
- 0th order term: `M_c^(2) * S_1 * S_0` (convert T to C^(2))

### Domain Scaling

Derivative operators automatically account for the physical domain extent:

- **Chebyshev** on [a, b]: each derivative picks up a factor `2/(b-a)` from the chain rule. For `Chebyshev(N, [0, 1])`, the first derivative is scaled by 2, the second by 4, etc.
- **Fourier** on [a, b): wavenumbers are `m * 2pi / (b-a)`. For `Fourier(N, [0, 2pi])`, wavenumber m has frequency m. For `Fourier(N, [0, 1])`, wavenumber m has frequency `2pi * m`.

Both constructor forms pass the domain extent through to all operators:
```julia
z = Chebyshev(30, [0, 1])                   # compact form
z = Chebyshev(N=30, lower=0.0, upper=1.0)   # keyword form (equivalent)
y = Fourier(60, [0, 1])                      # compact form
y = Fourier(N=60, L=1.0)                     # keyword form (equivalent, domain [0, L))
```

### Sparsity Summary

| Operator | Structure | Bandwidth |
|----------|-----------|-----------|
| D_p (differentiation) | Superdiagonal | 1 |
| S_p (conversion) | Diagonal + super-diagonal | 2 |
| M_f (multiplication) | Almost-banded | depends on smoothness of f |

### API

```julia
using BiGSTARS
N = 16
domain = Domain(z=Chebyshev(N, [0,1]))
z = gridpoints(domain, :z)
c = chebyshev_coefficients(z.^2)
f = to_physical(c, domain, :z; x=z)

D0 = BiGSTARS.differentiation_operator(0, N)   # T -> C^(1)
D1 = BiGSTARS.differentiation_operator(1, N)   # C^(1) -> C^(2)
S0 = BiGSTARS.conversion_operator(0, N)        # T -> C^(1)
S1 = BiGSTARS.conversion_operator(1, N)        # C^(1) -> C^(2)
Mf = BiGSTARS.multiplication_operator(c, N)
```

## Fourier Direction: Coefficient Space

For periodic directions, BiGSTARS operates in Fourier coefficient space where derivatives are diagonal.

### Differentiation

In Fourier coefficient space, the p-th derivative is a diagonal matrix:

```math
D_y^{(p)}[j,j] = \left(i m_j \frac{2\pi}{L}\right)^p
```

where m_j are the wavenumbers [0, 1, ..., N/2-1, -N/2, ..., -1].

### Field Multiplication

Pointwise multiplication becomes circular convolution in coefficient space — a circulant matrix. For smooth fields, this is effectively banded.

On a Fourier-only grid, `discretize(prob; coeff_tol=t)` retains shifts with
magnitude greater than `max(t, 1e-14)` times the largest coefficient across
the entire field. The default `t = 0.0` removes roundoff relative to the
field scale. This preserves small physical multipliers under rescaling.
`@compute` applies the same cutoff to sampled coefficients.

On a Fourier–Chebyshev grid, each Fourier shift has a vector of Chebyshev
coefficients. The solver keeps shifts whose Euclidean norm exceeds `t`
times the largest such norm. It makes this decision before converting to
the equation basis, so the same field retains the same shifts in equations,
derived variables and `@compute`. For example, `1 + 0.2z cos(y)` has shift
norms 1 and 0.1 on `[-1,1]`. A cutoff of 0.07 keeps both side modes, while
0.12 removes them. A separate relative cutoff removes roundoff.

### API

```julia
using BiGSTARS
N, L = 16, 2π
x = fourier_points(N, L)
f_hat = to_coefficients(cos.(x), :fourier)
D = BiGSTARS.fourier_diff_operator(N, L, 1)
Mf = BiGSTARS.fourier_multiply_operator(f_hat, N)
```

## Boundary Conditions: Boundary Bordering

BiGSTARS uses **boundary bordering**. In each Fourier output mode, a
condition replaces one of the last rows of an equation block. The solver
clears that row in every wavenumber component of both matrices before
inserting the boundary residual. In the pencil `A - σ B`, a condition
`R + σ M = 0` supplies the rows `A = R` and `B = -M`.

To estimate the number of rows to replace, BiGSTARS matches each unknown
to a different equation, maximizing the sum of normal derivative orders.
For instance, `s*u = -dz(dz(u))` together with `v = dz(u)` has order two.
Conditions on `v` replace two rows in the first equation and leave the
definition of the flux intact. Extra conditions cannot replace rows in
that diagnostic identity. This estimate uses the structure of the
equations. Cancellations in the interior operators can change the actual
order.

On the reference interval, the endpoint values follow directly from the
Chebyshev coefficients.
- psi(-1) = sum_n (-1)^n c_n (left boundary)
- psi(+1) = sum_n c_n (right boundary)

For an interval `[a,b]`, the derivative of order `p` includes the factor
`(2/(b-a))^p`. Its value at the lower endpoint for polynomial `T_n`
is `(-1)^(n+p)` times its value at the upper endpoint. Physical samples
from `gridpoints` run from `b` to `a`, so the first sample is the right
boundary. For a coefficient that varies along the periodic direction,
its endpoint values couple Fourier modes by circular convolution.

### Generalized BC Form

A homogeneous boundary condition can combine values and derivatives, as in `alpha_0*psi + alpha_1*dz(psi) + alpha_2*dz(dz(psi)) = 0`.

Dirichlet, Neumann, Robin, higher-order, coupled, and eigenvalue-dependent conditions must all be homogeneous.

### API

```julia
# In the DSL:
@bc left(psi) = 0               # Dirichlet
@bc right(dz(psi)) = 0          # Neumann
@bc left(3*psi + dz(psi)) = 0   # Robin
@bc right(dz(dz(psi))) = 0      # Higher-order
@bc left(psi + b) = 0           # Coupled
@bc left(psi + b, z, b) = 0     # Coupled, assigned to the b equation
```
