# Equation DSL

BiGSTARS.jl provides a symbolic DSL for defining eigenvalue problems. Users write governing equations in physical-space notation, and the package automatically discretizes them into sparse GEVP matrices.

## Domain Setup

Declare coordinates with named directions and discretization types:

```julia
domain = Domain(
    x = FourierTransformed(),        # wavenumber direction
    y = Fourier(60, [0, 1]),         # periodic, N=60, domain [0, 1)
    z = Chebyshev(30, [0, 1])        # bounded, N=30, domain [0, 1]
)
```

### Coordinate Types

| Type | Constructor forms | Produces |
|------|------------------|----------|
| `FourierTransformed()` | `FourierTransformed()` | named wavenumber multiplication, e.g. `dx(A) -> im*k_x*A` |
| Fourier (periodic) | `Fourier(N, [a, b])` or `Fourier(N=..., L=...)` | Diagonal Fourier operator, wavenumbers scaled by `2pi/(b-a)` |
| Chebyshev (bounded) | `Chebyshev(N, [a, b])` or `Chebyshev(N=..., lower=..., upper=...)` | Sparse ultraspherical operator, derivatives scaled by `2/(b-a)` |

All derivatives are automatically scaled to the physical domain. For example, `dz(psi)` on `Chebyshev(30, [0, 1])` applies the chain rule factor `2/(1-0) = 2` to the reference-domain derivative.

Multiple `FourierTransformed()` directions are allowed. A derivative in each transformed coordinate gets its own wavenumber symbol:

```julia
domain = Domain(
    x = FourierTransformed(),
    y = FourierTransformed(),
    z = Chebyshev(30, [0, 1])
)

# Internally:
# dx(A) -> im*k_x*A
# dy(A) -> im*k_y*A
```

This matters for operators such as `dx(dx(A)) + dy(dy(A))`: BiGSTARS keeps the `k_x^2` and `k_y^2` terms separate instead of collapsing them into one total power of `k`.

### Meshgrid for 2D Fields

For problems with spatially varying background fields:

```julia
Y, Z = meshgrid(domain, :y, :z)   # N_z x N_y matrices
U = @. Z - 0.5 + 0.1 * sin(2*pi*Y)  # 2D field
prob[:U] = vec(U)  # flatten with z-fastest ordering
```

## Problem Definition

Create an eigenvalue problem and declare variables and parameters:

```julia
prob = EVP(domain, variables=[:psi, :b], eigenvalue=:sigma)

# Background fields
Z = gridpoints(domain, :z)
prob[:U] = Z .- 0.5       # 1D field (z-only)
prob[:E] = 1e-12           # scalar parameter

# 2D fields
Y, Z = meshgrid(domain, :y, :z)
prob[:B] = vec(@. Ri * Z - Y)  # 2D field, flattened
```

A parameter can be a scalar, a vertical profile of length `N_z`, a sampled
field or a precomputed operator. Every entry must be finite. Sampled
physical fields must be real. Discretization rechecks mutable inputs.
On a mixed grid, use an `N_z × N_y` matrix or its column-major vector
`vec(U)`. A profile of length `N_z` broadcasts over the periodic direction.
On two Fourier axes the last declared coordinate varies fastest. For
`Domain(y=Fourier(...), z=Fourier(...))`, the matrix has size `(N_z,N_y)`.

BiGSTARS multiplies adjacent sampled factors on the grid before projecting
the product. Thus `F*G*u`, `G*F*u` and `F*(G*u)` use the same multiplier.
Choose a grid that resolves the product as well as the individual factors.
An intervening derivative or matrix keeps the operations separate.
Known sums such as `(F + G)` are evaluated on the grid before multiplication
by an unknown. A complex scalar can combine real samples into a complex
multiplier, as in `(F + c*G)*u` with `prob[:c] = 1im`. Integer samples and
literals are converted to working precision before arithmetic.

Parameters and derived fields must have distinct names. The parser
reserves single-argument derivative names such as `dz` for derivatives.

An `N_per_var × N_per_var` matrix acts on the spectral coefficients of
one variable. Its entries may be complex, as in a Fourier derivative.
Supply the operator's input and output in the state basis (Chebyshev T
and Fourier coefficients). For `M*u`, BiGSTARS applies `M` first and then
converts the result to the equation's ultraspherical basis. In `M*D*u`,
`D` acts first. A matrix on the right acts on the input state, so
`dz(u)*M` means `dz(M*u)` and `D*u*M` means `D*(M*u)`. These rules also
apply in `@compute`. A sampled scalar field on the right still multiplies
the result, so `dz(u)*F` means `F*dz(u)`.

Macros without a problem argument use the most recently created problem
in the current Julia task. Pass the problem explicitly when working with
several problems or sharing one across tasks.

## Substitutions

Define reusable operator shorthand:

```julia
@substitution LapH(A) = dx(dx(A)) + dy(dy(A))
@substitution Lap(A) = LapH(A) + dz(dz(A))
@substitution D4(A)  = Lap(Lap(A))
```

Replacing a template updates the expressions that refer to it. If the
replacement fails validation, the previous definition remains available.
Inline `@derive` operators have private names.

## Equations

Write equations using `dx()`, `dy()`, `dz()` for derivatives:

```julia
# Standard eigenvalue equation:
@equation sigma * Lap(psi) = -U * dx(Lap(psi)) + E * LapH(Lap(psi))

# Coupled system:
@equation sigma * Lap(psi) = U * dx(Lap(psi)) + dz(b)
@equation sigma * b        = U * dx(b) - E * Lap(b)

# Constraint equation (no eigenvalue — B matrix rows are zero):
@equation 0 = dz(w) + E * D2(zeta)
```

Each nonzero term must contain exactly one unknown and at most one factor
of the eigenvalue. This also applies after substitution expansion and to
boundary conditions. Sources such as `sigma*u = u + 3`, nonzero boundary
values, and polynomial eigenvalue problems are rejected.
Every field must match a distinct equation, including on periodic grids.
For division by a numeric constant `c`, set `prob[:invc] = 1/c` in Julia
and use `invc*u` inside the macro.

A derivative of a known profile is evaluated on its grid. For example,
`dz(U)*u` multiplies by the derivative of U, while `dz(U*u)` differentiates
the entire flux. Profiles are constant along transformed coordinates.
For mixed grids the Chebyshev index varies fastest, even when the domain
coordinates are declared in reverse order.

## Derived Variables

Define auxiliary variables implicitly via `Op(v) = rhs`. By default the variable is **augmented** into the system — kept as a sparse unknown governed by its defining equation, so the assembled operator stays sparse (no dense inverse). Pass `augment_derived=false` to `discretize` for the legacy path that eliminates `v` via the explicit operator inverse `Op⁻¹` (smaller system, denser). Two forms are supported:

**Form 1: Named operator** (requires a `@substitution`):
```julia
@substitution Dh2(A) = dx(dx(A)) + dy(dy(A))
@derive Dh2_v = -dy(dz(w)) + dx(zeta)
```

**Form 2: Inline operator** (no separate `@substitution` needed):
```julia
@derive v dx(dx(v)) + dy(dy(v)) = -dy(dz(w)) + dx(zeta)
```

Both define `v` by `Op(v) = rhs`. The variable `v` can then be used freely in equations:

```julia
@equation sigma * b = dBdz * w + dBdy * v + U * dx(b) - E * D2(b)
```

Form 2 works with any linear operator expression — derivatives, parameter coefficients, combinations:
```julia
@derive v 3*dz(dz(v)) + alpha*v = dz(w)   # general operator
```

### Boundary Conditions for Derived Variables

The equation `dz(dz(v)) = w` determines `v` only up to a linear function
of `z`. Two independent conditions on `v` can remove this ambiguity.

```julia
@derive v dz(dz(v)) = w  # w is a declared unknown
@derive_bc v left(v) = 0
@derive_bc v right(v) = 0
```

Each `@derive_bc` applies to the equation defining the named auxiliary
variable in both formulations. Use the variable itself or a normal derivative,
such as `@derive_bc v right(dz(v), z) = 0`. For a coupled or Robin condition
on auxiliary fields, keep the default augmented formulation and use `@bc`.

For a diagnostic definition such as `@derive v v = dz(u)`, the operator
on `v` has order zero. Use `@bc left(v) = 0` in the augmented formulation
to impose a zero flux on `u`. Using `@derive_bc` here would remove a row
from the definition of `v`, so the solver rejects it.

An operator such as `Dh2 = dx² + dy²` needs no vertical conditions.
Its constant mode is singular when both horizontal wavenumbers vanish.

With `augment_derived=false`, the operator must be invertible at each requested
wavenumber. A singular Fourier block raises `SingularException`. Supply enough
independent boundary conditions or reformulate the constraint to fix its nullspace.

## Boundary Conditions

### Algebraic BCs (no eigenvalue)

The following are examples of individual conditions. Choose the set required
by your equations. On an interval `[a,b]`, `left` means `a` and `right` means
`b`. The derivative `dz` always points toward increasing `z`. For an outward
normal derivative, use `-dz` on the left and `dz` on the right.

```julia
@bc left(psi) = 0                    # Dirichlet
@bc right(dz(psi)) = 0              # Neumann
@bc left(3*psi + dz(psi)) = 0       # Robin
@bc right(dz(dz(psi))) = 0          # Higher-order
@bc left(psi + b) = 0               # Coupled
```

The solver follows each field through its defining equations to find rows
for its boundary conditions. For example, the two conditions below replace
rows of the second equation so the first relation holds in every coefficient.

```julia
using BiGSTARS
d = Domain(z=Chebyshev(20, [-1,1]))
p = EVP(d, variables=[:u,:v], eigenvalue=:s)
@equation p s*u == v
@equation p s*v == dz(dz(u))
@bc p left(u) == 0
@bc p right(u) == 0
cache = discretize(p)
```

For an ambiguous system, specify the equation block as the third argument.
The names follow the order of `variables` and equations. For example,
`@bc p left(u + v, z, v) = 0` reserves a row in block two while keeping
both fields in the boundary residual. Explicit targets take priority.

Diagnostic equations keep all their rows. For example, when
`s*u = -dz(dz(u))` and `v = dz(u)`, the pair `left(v) = 0` and
`right(u) = 0` uses both available rows of the second-order equation.
Adding `left(u) = 0` is an error, even if the extra condition explicitly
targets the diagnostic equation. The same rule applies to `v = s*u + dz(u)`
and `(s+1)*v = dz(u)`. Both define `v` in terms of `u`, so prescribing
an extra endpoint value of `v` can contradict the defining equation.
A standalone evolution equation such as `s*v = 2*v` can still supply
a row for a dynamic condition on `v`.

### Dynamic BCs (eigenvalue-dependent)

A boundary residual `R(psi) + sigma*M(psi) = 0` contributes the rows `A = R` and `B = -M` to the generalized eigenproblem.

```julia
# Eady buoyancy boundary condition:
@bc left(sigma * dz(psi) + U * dx(dz(psi)) + dBdy * dx(psi)) = 0
@bc right(sigma * dz(psi) + U * dx(dz(psi)) + dBdy * dx(psi)) = 0
```

To state the boundary coordinate explicitly, use the coordinate-qualified form with a
**bare** coordinate name (not a `:symbol`): `left(expr, z)`. Only a **single** Chebyshev
direction is supported (optionally combined with one Fourier direction); 2-D Chebyshev ×
Chebyshev domains are not.

Boundary expressions support normal derivatives, derivatives along
`FourierTransformed()` coordinates, and spatially varying coefficients.
Derivatives of unknowns in a resolved periodic direction are unsupported.
For a flux, `dz(F*u)` includes both `dz(F)*u` and `F*dz(u)`.

### Checking conditions

Every condition must be homogeneous and independent of the others. The
solver checks the boundary equations at each periodic sample. A condition
like `right(dx(u)) = 0` vanishes at `k_x = 0`, so assembly rejects that
wavenumber. A dynamic condition may lose rank at an individual eigenvalue.
The check allows that case.

The rank check includes fully retained diagnostic equations with constant
coefficients, including sums, normal derivatives and eigenvalue factors.
An exactly uniform sampled profile acts as a scalar. General projected
profiles and supplied matrices need not act pointwise at an endpoint.
With `v = u + dz(u)`, the conditions `left(v) = 0` and
`left(u + dz(u)) = 0` repeat the same trace. With `v = s*u`, the pair
`left(u) = 0` and `left(v) = 0` also supplies only one independent condition.
Both pairs are rejected.

Before assigning rows, the solver combines sampled coefficients on a
common operator and cancels opposite terms. For example, if `H = 2G`
at every grid point, `2G*D4(u) - H*D4(u)` adds no differential order.
Adjacent partial derivatives commute. Multipliers and matrices keep their
position relative to derivatives.

Assembly checks transformed derivatives at each wavenumber. If the only
fourth-order term is `dx(dz(dz(dz(dz(u)))))`, it vanishes at `k_x = 0`.
Four boundary conditions then exceed the available differential order.
Use a separate problem with the appropriate conditions at that wavenumber.

In a coupled system the solver can match fields to different equations at
each wavenumber, provided the existing boundary rows still have sufficient
differential order. It rejects a missing unknown or an impossible matching
even on a grid without boundaries. This structural check does not establish
the numerical rank of the full pencil.

Normal derivatives of sampled coefficients use a roundoff tolerance scaled
to the profile and the endpoint derivative weights. For example, if
`F(z) = 1 + (z + 1)^2` on `[-1,1]`, the conditions `left(dz(F*u)) = 0`
and `left(dz(u)) = 0` are identical and cannot be used together.

A warning about missing conditions means fewer rows were replaced than
the estimated normal differential order. Check the formulation and row
targets before interpreting the spectrum. In a differential-algebraic
system the differential orders alone cannot establish well-posedness.
Check the computed eigenfunctions at both endpoints and repeat the solve
at a higher resolution to confirm the modes of interest.

## Discretize and Solve

```julia
# Discretize once
cache = discretize(prob)

# Solve over wavenumbers (one distributed eigenproblem per wavenumber)
k_values = range(0.1, 5.0, length=50)
results = solve(cache, k_values; sigma_0=0.02, nev=1)

# Parallelism is intrinsic — run across ranks with:
#   mpiexec -n P julia --project=. script.jl

# For problems without wavenumber direction:
results = solve(cache; sigma_0=0.02)
```

### Manual Assembly

For a single transformed direction, pass the scalar wavenumber:

```julia
cache = discretize(prob)
A, B = assemble(cache, 1.0)
```

For multiple transformed directions, use keyword assembly. Keyword names must match transformed coordinate names:

```julia
domain = Domain(
    x = FourierTransformed(),
    y = FourierTransformed(),
    z = Chebyshev(30, [0, 1])
)

cache = discretize(prob)
A, B = assemble(cache; k_x=1.0, k_y=0.5)

# Short coordinate aliases are also accepted:
A, B = assemble(cache; x=1.0, y=0.5)
```

Unknown keywords are rejected so typos fail loudly:

```julia
assemble(cache; kx=1.0)  # error: use k_x or x
```

!!! note
    `solve(cache, k_values; ...)` is the high-level sweep API for one scalar wavenumber applied to every transformed direction. For genuinely independent `k_x, k_y, ...` scans, call `assemble(cache; k_x=..., k_y=...)` to get the matrices and drive SLEPc yourself.

### Inspecting the Cache

```julia
cache = discretize(prob)
println(cache)  # shows size, k-powers, sparsity
A, B = assemble(cache, 1.0)  # single transformed direction
```

## Post-Processing with `@compute`

After solving, evaluate any expression on the eigenvector — same DSL syntax:

```julia
results = solve(cache, [0.1]; sigma_0=0.0288, n_tries=0)
if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    r = only(results)
    r.converged && size(r.eigenvectors, 2) > 0 || error("No converged mode")
    @compute_setup cache r.eigenvectors[:, 1] 0.1
    @compute velocity = v
    @compute flux = w * zeta
end
```

See [Post-Processing and Visualization](@ref) for details.

## Differentiating Background Profiles

Use `differentiate` to compute derivatives of known background fields spectrally:

```julia
z = gridpoints(domain, :z)
U = @. tanh(10 * (z - 0.5))
prob[:Uz]  = differentiate(U, domain, :z)
prob[:Uzz] = differentiate(U, domain, :z; order=2)
```

For Fourier directions, optional spectral filtering prevents Gibbs ringing:

```julia
prob[:Vy] = differentiate(V, domain, :y; filter=:exp)
```

## Complete Example (Eady Problem)

```julia
using BiGSTARS, MPI
import PetscWrap, SlepcWrap

domain = Domain(
    x = FourierTransformed(),
    y = Fourier(60, [0, 1]),
    z = Chebyshev(30, [0, 1])
)

prob = EVP(domain, variables=[:psi], eigenvalue=:sigma)

Z = gridpoints(domain, :z)
prob[:U]    = Z .- 0.5
prob[:E]    = 1e-12
prob[:dBdy] = -ones(length(Z))

@substitution LapH(A) = dx(dx(A)) + dy(dy(A))
@substitution Lap(A) = LapH(A) + dz(dz(A))

@equation sigma * Lap(psi) = -U * dx(Lap(psi)) + E * LapH(Lap(psi))

# Dynamic BCs (eigenvalue-dependent buoyancy condition):
@bc left(sigma * dz(psi) + U * dx(dz(psi)) + dBdy * dx(psi)) = 0
@bc right(sigma * dz(psi) + U * dx(dz(psi)) + dBdy * dx(psi)) = 0

cache = discretize(prob)
results = solve(cache, [0.1]; sigma_0=0.02)
```

## Complete Example (Stone 1971 with Derived Variables)

This example keeps the vertical resolution and diffusivity of the full
[Stone example](literated/Stone1971.md). At `k = 0.1`, the growing mode
that is uniform in the periodic direction has a growth rate near 0.02879.
Use the long-wave growth estimate as the shift. The closest eigenvalue
to a smaller shift can belong to a different Fourier mode.

```julia
using BiGSTARS, MPI
import PetscWrap, SlepcWrap

domain = Domain(
    x = FourierTransformed(),
    y = Fourier(24, [0, 1]),
    z = Chebyshev(30, [0, 1])
)

prob = EVP(domain, variables=[:w, :zeta, :b], eigenvalue=:sigma)

Z = gridpoints(domain, :z)
prob[:U]    = Z .- 0.5
prob[:dUdz] = ones(length(Z))
prob[:dBdy] = -ones(length(Z))
prob[:dBdz] = ones(length(Z))
prob[:E]    = 1e-10
prob[:eps2] = 0.01
prob[:eps2inv] = 100.0

@substitution D2(A)  = dx(dx(A)) + dy(dy(A)) + eps2inv * dz(dz(A))
@substitution Dh2(A) = dx(dx(A)) + dy(dy(A))
@substitution D4(A)  = D2(D2(A))

# Derived variable: v = cross-front velocity
@derive Dh2_v = -dy(dz(w)) + dx(zeta)
# Or equivalently with inline operator:
#   @derive v dx(dx(v)) + dy(dy(v)) = -dy(dz(w)) + dx(zeta)

@equation sigma * eps2 * D2(w) = -eps2 * U * dx(D2(w)) + eps2 * E * D4(w) - dz(zeta) + Dh2(b)
@equation sigma * zeta = dUdz * dy(w) + dz(w) - U * dx(zeta) + E * D2(zeta)
@equation sigma * b = -dBdz * w - dBdy * v - U * dx(b) + E * D2(b)

@bc left(w) = 0;          @bc right(w) = 0
@bc left(dz(dz(w))) = 0;  @bc right(dz(dz(w))) = 0
@bc left(dz(zeta)) = 0;   @bc right(dz(zeta)) = 0
@bc left(dz(b)) = 0;      @bc right(dz(b)) = 0

cache = discretize(prob)
k = 0.1
results = solve(cache, [k]; sigma_0=k / (2sqrt(3.0)), n_tries=0)
if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    r = only(results)
    @assert r.converged
    mode = findfirst(eachindex(r.eigenvalues)) do j
        fields = reshape(view(r.eigenvectors, :, j), 30, 24, :)
        sum(abs2, view(fields, :, 1, :)) >= (1 - 1e-6) * sum(abs2, fields)
    end
    @assert !isnothing(mode)
    @assert isapprox(real(r.eigenvalues[mode]), 0.02879; atol=1e-5)
end
```
