# Post-Processing and Visualization

## Computing Fields from Eigenvectors

After solving the eigenvalue problem, use `@compute` to evaluate any expression on the eigenvector fields. The syntax is the same DSL used for defining equations.

### Setup

Run `solve` on every rank. Only rank zero receives eigenvectors. With
`which=:LM` the columns are ordered by distance from the requested shift.
To examine the fastest growing **returned** mode, sort the available
columns by the real part of the corresponding eigenvalue.

```julia
using BiGSTARS, MPI
import PetscWrap, SlepcWrap

# For the long-wave Stone example
k_val = 0.1
target = k_val / (2sqrt(3.0))
cache = discretize(prob)
results = solve(cache, [k_val]; sigma_0=target, nev=2, n_tries=0)

function growth_order(r)
    r.converged || return Int[]
    n = min(length(r.eigenvalues), size(r.eigenvectors, 2))
    return sortperm(view(r.eigenvalues, 1:n); by=real, rev=true)
end

if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    r = only(results)
    modes = growth_order(r)
    isempty(modes) && error("No converged mode at k=$k_val")
    eigvec = r.eigenvectors[:, first(modes)]
    @compute_setup cache eigvec k_val
end
```

Run the field expressions below on rank zero after successful setup. Use
the expressions that match the fields in your problem. The Stone example
defines `w`, `zeta`, `b` and `v`. The Eady example defines `psi`.

The cache records a snapshot of the problem at discretization. Changing a
parameter or mutating its array later leaves existing caches unchanged.
Discretize again to evaluate a new parameter set. A name assigned by
`@compute` is a Julia variable. Only fields declared in the problem are
available by name inside another DSL expression.

### Evaluate Expressions

```julia
# Right-hand sides of the velocity equations
@compute v_rhs = -dy(dz(w)) + dx(zeta)
@compute u_rhs = -dx(dz(w)) - dy(zeta)

# Derived quantities:
@compute vorticity = dx(dx(psi)) + dy(dy(psi))
@compute buoyancy = dz(psi)

# Expressions with parameters and substitutions:
@compute momentum_flux = U * dy(b) - E * D2(zeta)

# Products of fields (nonlinear):
@compute buoyancy_flux = w * b
@compute squared_w = w * w
```

All DSL features work inside `@compute`: derivatives (`dx`, `dy`, `dz`), parameters, substitutions, and derived variables.

### Multiple Eigenmodes

Switch eigenvector for each available mode. A solve may return fewer
eigenpairs than requested.

```julia
if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    r = only(results)
    velocities = map(Iterators.take(growth_order(r), 2)) do j
        @compute_setup cache r.eigenvectors[:, j] k_val
        @compute velocity = v
    end
end
```

### Different Wavenumbers

```julia
results = solve(cache, k_values; sigma_0=target, nev=2, n_tries=0)
if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    for (k, r) in zip(k_values, results)
        available = growth_order(r)
        isempty(available) && continue
        @compute_setup cache r.eigenvectors[:, first(available)] k
        @compute velocity = v
        # Plot velocity at this k.
    end
end
```

## Reconstructing Derived Variables

For variables defined via `@derive`, use `reconstruct`:

```julia
v_coeffs = reconstruct(cache, prob, eigvec, k_val, :v)
```

For a scalar solve, `k_val` is the same wavenumber used to assemble and solve the matrices. In domains with several transformed directions, `reconstruct` currently uses the scalar value for each transformed direction; use direct expression evaluation only when that matches the assembled problem.

Pass a complete eigenvector of length `cache.N_total` to all field routines.
`evaluate_field` accepts its callback in either position or as a `do` block.

```julia
v = evaluate_field(cache, prob, eigvec, k_val, fields -> fields[:v])
v_energy = evaluate_field(cache, prob, eigvec, k_val) do fields
    sum(abs2, fields[:v])
end
```

Or get all fields at once:

```julia
fields = reconstruct_all(cache, prob, eigvec, k_val)
# fields[:w], fields[:zeta], fields[:b] — from eigenvector
# fields[:v] — read from its eigenvector block (augmented), or rebuilt via Op⁻¹ if augment_derived=false
```

## Converting to Physical Space

For a **one-dimensional** coefficient vector, use the domain-aware overload
to map physical Chebyshev points to the reference interval. The Fourier
transform uses the periodic grid implicitly.

```julia
z = gridpoints(domain, :z)
v_physical = to_physical(v, domain, :z; x=z)

y = gridpoints(domain, :y)
f_physical = to_physical(f, :fourier)
```

## Mixed Fourier and Chebyshev fields

For a Stone problem with a derived velocity `v`, first reshape the coefficients
with the Chebyshev index fastest. Evaluate each Chebyshev column at physical
heights and then invert the Fourier transform at each height. On rank zero,
after a successful solve, use the same wavenumber as the selected eigenvector.

```julia
@compute_setup cache eigvec k_val
@compute v_coeffs = v
y, z = gridpoints(domain, :y, :z)
fourier_modes = reshape(v_coeffs, length(z), length(y))
at_z = mapslices(c -> to_physical(c, domain, :z; x=z), fourier_modes; dims=1)
v_physical = mapslices(c -> to_physical(vec(c), :fourier), at_z; dims=2)
```

The result has one row per height and one column per periodic grid point.

## Sample Output

Typical eigenfunction structure from the Stone (1971) example:

![Eigenfunction visualization](eigfun_stone.png)
