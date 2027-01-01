# Performance & Sparsity

BiGSTARS assembles **sparse** generalized eigenvalue problems and solves them with
shift-and-invert. This page collects the knobs that control speed and sparsity.

## Sparsity is automatic

The discretized operators are sparse by construction:

- **Chebyshev (`z`) derivatives** — banded ultraspherical operators (Olver–Townsend).
- **Fourier (`y`) derivatives** — diagonal in coefficient space (`d/dy → ikₘ`).
- **Variable coefficients** `f(z)·…` — banded multiplication operator in the ultraspherical
  basis, with bandwidth equal to the number of significant Chebyshev modes of `f`. Density
  falls like `band/N`, so well-resolved problems stay sparse.
- **Constant-coefficient, multi-dimensional** problems decouple by Fourier mode → block
  structure, often `< 1 %` fill.

Fields with broad spectra can couple many modes, including at a boundary.
These operators can approach dense storage even when the differential
operators themselves are banded.

## Measuring memory allocations

Run the benchmark from the repository root after instantiating the package.

```sh
julia --project=. benchmark/allocations.jl
```

The benchmark warms each operation, then reports two quantities in MiB.

| Column | Meaning |
|---|---|
| `allocated` | Minimum cumulative Julia heap allocation over three measured calls, using `@allocated` |
| `retained` | Estimated size of the returned cache, matrix pair, field or solver results, using `Base.summarysize` |

The serial run includes a column view into a 32 MiB batch, one owned
Fourier row with a diagonal multiplier, nested Fourier products, a mixed
derivative, a sampled Chebyshev impulse, elimination of a diagonal
1,024-mode operator and a product of ten sampled sums. The batch is
created before measurement. Inspect the retained cache size to check
that it holds only the selected column.

Neither measure gives peak resident memory. Native allocations by FFTW, MPI,
PETSc, SLEPc and the factorization library require separate profiling.
For a distributed measurement, run each configuration in a new process
using a project with the MPI extension configured.

```sh
mpiexec -n 2 julia --project=examples benchmark/allocations.jl --mpi
mpiexec -n 2 julia --project=examples benchmark/allocations.jl --mpi --reuse
```

Each rank reports its own allocations for six Eady wavenumbers. The root
also holds the gathered eigenvectors. The benchmark uses one shift per
wavenumber (`n_tries=0`) and checks the computed growth rates against the
analytic solution. For mode shapes, keep the adaptive shift schedule and
check the eigenvector residuals as well.

### Where the memory goes

`discretize` builds sparse columns directly from the equation blocks and
boundary traces. On a Fourier–Chebyshev grid, terms with scalar or vertical
coefficients reuse a small vertical operator across Fourier modes. A sampled
field multiplying such a term uses one block per retained Fourier shift.
On Fourier-only grids each retained shift contributes one entry per owned
output row. For example, `cos(y)*cos(z)` on a 32 × 32 grid over `[0,2π)²`
needs four shifts, or 4,096 entries for the full multiplier. A rank
building one row stores just four entries plus column pointers. Computing
the shifts still requires the sampled field and its Fourier transform.
For a nested product such as `F*dy(G*u)`, the solver follows retained
shifts from the owned rows through the derivative to the input modes.
Diagonal spectral matrices preserve these intermediate modes.
On a mixed grid `dy(F*u)` scales the shifted output mode, while `F*dy(u)`
scales the input mode. General matrices can still require full variable
blocks.

The cache keeps a snapshot of each parameter. A column view into a
larger array is copied by value, so the cache retains only that column.
Products of sums of known profiles are folded on the grid before
expanding the linear terms involving unknowns.

Each `assemble` call returns independent matrices. Reusing the cache across
wavenumbers saves the cost of rebuilding the operators. The MPI solver
sums each rank's contributions directly into compressed sparse rows (CSR)
for PETSc, avoiding a second copy in column format. For repeated solves,
`reuse_factorization=true` also keeps the row pattern and insertion buffers
for each MPI group. The pattern includes every wavenumber power, which can
use more storage than the pattern at a single wavenumber.

For postprocessing, `@compute` applies derivatives to private coefficient
vectors. Products of two computed fields use Fourier transforms on purely
periodic grids. Chebyshev products with sampled profiles and with other
computed fields reuse the storage for one operator column across all
Fourier modes. Even a broadband profile uses linear workspace. A vertical
profile needs just one Chebyshev transform for the entire grid.
The package caches up to eight DCT-I plans for Chebyshev transforms.
Sweeping over many resolutions evicts the oldest plans.

### Distributed sparse solve

[`solve`](@ref) ships each assembled pencil to PETSc as a distributed sparse
`MatMPIAIJ` and factorizes it with a parallel direct solver (`mat_solver`, default
`:mumps`) for the shift-and-invert inner solves — there is no separate dense path.
The banded / block sparsity above is what keeps that factorization cheap.

## Derived variables (`@derive`)

By default, derived variables are **augmented** into the system: a derived `v` defined by
`Op(v) = rhs` becomes a regular unknown plus the sparse constraint equation `Op(v) − rhs = 0`,
instead of forming the dense inverse `Op⁻¹`. This keeps the operator sparse and even handles
operators whose inverse the elimination path cannot build.

```julia
cache = discretize(prob)                        # augment_derived = true (default)
cache = discretize(prob; augment_derived = false)  # legacy: eliminate v via Op⁻¹ (denser)
```

For legacy elimination a diagonal operator without boundary rows is
inverted entry by entry. General inverses can be dense. Concurrent
reconstruction calls share a synchronized cache of up to eight
wavenumber-dependent inverses.

For constraints independent of the eigenvalue, the augmented system
has a singular `B` (the constraint rows carry no eigenvalue), which
produces spurious/infinite eigenvalues. `solve` filters them, **but you should still
shift-target the physical region** (set `sigma_0` near the mode of interest) rather than
asking for the smallest-magnitude eigenvalue.

## Eigensolver tuning

[`solve`](@ref) keyword arguments control the shift-and-invert solve:

- **`nev`**, **`which`**, **`tol`**, **`maxiter`** — number of eigenvalues, target region
  (`:LM` nearest σ, `:LR`, `:SR`, …), tolerance, and the SLEPc iteration cap.
- **`n_tries`**, **`Δσ₀`**, **`incre`**, **`ϵ`** control the number and spacing
  of shifts around `sigma_0` and when the solver stops early. The default
  compares relative changes in successive leading eigenvalues at 1e-5.
  A numeric `ϵ` uses absolute eigenvalue units. Zero disables early stopping.
- **`mat_solver`** (default `:mumps`) — parallel direct solver for the inner factorization
  (`:mumps`, `:superlu_dist`, `:petsc`); **`eps_type`** (default `:krylovschur`) the SLEPc EPS.

With `:LM`, results are ordered by distance to the shift. Extremal selectors require an
invertible mass matrix and order results by the requested real or imaginary component.

```julia
solve(cache, k_values; sigma_0 = 0.5, nev = 3, which = :LR, mat_solver = :mumps)
```

## Time to first solve

BiGSTARS ships a `PrecompileTools` workload that exercises `discretize → assemble` on a tiny
problem at build time, so the first real call in a fresh session avoids most of the
discretization / assembly compilation latency. (The eigensolve lives in the SLEPc/PETSc
extension and is not precompiled here.)
