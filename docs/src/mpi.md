# Distributed (MPI) eigensolver

BiGSTARS solves eigenproblems across MPI ranks using SLEPc over PETSc — this is
the package's only eigensolver. Each rank assembles its own matrix rows and participates
in the shift-and-invert factorization and Krylov eigensolve. The
entrypoint is [`solve`](@ref), provided by the package extension `BiGSTARSMPIExt`,
which activates when `MPI`, `PetscWrap`, and `SlepcWrap` are all imported.

## Requirements

- A **complex-scalar** system build of PETSc and SLEPc
  (`./configure --with-scalar-type=complex`), with `PETSC_DIR`, `PETSC_ARCH`,
  and `SLEPC_DIR` exported.
- Julia packages `MPI`, `PetscWrap`, `SlepcWrap` installed. Importing all three
  activates the `BiGSTARSMPIExt` extension and the real `solve`. `]add BiGSTARS`
  works everywhere, but **solving** requires the complex PETSc/SLEPc build above;
  without it `solve` raises an install hint.

### PetscWrap 0.1.5 vs 0.2

PetscWrap 0.2 renamed its entire C-style API to method-style names (`MatCreate` →
`create(Mat, comm)`, `VecGetArray` → `getArray`, …). The extension supports both
generations — it binds the right names when it precompiles — so no user code changes.

Which generation you get is decided by SlepcWrap, not by BiGSTARS:

| | PetscWrap | MPI.jl | SlepcWrap |
|---|---|---|---|
| Registry resolve (**CI-verified**) | 0.1.5 | ≤ 0.19 | registry 0.1.3 |
| PetscWrap 0.2 stack | 0.2.x | 0.20 | **fork required** |

Registered SlepcWrap 0.1.3 pins `PetscWrap = "0.1.5"`, and upstream SlepcWrap has had
no release since January 2023, so nothing published works against PetscWrap 0.2. A 0.2
stack therefore needs a locally patched SlepcWrap that aliases the renamed PetscWrap
names (`PetscMat`/`PetscVec` → `Mat`/`Vec`, `MatCreateVecs` → `createVecs`,
`VecGetArray`/`VecRestoreArray` → `getArray`/`restoreArray`). The `mpi.yml` job
resolves the registry stack, so **0.1.5 is the generation the numerics are actually
verified against**; treat a 0.2 stack as working but unverified upstream.

## Usage

```julia
using BiGSTARS
using MPI
import PetscWrap, SlepcWrap   # import (not using): PetscWrap exports `solve`, which would shadow BiGSTARS.solve

cache = discretize(prob)
# solve initializes SLEPc itself — the static solver options must be in the PETSc
# options database at init time, so do NOT call SlepcInitialize yourself.
results = solve(cache, k_values;
                sigma_0=0.02, nev=5, which=:LM,
                tol=1e-10, mat_solver=:mumps)
# results is fully populated on rank 0; other ranks get empty markers.
```

Run with `mpiexec -n P julia --project=. script.jl`.

Let `solve` or `discretize_distributed` initialize MPI before querying
`MPI.COMM_WORLD`. By default, `solve` also initializes PETSc and SLEPc on
first use. At normal exit, each rank finalizes the libraries BiGSTARS
started, in the order SLEPc, PETSc, MPI. If your application supplies the
solver options and initializes both solver libraries, include
`-no_signal_handler` when initializing PETSc to preserve Julia's garbage
collection signal handlers. Pass `manage_init=false` to `solve` and handle
shutdown yourself.

If your application initializes MPI, it remains responsible for MPI shutdown.
With MPI.jl 0.19 on Julia 1.11 and later, use `MPI.Init(; finalize_atexit=false)`
because that release's default exit hook uses an incompatible Julia runtime
interface. MPI.jl 0.19 has no hooks for manual finalization. After the last
solve, call `SlepcWrap.SlepcFinalize()`, `PetscWrap.PetscFinalize()`, then
`MPI.Finalize()` on every rank when using the default solver initialization.

### Parallel across wavenumbers (`ngroups`)

By default (`ngroups=1`) all ranks collaborate on one wavenumber's pencil at a
time. Set `ngroups=G` to split the `P` ranks into `G` equal groups (requires
`P % G == 0`): the wavenumbers are distributed round-robin across groups, each
group solving its subset on its own sub-communicator while the matrix of each
pencil is still distributed across that group's ranks. Results are gathered to
global rank 0.

```bash
# 8 ranks, 4 groups of 2: 4 wavenumbers solved concurrently, each pencil on 2 ranks
mpiexec -n 8 julia --project=. -e '... solve(cache, k_values; sigma_0=0.02, nev=5, ngroups=4) ...'
```

Pick `ngroups` to balance across-wavenumber concurrency (more groups) against
per-solve distribution (larger groups). Each group assembles its pencil across its own ranks.

Give every rank the same finite, real wavenumbers and solver settings.
The powers of each wavenumber used by the equations must also remain finite.
BiGSTARS checks agreement across ranks before splitting the sweep.
If a group reports an assembly or solver error, all ranks leave the
sweep with an exception before collecting results.
If the initial shift makes the matrix singular, choose a nearby shift
and call `solve` again on all ranks.

### Lower per-rank memory: `discretize_distributed`

For very large problems, build the cache with `discretize_distributed(prob; ngroups=G)`
instead of `discretize(prob)`. It returns a cache holding only that rank's owned rows of
the operator components on every rank. Every rank (including group roots) holds only its
owned rows: the finite-eigenpair residual check runs on distributed vectors (`MatMult` +
`MPI.Allreduce`), so no rank needs the full mass matrix. Pass the **same** `ngroups` to
`solve`:

```julia
cache = discretize_distributed(prob; ngroups=4)
results = solve(cache, k_values; sigma_0=0.02, nev=5, ngroups=4)
```

Call `discretize_distributed` collectively on `MPI.COMM_WORLD` with the
same problem and settings. The routine assigns the row ranges. If any
rank fails during validation or local assembly, every rank raises an
exception before returning a cache. The ranks also check agreement on
problem size, group count, `augment_derived` and `coeff_tol`.

The cache is tied to the rank and group layout. Each rank writes the interior
and boundary entries for its own rows. A varying boundary field may still
require samples from the full periodic grid for its Fourier transform.
General operator products and legacy derived inverses can also occupy full
blocks. Memory savings depend on the problem and partition.

Every rank checks boundary independence, including ranks that hold no
boundary rows. When a condition depends on a transformed wavenumber,
`solve` checks the full sweep before splitting MPI groups. A value that
causes a condition to vanish or duplicate another condition raises
`ArgumentError` on all ranks before the first factorization.

### Reusing the sparse pattern

For a wavenumber sweep with the default augmented formulation, set
`reuse_factorization=true` to reuse the PETSc matrices and SLEPc solver
within each group. The group allocates a fixed row pattern covering all
powers of the wavenumber and refills the values in place, including zeros
when a term disappears. Numerical values still change at each wavenumber.
This option is incompatible with legacy elimination of derived variables.
Use a fresh process when changing the option because SLEPc reads its
initialization options once. See [Measuring memory allocations](@ref) for
a per-rank benchmark.

## Worked example: Eady baroclinic instability

The full runnable script is
[`examples/eady_mpi.jl`](https://github.com/subhk/BiGSTARS.jl/blob/main/examples/eady_mpi.jl).
Each rank builds the same problem and stores only its share of the matrix rows.

```julia
using BiGSTARS
using MPI
import PetscWrap, SlepcWrap
using Printf

# Build the same EVP on every rank.
domain = Domain(x = FourierTransformed(),
                y = Fourier(60, [0, 1]),
                z = Chebyshev(40, [0, 1]))
prob = EVP(domain, variables=[:psi], eigenvalue=:sigma)

Y, Z = gridpoints(domain, :y, :z)
Ri = 1.0
prob[:U]    = Z .- 0.5
prob[:invRi] = inv(Ri)
prob[:E]    = 1e-12
prob[:dBdy] = -ones(length(Z))
prob[:dQdy] = zeros(length(Z))

@substitution LapH(A) = dx(dx(A)) + dy(dy(A))
@substitution Lap(A) = LapH(A) + invRi * dz(dz(A))
@equation sigma * Lap(psi) = -U * dx(Lap(psi)) - dQdy * dx(psi) + E * LapH(Lap(psi))
@bc left(sigma * dz(psi)  + U * dx(dz(psi)) + dBdy * dx(psi)) = 0
@bc right(sigma * dz(psi) + U * dx(dz(psi)) + dBdy * dx(psi)) = 0

cache = discretize_distributed(prob)

# Solve one eigenproblem at k = 1.0 across all ranks.
# The growth rate is about 0.25. A 0.5% shift step helps resolve the lid traces.
results = solve(cache, [1.0];
                sigma_0=0.25, Δσ₀=0.005, nev=6, which=:LM,
                tol=1e-10, mat_solver=:mumps)

# Only rank 0 has populated results; other ranks get empty markers.
rank = MPI.Comm_rank(MPI.COMM_WORLD)
if rank == 0
    r = results[1]
    if r.converged
        i = argmax(real.(r.eigenvalues))   # most unstable = largest growth
        σ = r.eigenvalues[i]
        @printf("most unstable σ = %.6f %+.6fi\n", real(σ), imag(σ))
    else
        println("did not converge")
    end
end
```

### One-time environment setup

```bash
# 1. Build complex-scalar PETSc + SLEPc; export PETSC_DIR / PETSC_ARCH / SLEPC_DIR
#    ./configure --with-scalar-type=complex --download-mumps --download-scalapack

# 2. From the repository root, use the examples environment.
# The registered wrappers use MPI.jl 0.19, which reads these options at build time.
export JULIA_MPI_BINARY=system
export JULIA_MPIEXEC="$(command -v mpiexec)"
export JULIA_MPICC="$(command -v mpicc)"
JULIA_PKG_PRECOMPILE_AUTO=0 julia --project=examples -e 'using Pkg; Pkg.instantiate(); Pkg.build("MPI")'
mpiexec -n 4 julia --project=examples examples/eady_mpi.jl
```

The examples manifest was generated with Julia 1.10. If a newer Julia
reports a version mismatch, run
`julia --project=examples -e 'using Pkg; Pkg.resolve()'`
from the repository root to refresh the local manifest before building MPI.

Use the MPI installation that built PETSc. For an installation outside the
standard search path, set `JULIA_MPI_PATH` to its prefix before building MPI.jl.
If MPI.jl cannot identify its ABI, specify `JULIA_MPI_ABI=MPICH` or
`JULIA_MPI_ABI=OpenMPI` to match the installed library. The registered wrappers
look for `libpetsc.so` and `libslepc.so` under the respective library directories.
On macOS, a private directory with symlinks to the corresponding complex
`.dylib` files can provide those names.

## Notes

- `which=:LM` targets eigenvalues nearest `sigma_0` (shift-and-invert).
  `:LR`/`:SR`/`:LI`/`:SI` select by real/imaginary extremes on pencils with
  invertible `B`. These selectors solve once using a zero shift.
- `mat_solver` picks the parallel direct solver for the inner solves
  (`:mumps`, `:superlu_dist`, or `:petsc`).
- For `which=:LM`, each adaptive retry targets its own shift. Use
  `n_tries`, `Δσ₀`, `incre` and `ϵ` to control the retries.
  The default `ϵ=nothing` tests relative agreement at 1e-5. A numeric
  `ϵ` sets an absolute tolerance in eigenvalue units, and `ϵ=0` disables
  early stopping. If the initial attempt yields no mode, the solver
  tries both sides of the shift before stopping early.
  `result.history.eigenvalues` records the leading mode at each attempted
  shift. The returned eigenpairs come from one attempt and are ordered by
  distance from the original `sigma_0`. The solver compares up to `nev` modes,
  starting with the closest. `result.final_shift` identifies the selected
  attempt, which can be earlier than the last retry. Set `n_tries=0` to run
  only at `sigma_0`. If a retry shift coincides numerically with a previously
  converged, residual-checked eigenvalue, the group skips that singular
  factorization and keeps the earlier batch eligible. The skipped shift
  appears in `history.attempts` with `converged=false` and a reason in
  `history.errors`. Other native solver exceptions still propagate.
