# ==============================================================================
# solve.jl — public eigensolve entrypoint. The real implementation lives in the
# package extension BiGSTARSMPIExt (loaded when MPI, PetscWrap, and SlepcWrap are
# all imported). Without that backend, `solve` errors with an install hint. There
# is no in-process fallback — SLEPc/PETSc is the only eigensolver.
# ==============================================================================

"""
    solve(cache, k_values; sigma_0, nev=1, which=:LM, tol=1e-10, maxiter=300,
          ncv=0, mat_solver=:mumps, eps_type=:krylovschur,
          n_tries=8, Δσ₀=0.2, incre=1.2, ϵ=nothing,
          ngroups=1, manage_init=true, reuse_factorization=false,
          verbose=false) -> Vector{SolverResults}

Distributed eigensolve via SLEPc over PETSc, one generalized pencil per wavenumber
spread across all MPI ranks. `which=:LM` targets the shift using adaptive shift-and-invert.
Retries preserve the original `sigma_0` for selection and ordering. The default
`ϵ=nothing` compares successive leading eigenvalues at relative tolerance 1e-5.
A numeric `ϵ` is an absolute tolerance in eigenvalue units, with zero disabling
early stopping. After a failed initial solve the schedule tries both sides
of the target before stopping early. A retry
at a previously converged eigenvalue is skipped and recorded in `history`.
Errors at the initial shift and unclassified native failures propagate to
every rank. The returned
`final_shift` identifies the attempt that supplied the eigenpairs. Pass the same
finite, real wavenumbers and solver settings on every rank. Set `ngroups`
to divide the wavenumbers among groups in round-robin order. A failed group
propagates its error to the other groups before the result gather.
Extremal selectors (`:LR`, `:SR`, `:LI`, `:SI`) require invertible `B` and solve once
with a zero shift, returning modes ordered by the requested component. Provided by the
package extension `BiGSTARSMPIExt`, which loads only when `MPI`, `PetscWrap`, and
`SlepcWrap` are all imported. Returns `Vector{SolverResults}`, fully populated on
rank 0; other ranks return empty markers.

Requires a complex-scalar PETSc/SLEPc build (`--with-scalar-type=complex`, with
`PETSC_DIR`/`PETSC_ARCH`/`SLEPC_DIR` exported). Run under
`mpiexec -n P julia --project=. script.jl`. See `docs/src/mpi.md`.
"""
function solve end

"""
    solve(cache; sigma_0, kwargs...) -> Vector{SolverResults}

Single-problem overload (no wavenumber sweep). Also provided by the extension.
"""

# Least-specific fallback: the extension's concrete-typed methods win when the
# backend is loaded; otherwise this fires with an install hint.
function solve(@nospecialize(args...); kwargs...)
    error("BiGSTARS.solve requires the SLEPc/PETSc backend: install and import " *
          "MPI, PetscWrap, and SlepcWrap, plus a complex-scalar system PETSc/SLEPc " *
          "build (set PETSC_DIR, PETSC_ARCH, SLEPC_DIR). See docs/src/mpi.md.")
end

"""
    discretize_distributed(prob; ngroups=1, kwargs...) -> DiscretizationCache

Collectively build a cache of each rank's owned matrix rows on `MPI.COMM_WORLD`.
Every rank must supply the same problem and settings. Local failures are
reported on all ranks before returning a cache. Boundary assembly emits only
owned output modes. Individual interior operator blocks and legacy derived-variable
inverses can still require full per-variable storage. The solver checks residuals
on distributed vectors. Requires MPI, PetscWrap, SlepcWrap and complex PETSc/SLEPc.
Use the SAME `ngroups` in the subsequent `solve`. `kwargs` are forwarded
to `discretize` (e.g. `augment_derived`). Run under `mpiexec -n P julia …`.
"""
function discretize_distributed end

function discretize_distributed(@nospecialize(args...); kwargs...)
    error("BiGSTARS.discretize_distributed requires the SLEPc/PETSc backend: install " *
          "and import MPI, PetscWrap, and SlepcWrap, plus a complex-scalar PETSc/SLEPc " *
          "build. See docs/src/mpi.md.")
end
