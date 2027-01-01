# eady_mpi.jl — distributed (MPI) Eady baroclinic instability via `solve`.
#
# `solve` is the package's eigensolver (SLEPc over PETSc): the eigenproblem is
# spread across MPI ranks. Same problem as `examples/Eady.jl`.
#
# ── Prerequisites ────────────────────────────────────────────────────────────
# 1. A complex-scalar system PETSc + SLEPc build, with PETSC_DIR / PETSC_ARCH /
#    SLEPC_DIR exported:
#        ./configure --with-scalar-type=complex --download-mumps --download-scalapack
# 2. Bind MPI.jl 0.19 to the same MPI as PETSc. From the repository root:
#        export JULIA_MPI_BINARY=system
#        export JULIA_MPIEXEC="$(command -v mpiexec)" JULIA_MPICC="$(command -v mpicc)"
#        JULIA_PKG_PRECOMPILE_AUTO=0 julia --project=examples -e 'using Pkg; Pkg.instantiate(); Pkg.build("MPI")'
#        mpiexec -n 4 julia --project=examples examples/eady_mpi.jl
# See docs/src/mpi.md for custom MPI prefixes and macOS library names.
#
# `solve` initializes SLEPc itself (the static solver options must be in the PETSc
# options database at init time), so you do NOT call SlepcInitialize/SlepcFinalize.

using BiGSTARS
using MPI
import PetscWrap, SlepcWrap   # import (not using): PetscWrap exports `solve`, which would shadow BiGSTARS.solve
using Printf

# ── Build the same EVP on each rank ──
domain = Domain(
    x = FourierTransformed(),     # along-front → wavenumber k
    y = Fourier(60, [0, 1]),      # cross-front, periodic
    z = Chebyshev(40, [0, 1]),    # vertical, rigid lids
)

prob = EVP(domain, variables=[:psi], eigenvalue=:sigma)

Y, Z = gridpoints(domain, :y, :z)
Ri = 1.0
prob[:U]    = Z .- 0.5            # along-front velocity U(z) = z - 1/2
prob[:invRi] = inv(Ri)             # inverse Richardson number
prob[:E]    = 1e-12               # horizontal PV diffusivity
prob[:dBdy] = -ones(length(Z))   # dB/dy = -1 for the Eady basic state
prob[:dQdy] = zeros(length(Z))   # interior PV gradient (zero for Eady)

@substitution LapH(A) = dx(dx(A)) + dy(dy(A))
@substitution Lap(A) = LapH(A) + invRi * dz(dz(A))
@equation sigma * Lap(psi) = -U * dx(Lap(psi)) - dQdy * dx(psi) + E * LapH(Lap(psi))
@bc left(sigma * dz(psi)  + U * dx(dz(psi)) + dBdy * dx(psi)) = 0
@bc right(sigma * dz(psi) + U * dx(dz(psi)) + dBdy * dx(psi)) = 0

# Keep only the rows owned by this MPI rank.
cache = discretize_distributed(prob)

# ── Distributed solve: one eigenproblem at k = 1.0, across all ranks ──
# The analytic growth rate at k = 1 is about 0.25. A small relative
# shift step keeps the second solve close enough to resolve the lid traces.
# Rank 0 picks the most unstable of the modes nearest the shift.
results = solve(cache, [1.0];
                    sigma_0    = 0.25,
                    Δσ₀        = 0.005,
                    nev        = 6,
                    which      = :LM,     # eigenvalues nearest the shift
                    tol        = 1e-10,
                    mat_solver = :mumps)  # parallel direct solver for the inner solves

# ── Only rank 0 has populated results; other ranks get empty markers ──
rank = MPI.Comm_rank(MPI.COMM_WORLD)
if rank == 0
    r = results[1]
    if r.converged
        i = argmax(real.(r.eigenvalues))   # most unstable = largest growth rate
        σ = r.eigenvalues[i]
        @printf("k=1.00  most unstable σ = %.6f %+.6fi  (growth %.6f)\n",
                real(σ), imag(σ), real(σ))
    else
        println("did not converge")
    end
end
