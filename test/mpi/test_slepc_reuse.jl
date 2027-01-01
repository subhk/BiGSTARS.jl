# Run with: mpiexec -n {1,2,4} julia --project=test/mpi test/mpi/test_slepc_reuse.jl
# Validates the reuse_factorization=true solve path (persistent A/B/eps across a group's
# wavenumbers, MUMPS ordering reused) against the analytic reference.
#
# reuse_factorization changes the PETSc options string, which is set ONCE per process — so
# this runs in its OWN process (separate from test_slepc.jl, which exercises the non-reuse
# path) and checks reuse against analytic σ_n directly, rather than diffing two solves.
using BiGSTARS
using MPI
import PetscWrap, SlepcWrap
using Test
using LinearAlgebra

# Exercise caller-owned MPI. The script needs the group size before solve.
MPI.Init(; finalize_atexit=false)
rank = MPI.Comm_rank(MPI.COMM_WORLD)
nprocs = MPI.Comm_size(MPI.COMM_WORLD)

# σ u = -dx²u - dz²u, u(0)=u(1)=0 ⇒ σ_1(k) = k² + π² (Poisson pencil).
dom = Domain(x = FourierTransformed(), z = Chebyshev(N=24, lower=0.0, upper=1.0))
prob = EVP(dom, variables=[:u], eigenvalue=:sigma)
@equation prob sigma * u == -dx(dx(u)) - dz(dz(u))
@bc prob left(u) == 0
@bc prob right(u) == 0
cache = discretize(prob)

ng = (nprocs % 2 == 0) ? 2 : 1
ks = [0.5, 1.0, 0.0, 0.0, 2.0]  # both groups refill at zero after a nonzero k

@test_throws ArgumentError solve(cache, ks; sigma_0=10.0, manage_init=false)

# Reuse path on a full cache: A/B/eps held across the group's k-subset.
res = solve(cache, ks; sigma_0=10.0, nev=4, which=:LM, tol=1e-10,
            ngroups=ng, reuse_factorization=true)
if rank == 0
    @testset "reuse_factorization analytic (ngroups=$(ng))" begin
        @test length(res) == length(ks)
        for (j, kj) in enumerate(ks)
            @test res[j].converged
            σ1 = minimum(real, res[j].eigenvalues)            # smallest = k² + π²
            @test isapprox(σ1, kj^2 + π^2; rtol=1e-3)
        end
        println("reuse ng=$(ng): " *
                join(["k=$(ks[j]) σ1=$(minimum(real,res[j].eigenvalues))" for j in 1:length(ks)], "  "))
    end
end

# Reuse path on a per-rank row-restricted (distributed) cache.
dcache = discretize_distributed(prob; ngroups=ng)
if ng > 1
    @test_throws ArgumentError solve(dcache, [1.0]; sigma_0=10.0, nev=4, tol=1e-10,
                                     ngroups=1, reuse_factorization=true)
end
res_d = solve(dcache, ks; sigma_0=10.0, nev=4, which=:LM, tol=1e-10,
              ngroups=ng, reuse_factorization=true)
if rank == 0
    @testset "reuse + distributed cache (ngroups=$(ng))" begin
        @test length(res_d) == length(ks)
        for (j, kj) in enumerate(ks)
            @test res_d[j].converged
            @test isapprox(minimum(real, res_d[j].eigenvalues), kj^2 + π^2; rtol=1e-3)
        end
    end
end

# The value term in each Robin row vanishes as k passes through zero.
# The exact exponential mode exp(k² z) then becomes the constant mode.
robin = EVP(dom, variables=[:u], eigenvalue=:s)
@equation robin s*u == -dz(dz(u))
@bc robin left(dz(u)+dx(dx(u))) == 0
@bc robin right(dz(u)+dx(dx(u))) == 0
robin_ks = [0.5,0.75,0.0,0.0,1.0,1.25]
robin_results = solve(discretize_distributed(robin; ngroups=ng), robin_ks;
                      sigma_0=-0.2, nev=4, tol=1e-10, n_tries=0,
                      ngroups=ng, reuse_factorization=true)
if rank == 0
    @testset "reused Robin boundary rows" begin
        for (kj,r) in zip(robin_ks,robin_results)
            @test r.converged
            i = argmin(abs.(r.eigenvalues .+ kj^4))
            @test abs(r.eigenvalues[i] + kj^4) < 1e-7
            u = r.eigenvectors[:,i]
            for side in (-1,1)
                m = 0:length(u)-1
                @test abs(sum((side.^m) .* (2side .* m.^2 .- kj^2) .* u)) < 1e-7
            end
        end
    end
end

# Guard: reuse_factorization=true must REJECT a cache with derived-variable terms
# (augment_derived=false ⇒ non-empty derived_caches ⇒ dense H(k) block not in the union
# preallocation). The guard runs on every rank before any collective, so a plain try/catch
# on all ranks is deadlock-safe.
dom2 = Domain(z = Chebyshev(N=48, lower=0.0, upper=1.0))
prob2 = EVP(dom2, variables=[:psi], eigenvalue=:sigma)
@derive prob2 v dz(dz(v)) = psi
@derive_bc prob2 v left(v) == 0
@derive_bc prob2 v right(v) == 0
@equation prob2 sigma * psi == v
cache2 = discretize(prob2; augment_derived=false)
threw = false
try
    solve(cache2, [1.0]; sigma_0=-0.1, nev=4, which=:LM, tol=1e-10, reuse_factorization=true)
catch
    global threw = true
end
if rank == 0
    @testset "reuse guard rejects derived cache" begin
        @test threw
    end
end
@test !MPI.Finalized()
# MPI.jl 0.19 has no pre-finalize hooks. Close the solver stack before
# finalizing our own MPI session, without triggering a second cleanup at exit.
SlepcWrap.SlepcFinalize()
PetscWrap.PetscFinalize()
@test_throws ArgumentError solve(cache, ks; sigma_0=10.0, nev=4, reuse_factorization=true)
MPI.Finalize()
@test MPI.Finalized()
@test_throws ArgumentError solve(cache, ks; sigma_0=10.0)
