# Run with: mpiexec -n {1,2} julia --project=test/mpi test/mpi/test_slepc.jl
# Requires a complex-scalar system PETSc/SLEPc (PETSC_DIR/PETSC_ARCH/SLEPC_DIR)
# and MPI.jl bound to the same MPI.
#
# `solve` manages SlepcInitialize itself (the static solver options go into the
# PETSc options database at init time), so this script does not call it.
# Import PetscWrap/SlepcWrap to activate the BiGSTARSMPIExt extension
# (which provides the real `solve`). Use `import`, NOT `using`: PetscWrap exports
# `solve`, which would shadow BiGSTARS.solve used below.
using BiGSTARS
using MPI
import PetscWrap, SlepcWrap
using Test
using LinearAlgebra
include("check_shutdown.jl")

# ── Analytic reference (no serial solver exists anymore) ──────────────────────
# σ u = -dx²u - dz²u, u(0)=u(1)=0 on z∈[0,1], at wavenumber k.
# dx → ×k² (FourierTransformed); -dz² has eigenvalues (nπ)² ⇒ σ_n = k² + (nπ)².
dom = Domain(x = FourierTransformed(), z = Chebyshev(N=24, lower=0.0, upper=1.0))
prob = EVP(dom, variables=[:u], eigenvalue=:sigma)
@equation prob sigma * u == -dx(dx(u)) - dz(dz(u))
@bc prob left(u) == 0
@bc prob right(u) == 0
cache = discretize(prob)

k = 1.0
analytic(n) = k^2 + (n * π)^2          # σ_1 ≈ 10.8696, σ_2 ≈ 40.48, σ_3 ≈ 89.83

# SLEPc options (nev/which/tol/…) enter the PETSc database once per process and
# CANNOT change between solves; only the σ target may (via EPSSetTarget). So every
# solve() in this script MUST use the SAME nev/which/tol. One nev=4 solve covers
# both the σ_1 and σ_1..3 checks.
res = solve(cache, [k]; sigma_0=10.0, nev=4, which=:LM, tol=1e-10)
# Exercise solver-owned MPI startup and shutdown before using COMM_WORLD.
rank = MPI.Comm_rank(MPI.COMM_WORLD)

if rank == 0
    A, B = BiGSTARS.assemble(cache, k)   # serial matrices for the residual check
    @testset "SLEPc analytic reference" begin
        @test res[1].converged
        λ1 = res[1].eigenvalues[1]
        @test isapprox(real(λ1), analytic(1); rtol=1e-4)   # nearest the shift = σ_1
        @test abs(imag(λ1)) < 1e-6

        χ = res[1].eigenvectors[:, 1]
        @test norm(A * χ - λ1 * (B * χ)) / norm(χ) < 1e-6  # residual (also checks the gather)

        @test length(res[1].eigenvalues) ≥ 3
        got = sort(real.(res[1].eigenvalues))
        for n in 1:3
            @test minimum(abs.(got .- analytic(n))) < 1e-3  # σ_1,σ_2,σ_3 all present
        end

        @test !isempty(res[1].history.attempts)            # adaptive history populated
        println("σ_1 SLEPc=$(real(λ1))  analytic=$(analytic(1))")
    end
end

# ── Spurious-mode filter on a singular-B descriptor system ────────────────────
# Augmented derived system has zero rows in B (constraint + BC rows) → infinite
# modes; the filter must drop them. Physical σ = -1/(nπ)²; nearest -0.1 is -1/π².
dom2 = Domain(z = Chebyshev(N=48, lower=0.0, upper=1.0))
prob2 = EVP(dom2, variables=[:psi], eigenvalue=:sigma)
@derive prob2 v dz(dz(v)) = psi
@derive_bc prob2 v left(v) == 0
@derive_bc prob2 v right(v) == 0
@equation prob2 sigma * psi == v
cache2 = discretize(prob2; augment_derived=true)

# Same static options (nev/which/tol) as the solve above — required, since they
# are fixed once per process. Only sigma_0 differs (set via EPSSetTarget).
res_sp = solve(cache2; sigma_0=-0.1, nev=4, which=:LM, tol=1e-10, n_tries=2)
if rank == 0
    @testset "SLEPc spurious-mode filter (singular B)" begin
        @test res_sp[1].converged
        @test all(e -> abs(e) < 0.5, res_sp[1].eigenvalues)              # no infinite modes survive
        @test minimum(abs.(res_sp[1].eigenvalues .- (-1 / π^2))) < 1e-3  # physical n=1 present
    end
end

# ── Across-wavenumber groups (Phase 1) ────────────────────────────────────────
# Split ranks into 2 groups when nprocs is even (n=2 → 2×1, n=4 → 2×2); each group
# solves a round-robin subset of the wavenumbers and global rank 0 collects all.
# σ_1(k) = k² + π² for this Poisson pencil.
nprocs = MPI.Comm_size(MPI.COMM_WORLD)
ng = (nprocs % 2 == 0) ? 2 : 1
ks = [0.5, 1.0, 1.5, 2.0]
res_g = solve(cache, ks; sigma_0=10.0, nev=4, which=:LM, tol=1e-10, ngroups=ng)
if rank == 0
    @testset "across-k groups (ngroups=$(ng))" begin
        @test length(res_g) == length(ks)
        for (j, kj) in enumerate(ks)
            @test res_g[j].converged
            σ1 = minimum(real, res_g[j].eigenvalues)   # smallest = k² + π²
            @test isapprox(σ1, kj^2 + π^2; rtol=1e-3)
        end
        println("groups ng=$(ng): " *
                join(["k=$(ks[j]) σ1=$(minimum(real,res_g[j].eigenvalues))" for j in 1:length(ks)], "  "))
    end
end

# ── discretize_distributed (Phase 2b-i): per-rank row-restricted cache ─────────
# Build a per-rank restricted cache and solve from it; results must match the
# full-cache analytic reference σ_1(k) = k² + π².
nprocs2 = MPI.Comm_size(MPI.COMM_WORLD)
ngd = (nprocs2 % 2 == 0) ? 2 : 1
dcache = discretize_distributed(prob; ngroups=ngd)
res_d = solve(dcache, [1.0]; sigma_0=10.0, nev=4, which=:LM, tol=1e-10, ngroups=ngd)
if rank == 0
    @testset "discretize_distributed (ngroups=$(ngd))" begin
        @test res_d[1].converged
        @test isapprox(minimum(real, res_d[1].eigenvalues), 1.0 + π^2; rtol=1e-4)
    end
end

# 2b-ii: distributed mass filter on an ALL-RANKS-RESTRICTED cache (singular B).
dcache_sp = discretize_distributed(prob2; ngroups=ng, augment_derived=true)
res_dsp = solve(dcache_sp; sigma_0=-0.1, nev=4, which=:LM, tol=1e-10, n_tries=2, ngroups=ng)
if rank == 0
    @testset "distributed filter, all-ranks-restricted (ngroups=$(ng))" begin
        @test res_dsp[1].converged
        @test all(e -> abs(e) < 0.5, res_dsp[1].eigenvalues)              # infinite modes dropped
        @test minimum(abs.(res_dsp[1].eigenvalues .- (-1 / π^2))) < 1e-3  # physical n=1 kept
    end
end

# The second target is near a mode outside the first Krylov subspace.
high = EVP(Domain(z=Chebyshev(N=80, lower=0.0, upper=1.0)), variables=[:u], eigenvalue=:sigma)
@equation high sigma*u == -dz(dz(u))
@bc high left(u) == 0
@bc high right(u) == 0
λ20 = (20π)^2
shift0 = 10.0
shift1 = λ20 + 0.25
adaptive = only(solve(discretize(high); sigma_0=shift0, nev=4, tol=1e-10,
                      n_tries=1, Δσ₀=(shift1-shift0)/shift0))
if rank == 0
    @testset "adaptive solve retargets the Krylov subspace" begin
        @test adaptive.history.eigenvalues[1] ≈ π^2 rtol=1e-5
        @test adaptive.history.eigenvalues[2] ≈ λ20 rtol=1e-5
        @test adaptive.final_shift == adaptive.history.final_shift == shift0
        @test adaptive.eigenvalues[1] ≈ π^2 rtol=1e-5
        @test issorted(adaptive.eigenvalues; by=λ -> abs(λ-shift0))
        Ah, Bh = assemble(discretize(high), 0.0)
        for j in 1:4
            x = adaptive.eigenvectors[:,j]
            @test norm(Ah*x - adaptive.eigenvalues[j]*(Bh*x)) < 1e-6
        end
    end
end

scaled = EVP(Domain(y=Fourier(8, [0, 2π])), variables=[:u, :v], eigenvalue=:sigma)
@equation scaled sigma*u == 2*u + dy(u)
@equation scaled sigma*(1e-8*v) == 3e-8*v + 1e-8*dy(v)
scaled_result = only(solve(discretize(scaled); sigma_0=2.5, nev=4, tol=1e-10, n_tries=0))
if rank == 0
    @testset "rescaling an equation preserves both finite modes" begin
        @test minimum(abs, scaled_result.eigenvalues .- 2) < 1e-7
        @test minimum(abs, scaled_result.eigenvalues .- 3) < 1e-7
    end
end

# Each equation needs one boundary row, even when both conditions involve
# both fields and their rows belong to different MPI ranks.
coupled = EVP(Domain(z=Chebyshev(16, [-1,1])), variables=[:u,:v], eigenvalue=:s)
@equation coupled s*u == dz(u)
@equation coupled s*v == -dz(v)
@bc coupled left(u+v) == 0
@bc coupled right(u-v) == 0
modes = only(solve(discretize_distributed(coupled); sigma_0=0.1, nev=4, tol=1e-10, n_tries=0))
if rank == 0
    @testset "coupled boundary spectrum on distributed rows" begin
        @test modes.converged
        for λ in (-im*π/4, im*π/4)
            @test minimum(abs, modes.eigenvalues .- λ) < 1e-7
        end
    end
end

# A condition can disappear at just one wavenumber. Reject the complete
# sweep on all ranks before any group enters a PETSc solve.
degenerate = EVP(dom, variables=[:u], eigenvalue=:s)
@equation degenerate s*u == -dz(dz(u))
@bc degenerate left(u) == 0
@bc degenerate right(dx(u)) == 0
degenerate_cache = discretize_distributed(degenerate; ngroups=ng)
@test_throws ArgumentError solve(degenerate_cache, [1.0,0.0]; sigma_0=0.1, nev=4, ngroups=ng)

# Both traces involve u, but the second equation contains the derivatives.
# Verify the physical endpoints and the intact algebraic relation v = s*u.
wave = EVP(Domain(z=Chebyshev(16,[-1,1])), variables=[:u,:v], eigenvalue=:s)
@equation wave s*u == v
@equation wave s*v == dz(dz(u))
@bc wave left(u) == 0
@bc wave right(u) == 0
wave_result = only(solve(discretize_distributed(wave); sigma_0=0.1, nev=4, tol=1e-10, n_tries=0))
if rank == 0
    @testset "distributed wave boundary residuals" begin
        @test wave_result.converged
        @test minimum(abs, wave_result.eigenvalues) > 1.5
        i = argmin(abs.(wave_result.eigenvalues .- im*π/2))
        λ = wave_result.eigenvalues[i]
        @test abs(λ-im*π/2) < 1e-7
        u = wave_result.eigenvectors[1:16,i]
        v = wave_result.eigenvectors[17:32,i]
        @test abs(sum(u)) < 1e-8
        @test abs(sum((-1).^(0:15) .* u)) < 1e-8
        @test norm(v - λ*u) < 1e-8
    end
end

# Only the first equation uses v. The other ranks, including groups with
# no assigned wavenumber, must receive the error before collective assembly.
singular = EVP(Domain(y=Fourier(5, [0,2π]), z=Chebyshev(6, [-1,1])),
               variables=[:u,:w], eigenvalue=:s)
@derive singular v dy(dy(v)) + v = u
@equation singular s*u == v
@equation singular s*w == w
@testset "singular legacy inverse fails on every rank" begin
    for groups in unique((1, ng))
        local_cache = discretize_distributed(singular; augment_derived=false, ngroups=groups)
        @test_throws SingularException solve(local_cache, [0.0]; sigma_0=0.1, nev=4,
                                             tol=1e-10, n_tries=0, ngroups=groups)
    end
end

# A failed setup must leave the same process ready for a new collective solve.
recovered = only(solve(cache, [1.0]; sigma_0=10.0, nev=4, tol=1e-10, n_tries=0, ngroups=ng))
if rank == 0
    @testset "solve after a singular setup" begin
        @test recovered.converged
        @test minimum(abs, recovered.eigenvalues .- (1.0 + π^2)) < 1e-6
    end
end
