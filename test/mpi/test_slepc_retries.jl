# Run with two or four ranks. Each mode needs its own process because
# reuse_factorization changes PETSc's initialization options.
using BiGSTARS, MPI, LinearAlgebra, Test
import PetscWrap, SlepcWrap

reuse = "--reuse" in ARGS
opts = (; nev=1, ncv=5, reuse_factorization=reuse)
p = EVP(Domain(z=Chebyshev(32, [0,1])), variables=[:u], eigenvalue=:s)
@equation p s*u == -dz(dz(u))
@bc p left(u) == 0
@bc p right(u) == 0
c = discretize_distributed(p)
world = MPI.COMM_WORLD
rank = MPI.Comm_rank(world)
@testset "Collective distributed preprocessing and recovery" begin
    d = Domain(z=Chebyshev(8,[0,1]))
    two = EVP(d,variables=[:u,:v],eigenvalue=:s)
    two[:F] = Union{Missing,Float64}[1,2,3,4,5,6,7,8]
    @equation two s*u == 2*F*u
    @equation two s*v == 4*v
    @test discretize_distributed(two).N_total == 16
    two[:F][8] = missing
    @test_throws ArgumentError discretize_distributed(two)
    # The samples are representable, but doubling them in the first
    # equation would overflow the matrix entries on its owning ranks.
    two[:F] = fill(floatmax(Float64),8)
    two[:F][end] = prevfloat(floatmax(Float64))
    @test_throws ArgumentError discretize_distributed(two)
    two[:F] = ones(8)
    @test_throws ArgumentError discretize_distributed(two;ngroups=rank == 1 ? 0 : 1)
    @test_throws ArgumentError discretize_distributed(two;ngroups=rank == 1 ? 1.0 : 1)
    @test_throws ArgumentError discretize_distributed(two;augment_derived=rank == 1 ? missing : true)
    @test_throws ArgumentError discretize_distributed(two;row_range=(0,8))
    @test_throws ArgumentError discretize_distributed(two;ngroups=rank == 1 ? 2 : 1)
    @test_throws ArgumentError discretize_distributed(two;coeff_tol=rank == 1 ? 0.1 : 0.0)
    @test discretize_distributed(two).N_total == 16
    diagnostic = EVP(d,variables=[:u],eigenvalue=:s)
    @derive diagnostic v v = dz(u)
    @equation diagnostic s*u == -dz(dz(u))
    @bc diagnostic left(u) == 0
    @bc diagnostic right(u) == 0
    @bc diagnostic left(v) == 0
    @test_throws ArgumentError discretize_distributed(diagnostic)
    kdep = EVP(Domain(x=FourierTransformed(),z=Chebyshev(12,[0,1])),
               variables=[:u],eigenvalue=:s)
    @equation kdep s*u == -dz(dz(u)) + dx(dz(dz(dz(dz(u)))))
    @bc kdep left(u) == 0
    @bc kdep right(u) == 0
    @bc kdep left(dz(u)) == 0
    @bc kdep right(dz(u)) == 0
    @test_throws ArgumentError solve(discretize_distributed(kdep), [1.,0.]; sigma_0=9.5, opts...)
    cancelled = EVP(d,variables=[:u],eigenvalue=:s)
    @substitution cancelled D4(t) = dz(dz(dz(dz(t))))
    @equation cancelled s*u + D4(u) == D4(u) - dz(dz(u))
    @bc cancelled left(u) == 0
    @bc cancelled right(u) == 0
    @bc cancelled left(dz(u)) == 0
    @bc cancelled right(dz(u)) == 0
    @test_throws ArgumentError discretize_distributed(cancelled)
    missing_field = EVP(Domain(x=FourierTransformed(),y=Fourier(8,[0,2π])),
                        variables=[:u,:v],eigenvalue=:s)
    @equation missing_field s*u == u + v + dx(dx(v))
    @equation missing_field s*u == 2*u
    bad = discretize_distributed(missing_field;ngroups=2)
    @test_throws ArgumentError solve(bad, [0.,1.]; ngroups=2, sigma_0=1.5, opts...)
end

@testset "Local option errors reach every rank before PETSc initialization" begin
    @test_throws ArgumentError solve(c; sigma_0=rank == 1 ? missing : 3.4, opts...)
    @test_throws ArgumentError solve(c, [0.]; sigma_0=3.4, ngroups=rank == 1 ? 1.0 : 1, opts...)
    @test_throws ArgumentError solve(c, rank == 1 ? missing : [0.]; sigma_0=3.4, opts...)
    for invalid in ((;), (;sigma_0=3.4, unexpected=1), (;sigma_0=3.4, verbose=0),
                    (;sigma_0=3.4, which="LM"), (;sigma_0=3.4, tol=missing),
                    (;sigma_0=3.4, ϵ=-1.), (;sigma_0=3.4, ϵ=Inf))
        kw = rank == 1 ? invalid : (;sigma_0=3.4)
        @test_throws ArgumentError solve(c; kw..., opts...)
    end
    # Subsequent testsets perform collective solves in the same process.
end

@testset "Coupled equations can change matching within a sweep (reuse=$reuse)" begin
    d = Domain(x=FourierTransformed(),z=Chebyshev(24,[0,1]))
    q = EVP(d, variables=[:u,:v], eigenvalue=:s)
    @substitution q D(t) = dz(dz(t))
    @substitution q T(t) = D(t) + dx(D(t))
    @equation q s*u == -dx(D(u)) - T(v)
    @equation q s*v == -dx(D(v)) - T(u)
    @bc q left(u) == 0
    @bc q right(u) == 0
    @bc q left(v) == 0
    @bc q right(v) == 0
    for _ in 1:2
        cache = discretize_distributed(q; ngroups=2)
        ks = [1e-9, 0.0]
        results = solve(cache, ks; ngroups=2, sigma_0=9.5, n_tries=0, opts...)
        if rank == 0
            @test all(r -> r.converged, results)
            @test [first(r.eigenvalues) for r in results] ≈ π^2 .* (1 .+ 2im .* ks) atol=1e-8
        end
        reverse!(q.equations)
    end
    p = EVP(d, variables=[:u], eigenvalue=:s)
    p[:G] = 1 .+ gridpoints(d,:z)
    p[:H] = 2 .* p[:G]
    @substitution p D4(t) = dz(dz(dz(dz(t))))
    @equation p s*u == -dz(dz(u)) + 2*G*D4(u) - H*D4(u)
    @bc p left(u) == 0
    @bc p right(u) == 0
    r = only(solve(discretize_distributed(p); sigma_0=9.5, n_tries=0, opts...))
    if rank == 0
        @test r.converged && first(r.eigenvalues) ≈ π^2
    end
    @bc p left(dz(u)) == 0
    @bc p right(dz(u)) == 0
    @test_throws ArgumentError discretize_distributed(p)
end

@testset "A diagnostic flux keeps its full defining equation (reuse=$reuse)" begin
    n = 24
    d = Domain(z=Chebyshev(n, [0,1]))
    for derived in (false,true), self_mass in (false,true)
        q = EVP(d, variables=derived ? [:u] : [:u,:v], eigenvalue=:s)
        @equation q s*u == -dz(dz(u))
        if derived && self_mass
            @derive q v (s+1)*v = dz(u)
        elseif self_mass
            @equation q (s+1)*v == dz(u)
        elseif derived
            @derive q v v = s*u + dz(u)
        else
            @equation q v == s*u + dz(u)
        end
        @bc q left(u) == 0
        @bc q right(u) == 0
        cache = discretize_distributed(q)
        @bc q left(v) == 0
        @test_throws ArgumentError discretize_distributed(q)
        r = only(solve(cache; sigma_0=9.5, n_tries=0, opts...))
        if rank == 0
            @test r.converged
            if r.converged
                λ = first(r.eigenvalues)
                u, v = r.eigenvectors[1:n,1], r.eigenvectors[n+1:end,1]
                j = 0:n-1
                scale = abs(sum(cospi.(j./2) .* u))
                signs = (-1.).^j
                slope = -2sum(signs .* j.^2 .* u)
                @test λ ≈ π^2 atol=1e-8
                @test abs(slope)/scale ≈ π atol=1e-8
                flux = self_mass ? (1 + λ) .* v : v .- λ .* u
                @test abs(sum(signs .* flux) - slope) < 1e-8scale
            end
        end
    end
end

@testset "Physical flux traces and sampled potential (reuse=$reuse)" begin
    n = 24
    p = EVP(Domain(z=Chebyshev(n,[0,1])), variables=[:u], eigenvalue=:s)
    @derive p v v = dz(u)
    p[:F] = ones(n)
    @equation p s*u == -dz(dz(u)) + F*u
    @bc p left(v) == 0
    @bc p right(u) == 0
    p[:F][3] = NaN
    @test_throws ArgumentError discretize_distributed(p)
    p[:F][3] = 1
    result = only(solve(discretize_distributed(p); sigma_0=3.4, n_tries=0, opts...))
    if rank == 0
        @test result.converged
        @test first(result.eigenvalues) ≈ 1 + (π/2)^2 atol=1e-8
        # Evaluate both traces independently of the boundary builder.
        u = result.eigenvectors[1:n,1]
        v = result.eigenvectors[n+1:2n,1]
        j = 0:n-1
        signs = (-1.0).^j
        scale = abs(sum(cospi.(j./2) .* u))
        @test abs(sum(u)) < 1e-8scale
        @test abs(sum(signs .* v)) < 1e-8scale
        @test abs(-2sum(signs .* j.^2 .* u)) < 1e-8scale
    end
end

@testset "Nearest mode survives retargeting (reuse=$reuse)" begin
    result = only(solve(c; sigma_0=350., opts...))
    if rank == 0
        @test result.converged
        @test result.history.eigenvalues[2] ≈ (7π)^2 rtol=1e-6
        @test result.eigenvalues[1] ≈ (6π)^2 rtol=1e-6
        @test result.final_shift == result.history.final_shift == 350.
        A, B = assemble(discretize(p), 0.0)
        x = result.eigenvectors[:,1]
        @test norm(A*x - result.eigenvalues[1]*(B*x)) < 1e-6
    end
end

@testset "Worker group failure and recovery (reuse=$reuse)" begin
    q = EVP(Domain(x=FourierTransformed(), y=Fourier(16,[0,2π])), variables=[:u], eigenvalue=:s)
    @equation q s*u == -dx(dx(u)) - dy(dy(u))
    # The first retry would land at the eigenvalue 1. Skip the pole
    # collectively and keep the first converged batch.
    full = discretize_distributed(q)
    results = solve(full,[1.0,2.0];sigma_0=5/6,n_tries=1,opts...)
    if rank == 0
        first_mode = first(results)
        @test all(r -> r.converged, results)
        @test [first(r.eigenvalues) for r in results] ≈ [1,4]
        @test first_mode.final_shift == 5/6
        @test first_mode.history.attempts[2] == 1.0
        @test !first_mode.history.converged[2]
        @test occursin("singular", first_mode.history.errors[2])
        @test length(first_mode.history.attempts) == length(first_mode.history.errors)
        A,B = assemble(discretize(q),1.)
        x = first_mode.eigenvectors[:,1]
        @test norm(A*x-B*x) < 1e-8
    end
    # Recovering a zero mode from a nonzero shift leaves rounding error.
    # Disable early stopping so the final retry at zero is exercised.
    at_zero = only(solve(full,[0.0];sigma_0=0.125,n_tries=1,Δσ₀=1.0,ϵ=0.,opts...))
    if rank == 0
        @test at_zero.converged && abs(first(at_zero.eigenvalues)) < 1e-12
        @test at_zero.history.attempts == [0.125,0.25,0.0]
        @test occursin("singular", last(at_zero.history.errors))
    end
    cache = discretize_distributed(q; ngroups=2)
    sweep(ks, σ) = solve(cache, ks; sigma_0=σ, ngroups=2, n_tries=0, opts...)
    @test_throws ArgumentError sweep([2., missing], 0.95)
    @test_throws ArgumentError sweep([2., Inf], 0.95)
    @test_throws ArgumentError sweep([2., 1e200], 0.95)
    @test_throws ArgumentError sweep(rank == 1 ? [2., missing] : [2., 1.], 0.95)
    @test_throws ArgumentError sweep([2., 1.], rank == 1 ? NaN : 0.95)
    @test_throws ArgumentError sweep(rank == 1 ? [2.] : [2., 1.], 0.95)
    @test_throws ArgumentError sweep(rank == 1 ? [2., 3.] : [2., 1.], 0.95)
    @test_throws ArgumentError sweep([2., 1.], rank == 1 ? 0.96 : 0.95)
    @test isempty(sweep(Float64[], 0.95))
    # k=1 has an eigenvalue exactly at the shift. Only the second group
    # encounters the (expected) MUMPS zero pivot. Every rank must return
    # with the same error and remain able to run another collective solve.
    failure = try
        sweep([2., 1.], 1.)
        nothing
    catch err
        err
    end
    @test failure isa ErrorException
    @test occursin("wavenumber group 1", sprint(showerror, failure))
    recovered = sweep([2., 1.], 0.99)
    single = only(sweep([1.], 0.99))  # group 1 has no work
    if rank == 0
        @test all(r -> r.converged, recovered)
        @test [first(r.eigenvalues) for r in recovered] ≈ [4., 1.]
        @test first(single.eigenvalues) ≈ 1.
    end
end
