# Run in a separate process because maxiter and ncv are fixed at SLEPc init.
# With a short iteration budget the first target may fail, then retries
# on opposite sides of it return different nearby modes.
using BiGSTARS, MPI, LinearAlgebra, Test
import PetscWrap, SlepcWrap

reuse = "--reuse" in ARGS
@testset "Nearest retry is independent of eigenvalue units (reuse=$reuse)" begin
    offsets = 0.23:0.02:0.49
    spectrum = [1.201; 0.8005; 1 .+ offsets; 1 .- offsets]
    d = Domain(y=Fourier(length(spectrum), [0,2π]))
    for scale in (1.0, 1e-4, 1e-9, 1e-14), options in ((;), (;n_tries=1, ϵ=0.))
        p = EVP(d, variables=[:u], eigenvalue=:s)
        p[:M] = Diagonal(scale .* spectrum)
        @equation p s*u == M*u
        cache = discretize_distributed(p)
        r = only(solve(cache; sigma_0=scale, nev=1, ncv=6, maxiter=3,
                       reuse_factorization=reuse, options...))
        if MPI.Comm_rank(MPI.COMM_WORLD) == 0
            @test r.converged
            if r.converged
                if !first(r.history.converged)
                    @test any(<(scale), r.history.attempts)
                end
                λ = first(r.eigenvalues) / scale
                x = view(r.eigenvectors, :, 1)
                @test λ ≈ spectrum[2] atol=1e-9
                @test argmax(abs.(x)) == 2
                @test norm((spectrum .- λ) .* x) < 1e-8 * norm(x)
            end
        end
    end
end
