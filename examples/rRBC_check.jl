function check_rRBC(result, k_val, Ra_theory = 189.7)
    result.converged || error("No converged rotating convection mode at k=$k_val")
    physical = filter(result.eigenvalues) do λ
        isfinite(λ) && real(λ) > 0 && abs(imag(λ)) <= 1e-8 * real(λ)
    end
    isempty(physical) && error("No positive real Rayleigh number at k=$k_val")
    sort!(physical; by=real)
    Ra_numerical = real(first(physical))
    relative_error = abs(Ra_numerical - Ra_theory) / Ra_theory
    relative_error < 1e-2 ||
        error("Critical Rayleigh number disagrees at k=$k_val (got $Ra_numerical, expected $Ra_theory)")
    return (; physical, Ra_numerical, Ra_theory, relative_error)
end
