```@meta
EditURL = "../../../examples/Eady.jl"
```

### Baroclinic instability of a 2D front based on Eady (1949)

## Introduction
Eady (1949) [eady1949long](@cite) showed that in a uniformly sheared, stratified layer between two rigid lids on
an ``f``-plane, two counter-propagating Rossby edge waves can phase lock and convert available potential energy
into kinetic energy, producing baroclinic eddies that grow fastest at wavelengths about
four deformation radii and on timescales of a few days.

## Basic state
The basic state is given by
```math
\begin{align}
    B(y, z) &= \text{Ri}\, z - y, \\
    U(y, z) &= z - {1}/{2},
\end{align}
```
where ``\text{Ri}`` is the Richardson number, and $N^2 = \text{Ri}$ is the stratification.

## Governing equations
The non-dimensional form of the linearized version of the QG PV perturbation equation under
the $f$-plane approximation can be expressed as,
```math
\begin{align}
    \frac{\partial q^\text{qg}}{\partial t} + U \frac{\partial q^\text{qg}}{\partial x} + \frac{\partial \psi}{\partial x}
    \frac{\partial Q^\text{qg}}{\partial y} = \text{E} \, \nabla_h^2 q^\text{qg},
\,\,\,\,\,\,\  \text{for} \,\,\, 0 < z <1,
\end{align}
```
where $q^\text{qg}$ is the perturbation QG PV, and it is defined as
```math
\begin{align}
    q^\text{qg} = \nabla_h^2 \psi^\text{qg} +
    \frac{\partial}{\partial z}
    \left(\frac{1}{N^2} \frac{\partial \psi^\text{qg}}{\partial z}\right),
\end{align}
```

The variable $\psi^\text{qg}$ describes the QG perturbation streamfunction with
$u^\text{qg}=-\partial_y \psi^\text{qg}$ and $v^\text{qg}=\partial_x \psi^\text{qg}$.
The variable $Q^\text{qg}$ describes the QG PV of the basic state, which is defined as [pedlosky2013geophysical](@cite)
```math
\begin{align}
    Q^\text{qg} = -\frac{\partial U}{\partial y} + \frac{\partial}{\partial z}\left(\frac{B}{N^2} \right),
\end{align}
```
and the cross-front gradient of $Q^\text{qg}$ is defined as
```math
\begin{align}
    \frac{\partial Q^\text{qg}}{\partial y} = - \frac{\partial}{\partial z}\left(\frac{\partial_z U}{N^2} \right).
\end{align}
```

The linearized perturbation buoyancy equation at the top and the bottom boundary is
```math
\begin{align}
    \frac{\partial b^\text{qg}}{\partial t} + U \frac{\partial b^\text{qg}}{\partial x}
      + \frac{\partial \psi^\text{qg}}{\partial x}
    \frac{\partial B}{\partial y} = 0,
    \,\,\,\,\,\,\ \text{at} \, z=0 \,\ \text{and} \,\, 1,
\end{align}
```
where $b^\text{qg}=\partial_z \psi^\text{qg}$.

## Normal-mode solutions
Next, we seek normal-mode solutions for $\psi^\text{qg}$ and $q^\text{qg}$ in the form of
```math
\begin{align}
    [\psi^\text{qg}, q^\text{qg}] = \mathfrak{R}\big([\widetilde{\psi}^\text{qg},
  \widetilde{q}^\text{qg}] \big)(y, z) e^{i kx+\sigma t},
\end{align}
```
where $\widetilde{\psi}^\text{qg}$, $\widetilde{q}^\text{qg}$ are the eigenfunctions
of $\psi^\text{qg}$ and $q^\text{qg}$, respectively.
In terms of streamfunction $\psi^\text{qg}$,
```math
\begin{align}
    [\sigma + i k U - \text{E} \mathcal{D}_h^2] \mathscr{L}\widetilde{\psi}^\text{qg}
  + i k \partial_y Q^\text{qg} \widetilde{\psi}^\text{qg} &= 0, \,\,\,\,\  \text{for} \,\, 0 < z <1,
\\
    (\sigma + i k U_{-})\partial_z \widetilde{\psi}^\text{qg}_{-}
  + i k \partial_y B_{-} \widetilde{\psi}^\text{qg}_{-} &= 0, \,\,\,\,\, \text{at} \,\, z = 0,
\\
    (\sigma + i k U_{+})\partial_z \widetilde{\psi}^\text{qg}_{+}
  + i k \partial_y B_{+} \widetilde{\psi}^\text{qg}_{+} &= 0, \,\,\,\,\, \text{at} \,\, z = 1,
\end{align}
```
where $\mathscr{L}$ is a linear operator, and is defined as
$\mathscr{L} \equiv \mathcal{D}_h^2 + 1/N^2 \partial_z^2$,
where $\mathcal{D}_h^2 = (\partial_y^2 - k^2)$.
The subscripts $-,+$ denote the values of the fields at $z=0$ and $z=1$, respectively.

## Generalized eigenvalue problem
The above set of equations can be cast into a generalized eigenvalue problem
```math
\begin{align}
 AX= \lambda BX,
\end{align}
```
where $\lambda$ is the eigenvalue, and $X$ is the eigenvector.

## Implementation using the BiGSTARS equation DSL
The DSL allows us to write the equations in physical-space notation.
The `dx()` operator is automatically converted to `im*k` multiplication,
and the discretization is performed once with k-separated caching for
efficient wavenumber sweeps.

## Load required packages

````julia
using BiGSTARS
using MPI
import PetscWrap, SlepcWrap   # import: PetscWrap exports `solve`, which would shadow BiGSTARS.solve
using Printf
````

## 1. Domain
x is the along-front direction (Fourier-transformed → wavenumber k)
y is the cross-front direction (Fourier, periodic)
z is the vertical direction (Chebyshev, rigid lids at 0 and 1)

````julia
domain = Domain(
    x = FourierTransformed(),
    y = Fourier(60, [0, 1]),
    z = Chebyshev(30, [0, 1])
)
````

## 2. Problem

````julia
prob = EVP(domain, variables=[:psi], eigenvalue=:sigma)
````

## 3. Parameters and background state

````julia
Y, Z = gridpoints(domain, :y, :z)
H  = 1.0
Ri = 1.0

prob[:U]    = Z .- 0.5 * H     # along-front velocity: U(z) = z - 1/2
prob[:invRi] = inv(Ri)         # inverse Richardson number
prob[:E]    = 1e-12            # horizontal PV diffusivity
prob[:dBdy] = -ones(length(Z)) # dB/dy = -1 for Eady basic state
````

Background PV gradient (zero for the Eady problem)

````julia
prob[:dQdy] = zeros(length(Z))
````

## 4. Substitutions
QG PV operator: Lap = dx² + dy² + (1/Ri)*dz²
For Eady with constant N² = Ri: Lap(A) = dx(dx(A)) + dy(dy(A)) + (1/Ri)*dz(dz(A))

````julia
@substitution LapH(A) = dx(dx(A)) + dy(dy(A))
@substitution Lap(A) = LapH(A) + invRi * dz(dz(A))
````

## 5. Governing equation (interior QG PV)
Horizontal diffusion keeps the vertical problem second order, with one BC per lid.

````julia
@equation sigma * Lap(psi) = -U * dx(Lap(psi)) - dQdy * dx(psi) + E * LapH(Lap(psi))
````

## 6. Boundary conditions
Eady BCs: linearized buoyancy equation at z=0 and z=1
sigma * dz(psi) + U * dx(dz(psi)) + dBdy * dx(psi) = 0
These are eigenvalue-dependent (dynamic) BCs — the DSL detects sigma
and puts the sigma side into the B matrix, the rest into A.

````julia
@bc left(sigma * dz(psi)  + U * dx(dz(psi)) + dBdy * dx(psi)) = 0
@bc right(sigma * dz(psi) + U * dx(dz(psi)) + dBdy * dx(psi)) = 0
````

## 7. Discretize

````julia
cache = discretize(prob)
````

## 8. Find the growing mode that is uniform in y

````julia
function solve_eady(cache, k_values, Ri)
    # :LM selects modes near the shift. Use the long-wave growth scale
    # at small k, then a shift near the middle of the unstable band.
    results = map(k_values) do k
        target = min(0.25 * abs(k), 0.21 / sqrt(Ri))
        only(solve(cache, [k]; sigma_0=target, nev=4, which=:LM, n_tries=0))
    end

    # Finish every collective solve before inspecting the results on rank 0.
    MPI.Comm_rank(MPI.COMM_WORLD) == 0 || return Float64[]
    nz = cache.domain.coords[:z].N
    ny = cache.domain.coords[:y].N
    growth_rates = Float64[]
    println("\nComparison with Eady (1949) analytical solution:")
    for (k, r) in zip(k_values, results)
        r.converged || error("No converged Eady mode at k=$k")
        # The first Fourier column is the zero mode. Among modes on
        # this branch, select the one with the largest real part.
        uniform = filter(eachindex(r.eigenvalues)) do j
            field = reshape(view(r.eigenvectors, :, j), nz, ny)
            sum(abs2, view(field, :, 1)) >= (1 - 1e-6) * sum(abs2, field)
        end
        isempty(uniform) && error("No y-uniform Eady mode at k=$k")
        growth = maximum(real, view(r.eigenvalues, uniform))
        push!(growth_rates, growth)

        mu = abs(k) * sqrt(Ri) / 2
        theory = sqrt(max(0.0, (coth(mu) - mu) * (mu - tanh(mu)) / Ri))
        @printf "  k=%.1f: numerical=%.6f, analytical=%.6f\n" k growth theory
        isapprox(growth, theory; atol=1e-5) || error("Eady growth rate disagrees at k=$k")
    end

    if !isempty(growth_rates)
        idx = argmax(growth_rates)
        @printf "Most unstable sampled wavenumber: k = %.3f\n" k_values[idx]
        @printf "Maximum growth rate: sigma = %.6f\n" growth_rates[idx]
    end
    return growth_rates
end

k_values = [0.1, 1.0, 1.6]
growth_rates = solve_eady(cache, k_values, Ri)
````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

