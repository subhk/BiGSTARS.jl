#══════════════════════════════════════════════════════════════════════════════#
#  EVP: Eigenvalue Problem container                                          #
#══════════════════════════════════════════════════════════════════════════════#

"""Stored substitution: a template expression tree with named arguments."""
struct Substitution
    name::Symbol
    arg_names::Vector{Symbol}
    body::ExprNode
end

"""Stored equation: LHS == RHS expression trees."""
struct Equation
    lhs::ExprNode
    rhs::ExprNode
end

"""
Stored boundary condition.

Two kinds:
- **Algebraic** (`is_dynamic == false`): `left(psi) == 0`. Only modifies A; B row is zeroed.
- **Dynamic** (`is_dynamic == true`): `left(sigma*dz(psi) + U*dx(dz(psi))) == 0`.
  A boundary residual `R(psi) + sigma*M(psi) == 0` contributes the rows
  `A = R` and `B = -M` to the generalized eigenproblem.
"""
struct BoundaryCondition
    side::Symbol          # :left or :right
    coord::Symbol         # which Chebyshev coordinate
    expr::ExprNode        # full expression (may contain EigenvalueNode)
    rhs::Number           # inhomogeneous value (0 for homogeneous)
    is_dynamic::Bool      # true if expr contains the eigenvalue symbol
    target::Union{Nothing,Symbol}  # optional equation block for boundary bordering
end
BoundaryCondition(side, coord, expr, rhs, dynamic) =
    BoundaryCondition(side, coord, expr, rhs, dynamic, nothing)

"""
Derived (auxiliary) variable: defined implicitly by `Op(v) = rhs_expr(w, zeta, ...)`.
The default discretization keeps this equation as a constraint. Legacy
elimination computes `v = Op^{-1} * rhs_expr` at each wavenumber.

BCs for the inversion can be specified to ensure uniqueness when the operator
has a null space (e.g., `dz(dz(v)) = rhs` needs 2 BCs to pin the solution).
"""
struct DerivedVariable
    name::Symbol            # :v
    operator_name::Symbol   # :Dh2  (the operator applied to v on the LHS)
    rhs::ExprNode           # dy(dz(w)) - dx(zeta)  (the RHS expression)
    bcs::Vector{BoundaryCondition}  # BCs for the inversion (can be empty)
end

"""
    EVP(domain; variables, eigenvalue)

Eigenvalue problem container. Accumulates equations, BCs, parameters,
and substitutions before discretization.

Usage:
```julia
prob = EVP(domain, variables=[:psi, :b], eigenvalue=:sigma)
prob[:U] = U_field
prob[:E] = 1e-12
```
"""
mutable struct EVP
    domain::Domain
    variables::Vector{Symbol}
    eigenvalue::Symbol
    parameters::Dict{Symbol, Any}
    equations::Vector{Equation}
    bcs::Vector{BoundaryCondition}
    substitutions::Dict{Symbol, Substitution}
    derived_vars::Dict{Symbol, DerivedVariable}

    # Private expression workspace. Generated coefficients must neither change
    # the caller's parameters nor replace the active problem.
    EVP(p::EVP, parameters::Dict{Symbol,Any}=copy(p.parameters)) =
        new(p.domain, p.variables, p.eigenvalue, parameters,
            p.equations, p.bcs, p.substitutions, p.derived_vars)

    function EVP(domain::Domain; variables::Vector{Symbol}, eigenvalue::Symbol)
        allunique(variables) ||
            throw(ArgumentError("Duplicate variable names in $variables; each variable must be unique."))
        eigenvalue in variables &&
            throw(ArgumentError("Eigenvalue symbol :$eigenvalue cannot also be a variable name."))
        prob = new(domain, variables, eigenvalue,
            Dict{Symbol, Any}(),
            Equation[],
            BoundaryCondition[],
            Dict{Symbol, Substitution}(),
            Dict{Symbol, DerivedVariable}())
        _set_active_prob!(prob)
        return prob
    end
end

# ──────────────────────────────────────────────────────────────────────────────
#  Active problem registry
# ──────────────────────────────────────────────────────────────────────────────

const _active_prob_key = gensym(:bigstars_evp)

_set_active_prob!(prob::EVP) = task_local_storage(_active_prob_key, prob)

"""Return the active problem, or error with a clear message."""
function _get_active_prob()
    prob = get(task_local_storage(), _active_prob_key, nothing)
    isnothing(prob) &&
        error("No active EVP problem in this task. Create one with EVP(...) or pass `prob` explicitly.")
    return prob::EVP
end

# A full n-by-n matrix acts on a variable's spectral coefficients.
# Other arrays are sampled physical fields, including grid-shaped matrices.
_is_operator(value, n) = value isa AbstractMatrix && size(value) == (n, n)

# Deep-copy the metadata separately. A recursive copy of a view would
# also copy every other field in its parent array on every MPI rank.
function _snapshot_problem(prob::EVP)
    snapshot = deepcopy(EVP(prob, Dict{Symbol,Any}()))
    arrays = IdDict{Any,Any}()
    for (name, value) in prob.parameters
        snapshot.parameters[name] = if value isa AbstractArray
            get!(arrays, value) do
                copy(value)
            end
        else
            value
        end
    end
    return snapshot
end

function Base.setindex!(prob::EVP, value, name::Symbol)
    if name in prob.variables
        throw(ArgumentError("Cannot set parameter '$name': it is a declared variable"))
    end
    haskey(prob.derived_vars, name) &&
        throw(ArgumentError("Cannot set parameter '$name': it is a derived variable"))
    if name == prob.eigenvalue
        throw(ArgumentError("Cannot set parameter '$name': it is the eigenvalue symbol"))
    end
    # Sampled fields are real. Spectral operators such as a Fourier
    # derivative can have essential imaginary entries.
    if value isa AbstractArray{<:Complex} && !_is_operator(value, total_grid_size(prob.domain))
        all(isfinite, value) || throw(ArgumentError("Nonfinite sampled field :$name"))
        scale = isempty(value) ? 1.0 : Float64(maximum(abs, value))
        imax  = isempty(value) ? 0.0 : Float64(maximum(abs ∘ imag, value))
        imax ≤ 1e-12 * scale ||
            throw(ArgumentError("Parameter '$name' has a nonzero imaginary part " *
                "(max |imag| = $imax); field parameters must be real-valued."))
        value = real.(value)   # store real so the discretization's Float64 paths are exact
    end
    prob.parameters[name] = value
end

Base.getindex(prob::EVP, name::Symbol) = prob.parameters[name]

"""Add an equation LHS == RHS to the problem."""
function add_equation!(prob::EVP, lhs::ExprNode, rhs::ExprNode)
    push!(prob.equations, Equation(lhs, rhs))
end

function _dynamic_boundary(prob, expr, substitutions=prob.substitutions)
    expanded = expand_substitutions(expr, substitutions; allow_unknown=true)
    return _contains_eigenvalue(expanded, prob.eigenvalue)
end

"""Add a boundary condition to the problem."""
function add_bc!(prob::EVP, side::Symbol, coord::Symbol, expr::ExprNode, rhs::Number=0.0;
                 target::Union{Nothing,Symbol}=nothing)
    _check_boundary_location(prob.domain, side, coord)
    dynamic = _dynamic_boundary(prob, expr)
    push!(prob.bcs, BoundaryCondition(side, coord, expr, rhs, dynamic, target))
end

"""Register a derived (auxiliary) variable: Op(v) = rhs_expr."""
function add_derived!(prob::EVP, name::Symbol, operator::Union{Symbol,ExprNode}, rhs::ExprNode)
    name in prob.variables &&
        throw(ArgumentError("Derived variable :$name collides with a declared variable."))
    name == prob.eigenvalue &&
        throw(ArgumentError("Derived variable :$name collides with the eigenvalue symbol."))
    haskey(prob.parameters, name) &&
        throw(ArgumentError("Derived variable :$name collides with a parameter."))
    haskey(prob.derived_vars, name) &&
        throw(ArgumentError("Derived variable :$name is already defined."))
    # Register an inline operator only after both expressions have been parsed
    # and the name has passed validation. Never replace an existing template.
    operator_name = if operator isa Symbol
        operator
    else
        key = gensym(Symbol(:_derive_, name))
        prob.substitutions[key] = Substitution(key, [name], operator)
        key
    end
    prob.derived_vars[name] = DerivedVariable(name, operator_name, rhs, BoundaryCondition[])
end

"""Add a boundary condition for a derived variable's inversion."""
function add_derived_bc!(prob::EVP, var_name::Symbol, side::Symbol, coord::Symbol,
                         deriv_order::Int, rhs::Float64=0.0)
    haskey(prob.derived_vars, var_name) ||
        error("No derived variable :$var_name. Call @derive before @derive_bc.")
    _check_boundary_location(prob.domain, side, coord)
    deriv_order >= 0 || throw(ArgumentError("Derivative order must be non-negative"))
    expr::ExprNode = VarNode(var_name)
    for _ in 1:deriv_order
        expr = DerivNode(expr, coord)
    end
    # When promoted to an ordinary equation this condition still borders
    # the defining operator, just as it does in the elimination path.
    bc = BoundaryCondition(side, coord, expr, rhs, false, var_name)
    push!(prob.derived_vars[var_name].bcs, bc)
end

"""Check if an expression tree contains the eigenvalue symbol."""
function _contains_eigenvalue(expr::ExprNode, eig::Symbol)
    expr isa EigenvalueNode && expr.name == eig && return true
    expr isa BinaryOpNode && return _contains_eigenvalue(expr.left, eig) || _contains_eigenvalue(expr.right, eig)
    expr isa UnaryOpNode && return _contains_eigenvalue(expr.expr, eig)
    expr isa DerivNode && return _contains_eigenvalue(expr.expr, eig)
    expr isa SubstitutionNode && return any(a -> _contains_eigenvalue(a, eig), expr.args)
    return false
end

_derivative_name(name) = length(string(name)) == 2 && startswith(string(name), 'd')

"""Add a substitution template to the problem."""
function add_substitution!(prob::EVP, name::Symbol, arg_names::Vector{Symbol}, body::ExprNode)
    length(arg_names) == 1 && _derivative_name(name) &&
        throw(ArgumentError("Substitution :$name is reserved for a derivative"))
    allunique(arg_names) || throw(ArgumentError("Duplicate argument in substitution :$name"))
    # Expand against a candidate dictionary first. A failed replacement
    # must leave both the previous template and every boundary flag intact.
    candidate = copy(prob.substitutions)
    replacement = Substitution(name, arg_names, body)
    candidate[name] = replacement
    if haskey(prob.substitutions, name)
        for eq in prob.equations, expr in (eq.lhs,eq.rhs)
            expand_substitutions(expr, candidate; allow_unknown=true)
        end
        for d in values(prob.derived_vars)
            op = SubstitutionNode(d.operator_name, ExprNode[VarNode(d.name)])
            expand_substitutions(op, candidate; allow_unknown=true)
            expand_substitutions(d.rhs, candidate; allow_unknown=true)
        end
    end
    flags = [_dynamic_boundary(prob, bc.expr, candidate) for bc in prob.bcs]
    prob.substitutions[name] = replacement
    for (i, bc) in enumerate(prob.bcs)
        flags[i] == bc.is_dynamic && continue
        prob.bcs[i] = BoundaryCondition(bc.side, bc.coord, bc.expr, bc.rhs, flags[i], bc.target)
    end
    return replacement
end

function Base.show(io::IO, prob::EVP)
    println(io, "EVP Problem")
    println(io, "  Domain: ", prob.domain)
    println(io, "  Variables: ", prob.variables)
    println(io, "  Eigenvalue: ", prob.eigenvalue)
    println(io, "  Parameters: ", join(keys(prob.parameters), ", "))
    println(io, "  Equations: ", length(prob.equations))
    println(io, "  BCs: ", length(prob.bcs),
            " (", count(bc -> bc.is_dynamic, prob.bcs), " dynamic)")
    println(io, "  Substitutions: ", join(keys(prob.substitutions), ", "))
    isempty(prob.derived_vars) || println(io, "  Derived: ", join(keys(prob.derived_vars), ", "))
end

"""Find the first Chebyshev coordinate in the domain, or nothing if none exists."""
function first_chebyshev_coord(prob::EVP)
    for dim in prob.domain.coord_order
        if prob.domain.coords[dim] isa ChebyshevBasisSpec
            return dim
        end
    end
    return nothing
end
