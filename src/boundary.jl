#══════════════════════════════════════════════════════════════════════════════#
#  Generalized boundary conditions with boundary bordering                    #
#══════════════════════════════════════════════════════════════════════════════#

"""
    chebyshev_T(n, x)

Evaluate Chebyshev polynomial T_n(x). At boundaries: T_n(1)=1, T_n(-1)=(-1)^n.
"""
function chebyshev_T(n::Int, x::Float64)
    if x == 1.0
        return 1.0
    elseif x == -1.0
        return (-1.0)^n
    else
        return cos(n * acos(x))
    end
end

"""
    chebyshev_T_deriv(n, p, x)

Evaluate the p-th derivative of T_n at x = ±1 (boundary points).

Uses the closed-form: T_n^(p)(1) = ∏_{j=0}^{p-1} (n² - j²) / (2j + 1)
and T_n^(p)(-1) = (-1)^(n+p) * T_n^(p)(1).
"""
function chebyshev_T_deriv(n::Int, p::Int, x::Float64)
    p == 0 && return chebyshev_T(n, x)
    n < p && return 0.0  # derivative order > polynomial degree

    # T_n^(p)(1) = ∏_{j=0}^{p-1} (n² - j²) / (2j + 1)
    val_at_1 = 1.0
    for j in 0:p-1
        val_at_1 *= (n^2 - j^2) / (2j + 1)
    end

    if x == 1.0
        return val_at_1
    elseif x == -1.0
        return (-1.0)^(n + p) * val_at_1
    else
        error("chebyshev_T_deriv only implemented at boundary points x = ±1")
    end
end

"""
    chebyshev_boundary_row(side, deriv_order, N; a=-1.0, b=1.0) -> Vector{Float64}

Construct a row vector for evaluating a Chebyshev expansion (or its derivative)
at a boundary. Used for boundary bordering in the ultraspherical method.

- `side`: `:left` (lower bound a) or `:right` (upper bound b)
- `deriv_order`: 0 for value, 1 for first derivative, etc.
- `N`: number of Chebyshev coefficients
"""
function chebyshev_boundary_row(side::Symbol, deriv_order::Int, N::Int;
                                 a::Float64=-1.0, b::Float64=1.0)
    side in (:left, :right) || throw(ArgumentError("Unknown boundary side :$side"))
    deriv_order >= 0 || throw(ArgumentError("Derivative order must be non-negative"))
    N >= 1 || throw(ArgumentError("Expected a positive resolution"))
    _interval(a, b)
    scale = 2.0 / (b - a)
    # Evaluate on reference domain [-1, 1]
    x_eval = side == :left ? -1.0 : 1.0

    row = [scale^deriv_order * chebyshev_T_deriv(n - 1, deriv_order, x_eval) for n in 1:N]
    all(isfinite, row) || throw(ArgumentError("Nonfinite Chebyshev boundary weights"))
    return row
end

function _check_boundary_location(domain::Domain, side::Symbol, coord::Symbol)
    side in (:left, :right) || throw(ArgumentError("Unknown boundary side :$side"))
    get(domain.coords, coord, nothing) isa ChebyshevBasisSpec ||
        throw(ArgumentError("Boundary coordinate :$coord must be a Chebyshev direction"))
end

function _check_derived_bc_count(dvar, order)
    length(dvar.bcs) <= order && return
    throw(ArgumentError("Too many boundary conditions on the order-$order operator for :$(dvar.name). " *
                        "Use @bc for conditions on the full augmented problem."))
end

"""
    count_bc_deriv_order(expr)

Count the derivative order in a BC expression (e.g., dz(dz(psi)) → 2).
"""
function count_bc_deriv_order(expr::ExprNode)
    if expr isa DerivNode
        return 1 + count_bc_deriv_order(expr.expr)
    elseif expr isa BinaryOpNode
        return max(count_bc_deriv_order(expr.left), count_bc_deriv_order(expr.right))
    elseif expr isa UnaryOpNode
        return count_bc_deriv_order(expr.expr)
    else
        return 0
    end
end

# Each entry is the coefficient of one endpoint derivative of one unknown,
# before transformation in the periodic direction. Store one sample for a
# uniform coefficient. No entry depends on which output rows this rank owns.
const _TraceKey = Tuple{Int,Int,KPowerKey,Bool}  # variable, derivative, powers, mass
struct _BoundaryForm
    side::Symbol
    coefficients::Dict{_TraceKey,Vector{ComplexF64}}
end

# DCT noise in a smooth profile is amplified by the endpoint derivatives of
# high modes. Remove unresolved coefficients before weighting, then allow for
# cancellation among the resolved terms. This bound scales with the profile,
# independently of the units of the other fields or the boundary equation.
function _profile_trace(column, side, order, spec)
    order == 0 && return side == :left ? last(column) : first(column)
    isfinite(first(column)) && allequal(column) && return 0.0
    c = chebyshev_coefficients(column)
    all(isfinite, c) || throw(ArgumentError("Nonfinite boundary profile"))
    tol = _field_cutoff(c, 8eps(Float64))
    x = side == :left ? -1.0 : 1.0
    value = sensitivity = 0.0
    for j in eachindex(c)
        abs(c[j]) <= tol && continue
        weight = chebyshev_T_deriv(j-1, order, x)
        value = muladd(weight, c[j], value)
        sensitivity += abs(weight)
    end
    isfinite(value) && abs(value) <= tol * sensitivity && return 0.0
    return value * (2 / (spec.upper - spec.lower))^order
end

"""
Try to evaluate a BC expression node as a scalar (complex).
Handles: ConstNode, scalar ParamNode, field ParamNode (evaluated at boundary), negation, products of scalars.
"""
function _try_bc_scalar(expr::ExprNode, side::Symbol, coord::Symbol, prob::EVP,
                        y::Int=1)::Union{ComplexF64, Nothing}
    if expr isa ConstNode
        return ComplexF64(expr.value)
    elseif expr isa ParamNode || expr isa DerivNode
        order = expr isa DerivNode ? count_chained_derivs_any(expr, coord) : 0
        field = expr isa DerivNode ? unwrap_chained_derivs_any(expr, coord) : expr
        field isa ParamNode || return nothing
        val = prob.parameters[field.name]
        val isa Number && return order == 0 ? ComplexF64(val) : zero(ComplexF64)

        spec = prob.domain.coords[coord]
        n = spec.N
        values = vec(val)
        length(values) in (n, total_grid_size(prob.domain)) ||
            error("Invalid boundary field size for :$(field.name)")
        offset = length(values) == n ? 0 : (y - 1) * n
        column = view(values, offset+1:offset+n)
        return ComplexF64(_profile_trace(column, side, order, spec))
    elseif expr isa UnaryOpNode && expr.op == :-
        inner = _try_bc_scalar(expr.expr, side, coord, prob, y)
        return isnothing(inner) ? nothing : -inner
    elseif expr isa BinaryOpNode
        l = _try_bc_scalar(expr.left, side, coord, prob, y)
        r = _try_bc_scalar(expr.right, side, coord, prob, y)
        (isnothing(l) || isnothing(r)) && return nothing
        expr.op == :* && return l * r
        expr.op == :+ && return l + r
        expr.op == :- && return l - r
    end
    return nothing
end

count_chained_derivs_any(expr::DerivNode, coord::Symbol) =
    expr.coord == coord ? count_chained_derivs(expr, coord) : 0
unwrap_chained_derivs_any(expr::DerivNode, coord::Symbol) =
    expr.coord == coord ? unwrap_chained_derivs(expr, coord) : expr

"""
    _distribute_deriv(expr, coord, order)

Differentiate a linear boundary expression using the product rule. Derivatives
of coefficient fields remain in the tree for evaluation at the boundary.
"""
function _distribute_deriv(expr::ExprNode, coord::Symbol, order::Int)
    order == 0 && return expr
    if expr isa ConstNode
        return ConstNode(0.0)
    elseif expr isa VarNode || expr isa ParamNode
        # Wrap with derivative chain
        result = expr
        for _ in 1:order
            result = DerivNode(result, coord)
        end
        return result
    elseif expr isa BinaryOpNode && expr.op in (:+, :-)
        left = _distribute_deriv(expr.left, coord, order)
        right = _distribute_deriv(expr.right, coord, order)
        return BinaryOpNode(expr.op, left, right)
    elseif expr isa BinaryOpNode && expr.op == :*
        if expr.left isa ConstNode
            return BinaryOpNode(:*, expr.left, _distribute_deriv(expr.right, coord, order))
        elseif expr.right isa ConstNode
            return BinaryOpNode(:*, _distribute_deriv(expr.left, coord, order), expr.right)
        end
        isempty(collect_var_names(expr.left)) || isempty(collect_var_names(expr.right)) ||
            error("Cannot distribute derivative through nonlinear product in BC: $expr")

        # Leibniz rule, including normal derivatives of spatially varying coefficients.
        terms = map(0:order) do k
            left = _distribute_deriv(expr.left, coord, k)
            right = _distribute_deriv(expr.right, coord, order - k)
            term = BinaryOpNode(:*, left, right)
            c = binomial(order, k)
            c == 1 ? term : BinaryOpNode(:*, ConstNode(c), term)
        end
        return reduce((a, b) -> BinaryOpNode(:+, a, b), terms)
    elseif expr isa DerivNode
        # Derivative of a different coordinate inside: d_coord^order(d_other(psi))
        # Distribute the outer derivative through, keeping the inner one intact
        inner_distributed = _distribute_deriv(expr.expr, coord, order)
        return DerivNode(inner_distributed, expr.coord)
    elseif expr isa UnaryOpNode && expr.op == :-
        inner = _distribute_deriv(expr.expr, coord, order)
        return UnaryOpNode(:-, inner)
    else
        error("Cannot distribute derivative through BC expression: $(typeof(expr))")
    end
end

# Emit endpoint values and derivatives separately so the same product rule
# drives validation, the low-level row builder and sparse assembly.
function _foreach_trace(emit, expr, side, coord, prob, y, scale)
    if expr isa VarNode
        emit(expr.name, 0, scale)
    elseif expr isa ConstNode
        # Inhomogeneous terms are rejected before building rows.
        return nothing
    elseif expr isa DerivNode
        expr.coord == coord || error("Boundary derivative must be in :$coord, got :$(expr.coord)")
        order = count_chained_derivs_any(expr, coord)
        inner = unwrap_chained_derivs_any(expr, coord)
        if inner isa VarNode
            emit(inner.name, order, scale)
        else
            arg = _distribute_deriv(inner, coord, order)
            _foreach_trace(emit, arg, side, coord, prob, y, scale)
        end
    elseif expr isa UnaryOpNode
        _foreach_trace(emit, expr.expr, side, coord, prob, y, expr.op == :- ? -scale : scale)
    elseif expr isa BinaryOpNode && expr.op in (:+, :-)
        _foreach_trace(emit, expr.left, side, coord, prob, y, scale)
        _foreach_trace(emit, expr.right, side, coord, prob, y, expr.op == :- ? -scale : scale)
    elseif expr isa BinaryOpNode && expr.op == :*
        coeff = _try_bc_scalar(expr.left, side, coord, prob, y)
        arg = expr.right
        if isnothing(coeff)
            coeff = _try_bc_scalar(expr.right, side, coord, prob, y)
            arg = expr.left
        end
        isnothing(coeff) && error("Expected a linear boundary product, got $expr")
        iszero(coeff) || _foreach_trace(emit, arg, side, coord, prob, y, scale * coeff)
    else
        error("Expected a linear boundary expression, got $expr")
    end
    return nothing
end

"""Evaluate a normal boundary expression in the Chebyshev coefficient basis."""
function _build_bc_row_1d!(row_vec::AbstractVector, expr::ExprNode,
                           side::Symbol, coord::Symbol, prob::EVP;
                           scale::ComplexF64=ComplexF64(1.0),
                           target_var::Union{Symbol,Nothing}=nothing, y::Int=1)
    spec = prob.domain.coords[coord]
    _foreach_trace(expr, side, coord, prob, y, scale) do var, order, weight
        target_var === nothing || target_var == var || return
        row = chebyshev_boundary_row(side, order, spec.N; a=spec.lower, b=spec.upper)
        row_vec .+= weight .* row
    end
    return row_vec
end

function _has_full_field(expr, prob, nz)
    if expr isa ParamNode
        value = prob.parameters[expr.name]
        n = total_grid_size(prob.domain)
        _is_operator(value, n) &&
            throw(ArgumentError("Boundary coefficients must be scalars or sampled fields"))
        return value isa AbstractArray && length(value) > nz
    elseif expr isa BinaryOpNode
        # Check both operands for invalid boundary coefficients on every rank.
        return _has_full_field(expr.left, prob, nz) | _has_full_field(expr.right, prob, nz)
    elseif expr isa DerivNode || expr isa UnaryOpNode
        return _has_full_field(expr.expr, prob, nz)
    end
    return false
end

function _boundary_form(bc, prob, n_z, n_y)
    _check_boundary_location(prob.domain, bc.side, bc.coord)
    iszero(bc.rhs) || error("Inhomogeneous boundary condition (rhs = $(bc.rhs)) is not supported for eigenvalue problems.")
    expanded = _expand_expression(bc.expr, prob, bc.coord)
    lowered = lower_derivatives(expanded, prob.domain)
    periodic = _find_fourier_dim(prob.domain)
    if !isnothing(periodic) && any_deriv_in_direction(lowered, periodic)
        throw(ArgumentError("Boundary derivatives of unknowns must be normal to the boundary or Fourier-transformed"))
    end

    # Combine terms that refer to the same trace before matching equations or
    # testing independence. A field with a zero endpoint must not consume a slot.
    samples = _has_full_field(lowered, prob, n_z) ? n_y : 1
    coefficients = Dict{_TraceKey,Vector{ComplexF64}}()
    for term in separate_additive_terms(distribute_products(lowered))
        _validate_linear_term(term, prob) || continue
        mass = _contains_eigenvalue(term, prob.eigenvalue)
        stripped = mass ? _strip_eigenvalue_from_term(term, prob.eigenvalue) : term
        powers, reduced = extract_k_powers(stripped)
        if !isempty(prob.derived_vars)
            var = only(collect_var_names(reduced))
            haskey(prob.derived_vars, var) && throw(ArgumentError(
                "An @bc condition on the eliminated variable :$var requires augment_derived=true. " *
                "Use @derive_bc for boundary data on its defining operator."))
        end
        target = find_target_variable(reduced, prob.variables)
        for y in 1:samples
            # A - sB is the signed boundary residual, so B receives -M.
            _foreach_trace(reduced, bc.side, bc.coord, prob, y, mass ? -1.0 : 1.0) do _, order, value
                order < n_z || throw(ArgumentError(
                    "Derivative of order $order cannot be resolved with $n_z Chebyshev coefficients"))
                vals = get!(coefficients, (target, order, powers, mass)) do
                    zeros(ComplexF64, samples)
                end
                vals[y] += value
            end
        end
    end
    filter!(entry -> !all(iszero, last(entry)), coefficients)
    isempty(coefficients) && throw(ArgumentError(
        "Boundary condition $(bc.side)($(bc.expr)) vanishes identically"))
    for vals in values(coefficients)
        all(isfinite, vals) || throw(ArgumentError("Nonfinite boundary coefficient in $(bc.expr)"))
        allequal(vals) && resize!(vals, 1)
    end
    return _BoundaryForm(bc.side, coefficients)
end

function _boundary_forms(prob, n_z, n_y)
    isempty(prob.bcs) && return _BoundaryForm[]
    workspace = EVP(prob)
    return [_boundary_form(bc, workspace, n_z, n_y) for bc in prob.bcs]
end

_depends_on_k(bc::_BoundaryForm) = any(key -> !isempty(key[3]), keys(bc.coefficients))

# Recognize a scalar multiple of a single normal derivative. Only exact
# identities are safe here. A projected field product or a supplied matrix
# need not act pointwise at an endpoint.
function _normal_monomial(expr, prob, coord, order=0, scale=one(ComplexF64))
    if expr isa VarNode
        index = findfirst(==(expr.name), prob.variables)
        isnothing(index) || return (; index, order, scale)
    elseif expr isa DerivNode && expr.coord == coord
        return _normal_monomial(expr.expr, prob, coord, order+1, scale)
    elseif expr isa UnaryOpNode && expr.op == :-
        return _normal_monomial(expr.expr, prob, coord, order, -scale)
    elseif expr isa BinaryOpNode && expr.op == :*
        for (factor, term) in ((expr.left,expr.right), (expr.right,expr.left))
            c = _try_scalar(factor, prob)
            isnothing(c) || return _normal_monomial(term, prob, coord, order, scale*c)
        end
    end
    return nothing
end

# Append exact diagnostic identities to the *rank check* only. Keeping
# v - s*u - dz(u) as an extra row avoids dividing by a wavenumber or
# introducing higher powers of s when a dynamic trace refers to v.
function _diagnostic_traces(forms, eq_terms, orders, targets, owner, prob, coord, nz)
    (isempty(forms) || isnothing(eq_terms) || all(>(0), orders)) && return forms
    traces = copy(forms)
    seen = Set{Tuple{Symbol,Int,Int}}()
    i = 1
    while i <= length(traces)
        form = traces[i]
        i += 1
        for (var, order, _, _) in keys(form.coefficients)
            row = owner[var]
            # A fully retained zeroth-order equation imposes an identity
            # even if it could have carried a boundary equation of its own.
            iszero(orders[row]) && row ∉ targets || continue
            key = (form.side, var, order)
            key in seen && continue
            push!(seen, key)
            relation = _diagnostic_identity(eq_terms[row], prob, coord, nz, form.side, order)
            isnothing(relation) || push!(traces, relation)
        end
    end
    return traces
end

function _diagnostic_identity(terms, prob, coord, nz, side, order)
    coefficients = Dict{_TraceKey,Vector{ComplexF64}}()
    for (mass, group) in ((false, first(terms)), (true, last(terms))), t in group
        m = _normal_monomial(t.expr, prob, coord, order)
        isnothing(m) && return nothing
        m.order < nz || continue  # higher derivatives vanish in the truncated basis
        key = (m.index, m.order, t.k_powers, mass)
        vals = get!(coefficients, key) do
            zeros(ComplexF64, 1)
        end
        vals[1] += m.scale
    end
    filter!(kv -> !iszero(only(last(kv))), coefficients)
    return _BoundaryForm(side, coefficients)
end

function _full_trace_rank(M)
    size(M,1) <= size(M,2) || return false
    # A largest entry unique to its row supplies a unit pivot after row
    # scaling. If every row has one, this submatrix is diagonal up to a
    # permutation. Avoid a copy and an SVD at each periodic sample.
    independent = true
    for i in axes(M, 1)
        scale, j = findmax(abs, view(M, i, :))
        iszero(scale) && return false
        if any(r -> r != i && !iszero(M[r,j]), axes(M, 1))
            independent = false
            break
        end
    end
    independent && return true

    # The choice of physical units for each condition and variable is arbitrary.
    # Equilibrate the tiny trace matrix before numerically testing its row rank.
    T = copy(M)
    for row in eachrow(T)
        scale = maximum(abs, row)
        iszero(scale) && return false
        row ./= scale
    end
    for col in eachcol(T)
        scale = maximum(abs, col)
        iszero(scale) || (col ./= scale)
    end
    return rank(T) == size(T,1)
end

function _independent_traces(A, B)
    _full_trace_rank(A) && return true
    iszero(B) && return false
    _full_trace_rank(B) && return true
    # A dynamic boundary may legitimately lose rank at an eigenvalue. Check
    # generic rank instead. Every m-row minor has degree at most m in s.
    # Its leading and constant terms vanish when both A and B lack full rank.
    m = size(A,1)
    return any(j -> _full_trace_rank(A - cispi(2j/m) * B), 1:m-1)
end

# Fourier convolution is an invertible change of coordinates from pointwise
# boundary equations. Check the small physical trace system at every distinct
# sample. This works identically on a rank that owns none of the boundary rows.
function _validate_boundary_rank(forms, spec, k_vals=nothing)
    isempty(forms) && return
    # Before k is known, give distinct monomials their own columns. A
    # dependency even in this larger space is an identity for every k.
    column(side, var, order, powers) = (side, var, order, isnothing(k_vals) ? powers : ())
    columns = Dict{Tuple{Symbol,Int,Int,KPowerKey},Int}()
    n_y = 1
    max_order = 0
    for bc in forms, ((var, order, powers, _), vals) in bc.coefficients
        get!(columns, column(bc.side, var, order, powers), length(columns)+1)
        n_y = max(n_y, length(vals))
        max_order = max(max_order, order)
    end

    # Endpoint jets through order p are independent for N >= 2(p+1).
    # At lower resolutions test the actual traces in the truncated basis.
    basis = if 2(max_order+1) > spec.N
        vars = unique((key[2], key[4]) for key in keys(columns))
        T = zeros(length(columns), length(vars)*spec.N)
        for ((side, var, order, powers), i) in columns
            offset = (findfirst(==((var,powers)), vars)-1) * spec.N
            T[i, offset+1:offset+spec.N] .= chebyshev_boundary_row(side, order, spec.N;
                                                                  a=spec.lower, b=spec.upper)
        end
        T
    else
        nothing
    end

    A = zeros(ComplexF64, length(forms), length(columns))
    B = similar(A)
    for y in 1:n_y
        fill!(A, 0)
        fill!(B, 0)
        for (i, bc) in enumerate(forms), ((var, order, powers, mass), vals) in bc.coefficients
            w = isnothing(k_vals) || isempty(powers) ? 1.0 : _k_coeff(powers, k_vals)
            M = mass ? B : A
            M[i, columns[column(bc.side, var, order, powers)]] += w * vals[length(vals) == 1 ? 1 : y]
        end
        all(isfinite, A) && all(isfinite, B) ||
            throw(ArgumentError("Nonfinite boundary coefficients for $k_vals"))
        valid = isnothing(basis) ? _independent_traces(A, B) : _independent_traces(A*basis, B*basis)
        if !valid
            location = n_y == 1 ? "" : " at periodic sample $y"
            isnothing(k_vals) || (location *= " for $k_vals")
            throw(ArgumentError("Zero or linearly dependent boundary conditions$location. Supply independent boundary constraints."))
        end
    end
    return nothing
end

# Each equation must still have a distinct field after substituting k.
# An edge requires enough derivatives for the rows actually replaced in
# that equation. Nothing denotes unconditional support, an empty list no
# support, otherwise at least one operator polynomial must be nonzero.
const _OrderSupport = Union{Nothing,Vector{Vector{Tuple{KPowerKey,ComplexF64}}}}
struct _WavenumberCheck
    owner::Vector{Int}
    support::Matrix{_OrderSupport}
end

function _order_support(terms, prob, coord, field, required; mass_only=false, eliminated=nothing)
    legacy = !isnothing(eliminated) && !isempty(eliminated)
    operators = Tuple{Bool,ExprNode}[]
    coefficients = Vector{Tuple{KPowerKey,ComplexF64}}[]
    function record(mass, expr, powers)
        c, op = _operator_part(expr, prob)
        for (i, (other_mass, other)) in enumerate(operators)
            other_mass == mass || continue
            ratio = _operator_ratio(op, other, prob)
            isnothing(ratio) && continue
            weight = c * ratio
            isfinite(weight) && !iszero(weight) || continue
            push!(coefficients[i], (powers, weight))
            return
        end
        push!(operators, (mass, op))
        push!(coefficients, [(powers, c)])
    end
    for (mass, group) in ((false, first(terms)), (true, last(terms))), t in group
        mass_only && !mass && continue
        var = only(collect_var_names(t.expr))
        order = isnothing(coord) ? 0 : max_deriv_order(t.expr, coord)
        if var == field && order >= required
            record(mass, t.expr, t.k_powers)
        elseif legacy && haskey(eliminated, var)
            # The factor that vanishes may be on either side of H(k).
            # Keep the auxiliary field in the operator key so distinct
            # inverses are never combined.
            inverse_order, rhs = eliminated[var]
            for r in rhs
                field in collect_var_names(r.expr) || continue
                forcing = isnothing(coord) ? 0 : max_deriv_order(r.expr, coord)
                max(0, order - inverse_order + forcing) >= required || continue
                record(mass, BinaryOpNode(:*, t.expr, r.expr),
                       _merge_k_powers(t.k_powers, r.k_powers))
            end
        end
    end
    # One unconditional term of sufficient order is enough.
    any(p -> length(p) == 1 && isempty(first(only(p))), coefficients) && return nothing
    return coefficients
end

function _record_matching!(edge, checks, owner)
    # Normally the initial assignment works throughout a sweep. Only
    # retain the alternative edges if a matched entry can disappear.
    n = length(owner)
    support = Matrix{_OrderSupport}(undef, n, n)
    for (j, i) in enumerate(owner)
        support[i,j] = edge(i, j)
    end
    all(j -> isnothing(support[owner[j],j]), 1:n) && return
    for j in 1:n, i in 1:n
        i == owner[j] || (support[i,j] = edge(i, j))
    end
    push!(checks, _WavenumberCheck(owner, support))
end

function _supported_at(support, k_vals)
    isnothing(support) && return true
    return any(support) do poly
        value = sum(c * _k_coeff(powers, k_vals) for (powers,c) in poly)
        isfinite(value) || throw(ArgumentError("Nonfinite operator coefficient for $k_vals"))
        !iszero(value)
    end
end

function _check_boundary_wavenumber(cache, k_vals)
    for check in cache.order_checks
        owner = check.owner
        all(j -> _supported_at(check.support[owner[j],j], k_vals), eachindex(owner)) && continue
        # The original matching is only one witness. Recheck all viable
        # assignments without moving any boundary rows in the cached pencil.
        incidence = map(s -> _supported_at(s, k_vals) ? 0 : -1, check.support)
        isnothing(_normal_matching(incidence, falses(size(incidence)))) &&
            throw(ArgumentError("Cannot match every field to an equation with sufficient " *
                                "differential order for the assigned boundary rows at $k_vals"))
    end
    isempty(cache.boundary_forms) && return
    domain = cache.domain
    spec = domain.coords[_find_chebyshev_dim(domain)]
    _validate_boundary_rank(cache.boundary_forms, spec, k_vals)
end

# ──────────────────────────────────────────────────────────────────────────────
#  Build BC rows for the full system
# ──────────────────────────────────────────────────────────────────────────────

# Match each field to one equation, maximizing the sum of normal derivative
# orders. This is the structural degree of the determinant in d/dz. Counting
# the largest derivative in each row separately double-counts u' in systems
# such as s*u = -u'', v = u'. Here v is algebraic and its equation must stay
# intact even when the boundary condition is written on v.
function _normal_matching(incidence, varies)
    n = size(incidence, 1)
    # Hungarian algorithm. Use a spare column as the start of an augmenting
    # path. Use lexicographic weights. Maximize total order, then the
    # number of k-independent leading terms, then declared-order matches.
    root = n + 1
    owner = zeros(Int, root)
    row_price = zeros(Int, n)
    col_price = zeros(Int, root)
    prev = zeros(Int, n)
    for row in 1:n
        owner[root] = row
        seen = falses(root)
        cost = fill(typemax(Int), n)
        col = root
        while owner[col] != 0
            seen[col] = true
            i = owner[col]
            delta, next = typemax(Int), 0
            for j in 1:n
                seen[j] && continue
                if incidence[i,j] >= 0
                    weight = root * (root * incidence[i,j] + !varies[i,j]) + (i == j)
                    c = -weight - row_price[i] - col_price[j]
                    if c < cost[j]
                        cost[j], prev[j] = c, col
                    end
                end
                if cost[j] < delta
                    delta, next = cost[j], j
                end
            end
            iszero(next) && return nothing
            for j in 1:root
                if seen[j]
                    row_price[owner[j]] += delta
                    col_price[j] -= delta
                elseif cost[j] != typemax(Int)
                    cost[j] -= delta
                end
            end
            col = next
        end
        while col != root
            owner[col] = owner[prev[col]]
            col = prev[col]
        end
    end
    return owner[1:n]
end

function _boundary_layout!(incidence, n, varies)
    # Legacy elimination leaves only primary equation blocks. Include the
    # differential order of each outer operator, inverse and forcing once.
    for aux in n+1:size(incidence,1), i in 1:n
        incidence[i,aux] < 0 && continue
        for j in 1:n
            incidence[aux,j] < 0 && continue
            order = incidence[i,aux] - incidence[aux,aux] + incidence[aux,j]
            incidence[i,j] = max(incidence[i,j], order, 0)
        end
    end
    block = view(incidence, 1:n, 1:n)
    # Even a purely algebraic problem can have a dynamic boundary. Its
    # equation may be in a different position from the traced variable.
    owner = _normal_matching(block, varies)
    isnothing(owner) && throw(ArgumentError(
        "Cannot match every field to an equation. Check for missing or repeated equations."))
    orders = zeros(Int,n)
    for (j, i) in enumerate(owner)
        orders[i] = block[i,j]
    end
    return orders, owner
end

# Follow a field through its defining equation, including algebraic links.
# A downstream equation that merely uses the field as forcing is ineligible.
function _boundary_candidates(vars, orders, incidence, owner)
    fields = BitSet(vars)
    if !isnothing(incidence)
        while true
            previous = length(fields)
            for v in eachindex(owner)
                v in fields || continue
                for j in eachindex(owner)
                    incidence[owner[v],j] >= 0 && push!(fields, j)
                end
            end
            length(fields) == previous && break
        end
    end
    choices = [owner[v] for v in fields if orders[owner[v]] > 0]
    return sort!(choices; by=j -> (j ∉ vars, j))
end

# Match conditions to the highest rows of the differential equations.
# The unknown in a trace need not be the one naming the equation block.
# In s*u = v, s*v = dz(dz(u)), both u conditions belong in block two.
function _boundary_targets(prob, forms, orders, incidence, owner, capacity)
    candidates = Vector{Int}[]
    targets = zeros(Int, length(forms))
    algebraic = zeros(Int, length(forms))
    used = zeros(Int, length(prob.variables))
    for (i, (bc, form)) in enumerate(zip(prob.bcs, forms))
        vars = sort!(unique(key[1] for key in keys(form.coefficients)))
        if bc.target !== nothing
            idx = findfirst(==(bc.target), prob.variables)
            isnothing(idx) && throw(ArgumentError("Unknown boundary equation target :$(bc.target)"))
            targets[i] = idx
            used[idx] += 1
            used[idx] <= capacity[idx] ||
                throw(ArgumentError("Too many boundary conditions targeting equation :$(bc.target)"))
            push!(candidates, [idx])
            continue
        end

        choices = _boundary_candidates(vars, orders, incidence, owner)
        if length(vars) == 1 && iszero(orders[owner[only(vars)]])
            algebraic[i] = owner[only(vars)]
        elseif isempty(choices)
            choices = owner[vars]
        end
        push!(candidates, choices)
    end

    # Reserve fixed targets first. When necessary an augmenting path moves
    # a previously matched condition to a different available equation.
    slots = [j for j in eachindex(orders) for _ in used[j]+1:min(capacity[j], max(1, orders[j]))]
    assigned = zeros(Int, length(slots))
    function place(i, seen)
        for free in (true, false), j in candidates[i], slot in eachindex(slots)
            seen[slot] && continue
            slots[slot] == j || continue
            iszero(assigned[slot]) == free || continue
            seen[slot] = true
            if free || place(assigned[slot], seen)
                assigned[slot] = i
                targets[i] = j
                return true
            end
        end
        return false
    end
    # Give differential fields priority. A purely algebraic field may
    # carry its own boundary dynamics when the related differential
    # equations already have their own independent boundary data.
    for i in sortperm(eachindex(forms); by=i -> (algebraic[i] != 0, length(candidates[i])))
        targets[i] != 0 && continue
        place(i, falses(length(slots))) && continue
        if algebraic[i] != 0 && !iszero(capacity[algebraic[i]]) &&
                count(==(algebraic[i]), targets) < capacity[algebraic[i]] &&
                !any(j -> algebraic[j] == algebraic[i] &&
                targets[j] != 0 && targets[j] != algebraic[i], eachindex(targets))
            targets[i] = algebraic[i]
            continue
        end
        throw(ArgumentError(
            "No available differential equation row for boundary $(prob.bcs[i].expr). " *
            "Check the number of conditions. A diagnostic definition must retain every row."))
    end
    return targets
end

# A Chebyshev endpoint row times a circulant Fourier multiplier. Keep the
# factors separate until writing the owned entries into their final columns.
struct _TraceBlock
    firstrow::Int                     # local row for output mode 0
    outputs::UnitRange{Int}           # owned, zero-based Fourier modes
    col_offset::Int
    width::Int
    trace::Vector{Float64}
    modes::Vector{ComplexF64}         # one entry for a uniform multiplier
end

@inline function _trace_column(emit, block::_TraceBlock, col)
    j = col - block.col_offset - 1
    0 <= j < block.width || return
    nz = length(block.trace)
    input, z = divrem(j, nz)
    value = block.trace[z + 1]
    iszero(value) && return
    if length(block.modes) == 1
        input in block.outputs && emit(block.firstrow + input*nz, block.modes[1] * value)
    else
        for output in block.outputs
            weight = block.modes[mod(output - input, length(block.modes)) + 1]
            iszero(weight) || emit(block.firstrow + output*nz, weight * value)
        end
    end
    return nothing
end

function _foreach_boundary_block(emit, prob::EVP, N_per_var::Int, N_total::Int;
                                 orders=zeros(Int, length(prob.variables)), incidence=nothing,
                                 eq_terms=nothing,
                                 owner=collect(eachindex(prob.variables)),
                                 row_range=(0, N_total), powers_seen=Set{KPowerKey}(),
                                 k_dependent_forms=_BoundaryForm[])
    domain = prob.domain
    cheb_dim = _find_chebyshev_dim(domain)
    isnothing(cheb_dim) && !isempty(prob.bcs) && error("Boundary conditions require a Chebyshev coordinate")
    counts = zeros(Int, length(prob.variables))
    isnothing(cheb_dim) && return counts
    spec = domain.coords[cheb_dim]
    N_z = spec.N
    N_y = N_per_var ÷ N_z
    forms = _boundary_forms(prob, N_z, N_y)
    # A standalone zeroth-order evolution equation can carry boundary
    # dynamics. A forced field has no independent integration constants,
    # even when its own coefficient contains the eigenvalue.
    # Raw build_bc_rows calls have no interior equations to protect.
    capacity = min.(N_z, orders)
    for (var, row) in enumerate(owner)
        iszero(orders[row]) || continue
        # Keep every row of both v = s*u + u′ and (s+1)*v = u′. In the
        # latter case a missing coefficient of v can mask an invalid mode.
        if isnothing(eq_terms) || (!isempty(last(eq_terms[row])) &&
                all(j -> j == var || incidence[row,j] < 0, axes(incidence, 2)))
            capacity[row] = N_z
        end
    end
    targets = _boundary_targets(prob, forms, orders, incidence, owner, capacity)
    traces = _diagnostic_traces(forms, eq_terms, orders, targets, owner, prob, cheb_dim, N_z)
    _validate_boundary_rank(traces, spec)
    any(_depends_on_k, traces) && append!(k_dependent_forms, traces)
    rstart, rend = row_range

    for (i, form) in enumerate(forms)
        primary = targets[i]
        count = counts[primary] += 1
        count <= N_z || throw(ArgumentError("Too many boundary conditions for :$(prob.variables[primary]) at resolution $N_z"))
        firstrow = (primary - 1) * N_per_var + N_z - count + 1
        outputs = max(0, cld(rstart+1-firstrow, N_z)):min(N_y-1, fld(rend-firstrow, N_z))
        for ((target, order, powers, mass), values) in form.coefficients
            push!(powers_seen, powers)
            isempty(outputs) && continue
            trace = chebyshev_boundary_row(form.side, order, N_z; a=spec.lower, b=spec.upper)
            modes = length(values) == 1 ? values : _normalized_fft(values)
            block = _TraceBlock(firstrow - rstart, outputs, (target - 1) * N_per_var,
                                N_per_var, trace, modes)
            emit(powers, mass, block)
        end
    end
    for (i, order) in enumerate(orders)
        if counts[i] < order
            @warn "Equation :$(prob.variables[i]) has order $order in :$cheb_dim but only $(counts[i]) BCs (need $order). Missing BCs may cause spurious eigenvalues."
        end
    end
    return counts
end

"""Materialize individual sparse boundary rows for inspection. Indices are global."""
function build_bc_rows(prob::EVP, N_per_var::Int, N_total::Int; row_range=(0, N_total), kwargs...)
    Row = SparseVector{ComplexF64,Int}
    rows = Tuple{Int,KPowerKey,Row,Row}[]
    positions = Dict{Tuple{Int,KPowerKey},Int}()
    _foreach_boundary_block(prob, N_per_var, N_total; row_range, kwargs...) do powers, mass, block
        for m in block.outputs
            row = block.firstrow + m * length(block.trace)
            get!(positions, (row, powers)) do
                push!(rows, (row + first(row_range), powers,
                             spzeros(ComplexF64, N_total), spzeros(ComplexF64, N_total)))
                length(rows)
            end
        end
        for col in block.col_offset+1:block.col_offset+block.width
            _trace_column(block, col) do row, value
                dest = rows[positions[(row, powers)]][mass ? 4 : 3]
                dest[col] += value
            end
        end
    end
    return rows, zeros(ComplexF64, length(rows))
end
