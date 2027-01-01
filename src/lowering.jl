#══════════════════════════════════════════════════════════════════════════════#
#  Derivative lowering: FourierTransformed dx → im*k, tree utilities          #
#══════════════════════════════════════════════════════════════════════════════#

"""
    lower_derivatives(expr, domain)

Replace DerivNode in FourierTransformed directions with im*k multiplication.
Resolved directions (Fourier, Chebyshev) are left as DerivNode.
"""
function lower_derivatives(expr::ExprNode, domain::Domain)
    if expr isa DerivNode
        inner = lower_derivatives(expr.expr, domain)
        coord = expr.coord
        spec = get(domain.coords, coord, nothing)
        if spec isa FourierTransformed
            # dx(f) → im * k_x * f
            k_node = WavenumberNode(Symbol(:k_, coord))
            return BinaryOpNode(:*, BinaryOpNode(:*, ConstNode(im), k_node), inner)
        else
            return DerivNode(inner, coord)
        end
    elseif expr isa BinaryOpNode
        left = lower_derivatives(expr.left, domain)
        right = lower_derivatives(expr.right, domain)
        return BinaryOpNode(expr.op, left, right)
    elseif expr isa UnaryOpNode
        inner = lower_derivatives(expr.expr, domain)
        return UnaryOpNode(expr.op, inner)
    else
        return expr
    end
end

"""Return whether an expanded expression contains an unknown. Reject nonlinear products."""
function _has_linear_variable(expr::ExprNode)::Bool
    if expr isa BinaryOpNode
        left = _has_linear_variable(expr.left)
        right = _has_linear_variable(expr.right)
        if expr.op == :* && left && right
            throw(ArgumentError("Nonlinear product of unknowns in eigenvalue problem: $expr"))
        end
        return left || right
    elseif expr isa DerivNode || expr isa UnaryOpNode
        return _has_linear_variable(expr.expr)
    end
    return expr isa VarNode
end

"""Check if tree contains a WavenumberNode."""
function contains_wavenumber(expr::ExprNode)
    expr isa WavenumberNode && return true
    expr isa BinaryOpNode && return contains_wavenumber(expr.left) || contains_wavenumber(expr.right)
    expr isa UnaryOpNode && return contains_wavenumber(expr.expr)
    expr isa DerivNode && return contains_wavenumber(expr.expr)
    return false
end

"""Check if tree contains a DerivNode in a specific direction."""
function any_deriv_in_direction(expr::ExprNode, coord::Symbol)
    expr isa DerivNode && expr.coord == coord && return true
    expr isa DerivNode && return any_deriv_in_direction(expr.expr, coord)
    expr isa BinaryOpNode && return any_deriv_in_direction(expr.left, coord) || any_deriv_in_direction(expr.right, coord)
    expr isa UnaryOpNode && return any_deriv_in_direction(expr.expr, coord)
    return false
end

"""Find the maximum derivative order in a given resolved direction."""
function max_deriv_order(expr::ExprNode, coord::Symbol)
    if expr isa DerivNode && expr.coord == coord
        return 1 + max_deriv_order(expr.expr, coord)
    elseif expr isa DerivNode
        return max_deriv_order(expr.expr, coord)
    elseif expr isa BinaryOpNode
        return max(max_deriv_order(expr.left, coord), max_deriv_order(expr.right, coord))
    elseif expr isa UnaryOpNode
        return max_deriv_order(expr.expr, coord)
    else
        return 0
    end
end

"""Count consecutive DerivNodes in the same direction."""
function count_chained_derivs(expr::DerivNode, coord::Symbol)
    if expr.expr isa DerivNode && expr.expr.coord == coord
        return 1 + count_chained_derivs(expr.expr, coord)
    end
    return 1
end

"""Unwrap consecutive DerivNodes, returning the inner expression."""
function unwrap_chained_derivs(expr::DerivNode, coord::Symbol)
    if expr.expr isa DerivNode && expr.expr.coord == coord
        return unwrap_chained_derivs(expr.expr, coord)
    end
    return expr.expr
end

"""Collect all VarNode names in an expression."""
function collect_var_names(expr::ExprNode)
    names = Set{Symbol}()
    _collect_vars!(names, expr)
    return names
end

function _collect_vars!(names::Set{Symbol}, expr::ExprNode)
    if expr isa VarNode
        push!(names, expr.name)
    elseif expr isa BinaryOpNode
        _collect_vars!(names, expr.left)
        _collect_vars!(names, expr.right)
    elseif expr isa UnaryOpNode
        _collect_vars!(names, expr.expr)
    elseif expr isa DerivNode
        _collect_vars!(names, expr.expr)
    elseif expr isa SubstitutionNode
        for a in expr.args
            _collect_vars!(names, a)
        end
    end
end


# A derivative of a known coefficient must be evaluated on its samples before
# lowering dx to ik or constructing differentiation matrices for the unknown.
function _differentiate_profile(values, domain, coord, order)
    spec = domain.coords[coord]
    all(isfinite, values) || throw(ArgumentError("Cannot differentiate a nonfinite coefficient"))
    # A transform of exactly constant data can leave roundoff in every mode.
    # Taking its derivative would turn a zero multiplier into a dense block.
    (values isa Number || spec isa FourierTransformed || allequal(values)) && return 0.0
    dims = domain.resolved_dims
    cheb = _find_chebyshev_dim(domain)
    if !isnothing(cheb) && length(values) == get_N(domain, cheb)
        coord == cheb || return 0.0  # z-only profile
        return differentiate(vec(values), domain, coord; order)
    end
    length(values) == total_grid_size(domain) ||
        throw(DimensionMismatch("Expected one coefficient sample per grid point"))
    length(dims) == 1 && return differentiate(vec(values), domain, coord; order)

    # Mixed grids always store z fastest. Periodic pairs store the last axis fastest.
    fast = isnothing(cheb) ? last(dims) : cheb
    grid = reshape(values, get_N(domain, fast), :)
    result = similar(grid, Float64)
    lines = coord == fast ? eachcol : eachrow
    for (src, dst) in zip(lines(grid), lines(result))
        dst .= allequal(src) ? 0.0 : differentiate(src, domain, coord; order)
    end
    return vec(result)
end

# Convert before arithmetic. Native integer products can wrap even when
# the final coefficient is easily representable in the working precision.
_coefficient_number(x::Real) = Float64(x)
_coefficient_number(x::Number) = ComplexF64(x)

# User samples are real, but combining them with a complex scalar can
# produce a complex multiplier. Keep these generated samples private to
# the expression workspace and preserve both components through projection.
function _sampled_coefficient!(prob, samples)
    all(isfinite, samples) || throw(ArgumentError("Nonfinite sampled coefficient"))
    allequal(samples) && return ConstNode(first(samples))
    name = gensym(:coefficient)
    prob.parameters[name] = vec(samples)
    return ParamNode(name)
end

_working_samples(v) = eltype(v) in (Float64, ComplexF64) ? v : Float64.(v)

function _profile_values(expr, prob)
    expr isa ConstNode && return _coefficient_number(expr.value)
    if expr isa ParamNode
        v = prob.parameters[expr.name]
        v isa Number && return _coefficient_number(v)
        n = total_grid_size(prob.domain)
        _is_operator(v, n) &&
            throw(ArgumentError("Cannot differentiate a precomputed operator as a field"))
        # Give full fields and z-only profiles compatible broadcast dimensions.
        v = _working_samples(v)
        cheb = _find_chebyshev_dim(prob.domain)
        return isnothing(cheb) ? vec(v) : reshape(v, get_N(prob.domain, cheb), :)
    elseif expr isa UnaryOpNode
        v = _profile_values(expr.expr, prob)
        return expr.op == :- ? -v : v
    elseif expr isa BinaryOpNode
        a = _profile_values(expr.left, prob)
        b = _profile_values(expr.right, prob)
        return expr.op == :* ? a .* b : expr.op == :+ ? a .+ b : a .- b
    end
    throw(ArgumentError("Expected a physical coefficient, got $expr"))
end

function _derivative_chain(expr, coord, order)
    for _ in 1:order
        expr = DerivNode(expr, coord)
    end
    return expr
end

function _profile_derivative_node(values, prob, coord, order, endpoint)
    if values isa AbstractArray{<:Complex}
        # Scalar factors can be complex even when all sampled fields are real.
        re = _profile_derivative_node(real.(values), prob, coord, order, endpoint)
        im_part = _profile_derivative_node(imag.(values), prob, coord, order, endpoint)
        return BinaryOpNode(:+, re, BinaryOpNode(:*, ConstNode(im), im_part))
    end
    # At a boundary, keep the original samples until the trace is evaluated.
    # This gives dz(2*F)*u the same roundoff treatment as dz(2*F*u).
    defer = endpoint && values isa AbstractArray && !allequal(values)
    samples = defer ? values : _differentiate_profile(values, prob.domain, coord, order)
    samples isa Number && return ConstNode(samples)
    name = gensym(:profile)
    prob[name] = samples
    return defer ? _derivative_chain(ParamNode(name), coord, order) : ParamNode(name)
end

function _coefficient_derivative(arg, prob, coord, order, endpoint)
    if !_contains_eigenvalue(arg, prob.eigenvalue)
        return _profile_derivative_node(_profile_values(arg, prob), prob, coord, order, endpoint)
    end
    # The eigenvalue is spatially constant. Pull it out before differentiating
    # the profile, including in expressions like dy((s + a) * U) * u.
    folded = _fold_profile_sums(arg, prob, total_grid_size(prob.domain))
    terms = separate_additive_terms(distribute_products(folded))
    derivatives = map(terms) do t
        _eigenvalue_degree(t) <= 1 ||
            throw(ArgumentError("Term $t is nonlinear in the eigenvalue $(prob.eigenvalue)"))
        mass = _contains_eigenvalue(t, prob.eigenvalue)
        profile = mass ? _strip_eigenvalue_from_term(t, prob.eigenvalue) : t
        d = _profile_derivative_node(_profile_values(profile, prob), prob, coord, order, endpoint)
        mass ? BinaryOpNode(:*, EigenvalueNode(prob.eigenvalue), d) : d
    end
    return reduce((a,b) -> BinaryOpNode(:+, a, b), derivatives)
end

function _resolve_coefficient_derivatives(expr, prob, normal=nothing)
    if expr isa DerivNode
        haskey(prob.domain.coords, expr.coord) ||
            throw(ArgumentError("Unknown derivative direction :$(expr.coord)"))
        order = count_chained_derivs(expr, expr.coord)
        inner = unwrap_chained_derivs(expr, expr.coord)
        if isempty(collect_var_names(inner))
            # Nested derivatives of known data need the whole grid.
            arg = _resolve_coefficient_derivatives(inner, prob)
            return _coefficient_derivative(arg, prob, expr.coord, order, expr.coord == normal)
        end
        arg = _resolve_coefficient_derivatives(inner, prob, normal)
        return _derivative_chain(arg, expr.coord, order)
    elseif expr isa BinaryOpNode
        return BinaryOpNode(expr.op, _resolve_coefficient_derivatives(expr.left, prob, normal),
                            _resolve_coefficient_derivatives(expr.right, prob, normal))
    elseif expr isa UnaryOpNode
        return UnaryOpNode(expr.op, _resolve_coefficient_derivatives(expr.expr, prob, normal))
    end
    return expr
end

function _expand_expression(expr, prob, normal=nothing)
    expanded = expand_substitutions(expr, prob.substitutions)
    resolved = _resolve_coefficient_derivatives(expanded, prob, normal)
    return _fold_profile_sums(resolved, prob, total_grid_size(prob.domain))
end

# Reduce sums of known pointwise coefficients before distributing products.
# Keep matrix composition, derivatives of unknowns and the spectral parameters
# symbolic. In particular, multiplying m profile sums need not create 2^m terms.
function _fold_profile_sums(expr, prob, n)
    if _sampled_field(expr, prob, n)
        # An exactly uniform profile is a scalar, including in a diagnostic
        # trace or on the inside of a derivative. Never do this for a matrix.
        values = prob.parameters[expr.name]
        allequal(values) && return ConstNode(_coefficient_number(first(values)))
    elseif expr isa BinaryOpNode
        if expr.op in (:+, :-) && _is_coefficient(expr, prob, n) &&
           !_contains_eigenvalue(expr, prob.eigenvalue)
            values = _profile_values(expr, prob)
            values isa Number || return _sampled_coefficient!(prob, values)
            isfinite(values) || throw(ArgumentError("Nonfinite coefficient sum"))
            return ConstNode(values)
        end
        a = _fold_profile_sums(expr.left, prob, n)
        b = _fold_profile_sums(expr.right, prob, n)
        a === expr.left && b === expr.right && return expr
        return BinaryOpNode(expr.op, a, b)
    elseif expr isa DerivNode
        inner = _fold_profile_sums(expr.expr, prob, n)
        return inner === expr.expr ? expr : DerivNode(inner, expr.coord)
    elseif expr isa UnaryOpNode
        inner = _fold_profile_sums(expr.expr, prob, n)
        expr.op == :+ && return inner
        return inner === expr.expr ? expr : UnaryOpNode(expr.op, inner)
    end
    return expr
end

function _has_array_parameter(expr, prob)
    expr isa ParamNode && return prob.parameters[expr.name] isa AbstractArray
    if expr isa BinaryOpNode
        return _has_array_parameter(expr.left, prob) || _has_array_parameter(expr.right, prob)
    elseif expr isa DerivNode || expr isa UnaryOpNode
        return _has_array_parameter(expr.expr, prob)
    end
    return false
end

# Pointwise factors commute with scalars, but not with derivatives or
# supplied spectral matrices. Fuse neighboring sampled fields before the
# first projection. Projecting G*u first can lose modes that F brings
# back into the retained range in F*G*u.
_sampled_field(e, prob, n) = e isa ParamNode &&
    prob.parameters[e.name] isa AbstractArray && !_is_operator(prob.parameters[e.name], n)

function _prepend_factor(factor, operand, prob, n)
    if factor isa BinaryOpNode && factor.op == :*
        inner = _prepend_factor(factor.right, operand, prob, n)
        return _prepend_factor(factor.left, inner, prob, n)
    end
    if _sampled_field(factor, prob, n)
        product = operand isa BinaryOpNode && operand.op == :*
        next = product ? operand.left : operand
        if _sampled_field(next, prob, n)
            a = _profile_values(factor, prob)
            b = _profile_values(next, prob)
            combined = _sampled_coefficient!(prob, a .* b)
            return product ? BinaryOpNode(:*, combined, operand.right) : combined
        elseif product && (next isa EigenvalueNode || !isnothing(_try_scalar(next, prob)))
            return BinaryOpNode(:*, next, _prepend_factor(factor, operand.right, prob, n))
        end
    end
    return BinaryOpNode(:*, factor, operand)
end

# A right-hand matrix composes with the input of a linear operator:
# dz(u)*M = dz(M*u), and D*u*M = D*(M*u). Both the pencil and @compute
# use the same tree. Keep matrix-free evaluation for postprocessing.
function _compose_input(expr, factor, prob, n)
    if expr isa DerivNode
        return DerivNode(_compose_input(expr.expr, factor, prob, n), expr.coord)
    elseif expr isa BinaryOpNode && expr.op == :* &&
           _is_coefficient(expr.left, prob, n; operators=true)
        return _prepend_factor(expr.left, _compose_input(expr.right, factor, prob, n), prob, n)
    end
    return _prepend_factor(factor, expr, prob, n)
end

function _normalize_products(expr, prob, n, k=nothing)
    if expr isa DerivNode
        inner = _normalize_products(expr.expr, prob, n, k)
        # Assembly has already extracted transformed derivatives as scalars.
        # At a known k they must also allow adjacent fields to fuse in @compute.
        if !isnothing(k) && prob.domain.coords[expr.coord] isa FourierTransformed
            return BinaryOpNode(:*, ConstNode(im*k), inner)
        end
        return DerivNode(inner, expr.coord)
    elseif expr isa UnaryOpNode
        inner = _normalize_products(expr.expr, prob, n, k)
        return expr.op == :- ? BinaryOpNode(:*, ConstNode(-1.0), inner) : inner
    elseif expr isa BinaryOpNode
        a = _normalize_products(expr.left, prob, n, k)
        b = _normalize_products(expr.right, prob, n, k)
        if expr.op == :*
            if _is_coefficient(a, prob, n; operators=true)
                return _prepend_factor(a, b, prob, n)
            elseif _is_coefficient(b, prob, n; operators=true)
                return _is_coefficient(b, prob, n) ? _prepend_factor(b, a, prob, n) :
                       _compose_input(a, b, prob, n)
            end
        end
        return BinaryOpNode(expr.op, a, b)
    end
    return expr
end

# Called on one distributed product at a time. Zero sources are harmless,
# but any other source would turn a homogeneous EVP into an affine system.
function _validate_linear_term(term, prob)
    if !_has_linear_variable(term)
        scalar = _try_scalar(term, prob)
        !isnothing(scalar) && iszero(scalar) && return false
        throw(ArgumentError("Nonhomogeneous term $term has no unknown in the eigenvalue problem"))
    end
    _eigenvalue_degree(term) <= 1 ||
        throw(ArgumentError("Term $term is nonlinear in the eigenvalue $(prob.eigenvalue)"))
    return true
end

_eigenvalue_degree(::ExprNode) = 0
_eigenvalue_degree(::EigenvalueNode) = 1
_eigenvalue_degree(e::Union{DerivNode,UnaryOpNode}) = _eigenvalue_degree(e.expr)
_eigenvalue_degree(e::BinaryOpNode) = _eigenvalue_degree(e.left) + _eigenvalue_degree(e.right)

# A disabled high-order operator must not change the equation basis or
# allocate extra boundary rows. Only discard factors known to be exactly
# zero at discretization, never factors that vanish at a particular k.
function _has_zero_factor(expr, prob)
    expr isa ConstNode && return iszero(expr.value)
    expr isa ParamNode && return iszero(prob.parameters[expr.name])
    if expr isa DerivNode || expr isa UnaryOpNode
        return _has_zero_factor(expr.expr, prob)
    elseif expr isa BinaryOpNode && expr.op == :*
        return _has_zero_factor(expr.left, prob) || _has_zero_factor(expr.right, prob)
    end
    return false
end

function _linear_terms(expr, prob; combine=true)
    return _expanded_linear_terms(_expand_expression(expr, prob), prob; combine)
end

function _expanded_linear_terms(expanded, prob; combine=true)
    n = total_grid_size(prob.domain)
    lowered = lower_derivatives(expanded, prob.domain)
    terms = separate_by_k_power(lowered)
    filter!(t -> _validate_linear_term(t.expr, prob), terms)
    for (i, term) in enumerate(terms)
        _has_array_parameter(term.expr, prob) || continue
        normalized = _normalize_products(term.expr, prob, n)
        terms[i] = KTerm(term.k_powers, normalized)
    end
    # Two nonzero profiles with disjoint support can multiply to zero.
    filter!(t -> !_has_zero_factor(t.expr, prob), terms)
    return combine ? _combine_terms!(terms, prob) : terms
end

# Adjacent partial derivatives commute on the tensor grid. Stop at the
# first intervening multiplier or other operator.
function _ordered_derivative(coord, inner)::DerivNode
    if inner isa DerivNode && isless(inner.coord, coord)
        return DerivNode(_ordered_derivative(coord, inner.expr), inner.coord)
    end
    return DerivNode(inner, coord)
end

# A spatially constant multiplier commutes with every linear operator.
# Collect it separately without moving matrices or fields across derivatives.
function _operator_part(e, prob)::Tuple{ComplexF64,Union{ExprNode,Nothing}}
    if e isa ConstNode || e isa ParamNode
        value = _try_scalar(e, prob)
        isnothing(value) || return value, nothing
    elseif e isa UnaryOpNode
        c, term = _operator_part(e.expr, prob)
        return (e.op == :- ? -c : c), term
    elseif e isa DerivNode
        c, term = _operator_part(e.expr, prob)
        isnothing(term) && return zero(c), nothing
        return c, _ordered_derivative(e.coord, term)
    elseif e isa BinaryOpNode && e.op == :*
        a, x = _operator_part(e.left, prob)
        b, y = _operator_part(e.right, prob)
        isnothing(x) && return a*b, y
        isnothing(y) && return a*b, x
        return a*b, (x === e.left && y === e.right ? e : BinaryOpNode(:*, x, y))
    end
    return one(ComplexF64), e
end

# Return r only when a = r*b in the same composition order. Across powers
# of k, e.g. 2G*D(u) + dx(dx(H*D(u))), H = 2G must count as the same
# operator. Test every sample exactly and never infer a ratio for matrices.
function _operator_ratio(a, b, prob)::Union{Nothing,ComplexF64}
    a == b && return 1
    if a isa ParamNode && b isa ParamNode
        f, g = prob.parameters[a.name], prob.parameters[b.name]
        f == g && return 1
        n = total_grid_size(prob.domain)
        _sampled_field(a, prob, n) && _sampled_field(b, prob, n) || return nothing
        length(f) == length(g) || return nothing
        f, g = vec(f), vec(g)
        i = findfirst(!iszero, g)
        isnothing(i) && return nothing
        ratio = _coefficient_number(f[i]) / _coefficient_number(g[i])
        isfinite(ratio) && !iszero(ratio) || return nothing
        all(j -> _coefficient_number(f[j]) == ratio * _coefficient_number(g[j]),
            eachindex(f, g)) && return ratio
    elseif a isa DerivNode && b isa DerivNode
        a.coord == b.coord && return _operator_ratio(a.expr, b.expr, prob)
    elseif a isa BinaryOpNode && b isa BinaryOpNode && a.op == b.op == :*
        left = _operator_ratio(a.left, b.left, prob)
        isnothing(left) && return nothing
        right = _operator_ratio(a.right, b.right, prob)
        isnothing(right) && return nothing
        ratio = left * right
        isfinite(ratio) && !iszero(ratio) && return ratio
    end
    return nothing
end

_same_operator(a, b, prob) = _operator_ratio(a, b, prob) == 1

# Combine sampled coefficients only at the same position in the operator.
# In particular D(F*u) + D(G*u) can share a profile, but D(F*u) and F*D(u)
# cannot. Comparing samples before projection avoids residual high-order
# terms from separately transformed profiles.
function _profile_sum(a, x, b, y, prob, n)::Union{ExprNode,Nothing}
    if x isa DerivNode && y isa DerivNode && x.coord == y.coord
        inner = _profile_sum(a, x.expr, b, y.expr, prob, n)
        return isnothing(inner) ? nothing : DerivNode(inner, x.coord)
    elseif x isa BinaryOpNode && y isa BinaryOpNode && x.op == y.op == :* &&
           _same_operator(x.left, y.left, prob)
        inner = _profile_sum(a, x.right, b, y.right, prob, n)
        return isnothing(inner) ? nothing : BinaryOpNode(:*, x.left, inner)
    end
    # Keep independent scalar terms separate. Adding a tiny scalar to
    # each large sample can lose it before opposite profiles cancel.
    x isa BinaryOpNode && x.op == :* && _sampled_field(x.left, prob, n) || return nothing
    y isa BinaryOpNode && y.op == :* && _sampled_field(y.left, prob, n) || return nothing
    _same_operator(x.right, y.right, prob) || return nothing
    f = _profile_values(x.left, prob)
    g = _profile_values(y.left, prob)
    profile = _sampled_coefficient!(prob, a .* f .+ b .* g)
    return BinaryOpNode(:*, profile, x.right)
end

# Combine the signed contributions from both sides before determining
# differential order, equation matching or boundary capacity. Use exact
# cancellation only, preserving arbitrarily small nonzero coefficients.
function _combine_terms!(terms, prob)
    length(terms) <= 1 && return terms
    scales = ComplexF64[]
    errors = zeros(ComplexF64, length(terms))
    n = total_grid_size(prob.domain)
    for t in terms
        c, op = _operator_part(t.expr, prob)
        j = 0
        while !iszero(c) && j < length(scales)
            j += 1
            terms[j].k_powers == t.k_powers || continue
            iszero(scales[j]) && iszero(errors[j]) && continue
            old = terms[j].expr
            if _same_operator(old, op, prob)
                # TwoSum on both complex components preserves the low
                # part of (large + small) when a later term cancels large.
                s = scales[j] + c
                part = s - scales[j]
                errors[j] += (scales[j] - (s - part)) + (c - part)
                scales[j] = s
                c = zero(c)
                break
            end
            sum_op = _profile_sum(scales[j] + errors[j], old, c, op, prob, n)
            isnothing(sum_op) && continue
            # Two profiles can sum to a scalar matching an earlier term.
            # Retire the consumed slot and match the new operator again.
            scales[j] = errors[j] = 0
            c, op = _operator_part(sum_op, prob)
            j = 0
        end
        iszero(c) && continue
        push!(scales, c)
        terms[length(scales)] = KTerm(t.k_powers, op)
    end
    kept = 0
    for i in eachindex(scales)
        c = scales[i] + errors[i]
        isfinite(c) || throw(ArgumentError("Nonfinite operator coefficient"))
        iszero(c) && continue
        t = terms[i]
        kept += 1
        terms[kept] = isone(c) ? t : KTerm(t.k_powers, BinaryOpNode(:*, ConstNode(c), t.expr))
    end
    return resize!(terms, kept)
end
