using Test
using BiGSTARS: BinaryOpNode, EigenvalueNode, SubstitutionNode

@testset "DSL Macros" begin

    @testset "Reject ambiguous parameter, field and derivative names atomically" begin
        d = Domain(z=Chebyshev(8, [-1,1]))
        p = EVP(d, variables=[:u], eigenvalue=:s)
        p[:v] = 3
        @equation p s*u == v*u
        @test_throws ArgumentError @derive p v v = 2*u
        @test p[:v] == 3 && isempty(p.derived_vars) && isempty(p.substitutions)
        A, B = assemble(discretize(p), 0)
        @test A == 3B

        q = EVP(d, variables=[:u], eigenvalue=:s)
        @derive q v v = 2*u
        @test_throws ArgumentError q[:v] = 3
        @test haskey(q.derived_vars, :v) && !haskey(q.parameters, :v)
        @test_throws ArgumentError @substitution q dz(t) = 2*t
        @test !haskey(q.substitutions, :dz)
        @equation q s*u == v
        x = [1.; zeros(7)]
        @compute_setup discretize(q) [x; 2x] 0
        @compute field = v
        @test field == 2x
    end

    @testset "Division diagnostic gives an executable alternative" begin
        err = try
            macroexpand(@__MODULE__, :(@equation prob s*u == u/c))
            nothing
        catch e
            e
        end
        @test occursin("prob[:invc] = 1/c", sprint(showerror, err))
        prob = EVP(Domain(z=Chebyshev(6, [-1,1])), variables=[:u], eigenvalue=:s)
        c = 4
        prob[:invc] = 1/c
        @equation prob s*u == invc*u
        A, B = assemble(discretize(prob), 0.0)
        @test A == B/c
    end

    @testset "Implicit macros use the active problem in their own task" begin
        d = Domain(z=Chebyshev(6,[-1,1]))
        parent = EVP(d,variables=[:u],eigenvalue=:s)
        child = fetch(@async begin
            q = EVP(d,variables=[:u],eigenvalue=:s)
            @equation s*u == 2*u
            q
        end)
        @equation s*u == u
        @test BiGSTARS._get_active_prob() === parent
        @test length(parent.equations) == length(child.equations) == 1
        for (prob, scale) in ((parent,1),(child,2))
            A,B = assemble(discretize(prob),0.0)
            @test A == scale*B
        end
    end

    @testset "Atomic template registration" begin
        d = Domain(z=Chebyshev(8,[-1,1]))
        p = EVP(d,variables=[:u],eigenvalue=:s)
        @derive p v v = u
        @equation p s*u == v
        before = assemble(discretize(p),0.0)
        @substitution p _derive_v(t) = 2*t
        @test assemble(discretize(p),0.0) == before
        @test_throws ArgumentError @substitution p Bad(t,t) = t

        q = EVP(d,variables=[:u],eigenvalue=:s)
        @equation q s*u == -dz(dz(u))
        @substitution q T(t) = t
        @bc q left(T(u)) == 0
        @bc q right(u) == 0
        before = assemble(discretize(q),0.0)
        templates, bcs = copy(q.substitutions), copy(q.bcs)
        @test_throws ErrorException @substitution q T(a,b) = a+b
        @test q.substitutions == templates && q.bcs == bcs
        @test assemble(discretize(q),0.0) == before
        @substitution q T(t) = s*t
        @test q.bcs[1].is_dynamic

        r = EVP(d, variables=[:u], eigenvalue=:s)
        @substitution r M(t) = t
        @substitution r Op(t) = t
        @derive r Op_v = u
        @equation r s*u == M(v)
        pencil = assemble(discretize(r),0.0)
        @test_throws ErrorException @substitution r M(a,b) = a+b
        @test_throws ErrorException @substitution r Op(a,b) = a+b
        @test assemble(discretize(r),0.0) == pencil
    end

    @testset "Derived definitions survive rejected registrations" begin
        p = EVP(Domain(z=Chebyshev(6, [-1,1])), variables=[:u], eigenvalue=:s)
        @derive p v v = u
        @equation p s*u == v
        before = assemble(discretize(p), 0.0)
        templates = copy(p.substitutions)
        @test_throws ArgumentError @derive p v 2*v = u
        @test_throws ArgumentError @derive p u 3*u = u
        @test_throws ErrorException @derive p w w = unknown
        @test p.substitutions == templates
        @test collect(keys(p.derived_vars)) == [:v]
        @test assemble(discretize(p), 0.0) == before

        @substitution p _derive_w(A) = 5*A
        original = p.substitutions[:_derive_w]
        @derive p w w = u
        @test p.substitutions[:_derive_w] === original
        @test p.derived_vars[:w].operator_name != :_derive_w
    end

    @testset "Named operators split at the last Unicode-safe separator" begin
        p = EVP(Domain(z=Chebyshev(6, [-1,1])), variables=[:u], eigenvalue=:s)
        @substitution p Δ(A) = 2*A
        @derive p Δ_v = u
        @substitution p My_Δ(A) = 3*A
        @derive p My_Δ_ψ = u
        @test p.derived_vars[:v].operator_name == :Δ
        @test p.derived_vars[:ψ].operator_name == :My_Δ
        @equation p s*u == v + ψ
        A, B = assemble(discretize(p; augment_derived=false), 0.0)
        @test A ≈ (1/2 + 1/3)*B
    end

    @testset "@substitution" begin
        domain = Domain(
            x = FourierTransformed(),
            z = Chebyshev(N=10, lower=0.0, upper=1.0)
        )
        prob = EVP(domain, variables=[:psi], eigenvalue=:sigma)

        @substitution prob Lap(A) = dx(dx(A)) + dz(dz(A))

        @test haskey(prob.substitutions, :Lap)
        @test prob.substitutions[:Lap].arg_names == [:A]
        @test prob.substitutions[:Lap].body isa BinaryOpNode
    end

    @testset "@equation" begin
        domain = Domain(
            x = FourierTransformed(),
            z = Chebyshev(N=10, lower=0.0, upper=1.0)
        )
        prob = EVP(domain, variables=[:psi], eigenvalue=:sigma)
        prob[:U] = ones(10)
        prob[:E] = 1e-12

        @equation prob sigma * psi == U * dx(psi) - E * dz(dz(psi))

        @test length(prob.equations) == 1
        eq = prob.equations[1]
        @test eq.lhs isa BinaryOpNode
        @test eq.lhs.op == :*
        @test eq.lhs.left isa EigenvalueNode
        @test eq.rhs isa BinaryOpNode
    end

    @testset "@equation with substitution" begin
        domain = Domain(
            x = FourierTransformed(),
            z = Chebyshev(N=10, lower=0.0, upper=1.0)
        )
        prob = EVP(domain, variables=[:psi], eigenvalue=:sigma)
        prob[:U] = ones(10)

        @substitution prob Lap(A) = dx(dx(A)) + dz(dz(A))
        @equation prob sigma * Lap(psi) == U * dx(Lap(psi))

        @test length(prob.equations) == 1
        # LHS should contain SubstitutionNode for Lap (expanded at discretize-time)
        @test prob.equations[1].lhs.right isa SubstitutionNode
    end

    @testset "@bc" begin
        domain = Domain(
            x = FourierTransformed(),
            z = Chebyshev(N=10, lower=0.0, upper=1.0)
        )
        prob = EVP(domain, variables=[:psi, :b], eigenvalue=:sigma)
        prob[:Ri] = 1.0

        @bc prob left(psi) == 0
        @bc prob right(dz(psi)) == 0
        @bc prob left(b) == 0
        @bc prob right(psi) == 1.0

        @test length(prob.bcs) == 4
        @test prob.bcs[1].side == :left
        @test prob.bcs[1].rhs == 0.0
        @test prob.bcs[2].side == :right
        @test prob.bcs[4].rhs == 1.0
        # All should default to :z coordinate
        @test all(bc.coord == :z for bc in prob.bcs)
    end

    @testset "Coupled system" begin
        domain = Domain(
            x = FourierTransformed(),
            z = Chebyshev(N=10, lower=0.0, upper=1.0)
        )
        prob = EVP(domain, variables=[:psi, :b], eigenvalue=:sigma)
        prob[:U] = ones(10)
        prob[:E] = 1e-12

        @substitution prob Lap(A) = dx(dx(A)) + dz(dz(A))

        @equation prob sigma * Lap(psi) == U * dx(Lap(psi)) - E * Lap(Lap(psi)) + dz(b)
        @equation prob sigma * b == U * dx(b) - E * Lap(b)

        @test length(prob.equations) == 2
    end

end
