# Run from the repository root with julia --project=docs docs/test.jl
using Test
include("build.jl")

@testset "Documentation build with prettyurls=$pretty" for pretty in (false, true)
    mktempdir() do work
        root = joinpath(work, "docs")
        mkpath(root)
        cp(joinpath(@__DIR__, "..", "Project.toml"), joinpath(work, "Project.toml"))
        cp(joinpath(@__DIR__, "src"), joinpath(root, "src"))
        cp(joinpath(@__DIR__, "..", "examples"), joinpath(work, "examples"))
        fixtures = ("src/inputs/profile.jld2", "data/old_run.nc", "data/old.nc.backup",
                    "data/both.nc.jld2", "data/reference.jld2.md")
        for name in fixtures
            mkpath(dirname(joinpath(root, name)))
            write(joinpath(root, name), "original $name")
        end
        build_docs(root; prettyurls=pretty, edit_link=nothing, remotes=nothing)
        for name in fixtures
            @test read(joinpath(root, name), String) == "original $name"
        end

        # Limit checks to the page content, excluding the sidebar.
        build = joinpath(root, "build")
        html = read(joinpath(build, "index.html"), String)
        content = first(split(last(split(html, "bigstars-hero"; limit=2)), "Quick-Start"; limit=2))
        links = Dict(m[2] => m[1] for m in
            eachmatch(r"""<a [^>]*href="([^"#]+)"[^>]*>([^<]+)</a>""", content))
        for (label, page) in ("Start with the DSL" => "equation_dsl",
                              "Open an example" => "literated/Eady",
                              "Distributed (MPI)" => "mpi",
                              "Equation DSL" => "equation_dsl",
                              "Eigenvalue Solver" => "method",
                              "Post-processing" => "visualization",
                              "Examples" => "literated/Eady")
            target = page * (pretty ? "/" : ".html")
            @test get(links, label, nothing) == target
            @test isfile(joinpath(build, pretty ? target * "index.html" : target))
        end
        page = joinpath("src", "literated", "rRBC.md")
        @test read(joinpath(root, page)) == read(joinpath(@__DIR__, page))
    end
end
