using Documenter
using DocumenterCitations
using Literate
using BiGSTARS

# Keep the build independent of deployment so both URL layouts can be tested
# on copies of the documentation without touching a contributor's files.
function build_docs(root=@__DIR__; prettyurls=get(ENV, "CI", "false") == "true",
                    edit_link="main", kwargs...)
    realpath(pathof(BiGSTARS)) == realpath(joinpath(@__DIR__, "..", "src", "BiGSTARS.jl")) ||
        error("Build the docs with the local BiGSTARS checkout. See CONTRIBUTING.md.")

    bib = CitationBibliography(joinpath(root, "src", "references.bib"), style=:authoryear)
    # The examples need complex PETSc and SLEPc. Render static code in both
    # Literate and Documenter, leaving execution to the MPI tests.
    for example in ("Stone1971.jl", "Eady.jl", "rRBC.jl")
        # Keep the published example self-contained even though the serial
        # validation tests share its reference check.
        preprocess = example == "rRBC.jl" ?
            s -> replace(s, "include(\"rRBC_check.jl\")" =>
                chomp(read(joinpath(root, "..", "examples", "rRBC_check.jl"), String))) :
            identity
        Literate.markdown(joinpath(root, "..", "examples", example),
                          joinpath(root, "src", "literated");
                          flavor=Literate.DocumenterFlavor(), execute=false, preprocess,
                          postprocess=s -> replace(s, r"```@example[^\n]*" => "```julia"))
    end

    format = Documenter.HTML(;
        collapselevel=2, edit_link, prettyurls,
        size_threshold=250 * 1024^2,
        size_threshold_warn=20 * 1024^2,
        canonical="https://subhk.github.io/BiGSTARS.jl/stable",
        assets=["assets/bigstars.css"],
    )
    pages = Any[
        "Home" => "index.md",
        "Installation instructions" => "installation_instructions.md",
        "Equation DSL" => "equation_dsl.md",
        "Spectral Operators" => "matrices.md",
        "Eigenvalue Solver" => "method.md",
        "Distributed (MPI)" => "mpi.md",
        "Performance & Sparsity" => "performance.md",
        "Utility functions" => "basic_functionality.md",
        "API Reference" => "modules/BiGSTARS.md",
        "Examples" => Any[
            "Eady" => "literated/Eady.md",
            "Stone (1971)" => "literated/Stone1971.md",
            "Rotating RBC" => "literated/rRBC.md",
        ],
        "Visualization" => "visualization.md",
        "Contributor's Guide" => "contributing.md",
        "References" => "references.md"
    ]
    return makedocs(;
        root, format, pages,
        authors="Subhajit Kar and contributors",
        sitename="BiGSTARS.jl",
        modules=[BiGSTARS],
        plugins=[bib],
        doctest=true, clean=true,
        checkdocs=:warn, warnonly=[:cross_references],
        kwargs...,
    )
end
