include("build.jl")
build_docs()

if get(ENV, "CI", "false") == "true"
    event_name = get(ENV, "GITHUB_EVENT_NAME", "")
    actor = get(ENV, "GITHUB_ACTOR", "")
    documenter_key = get(ENV, "DOCUMENTER_KEY", "")

    # All docs — stable, dev, versioned tags, and PR previews — deploy to this
    # repo's own gh-pages. A single write deploy key (DOCUMENTER_KEY on
    # subhk/BiGSTARS.jl) serves both this deploy and TagBot's release tags.
    if event_name == "pull_request"
        if !isempty(documenter_key) && actor != "dependabot[bot]"
            deploydocs(repo = "github.com/subhk/BiGSTARS.jl",
                       devbranch = "main",
                       forcepush = true,
                       push_preview = true,
                       versions = ["stable" => "v^", "dev" => "dev", "v#.#.#"])
        else
            @info "Skipping deploydocs: deploy credentials unavailable (fork PR or dependabot)."
        end
    else
        deploydocs(repo = "github.com/subhk/BiGSTARS.jl",
                   devbranch = "main",
                   forcepush = true,
                   versions = ["stable" => "v^", "dev" => "dev", "v#.#.#"])
    end
else
    @info "Skipping deploydocs outside CI."
end
