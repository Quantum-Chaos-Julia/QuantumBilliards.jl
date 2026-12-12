using Documenter, DocumenterInterLinks
using QuantumBilliards, BilliardGeometry

DocMeta.setdocmeta!(QuantumBilliards, :DocTestSetup, :(using QuantumBilliards, BilliardGeometry); recursive = true)

# Cross-links to the BilliardGeometry.jl manual, used as [`TriangleBilliard`](@extref BilliardGeometry).
# The local inventory (built by BilliardGeometry.jl/docs/make.jl) is tried first, then the deployed one.
const BG_URL = "https://quantum-chaos-julia.github.io/BilliardGeometry.jl/dev/"
links = InterLinks(
    "BilliardGeometry" => (
        BG_URL,
        joinpath(@__DIR__, "..", "..", "BilliardGeometry.jl", "docs", "build", "objects.inv"),
        BG_URL * "objects.inv",
    ),
)

makedocs(
    sitename = "QuantumBilliards.jl",
    modules = [QuantumBilliards],
    plugins = [links],
    pages = [
        "Home" => "index.md",
        "Getting started" => [
            "Installation" => "installation.md",
            "Other components" => "components.md",
            "Quickstart: triangles" => "quickstart.md",
        ],
        "Manual" => [
            "Billiards and symmetries" => "manual/billiards.md",
            "Choosing a solver" => "manual/choosing_solver.md",
            "Basis methods" => "manual/basis.md",
            "Sweep methods" => "manual/sweep.md",
            "BIM methods" => "manual/bim.md",
            "Accelerated methods" => "manual/accelerated.md",
            "States" => [
                "Wavefunctions" => "manual/wavefunctions.md",
                "Husimi functions" => "manual/husimi.md",
                "Boundary functions" => "manual/boundaryfunctions.md",
            ],
            "Computing spectra" => "manual/spectra.md",
            "Verifying results" => "manual/verification.md",
            "Performance" => "manual/performance.md",
            "Saving and loading" => "manual/data.md",
            "Conventions" => "manual/conventions.md",
        ],
        "Benchmarking" => "benchmarking.md",
        "Background" => "theory.md",
        "Developer guide" => "developer.md",
        "FAQ" => "faq.md",
        "API" => "api.md",
    ],
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
        size_threshold = 1_000_000,
        size_threshold_warn = 500_000,
    ),
    warnonly = [:missing_docs, :cross_references, :external_cross_references],
)

deploydocs(
    repo = "github.com/Quantum-Chaos-Julia/QuantumBilliards.jl.git",
    push_preview = true,
)
