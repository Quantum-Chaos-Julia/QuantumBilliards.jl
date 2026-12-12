# Billiards and symmetries

```@setup billiards
using QuantumBilliards, BilliardGeometry
using CairoMakie, BilliardGeometryPlotting
CairoMakie.activate!(type = "png")
```

## Creating a billiard

Billiards come from BilliardGeometry.jl. Every predefined shape is shown in the
[billiard catalogue](@extref BilliardGeometry catalogue); new shapes
are described in
[Creating new billiards](@extref BilliardGeometry manual-new-billiards).

```@example billiards
stadium = StadiumBilliard(0.5)       # half-width of the straight segment
sinai   = SinaiBilliard(1.0, 0.3)   # square half-side, disc radius
fig = Figure(size = (700, 300))
plot_domain!(Axis(fig[1, 1]; aspect = DataAspect()), stadium)
plot_domain!(Axis(fig[1, 2]; aspect = DataAspect()), sinai)
fig
```

A billiard stores only its **fundamental domain** and a registry of its
symmetries; the physical boundary is reconstructed when needed. The solvers
work on the fundamental domain when a symmetry sector is selected, and on the
full billiard otherwise.

```@example billiards
fig = Figure(size = (400, 300))
plot_domain!(Axis(fig[1, 1]; aspect = DataAspect()), stadium; fundamental_only = true)
fig
```

## Symmetries

### Finding the symmetries of a billiard

```@example billiards
get_symmetries(stadium)          # generators of the registered group
```

```@example billiards
symmetry_irreps(sinai)            # one- and two-dimensional irreps of D₄
```

[`log_symmetries`](@ref) prints the group, its irreps and the parity
conventions. For billiards with holes only the elements that map every hole
onto itself are kept
([`get_symmetry_group`](@extref BilliardGeometry.get_symmetry_group)).

### Symmetry sectors

A [`SymmetrySector`](@ref) selects an irreducible representation. One-dimensional
irreps are given by characters `±1` per generator:

```@example billiards
sector = symmetry_sector(sinai, DiagonalReflection => 1, YAxisReflection => -1)
```

Basis solvers take the parities in the basis
([`RealPlaneWaves`](@ref)`(dim; sym_x, sym_y)`, [`FourierBessel`](@ref)); BIM
solvers take `symmetry`/`sym_characters` or a sector directly
(`DoubleLayerPotentialSolver(ppw, sector)`). `symmetry = nothing` solves the
whole billiard.

### Billiards with holes

A billiard with holes has the symmetry group `G'` of the elements of its
registered group `G` that map every hole onto itself. Holes that carry their
own symmetry are built from one fundamental piece with `SymmetricHole`; copies
of a hole placed by the symmetry of the billiard are built with
`SymmetrizedHoles`. The origin-centered `SinaiBilliard` (`D₄`), `AnnularBilliard`
(mirror `y → -y`) and a single concentric `SquareWithinSquareBilliard` (`D₄`)
are built this way; a nonzero `center` gives the unreduced billiard with an
empty registry.

A composite boundary-integral solver acts on the reduced billiard through the
irreducible representations of `G'`. A symmetry that a hole breaks is rejected
with an error that names `G'` and the first offending hole; use a subgroup of
`G'` or `symmetry = nothing`.

### Two-dimensional irreps

For a dihedral group `D_d` the two-dimensional irreps `E_k` (`1 ≤ k < d/2`) are
selected with the `irrep2d` keyword. `E_k` restricts to the cyclic sectors
`s = k` and `s = d-k`, so the solve runs in the cyclic sector `s = k`, which
contains every `E_k` level once; each level is twofold degenerate in the full
problem ([`symmetry_degeneracy`](@ref)`(sector) == 2`).
`symmetry_irreps(b).irreps_2d` lists the valid `k`, and
[`symmetry_partner`](@ref)`(f, b)` gives the degenerate partner `f∘σ` of a state.

```@example billiards
sector_E = symmetry_sector(sinai; irrep2d = 1)
symmetry_degeneracy(sector_E)
```

!!! info "TODO"
    Table of the predefined billiards with their groups and the recommended
    basis / BIM kernel for each.
