module QuantumBilliards
using Bessels
using SpecialFunctions
using QuadGK
using LinearAlgebra, StaticArrays, CircularArrays
using Optim
using FFTW
using Logging, TimerOutputs
using Random, Distributions
using BilliardGeometry
using KrylovKit
using Printf
using ProgressMeter

#abstract types
include("abstracttypes.jl")
export AbsBasis, AbsSolver, AbsBasisSolver, AbsBIMSolver

include("utils/coordinatesystems.jl")
include("utils/macros.jl")
export @use_threads, @blas_multi, @blas_1, @blas_multi_then_1, try_MKL!
include("utils/billiardutils.jl")
export make_triangle_and_basis, adapt_basis
include("solvers/boundarypoints.jl")
export BoundaryPoints
export boundary_s, component_offsets, points_in_billiard, boundary_coords
include("solvers/boundarygeomcache.jl")
export BoundaryPanelArrays, BoundaryGeomCache, boundary_geom_cache, component_normals
export flatten_boundary_components, flatten_boundary_ds
include("solvers/taylor/recurrence_core.jl")

include("states/symmetry/symmetrysector.jl")
export SymmetrySector, symmetry_sector, symmetry_irreps, log_symmetries, symmetry_degeneracy, symmetry_partner

include("basis/planewaves/realplanewaves.jl")
include("basis/planewaves/realplanewaves_recurrence.jl")
export RealPlaneWaves
include("basis/fourierbessel/corneradapted.jl")
include("basis/fourierbessel/corneradapted_recurrence.jl")
export CornerAdaptedFourierBessel
include("basis/fourierbessel/fourierbessel.jl")
include("basis/fourierbessel/fourierbessel_recurrence.jl")
export FourierBessel
include("basis/basisshow.jl")
export resize_basis, basis_fun, dk_fun, gradient, basis_and_gradient 

include("solvers/decompositions.jl")
include("solvers/matrixconstructors.jl")
export basis_matrix, basis_and_gradient_matrices, dk_matrix

include("solvers/chebyshev/core.jl")
include("solvers/chebyshev/bessels.jl")
include("solvers/sweepmethods/decompositionmethod.jl")
include("solvers/sweepmethods/particularsolutions.jl")
include("solvers/sweepmethods/boundarygrading.jl")
include("solvers/sweepmethods/dlp.jl")
include("solvers/sweepmethods/cfie.jl")
include("solvers/sweepmethods/compositebim.jl")
include("solvers/sweepmethods/barrierbim.jl")
include("solvers/sweepmethods/sweepmethods.jl")
include("solvers/acceleratedmethods/chebyshevconfig.jl")
include("solvers/taylor/bim_kernels_recurrence.jl")
include("solvers/acceleratedmethods/verginisaraceno.jl")
include("solvers/acceleratedmethods/ebim.jl")
include("solvers/acceleratedmethods/beyn.jl")
include("solvers/acceleratedmethods/cork.jl")
include("solvers/acceleratedmethods/acceleratedmethods.jl")
include("solvers/memoryestimates.jl")
export estimate_memory, MemoryEstimate, default_memory_limit
include("solvers/computationplan.jl")
export with_params, expected_states, WindowPlan, ComputationPlan, plan_computation
include("solvers/solverlogging.jl")
export log_solver
include("solvers/chebyshev/optimalpanelization.jl")
include("solvers/chebyshev/dlp.jl")
include("solvers/chebyshev/cfie.jl")
export SweepBasisSolver, AcceleratedBasisSolver
export SweepBIMSolver, AcceleratedBIMSolver
export VerginiSaracenoSolver
export DecompositionMethodSolver
export ParticularSolutionsMethodSolver
export BoundaryGrading, SmoothPeriodicGrading, CornerGrading, GlobalCornerGrading
export DoubleLayerPotentialSolver, CombinedFieldIntegralEquationSolver, CompositeBIMSolver, BarrierBIMSolver
export ExpandedBIMSolver, BeynSolver, CORKSolver
export ChebyshevConfig
export evaluate_points, construct_matrices
export solve, solve_vect, solve_vectors, solve_left_vectors, solve_state
export solve_wavenumber, solve_spectrum
export k_sweep
export boundary_matrix_size
export weyl_window_width, plan_weyl_windows, beyn_disks_from_windows, beyn_buffer_matrices

include("spectra/spectralutils.jl")
export SpectralData, compute_spectrum, overlap_and_merge!, overlap_and_merge_ebim!
export k_range, sweep_windows, weyl_window_count
include("spectra/unfolding.jl")
export weyl_law, state_at_k, spectral_density, k_range_for_states

include("states/eigenstates.jl")
include("states/basisstates.jl")

export BasisEigenstate, BasisState
export compute_eigenstate
export BIMEigenstate
include("states/symmetry/reflections.jl")
export apply_symmetries_to_wavefunction, apply_symmetries_to_boundary_function, apply_symmetries_to_boundary_points
include("states/sampledfunctions.jl")
export Wavefunction, BoundaryFunction, HusimiFunction
include("states/wavefunctions.jl")
include("states/boundaryfunctions.jl")
include("states/boundarystates.jl")
include("states/husimifunctions.jl")

export wavefunction, compute_psi, boundary_limits #wavefunction_norm 
export get_boundary_curves_with_ignored, boundary_function, momentum_function, husimi_function, boundary_states, compute_boundary_functions

public weyl_inputs, boundary_orbits, debroglie_grid_size, outer_perimeter


end