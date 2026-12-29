add_library(pde_core
    src/core/parallel.cpp
    src/coupling/fluid_structure.cpp
    src/fem/csr_matrix.cpp
    src/fem/linear_elasticity.cpp
    src/io/checkpoint.cpp
    src/io/gmsh_reader.cpp
    src/io/vtk_writer.cpp
    src/mesh/mesh.cpp
    src/mesh/mesh_quality.cpp
    src/numerics/aerodynamic_loads.cpp
    src/numerics/compressible_fv.cpp
    src/numerics/compressible_solver.cpp
    src/numerics/flow_diagnostics.cpp
    src/numerics/reconstruction.cpp
    src/numerics/solution_transfer.cpp
    src/numerics/stationary_convergence.cpp
    src/numerics/subgrid_scale.cpp
    src/optimization/discrete_adjoint.cpp
    src/optimization/finite_difference_objective.cpp
    src/optimization/objective.cpp
    src/optimization/shape_optimization.cpp
    src/physics/compressible_flow.cpp
)
add_library(pde::core ALIAS pde_core)

target_compile_features(pde_core PUBLIC cxx_std_20)
target_include_directories(pde_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(PDE_ENABLE_OPENMP)
    target_link_libraries(pde_core PUBLIC OpenMP::OpenMP_CXX)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        # Copie locale du runtime de développement dans le dossier des binaires.
        add_custom_command(TARGET pde_core POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<IF:$<CONFIG:Debug>,${PDE_OMP_DEBUG},${PDE_OMP_RELEASE}>"
                "$<TARGET_FILE_DIR:pde_core>" VERBATIM)
    endif()
endif()
target_compile_definitions(pde_core PUBLIC PDE_HAS_OPENMP=$<BOOL:${PDE_ENABLE_OPENMP}>)

if(PDE_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(pde_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(pde_core PUBLIC -fsanitize=address,undefined)
endif()
