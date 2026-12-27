cmake_minimum_required(VERSION 3.25)

project(GeneralPdeSolver VERSION 0.1.0 LANGUAGES CXX)

option(PDE_ENABLE_SANITIZERS "Active AddressSanitizer et UndefinedBehaviorSanitizer" OFF)
option(PDE_WARNINGS_AS_ERRORS "Traite les avertissements du projet comme des erreurs" ON)
option(PDE_ENABLE_LIVE_VIEWER "Compile le visualiseur temps réel optionnel SFML" ON)
option(PDE_ENABLE_OPENMP "Active le parallélisme partagé OpenMP" ON)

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

set(PDE_HAS_OPENMP 0)
if(PDE_ENABLE_OPENMP)
    if(APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
        find_path(PDE_LIBOMP_INCLUDE_DIR omp.h
            HINTS /opt/homebrew/opt/libomp/include /usr/local/opt/libomp/include
            NO_DEFAULT_PATH
        )
        find_library(PDE_LIBOMP_LIBRARY omp
            HINTS /opt/homebrew/opt/libomp/lib /usr/local/opt/libomp/lib
            NO_DEFAULT_PATH
        )
        if(PDE_LIBOMP_INCLUDE_DIR AND PDE_LIBOMP_LIBRARY)
            set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp" CACHE STRING
                "Drapeaux OpenMP AppleClang" FORCE
            )
            set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING
                "Runtime OpenMP AppleClang" FORCE
            )
            set(OpenMP_omp_LIBRARY "${PDE_LIBOMP_LIBRARY}" CACHE FILEPATH
                "Bibliothèque libomp" FORCE
            )
            set(OpenMP_CXX_INCLUDE_DIR "${PDE_LIBOMP_INCLUDE_DIR}" CACHE PATH
                "En-têtes libomp" FORCE
            )
        endif()
    endif()
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(pde_core PUBLIC OpenMP::OpenMP_CXX)
    set(PDE_HAS_OPENMP 1)
    message(STATUS "Parallélisme OpenMP activé")
endif()
target_compile_definitions(pde_core PUBLIC PDE_HAS_OPENMP=${PDE_HAS_OPENMP})

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    set(PDE_WARNING_FLAGS -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow)
    if(PDE_WARNINGS_AS_ERRORS)
        list(APPEND PDE_WARNING_FLAGS -Werror)
    endif()
    target_compile_options(pde_core PRIVATE ${PDE_WARNING_FLAGS})
endif()

if(PDE_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(pde_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(pde_core PUBLIC -fsanitize=address,undefined)
endif()

add_library(pde_app_support STATIC
    app/gmsh_naca_runner.cpp
    app/naca_optimization.cpp
    app/stationary_flow_adjoint.cpp
)
add_library(pde::app_support ALIAS pde_app_support)
target_compile_features(pde_app_support PUBLIC cxx_std_20)
target_include_directories(pde_app_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/app)
target_link_libraries(pde_app_support PUBLIC pde::core)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(pde_app_support PRIVATE ${PDE_WARNING_FLAGS})
endif()

add_library(pde_solve_support STATIC
    app/compressible_run_configuration.cpp
    app/static_fsi.cpp
)
add_library(pde::solve_support ALIAS pde_solve_support)
target_compile_features(pde_solve_support PUBLIC cxx_std_20)
target_include_directories(pde_solve_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/app)
target_link_libraries(pde_solve_support PUBLIC pde::core)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(pde_solve_support PRIVATE ${PDE_WARNING_FLAGS})
endif()

add_executable(pde_solve app/pde_solve.cpp)
target_link_libraries(pde_solve PRIVATE pde::solve_support)
set(PDE_HAS_LIVE_VIEWER 0)

if(PDE_ENABLE_LIVE_VIEWER)
    find_package(SFML 3 QUIET COMPONENTS Graphics Window System)
    if(SFML_FOUND)
        target_sources(pde_solve PRIVATE app/live_viewer.cpp)
        target_link_libraries(pde_solve PRIVATE SFML::Graphics SFML::Window SFML::System)
        set(PDE_HAS_LIVE_VIEWER 1)
        message(STATUS "Visualiseur temps réel SFML activé")
    else()
        message(WARNING
            "SFML 3 est absent : pde_solve reste disponible, mais --live sera désactivé")
    endif()
endif()
target_compile_definitions(pde_solve PRIVATE PDE_HAS_LIVE_VIEWER=${PDE_HAS_LIVE_VIEWER})
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(pde_solve PRIVATE ${PDE_WARNING_FLAGS})
endif()

add_executable(pde_fsi app/pde_fsi.cpp)
target_link_libraries(pde_fsi PRIVATE pde::solve_support)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(pde_fsi PRIVATE ${PDE_WARNING_FLAGS})
endif()

add_executable(pde_mesh_quality app/pde_mesh_quality.cpp)
target_link_libraries(pde_mesh_quality PRIVATE pde::core)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(pde_mesh_quality PRIVATE ${PDE_WARNING_FLAGS})
endif()

add_executable(pde_transfer_checkpoint app/pde_transfer_checkpoint.cpp)
target_link_libraries(pde_transfer_checkpoint PRIVATE pde::core)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(pde_transfer_checkpoint PRIVATE ${PDE_WARNING_FLAGS})
endif()

add_executable(pde_optimize_naca app/pde_optimize_naca.cpp)
target_link_libraries(pde_optimize_naca PRIVATE pde::app_support)
target_compile_definitions(pde_optimize_naca PRIVATE
    PDE_DEFAULT_NACA_GEO="${CMAKE_CURRENT_SOURCE_DIR}/meshes/naca2412_multiblock.geo"
)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(pde_optimize_naca PRIVATE ${PDE_WARNING_FLAGS})
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(Threads REQUIRED)
    add_executable(pde_tests tests/pde_tests.cpp)
    target_link_libraries(pde_tests PRIVATE pde::core)
    target_compile_definitions(pde_tests PRIVATE
        PDE_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_tests COMMAND pde_tests)

    add_executable(pde_gradient_convergence tests/gradient_convergence.cpp)
    target_link_libraries(pde_gradient_convergence PRIVATE pde::core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_gradient_convergence PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_gradient_convergence COMMAND pde_gradient_convergence)

    add_executable(pde_solution_transfer_tests tests/solution_transfer_tests.cpp)
    target_link_libraries(pde_solution_transfer_tests PRIVATE pde::core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_solution_transfer_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_solution_transfer_tests COMMAND pde_solution_transfer_tests)

    add_executable(pde_openmp_reproducibility_tests
        tests/openmp_reproducibility_tests.cpp
    )
    target_link_libraries(pde_openmp_reproducibility_tests PRIVATE pde::core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_openmp_reproducibility_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_openmp_reproducibility_tests
        COMMAND pde_openmp_reproducibility_tests
    )

    add_executable(pde_live_viewer_sampling_tests tests/live_viewer_sampling_tests.cpp)
    target_compile_features(pde_live_viewer_sampling_tests PRIVATE cxx_std_20)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_live_viewer_sampling_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_live_viewer_sampling_tests COMMAND pde_live_viewer_sampling_tests)

    add_executable(pde_vtk_writer_tests tests/vtk_writer_tests.cpp)
    target_link_libraries(pde_vtk_writer_tests PRIVATE pde::core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_vtk_writer_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_vtk_writer_tests COMMAND pde_vtk_writer_tests)

    add_executable(pde_checkpoint_tests tests/checkpoint_tests.cpp)
    target_link_libraries(pde_checkpoint_tests PRIVATE pde::core Threads::Threads)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_checkpoint_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_checkpoint_tests COMMAND pde_checkpoint_tests)

    add_executable(pde_compressible_run_configuration_tests
        tests/compressible_run_configuration_tests.cpp
    )
    target_link_libraries(pde_compressible_run_configuration_tests
        PRIVATE pde::solve_support
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_compressible_run_configuration_tests
            PRIVATE ${PDE_WARNING_FLAGS}
        )
    endif()
    add_test(NAME pde_compressible_run_configuration_tests
        COMMAND pde_compressible_run_configuration_tests
    )

    add_executable(pde_cli_contract_tests tests/cli_contract_tests.cpp)
    target_link_libraries(pde_cli_contract_tests PRIVATE pde::app_support)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_cli_contract_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_cli_contract_tests COMMAND pde_cli_contract_tests)

    add_test(NAME pde_naca_high_angle_case_contract
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/naca_high_angle_case_contract.sh
    )

    add_executable(pde_mesh_quality_tests tests/mesh_quality_tests.cpp)
    target_link_libraries(pde_mesh_quality_tests PRIVATE pde::core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_mesh_quality_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_mesh_quality_tests COMMAND pde_mesh_quality_tests)

    add_executable(pde_aerodynamic_loads_tests tests/aerodynamic_loads_tests.cpp)
    target_link_libraries(pde_aerodynamic_loads_tests PRIVATE pde::core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_aerodynamic_loads_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_aerodynamic_loads_tests COMMAND pde_aerodynamic_loads_tests)

    add_executable(pde_fluid_structure_coupling_tests
        tests/fluid_structure_coupling_tests.cpp
    )
    target_link_libraries(pde_fluid_structure_coupling_tests PRIVATE pde::core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_fluid_structure_coupling_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_fluid_structure_coupling_tests
        COMMAND pde_fluid_structure_coupling_tests
    )

    add_executable(pde_fem_linear_elasticity_tests
        tests/fem_linear_elasticity_tests.cpp
    )
    target_link_libraries(pde_fem_linear_elasticity_tests PRIVATE pde::core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_fem_linear_elasticity_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_fem_linear_elasticity_tests
        COMMAND pde_fem_linear_elasticity_tests
    )

    add_executable(pde_static_fsi_tests tests/static_fsi_tests.cpp)
    target_link_libraries(pde_static_fsi_tests PRIVATE pde::solve_support)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_static_fsi_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_static_fsi_tests COMMAND pde_static_fsi_tests)

    add_executable(pde_stationary_convergence_tests
        tests/stationary_convergence_tests.cpp
    )
    target_link_libraries(pde_stationary_convergence_tests PRIVATE pde::core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_stationary_convergence_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_stationary_convergence_tests
        COMMAND pde_stationary_convergence_tests
    )

    add_executable(pde_optimization_objective_tests tests/optimization_objective_tests.cpp)
    target_link_libraries(pde_optimization_objective_tests PRIVATE pde::core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_optimization_objective_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_optimization_objective_tests COMMAND pde_optimization_objective_tests)

    add_executable(pde_discrete_adjoint_tests tests/discrete_adjoint_tests.cpp)
    target_link_libraries(pde_discrete_adjoint_tests PRIVATE pde::core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_discrete_adjoint_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_discrete_adjoint_tests COMMAND pde_discrete_adjoint_tests)

    add_executable(pde_gmsh_naca_runner_tests tests/gmsh_naca_runner_tests.cpp)
    target_link_libraries(pde_gmsh_naca_runner_tests PRIVATE pde::app_support)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_gmsh_naca_runner_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_gmsh_naca_runner_tests COMMAND pde_gmsh_naca_runner_tests)

    add_executable(pde_naca_optimization_tests tests/naca_optimization_tests.cpp)
    target_link_libraries(pde_naca_optimization_tests PRIVATE pde::app_support)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(pde_naca_optimization_tests PRIVATE ${PDE_WARNING_FLAGS})
    endif()
    add_test(NAME pde_naca_optimization_tests COMMAND pde_naca_optimization_tests)

    find_program(PDE_GMSH_EXECUTABLE NAMES gmsh)
    if(PDE_GMSH_EXECUTABLE)
        find_program(PDE_PYTHON_EXECUTABLE NAMES python3 REQUIRED)
        add_executable(pde_gmsh_naca_integration_tests
            tests/gmsh_naca_integration_tests.cpp
        )
        target_link_libraries(pde_gmsh_naca_integration_tests PRIVATE pde::app_support)
        target_compile_definitions(pde_gmsh_naca_integration_tests PRIVATE
            PDE_TEST_GMSH_EXECUTABLE="${PDE_GMSH_EXECUTABLE}"
            PDE_TEST_NACA_GEO="${CMAKE_CURRENT_SOURCE_DIR}/meshes/naca2412_multiblock.geo"
            PDE_TEST_HIGH_ANGLE_NACA_GEO="${CMAKE_CURRENT_SOURCE_DIR}/meshes/naca2412_high_angle_multiblock.geo"
        )
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(pde_gmsh_naca_integration_tests PRIVATE ${PDE_WARNING_FLAGS})
        endif()
        add_test(NAME pde_gmsh_naca_integration_tests
            COMMAND pde_gmsh_naca_integration_tests
        )
        set_tests_properties(pde_gmsh_naca_integration_tests PROPERTIES
            LABELS "gmsh;integration"
        )

        add_test(NAME pde_gmsh_naca_structure_integration
            COMMAND ${CMAKE_COMMAND} -E env
                PDE_GMSH=${PDE_GMSH_EXECUTABLE}
                PDE_PYTHON=${PDE_PYTHON_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/verification/naca_structure/run_validation.sh
        )
        set_tests_properties(pde_gmsh_naca_structure_integration PROPERTIES
            LABELS "gmsh;integration;fem;coupling"
            TIMEOUT 120
        )

        add_test(NAME pde_fsi_static_integration
            COMMAND ${CMAKE_COMMAND} -E env
                "PDE_GMSH=${PDE_GMSH_EXECUTABLE}"
                "PDE_PYTHON=${PDE_PYTHON_EXECUTABLE}"
                "PDE_SOLVER=$<TARGET_FILE:pde_solve>"
                "PDE_FSI=$<TARGET_FILE:pde_fsi>"
                ${CMAKE_CURRENT_SOURCE_DIR}/verification/fsi_static/run_validation.sh
        )
        set_tests_properties(pde_fsi_static_integration PROPERTIES
            LABELS "integration;fsi;gmsh"
            TIMEOUT 120
        )

        add_executable(pde_naca_optimization_integration_tests
            tests/naca_optimization_integration_tests.cpp
        )
        target_link_libraries(pde_naca_optimization_integration_tests
            PRIVATE pde::app_support
        )
        target_compile_definitions(pde_naca_optimization_integration_tests PRIVATE
            PDE_TEST_GMSH_EXECUTABLE="${PDE_GMSH_EXECUTABLE}"
            PDE_TEST_NACA_GEO="${CMAKE_CURRENT_SOURCE_DIR}/meshes/naca2412_multiblock.geo"
        )
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(pde_naca_optimization_integration_tests
                PRIVATE ${PDE_WARNING_FLAGS}
            )
        endif()
        add_test(NAME pde_naca_optimization_integration_tests
            COMMAND pde_naca_optimization_integration_tests
        )
        set_tests_properties(pde_naca_optimization_integration_tests PROPERTIES
            LABELS "gmsh;integration;optimization"
            TIMEOUT 180
        )

        add_executable(pde_naca_adjoint_integration_tests tests/naca_adjoint_integration_tests.cpp)
        target_link_libraries(pde_naca_adjoint_integration_tests PRIVATE pde::app_support)
        target_compile_definitions(pde_naca_adjoint_integration_tests PRIVATE
            PDE_TEST_GMSH_EXECUTABLE="${PDE_GMSH_EXECUTABLE}"
            PDE_TEST_NACA_ADJOINT_GEO="${CMAKE_CURRENT_SOURCE_DIR}/tests/data/naca_adjoint_channel.geo"
        )
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(pde_naca_adjoint_integration_tests PRIVATE ${PDE_WARNING_FLAGS})
        endif()
        add_test(NAME pde_naca_adjoint_integration_tests COMMAND pde_naca_adjoint_integration_tests)
        set_tests_properties(pde_naca_adjoint_integration_tests PROPERTIES
            LABELS "gmsh;integration;optimization"
            TIMEOUT 180
        )
    else()
        message(STATUS
            "Gmsh absent : le test d'intégration NACA multibloc reste désactivé")
    endif()

    get_property(PDE_ALL_TESTS DIRECTORY PROPERTY TESTS)
    set_tests_properties(${PDE_ALL_TESTS} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=FALSE"
    )
endif()
