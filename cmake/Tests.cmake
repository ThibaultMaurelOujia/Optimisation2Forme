include(CTest)
if(BUILD_TESTING)
    find_package(Threads REQUIRED)
    add_executable(pde_tests tests/pde_tests.cpp)
    target_link_libraries(pde_tests PRIVATE pde::core)
    target_compile_definitions(pde_tests PRIVATE
        PDE_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
    )
    add_test(NAME pde_tests COMMAND pde_tests)

    add_executable(pde_gradient_convergence tests/gradient_convergence.cpp)
    target_link_libraries(pde_gradient_convergence PRIVATE pde::core)
    add_test(NAME pde_gradient_convergence COMMAND pde_gradient_convergence)

    add_executable(pde_solution_transfer_tests tests/solution_transfer_tests.cpp)
    target_link_libraries(pde_solution_transfer_tests PRIVATE pde::core)
    add_test(NAME pde_solution_transfer_tests COMMAND pde_solution_transfer_tests)

    add_executable(pde_openmp_reproducibility_tests
        tests/openmp_reproducibility_tests.cpp
    )
    target_link_libraries(pde_openmp_reproducibility_tests PRIVATE pde::core)
    add_test(NAME pde_openmp_reproducibility_tests
        COMMAND pde_openmp_reproducibility_tests
    )

    add_executable(pde_live_viewer_sampling_tests tests/live_viewer_sampling_tests.cpp)
    target_compile_features(pde_live_viewer_sampling_tests PRIVATE cxx_std_20)
    add_test(NAME pde_live_viewer_sampling_tests COMMAND pde_live_viewer_sampling_tests)

    add_executable(pde_vtk_writer_tests tests/vtk_writer_tests.cpp)
    target_link_libraries(pde_vtk_writer_tests PRIVATE pde::core)
    add_test(NAME pde_vtk_writer_tests COMMAND pde_vtk_writer_tests)

    add_executable(pde_checkpoint_tests tests/checkpoint_tests.cpp)
    target_link_libraries(pde_checkpoint_tests PRIVATE pde::core Threads::Threads)
    add_test(NAME pde_checkpoint_tests COMMAND pde_checkpoint_tests)

    add_executable(pde_compressible_run_configuration_tests
        tests/compressible_run_configuration_tests.cpp
    )
    target_link_libraries(pde_compressible_run_configuration_tests
        PRIVATE pde::solve_support
    )
    add_test(NAME pde_compressible_run_configuration_tests
        COMMAND pde_compressible_run_configuration_tests
    )

    add_executable(pde_cli_contract_tests tests/cli_contract_tests.cpp)
    target_link_libraries(pde_cli_contract_tests PRIVATE pde::app_support)
    add_test(NAME pde_cli_contract_tests COMMAND pde_cli_contract_tests)

    if(WIN32)
        # Git Bash convertit les chemins pour les exécutables Windows.
        # Éviter le bash.exe de WSL éventuellement présent dans System32.
        find_package(Git QUIET)
        if(GIT_FOUND)
            get_filename_component(pde_git_dir "${GIT_EXECUTABLE}" DIRECTORY)
            find_program(PDE_BASH_EXECUTABLE NAMES bash.exe
                HINTS "${pde_git_dir}/../bin" "${pde_git_dir}" NO_DEFAULT_PATH)
        endif()
        if(NOT PDE_BASH_EXECUTABLE)
            message(WARNING "Git Bash absent, les trois tests shell sont indisponibles")
        endif()
    endif()
    if(UNIX OR PDE_BASH_EXECUTABLE)
        add_test(NAME pde_naca_high_angle_case_contract
            COMMAND ${PDE_BASH_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/naca_high_angle_case_contract.sh
        )
    endif()

    add_executable(pde_mesh_quality_tests tests/mesh_quality_tests.cpp)
    target_link_libraries(pde_mesh_quality_tests PRIVATE pde::core)
    add_test(NAME pde_mesh_quality_tests COMMAND pde_mesh_quality_tests)

    add_executable(pde_aerodynamic_loads_tests tests/aerodynamic_loads_tests.cpp)
    target_link_libraries(pde_aerodynamic_loads_tests PRIVATE pde::core)
    add_test(NAME pde_aerodynamic_loads_tests COMMAND pde_aerodynamic_loads_tests)

    add_executable(pde_fluid_structure_coupling_tests
        tests/fluid_structure_coupling_tests.cpp
    )
    target_link_libraries(pde_fluid_structure_coupling_tests PRIVATE pde::core)
    add_test(NAME pde_fluid_structure_coupling_tests
        COMMAND pde_fluid_structure_coupling_tests
    )

    add_executable(pde_fem_linear_elasticity_tests
        tests/fem_linear_elasticity_tests.cpp
    )
    target_link_libraries(pde_fem_linear_elasticity_tests PRIVATE pde::core)
    add_test(NAME pde_fem_linear_elasticity_tests
        COMMAND pde_fem_linear_elasticity_tests
    )

    add_executable(pde_static_fsi_tests tests/static_fsi_tests.cpp)
    target_link_libraries(pde_static_fsi_tests PRIVATE pde::solve_support)
    add_test(NAME pde_static_fsi_tests COMMAND pde_static_fsi_tests)

    add_executable(pde_stationary_convergence_tests
        tests/stationary_convergence_tests.cpp
    )
    target_link_libraries(pde_stationary_convergence_tests PRIVATE pde::core)
    add_test(NAME pde_stationary_convergence_tests
        COMMAND pde_stationary_convergence_tests
    )

    add_executable(pde_optimization_objective_tests tests/optimization_objective_tests.cpp)
    target_link_libraries(pde_optimization_objective_tests PRIVATE pde::core)
    add_test(NAME pde_optimization_objective_tests COMMAND pde_optimization_objective_tests)

    add_executable(pde_discrete_adjoint_tests tests/discrete_adjoint_tests.cpp)
    target_link_libraries(pde_discrete_adjoint_tests PRIVATE pde::core)
    add_test(NAME pde_discrete_adjoint_tests COMMAND pde_discrete_adjoint_tests)

    add_executable(pde_gmsh_naca_runner_tests tests/gmsh_naca_runner_tests.cpp)
    target_link_libraries(pde_gmsh_naca_runner_tests PRIVATE pde::app_support)
    add_test(NAME pde_gmsh_naca_runner_tests COMMAND pde_gmsh_naca_runner_tests)

    foreach(component IN ITEMS free_form_profile free_form_output)
        add_executable(pde_${component}_tests tests/${component}_tests.cpp)
        target_link_libraries(pde_${component}_tests PRIVATE pde::app_support)
        add_test(NAME pde_${component}_tests COMMAND pde_${component}_tests)
    endforeach()

    add_executable(pde_naca_optimization_tests tests/naca_optimization_tests.cpp)
    target_link_libraries(pde_naca_optimization_tests PRIVATE pde::app_support)
    add_test(NAME pde_naca_optimization_tests COMMAND pde_naca_optimization_tests)

    if(PDE_GMSH_EXECUTABLE)
        add_executable(pde_gmsh_naca_integration_tests
            tests/gmsh_naca_integration_tests.cpp
        )
        target_link_libraries(pde_gmsh_naca_integration_tests PRIVATE pde::app_support)
        target_compile_definitions(pde_gmsh_naca_integration_tests PRIVATE
            PDE_TEST_GMSH_EXECUTABLE="${PDE_GMSH_EXECUTABLE}"
            PDE_TEST_NACA_GEO="${CMAKE_CURRENT_SOURCE_DIR}/meshes/naca2412_multiblock.geo"
            PDE_TEST_HIGH_ANGLE_NACA_GEO="${CMAKE_CURRENT_SOURCE_DIR}/meshes/naca2412_high_angle_multiblock.geo"
        )
        add_test(NAME pde_gmsh_naca_integration_tests
            COMMAND pde_gmsh_naca_integration_tests
        )
        set_tests_properties(pde_gmsh_naca_integration_tests PROPERTIES
            LABELS "gmsh;integration"
        )

        if(UNIX OR PDE_BASH_EXECUTABLE)
            if(WIN32)
                find_package(Python3 REQUIRED COMPONENTS Interpreter)
                set(PDE_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}")
            else()
                find_program(PDE_PYTHON_EXECUTABLE NAMES python3 REQUIRED)
            endif()
            add_test(NAME pde_gmsh_naca_structure_integration
                COMMAND ${CMAKE_COMMAND} -E env
                    PDE_GMSH=${PDE_GMSH_EXECUTABLE}
                    PDE_PYTHON=${PDE_PYTHON_EXECUTABLE}
                    PYTHONUTF8=1
                    ${PDE_BASH_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/verification/naca_structure/run_validation.sh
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
                    PYTHONUTF8=1
                    ${PDE_BASH_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/verification/fsi_static/run_validation.sh
            )
            set_tests_properties(pde_fsi_static_integration PROPERTIES
                LABELS "integration;fsi;gmsh"
                TIMEOUT 120
            )
        endif()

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
        add_test(NAME pde_naca_adjoint_integration_tests COMMAND pde_naca_adjoint_integration_tests)
        add_test(NAME pde_volume_adjoint_integration
            COMMAND pde_naca_adjoint_integration_tests volume-cpu)
        set_tests_properties(pde_volume_adjoint_integration PROPERTIES
            LABELS "gmsh;integration;optimization;volume" TIMEOUT 180)
        if(PDE_ENABLE_CUDA)
            add_test(NAME pde_cuda_adjoint_integration
                COMMAND pde_naca_adjoint_integration_tests cuda)
            add_test(NAME pde_cuda_linear_adjoint_integration
                COMMAND pde_naca_adjoint_integration_tests cuda-adjoint)
            set_tests_properties(pde_cuda_adjoint_integration pde_cuda_linear_adjoint_integration PROPERTIES
                LABELS "gmsh;integration;optimization;volume;cuda" TIMEOUT 180 RUN_SERIAL TRUE)
        endif()
        set_tests_properties(pde_naca_adjoint_integration_tests PROPERTIES
            LABELS "gmsh;integration;optimization"
            TIMEOUT 180
        )
    else()
        message(STATUS
            "Gmsh absent : le test d'intégration NACA multibloc reste désactivé")
    endif()

    add_executable(pde_volume_section_tests tests/volume_section_tests.cpp)
    target_link_libraries(pde_volume_section_tests PRIVATE pde::app_support)
    add_test(NAME pde_volume_section_tests COMMAND pde_volume_section_tests)
    set_tests_properties(pde_volume_section_tests PROPERTIES LABELS "optimization;volume")
    if(PDE_ENABLE_CUDA)
        add_executable(pde_cuda_adjoint_tests tests/cuda_adjoint_tests.cpp)
        target_link_libraries(pde_cuda_adjoint_tests PRIVATE pde::app_support)
        add_test(NAME pde_cuda_adjoint_tests COMMAND pde_cuda_adjoint_tests)
        set_tests_properties(pde_cuda_adjoint_tests PROPERTIES
            LABELS "optimization;volume;cuda" RUN_SERIAL TRUE TIMEOUT 60)
    endif()
    get_property(PDE_ALL_TESTS DIRECTORY PROPERTY TESTS)
    set_tests_properties(${PDE_ALL_TESTS} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=FALSE"
    )
endif()
