add_library(pde_app_support STATIC
    app/optimization/free_form_profile.cpp
    app/optimization/free_form_output.cpp
    app/optimization/gmsh_naca_runner.cpp
    app/optimization/naca_optimization.cpp
    app/optimization/stationary_flow_adjoint.cpp
)
add_library(pde::app_support ALIAS pde_app_support)
target_compile_features(pde_app_support PUBLIC cxx_std_20)
target_include_directories(pde_app_support PUBLIC app/optimization app/common)
target_link_libraries(pde_app_support PUBLIC pde::core)

add_library(pde_solve_support STATIC
    app/flow/compressible_run_configuration.cpp
    app/flow/static_fsi.cpp
)
add_library(pde::solve_support ALIAS pde_solve_support)
target_compile_features(pde_solve_support PUBLIC cxx_std_20)
target_include_directories(pde_solve_support PUBLIC app/flow app/viewer app/common)
target_link_libraries(pde_solve_support PUBLIC pde::core)

add_executable(pde_solve app/flow/pde_solve.cpp)
target_link_libraries(pde_solve PRIVATE pde::solve_support)
if(PDE_ENABLE_LIVE_VIEWER)
    target_sources(pde_solve PRIVATE app/viewer/live_viewer.cpp)
    target_link_libraries(pde_solve PRIVATE SFML::Graphics SFML::Window SFML::System)
    if(WIN32 AND NOT SFML_STATIC_LIBRARIES)
        add_custom_command(TARGET pde_solve POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_RUNTIME_DLLS:pde_solve> "$<TARGET_FILE_DIR:pde_solve>"
            COMMAND_EXPAND_LISTS VERBATIM)
    endif()
endif()
target_compile_definitions(pde_solve PRIVATE PDE_HAS_LIVE_VIEWER=$<BOOL:${PDE_ENABLE_LIVE_VIEWER}>)

add_executable(pde_fsi app/flow/pde_fsi.cpp)
target_link_libraries(pde_fsi PRIVATE pde::solve_support)

add_executable(pde_mesh_quality app/utilities/pde_mesh_quality.cpp)
target_link_libraries(pde_mesh_quality PRIVATE pde::core)

add_executable(pde_transfer_checkpoint app/utilities/pde_transfer_checkpoint.cpp)
target_link_libraries(pde_transfer_checkpoint PRIVATE pde::core)

add_executable(pde_optimize_naca app/optimization/pde_optimize_naca.cpp)
target_link_libraries(pde_optimize_naca PRIVATE pde::app_support)
target_compile_definitions(pde_optimize_naca PRIVATE
    PDE_DEFAULT_NACA_GEO="${CMAKE_CURRENT_SOURCE_DIR}/meshes/naca2412_multiblock.geo"
)
if(PDE_GMSH_EXECUTABLE)
    target_compile_definitions(pde_optimize_naca PRIVATE
        PDE_DEFAULT_GMSH_EXE="${PDE_GMSH_EXECUTABLE}")
endif()
