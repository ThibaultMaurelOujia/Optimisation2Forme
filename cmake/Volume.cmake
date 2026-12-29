# Socle volumique commun aux deux applications, séparé du solveur plan historique.
add_library(pde_volume
    src/mesh/extrusion.cpp
    src/io/volume_vtk.cpp
    src/volume/flow.cpp
    src/fem/elasticity3d.cpp
)
add_library(pde::volume ALIAS pde_volume)
target_link_libraries(pde_volume PUBLIC pde::core)

target_sources(pde_app_support PRIVATE app/optimization/volume_section.cpp
    app/optimization/volume_stationary.cpp)
target_include_directories(pde_app_support PRIVATE src/volume)
target_link_libraries(pde_app_support PUBLIC pde::volume)

foreach(name IN ITEMS flow3d elasticity3d)
    add_executable(pde_${name} app/volume/pde_${name}.cpp)
    target_include_directories(pde_${name} PRIVATE app/common)
    target_link_libraries(pde_${name} PRIVATE pde::volume)
endforeach()

if(BUILD_TESTING)
    foreach(name IN ITEMS volume_mesh volume_flux volume_flow volume_sampling elasticity3d)
        set(target pde_${name}_tests)
        add_executable(${target} tests/${name}_tests.cpp)
        target_link_libraries(${target} PRIVATE pde::volume)
        add_test(NAME ${target} COMMAND ${target})
        set_tests_properties(${target} PROPERTIES LABELS volume
            ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=FALSE")
    endforeach()
endif()
