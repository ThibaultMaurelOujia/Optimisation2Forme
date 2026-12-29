# Le chemin CPU reste utilisable sans pilote, SDK ni GPU.
option(PDE_ENABLE_CUDA "Compiler les noyaux volumiques NVIDIA" OFF)
if(NOT PDE_ENABLE_CUDA)
    target_compile_definitions(pde_volume PUBLIC PDE_HAS_CUDA=0)
    return()
endif()

find_package(CUDAToolkit 11.7 REQUIRED)
target_sources(pde_app_support PRIVATE app/optimization/cuda_adjoint.cpp)
target_link_libraries(pde_app_support PRIVATE CUDA::cusolver CUDA::cusparse CUDA::cudart)

if(NOT CUDAToolkit_NVCC_EXECUTABLE)
    message(FATAL_ERROR "Le compilateur nvcc est requis avec PDE_ENABLE_CUDA")
endif()
set(PDE_CUDA_ARCH "75" CACHE STRING "Architecture CUDA numérique (75 pour Turing)")
if(NOT PDE_CUDA_ARCH MATCHES "^[0-9]+$")
    message(FATAL_ERROR "PDE_CUDA_ARCH attend un entier, par exemple 75")
endif()
message(STATUS "Noyaux CFD et CG CUDA ${CUDAToolkit_VERSION}, sm_${PDE_CUDA_ARCH}")

# NVCC 11.7 accepte C++17. L'interface de pde_volume reste en C++20.
# Les objets explicites fonctionnent aussi avec Visual Studio installé après
# le toolkit, sans modifier les fichiers BuildCustomizations de la machine.
function(pde_device_module source)
    get_filename_component(name "${source}" NAME_WE)
    set(obj "${CMAKE_CURRENT_BINARY_DIR}/device/$<CONFIG>/${name}_kernel${CMAKE_CXX_OUTPUT_EXTENSION}")
    set(flags --std=c++17 --fmad=false "-arch=sm_${PDE_CUDA_ARCH}"
        "-I${PROJECT_SOURCE_DIR}/include" -ccbin "${CMAKE_CXX_COMPILER}"
        "$<IF:$<CONFIG:Debug>,-O0,-O3>" -lineinfo)
    if(MSVC)
        list(APPEND flags "-Xcompiler=/utf-8" "$<IF:$<CONFIG:Debug>,-Xcompiler=/MDd,-Xcompiler=/MD>")
    else()
        list(APPEND flags -Xcompiler=-fPIC)
    endif()
    add_custom_command(OUTPUT "${obj}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/device/$<CONFIG>"
        COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" ${flags}
            -c "${PROJECT_SOURCE_DIR}/${source}" -o "${obj}"
        DEPENDS "${source}" ${ARGN} cmake/Cuda.cmake
        VERBATIM COMMENT "NVCC ${source}")
    set_source_files_properties("${obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
    target_sources(pde_volume PRIVATE "${obj}")
endfunction()

pde_device_module(src/volume/cuda_flow.cu src/volume/cuda_step.cuh src/volume/device.hpp src/volume/kernels.hpp
    include/pde/volume/flux.hpp)
pde_device_module(src/volume/resident.cu src/volume/resident.hpp src/volume/resident_metric.hpp
    src/volume/resident_adjoint.cuh src/volume/resident_geometry.cuh
    src/volume/resident_geometry.hpp src/volume/resident_lbfgs.cuh src/volume/resident_smoothing.cuh
    src/volume/cuda_step.cuh src/volume/device.hpp src/volume/kernels.hpp
    include/pde/volume/flux.hpp)
add_executable(pde_resident app/optimization/pde_resident.cpp)
target_include_directories(pde_resident PRIVATE src/volume)
target_link_libraries(pde_resident PRIVATE pde::app_support CUDA::cusolver CUDA::cusparse CUDA::cudart)
if(PDE_GMSH_EXECUTABLE)
    target_compile_definitions(pde_resident PRIVATE PDE_DEFAULT_GMSH_EXE="${PDE_GMSH_EXECUTABLE}")
endif()
pde_device_module(src/fem/cuda_cg.cu src/fem/cuda_cg_device.hpp)
target_sources(pde_volume PRIVATE src/volume/cuda_flow.cpp src/fem/cuda_cg.cpp)
if(WIN32)
    # Le runtime statique NVIDIA utilise LIBCMT alors que MSVC et SFML emploient /MD.
    target_link_libraries(pde_volume PRIVATE CUDA::cudart)
    file(GLOB pde_cuda_runtime "${CUDAToolkit_BIN_DIR}/cudart64_*.dll")
    if(NOT pde_cuda_runtime)
        message(FATAL_ERROR "DLL du runtime CUDA introuvable dans ${CUDAToolkit_BIN_DIR}")
    endif()
    add_custom_command(TARGET pde_volume POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${pde_cuda_runtime} "$<TARGET_FILE_DIR:pde_volume>" VERBATIM)
else()
    target_link_libraries(pde_volume PRIVATE CUDA::cudart_static)
endif()
target_compile_definitions(pde_volume PUBLIC PDE_HAS_CUDA=1)
if(BUILD_TESTING)
    pde_device_module(tests/resident_lbfgs_tests.cu src/volume/resident_lbfgs.cuh src/volume/resident_smoothing.cuh)
    foreach(name IN ITEMS cuda_smoke cuda_cg_tests cuda_flow_tests resident_lbfgs_tests)
        add_executable(pde_${name} tests/${name}.cpp)
        target_link_libraries(pde_${name} PRIVATE pde::volume)
        add_test(NAME pde_${name} COMMAND pde_${name})
        set_tests_properties(pde_${name} PROPERTIES LABELS "volume;cuda" RUN_SERIAL TRUE
            ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=FALSE")
    endforeach()
    if(PDE_GMSH_EXECUTABLE)
        pde_device_module(tests/resident_geometry_tests.cu src/volume/resident_geometry.cuh
            src/volume/resident_geometry.hpp src/volume/kernels.hpp include/pde/volume/flux.hpp)
        add_executable(pde_resident_geometry_tests tests/resident_geometry_tests.cpp)
        target_include_directories(pde_resident_geometry_tests PRIVATE src/volume)
        target_link_libraries(pde_resident_geometry_tests PRIVATE pde::app_support)
        add_test(NAME pde_resident_geometry_tests COMMAND pde_resident_geometry_tests
            "${PDE_GMSH_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/meshes/naca2412_multiblock.geo")
        set_tests_properties(pde_resident_geometry_tests PROPERTIES LABELS "gmsh;optimization;volume;cuda"
            RUN_SERIAL TRUE TIMEOUT 60 ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=FALSE")
    endif()
endif()
