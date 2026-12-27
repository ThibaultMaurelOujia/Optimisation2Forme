cmake_minimum_required(VERSION 3.25)

project(PdeAcoustics3d VERSION 0.1.0 LANGUAGES CXX)

option(ACOUSTICS_WARNINGS_AS_ERRORS "Traite les avertissements comme des erreurs" ON)
option(ACOUSTICS_ENABLE_OPENMP "Active l'oracle CPU parallèle OpenMP" ON)
option(ACOUSTICS_ENABLE_SANITIZERS "Active AddressSanitizer et UndefinedBehaviorSanitizer" OFF)
set(ACOUSTICS_CUDA "AUTO" CACHE STRING "Backend CUDA : AUTO, ON ou OFF")
set_property(CACHE ACOUSTICS_CUDA PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${ACOUSTICS_CUDA}" ACOUSTICS_CUDA)
if(NOT ACOUSTICS_CUDA MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "ACOUSTICS_CUDA doit valoir AUTO, ON ou OFF")
endif()

add_library(acoustics3d_core
    src/analysis.cpp
    src/io.cpp
    src/materials.cpp
    src/scene.cpp
    src/solver_cpu.cpp
    src/source.cpp
    src/types.cpp
)
add_library(acoustics3d::core ALIAS acoustics3d_core)
target_compile_features(acoustics3d_core PUBLIC cxx_std_20)
target_include_directories(acoustics3d_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

set(ACOUSTICS_HAS_OPENMP 0)
if(ACOUSTICS_ENABLE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(acoustics3d_core PUBLIC OpenMP::OpenMP_CXX)
        set(ACOUSTICS_HAS_OPENMP 1)
        message(STATUS "Acoustique : OpenMP activé")
    else()
        message(WARNING "Acoustique : OpenMP absent, oracle CPU séquentiel")
    endif()
endif()
target_compile_definitions(acoustics3d_core PUBLIC
    ACOUSTICS_HAS_OPENMP=${ACOUSTICS_HAS_OPENMP}
)

set(ACOUSTICS_WARNING_FLAGS)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    list(APPEND ACOUSTICS_WARNING_FLAGS
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow
    )
    if(ACOUSTICS_WARNINGS_AS_ERRORS)
        list(APPEND ACOUSTICS_WARNING_FLAGS -Werror)
    endif()
    foreach(ACOUSTICS_WARNING_FLAG IN LISTS ACOUSTICS_WARNING_FLAGS)
        target_compile_options(acoustics3d_core PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${ACOUSTICS_WARNING_FLAG}>
        )
    endforeach()
endif()

include(CheckLanguage)
set(ACOUSTICS_HAS_CUDA 0)
if(NOT ACOUSTICS_CUDA STREQUAL "OFF")
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit 12.0 REQUIRED)
        set(ACOUSTICS_HAS_CUDA 1)
        message(STATUS "Acoustique : backend CUDA activé avec ${CMAKE_CUDA_COMPILER}")
    elseif(ACOUSTICS_CUDA STREQUAL "ON")
        message(FATAL_ERROR
            "ACOUSTICS_CUDA=ON mais aucun compilateur CUDA n'a été trouvé. "
            "Installer le toolkit puis utiliser un nouveau dossier de build."
        )
    else()
        message(STATUS "Acoustique : nvcc absent, backend CPU uniquement")
    endif()
endif()

if(ACOUSTICS_HAS_CUDA)
    target_sources(acoustics3d_core PRIVATE cuda/solver_cuda.cu)
    target_link_libraries(acoustics3d_core PUBLIC CUDA::cudart)
    set_target_properties(acoustics3d_core PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED YES
        CUDA_SEPARABLE_COMPILATION OFF
    )
else()
    target_sources(acoustics3d_core PRIVATE src/solver_cuda_stub.cpp)
endif()
target_compile_definitions(acoustics3d_core PUBLIC ACOUSTICS_HAS_CUDA=${ACOUSTICS_HAS_CUDA})

if(ACOUSTICS_ENABLE_SANITIZERS)
    if(ACOUSTICS_HAS_CUDA)
        message(FATAL_ERROR
            "Les sanitizers du sous-projet qualifient l'oracle CPU : "
            "reconfigurer avec ACOUSTICS_CUDA=OFF"
        )
    endif()
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        message(FATAL_ERROR "Les sanitizers acoustiques exigent Clang ou GCC")
    endif()
    target_compile_options(acoustics3d_core PUBLIC
        -fsanitize=address,undefined
        -fno-omit-frame-pointer
    )
    target_link_options(acoustics3d_core PUBLIC -fsanitize=address,undefined)
endif()

add_executable(pde_acoustics app/pde_acoustics.cpp)
target_link_libraries(pde_acoustics PRIVATE acoustics3d::core)
if(ACOUSTICS_WARNING_FLAGS)
    target_compile_options(pde_acoustics PRIVATE ${ACOUSTICS_WARNING_FLAGS})
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(acoustics3d_tests tests/acoustics_tests.cpp)
    target_link_libraries(acoustics3d_tests PRIVATE acoustics3d::core)
    if(ACOUSTICS_WARNING_FLAGS)
        target_compile_options(acoustics3d_tests PRIVATE ${ACOUSTICS_WARNING_FLAGS})
    endif()
    add_test(NAME acoustics3d_tests COMMAND acoustics3d_tests)
    set_tests_properties(acoustics3d_tests PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=FALSE"
    )
endif()
