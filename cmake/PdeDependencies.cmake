# Détection commune aux préréglages et à la configuration directe avec -S et -B.
option(PDE_FETCH_MISSING_TOOLS "Récupère les outils Windows x64 manquants dans build/tools" OFF)
set(pde_tools "${PROJECT_SOURCE_DIR}/build/tools")

function(pde_fetch_tool url sha256)
    get_filename_component(archive "${url}" NAME)
    file(MAKE_DIRECTORY "${pde_tools}")
    file(LOCK "${pde_tools}/install.lock" GUARD FUNCTION TIMEOUT 180)
    message(STATUS "Installation locale de ${archive}")
    file(DOWNLOAD "${url}" "${pde_tools}/${archive}" TLS_VERIFY ON
        EXPECTED_HASH "SHA256=${sha256}" TIMEOUT 180)
    file(ARCHIVE_EXTRACT INPUT "${pde_tools}/${archive}" DESTINATION "${pde_tools}")
endfunction()

if(APPLE)
    # Préserver la priorité des préfixes explicites et prendre en charge les
    # deux emplacements usuels de Homebrew (Apple Silicon et Intel).
    list(APPEND CMAKE_PREFIX_PATH /opt/homebrew /usr/local)
    foreach(prefix IN LISTS CMAKE_PREFIX_PATH)
        if(IS_DIRECTORY "${prefix}/opt/libomp")
            list(APPEND CMAKE_PREFIX_PATH "${prefix}/opt/libomp")
        endif()
    endforeach()
elseif(WIN32)
    list(APPEND CMAKE_PREFIX_PATH "${pde_tools}/SFML-3.0.2")
    list(APPEND CMAKE_PROGRAM_PATH "${pde_tools}/gmsh-4.13.1-Windows64")
endif()

find_program(PDE_GMSH_EXECUTABLE NAMES gmsh)
if(WIN32 AND PDE_FETCH_MISSING_TOOLS AND NOT PDE_GMSH_EXECUTABLE)
    pde_fetch_tool("https://gmsh.info/bin/Windows/gmsh-4.13.1-Windows64.zip"
        "2a98173869aa2bab77b19be361cfa371f6e4e826535e6386768c1b34ba30cd2e")
    find_program(PDE_GMSH_EXECUTABLE NAMES gmsh REQUIRED)
endif()
if(PDE_GMSH_EXECUTABLE)
    message(STATUS "Gmsh ${PDE_GMSH_EXECUTABLE}")
endif()

if(PDE_ENABLE_LIVE_VIEWER)
    if(MSVC AND PDE_FETCH_MISSING_TOOLS AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        find_package(SFML 3 CONFIG QUIET COMPONENTS Graphics Window System)
        if(NOT SFML_FOUND)
            pde_fetch_tool("https://github.com/SFML/SFML/releases/download/3.0.2/SFML-3.0.2-Windows.VS2022.x64.zip"
                "979756b373901ca8f58d8d187af3ba6338c4f23078f2a6ab2e8468b26ded6fba")
        endif()
    endif()
    if(NOT SFML_FOUND)
        find_package(SFML 3 CONFIG REQUIRED COMPONENTS Graphics Window System)
    endif()
    message(STATUS "Visualiseur temps réel SFML ${SFML_VERSION} activé")
endif()

if(PDE_ENABLE_OPENMP)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        # Le mode classique refuse les indices non signés et la réduction min.
        set(OpenMP_CXX_FLAGS "-openmp:llvm" CACHE STRING "OpenMP LLVM de MSVC" FORCE)
        file(GLOB pde_omp_dirs LIST_DIRECTORIES true
            "${CMAKE_GENERATOR_INSTANCE}/VC/Redist/MSVC/*/debug_nonredist/x64/Microsoft.VC*.OpenMP.LLVM"
            "$ENV{VCToolsRedistDir}/debug_nonredist/x64/Microsoft.VC*.OpenMP.LLVM")
        list(SORT pde_omp_dirs COMPARE NATURAL ORDER DESCENDING)
        find_file(PDE_OMP_RELEASE NAMES libomp140.x86_64.dll HINTS ${pde_omp_dirs} REQUIRED)
        find_file(PDE_OMP_DEBUG NAMES libomp140d.x86_64.dll HINTS ${pde_omp_dirs} REQUIRED)
    elseif(APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
        find_path(PDE_LIBOMP_INCLUDE_DIR omp.h REQUIRED)
        find_library(PDE_LIBOMP_LIBRARY omp REQUIRED)
        set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp")
        set(OpenMP_CXX_LIB_NAMES "omp")
        set(OpenMP_omp_LIBRARY "${PDE_LIBOMP_LIBRARY}")
        set(OpenMP_CXX_INCLUDE_DIR "${PDE_LIBOMP_INCLUDE_DIR}")
    endif()
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    message(STATUS "Parallélisme OpenMP activé (${OpenMP_CXX_FLAGS})")
endif()
