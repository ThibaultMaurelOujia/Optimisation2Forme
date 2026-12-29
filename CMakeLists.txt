cmake_minimum_required(VERSION 3.25)

project(GeneralPdeSolver VERSION 0.1.0 LANGUAGES CXX)

option(PDE_ENABLE_SANITIZERS "Active AddressSanitizer et UndefinedBehaviorSanitizer" OFF)
option(PDE_WARNINGS_AS_ERRORS "Traite les avertissements du projet comme des erreurs" ON)
option(PDE_ENABLE_LIVE_VIEWER "Compile le visualiseur temps réel optionnel SFML" ON)
option(PDE_ENABLE_OPENMP "Active le parallélisme partagé OpenMP" ON)

message(STATUS "Plateforme ${CMAKE_SYSTEM_NAME} / ${CMAKE_CXX_COMPILER_ID} / ${CMAKE_GENERATOR}")
include(cmake/PdeDependencies.cmake)

# Les scripts trouvent les exécutables au même endroit avec Visual Studio,
# Xcode, Ninja ou Make. Les autres configurations restent dans leur dossier.
if(CMAKE_CONFIGURATION_TYPES AND CMAKE_BUILD_TYPE)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" pde_config)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${pde_config} "${CMAKE_CURRENT_BINARY_DIR}")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${pde_config} "${CMAKE_CURRENT_BINARY_DIR}")
endif()

if(MSVC)
    add_compile_options(/utf-8)
    if(PDE_WARNINGS_AS_ERRORS)
        add_compile_options(/WX)
    endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options(-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow)
    if(PDE_WARNINGS_AS_ERRORS)
        add_compile_options(-Werror)
    endif()
endif()

# Les modules gardent la racine comme répertoire source pour les cas et les tests.
include(cmake/Core.cmake)
include(cmake/Applications.cmake)
include(cmake/Tests.cmake)
include(cmake/Volume.cmake)
include(cmake/Cuda.cmake)
