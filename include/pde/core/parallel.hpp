#pragma once

#include <cstddef>

namespace pde {

// Configure le runtime partagé sans modifier les résultats numériques. Une
// valeur nulle respecte OMP_NUM_THREADS ; sans cette variable, macOS préfère
// les cœurs de performance et les autres plateformes gardent le choix
// d'OpenMP. Une valeur positive impose le nombre des prochaines régions.
void configure_parallel_execution(std::size_t thread_count = 0U);

[[nodiscard]] bool openmp_available() noexcept;
[[nodiscard]] std::size_t parallel_thread_count() noexcept;

}  // namespace pde
