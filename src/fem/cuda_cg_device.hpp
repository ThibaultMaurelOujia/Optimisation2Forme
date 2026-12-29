#pragma once

#include <cstddef>
#include <cstdint>

namespace pde::fem::detail {

// Frontière privée entre le client C++20 et les noyaux compilés en C++17.
// Tous les pointeurs de cette interface désignent de la mémoire hôte.
struct CgSystem {
    std::uint32_t count;
    const std::uint32_t* offsets;
    const std::uint32_t* columns;
    const double* entries;
    const double* inverse_diagonal;
};

std::size_t iterate_cg_cuda(const CgSystem& system, const double* residual, double* solution,
                            double target, std::size_t budget);

}  // namespace pde::fem::detail
