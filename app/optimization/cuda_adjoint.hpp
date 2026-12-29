#pragma once

#include "pde/optimization/discrete_adjoint.hpp"

namespace pde::app {

// Résolution du système transposé sur GPU, après équilibrage sur CPU.
[[nodiscard]] AdjointLinearSolution solve_cuda_adjoint(const AdjointCsrMatrix& matrix,
                                                       std::span<const double> rhs);
}  // namespace pde::app
