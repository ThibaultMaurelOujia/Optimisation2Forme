#pragma once

#include <span>

#include "pde/fem/csr_matrix.hpp"

namespace pde::fem {

// Même disposition, tolérances et critères de résidu vrai que le CG CPU.
// Disponible uniquement si PDE_HAS_CUDA. Aucun repli implicite sur CPU.
[[nodiscard]] ConjugateGradientResult solve_conjugate_gradient_cuda(
    const CsrMatrix& matrix, std::span<const double> right_hand_side,
    const ConjugateGradientOptions& options = {}, std::span<const double> initial_guess = {});

}  // namespace pde::fem
