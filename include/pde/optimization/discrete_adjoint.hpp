#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "pde/core/types.hpp"

namespace pde {

// Jacobienne carrée du résidu discret. Chaque ligne CSR a des colonnes
// strictement croissantes. La dimension est row_offsets.size() - 1.
struct AdjointCsrMatrix {
    std::vector<std::size_t> row_offsets;
    std::vector<Index> columns;
    std::vector<double> values;
};

struct AdjointLinearSolverOptions {
    std::size_t restart{40U};
    std::size_t maximum_iterations{400U};
    double relative_tolerance{1.0e-8};
    bool first_level_fill{false};  // ILU(1) au lieu de ILU(0) pour le préconditionneur.
};

struct AdjointLinearSolution {
    std::vector<double> lambda;
    std::size_t iterations{0U};
    double relative_residual{0.0};
};

// Résout Aᵀ λ = ∂J/∂U par GMRES redémarré. L'équilibrage des lignes de Aᵀ
// et le préconditionneur ILU préservent l'équation. La décision de
// convergence repose sur le résidu L2 du système original. En cas d'échec,
// lève une exception et ne fournit pas de gradient adjoint approximatif.
[[nodiscard]] AdjointLinearSolution solve_discrete_adjoint(
    const AdjointCsrMatrix& matrix, std::span<const double> d_objective_d_state,
    const AdjointLinearSolverOptions& options = {});

// Le solveur direct reçoit Aᵀ et le second membre déjà équilibrés, puis
// remplit λ. Le cœur vérifie lui-même le résidu du système d'origine.
using DirectLinearSolve = void (*)(const AdjointCsrMatrix&, std::span<const double>,
                                   std::span<double>);
[[nodiscard]] AdjointLinearSolution solve_direct_adjoint(
    const AdjointCsrMatrix& matrix, std::span<const double> d_objective_d_state,
    DirectLinearSolve solve);

}  // namespace pde
