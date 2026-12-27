#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "pde/core/types.hpp"

namespace pde::fem {

// Matrice creuse carrée au format CSR. Les colonnes sont strictement
// croissantes dans chaque ligne afin de garantir parcours et assemblage
// déterministes.
struct CsrMatrix {
    Index dimension{0U};
    std::vector<Index> row_offsets;
    std::vector<Index> column_indices;
    std::vector<double> values;

    [[nodiscard]] std::size_t nonzero_count() const noexcept { return values.size(); }
    [[nodiscard]] double coefficient(Index row, Index column) const;
    void multiply(std::span<const double> input, std::span<double> output) const;
    void validate() const;
};

struct DirichletConstraint {
    Index degree_of_freedom{invalid_index};
    double value{0.0};
};

// Élimination forte symétrique. La diagonale originale de chaque ddl imposé
// est conservée comme échelle afin de ne pas dégrader artificiellement le
// conditionnement avec une diagonale unité sans dimension.
void apply_dirichlet_constraints(CsrMatrix& matrix, std::span<double> right_hand_side,
                                 std::span<const DirichletConstraint> constraints);

struct ConjugateGradientOptions {
    std::size_t maximum_iterations{10'000U};
    double relative_tolerance{1.0e-9};
    double absolute_tolerance{0.0};

    void validate() const;
};

enum class ConjugateGradientStatus : std::uint8_t {
    Converged,
    MaximumIterations,
};

struct ConjugateGradientResult {
    std::vector<double> solution;
    std::size_t iteration_count{0U};
    double initial_residual_norm{0.0};
    double final_residual_norm{0.0};
    double target_residual_norm{0.0};
    ConjugateGradientStatus status{ConjugateGradientStatus::MaximumIterations};

    [[nodiscard]] bool converged() const noexcept {
        return status == ConjugateGradientStatus::Converged;
    }
};

// Gradient conjugué préconditionné par la diagonale. Une courbure non positive
// rencontrée, une diagonale non positive ou une perte de finitude sont
// rejetées. Ce contrôle ne constitue pas une factorisation certifiant à lui
// seul qu'une matrice symétrique arbitraire est définie positive.
[[nodiscard]] ConjugateGradientResult solve_conjugate_gradient(
    const CsrMatrix& matrix, std::span<const double> right_hand_side,
    const ConjugateGradientOptions& options = {}, std::span<const double> initial_guess = {});

}  // namespace pde::fem
