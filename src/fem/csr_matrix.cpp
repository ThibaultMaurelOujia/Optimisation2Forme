#include "pde/fem/csr_matrix.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace pde::fem {
namespace {

#if PDE_HAS_OPENMP
constexpr std::size_t parallel_dimension_threshold = 4096U;
#endif

void multiply_validated(const CsrMatrix& matrix, std::span<const double> input,
                        std::span<double> output) {
    const std::size_t dimension = matrix.dimension;
    std::size_t non_finite_count = 0U;
#if PDE_HAS_OPENMP
#pragma omp parallel for schedule(dynamic, 64) if (dimension >= parallel_dimension_threshold) \
    reduction(+ : non_finite_count)
#endif
    for (std::size_t row = 0U; row < dimension; ++row) {
        double value = 0.0;
        const std::size_t begin = matrix.row_offsets[row];
        const std::size_t end = matrix.row_offsets[row + 1U];
        for (std::size_t entry = begin; entry < end; ++entry) {
            value += matrix.values[entry] * input[matrix.column_indices[entry]];
        }
        output[row] = value;
        if (!std::isfinite(value)) {
            ++non_finite_count;
        }
    }
    if (non_finite_count > 0U) {
        throw std::runtime_error("produit CSR non fini");
    }
}

double coefficient_validated(const CsrMatrix& matrix, Index row, Index column) {
    const auto begin = matrix.column_indices.begin() + matrix.row_offsets[row];
    const auto end = matrix.column_indices.begin() + matrix.row_offsets[row + 1U];
    const auto iterator = std::lower_bound(begin, end, column);
    if (iterator == end || *iterator != column) {
        return 0.0;
    }
    return matrix.values[static_cast<std::size_t>(iterator - matrix.column_indices.begin())];
}

double dot_product(std::span<const double> left, std::span<const double> right) {
    double result = 0.0;
    for (std::size_t index = 0U; index < left.size(); ++index) {
        result += left[index] * right[index];
    }
    if (!std::isfinite(result)) {
        throw std::runtime_error("produit scalaire non fini dans le CG");
    }
    return result;
}

double euclidean_norm(std::span<const double> values) {
    double result = 0.0;
    for (const double value : values) {
        result = std::hypot(result, value);
    }
    if (!std::isfinite(result)) {
        throw std::runtime_error("norme non finie dans le CG");
    }
    return result;
}

void validate_symmetric(const CsrMatrix& matrix) {
    constexpr double tolerance_factor = 128.0;
    const double epsilon = std::numeric_limits<double>::epsilon();
    for (Index row = 0U; row < matrix.dimension; ++row) {
        const std::size_t begin = matrix.row_offsets[row];
        const std::size_t end = matrix.row_offsets[row + 1U];
        for (std::size_t entry = begin; entry < end; ++entry) {
            const Index column = matrix.column_indices[entry];
            const double transposed = coefficient_validated(matrix, column, row);
            const double scale =
                std::max({1.0, std::abs(matrix.values[entry]), std::abs(transposed)});
            if (std::abs(matrix.values[entry] - transposed) > tolerance_factor * epsilon * scale) {
                throw std::invalid_argument("le CG exige une matrice CSR symétrique");
            }
        }
    }
}

}  // namespace

void CsrMatrix::validate() const {
    const std::size_t row_count = dimension;
    if (row_offsets.size() != row_count + 1U) {
        throw std::invalid_argument("taille des offsets CSR incompatible avec la dimension");
    }
    if (row_offsets.empty() || row_offsets.front() != 0U) {
        throw std::invalid_argument("le premier offset CSR doit être nul");
    }
    if (column_indices.size() != values.size() || row_offsets.back() != values.size()) {
        throw std::invalid_argument("tableaux CSR de tailles incohérentes");
    }
    for (std::size_t row = 0U; row < row_count; ++row) {
        const std::size_t begin = row_offsets[row];
        const std::size_t end = row_offsets[row + 1U];
        if (end < begin || end > values.size()) {
            throw std::invalid_argument("offsets CSR non monotones");
        }
        Index previous = invalid_index;
        for (std::size_t entry = begin; entry < end; ++entry) {
            const Index column = column_indices[entry];
            if (column >= dimension) {
                throw std::invalid_argument("colonne CSR hors de la matrice");
            }
            if (previous != invalid_index && column <= previous) {
                throw std::invalid_argument(
                    "les colonnes CSR doivent être strictement croissantes");
            }
            if (!std::isfinite(values[entry])) {
                throw std::invalid_argument("coefficient CSR non fini");
            }
            previous = column;
        }
    }
}

double CsrMatrix::coefficient(Index row, Index column) const {
    validate();
    if (row >= dimension || column >= dimension) {
        throw std::out_of_range("indice de coefficient CSR hors limites");
    }
    return coefficient_validated(*this, row, column);
}

void CsrMatrix::multiply(std::span<const double> input, std::span<double> output) const {
    validate();
    if (input.size() != dimension || output.size() != dimension) {
        throw std::invalid_argument("dimensions incompatibles pour le produit CSR");
    }
    if (input.data() == output.data()) {
        throw std::invalid_argument("le produit CSR ne peut pas écraser son entrée");
    }
    for (const double value : input) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("vecteur non fini pour le produit CSR");
        }
    }
    multiply_validated(*this, input, output);
}

void apply_dirichlet_constraints(CsrMatrix& matrix, std::span<double> right_hand_side,
                                 std::span<const DirichletConstraint> constraints) {
    matrix.validate();
    validate_symmetric(matrix);
    const std::size_t dimension = matrix.dimension;
    if (right_hand_side.size() != dimension) {
        throw std::invalid_argument("second membre incompatible avec la matrice CSR");
    }
    for (const double value : right_hand_side) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("second membre non fini avant Dirichlet");
        }
    }

    std::vector<bool> constrained(dimension, false);
    std::vector<double> prescribed(dimension, 0.0);
    std::vector<double> diagonal(dimension, 0.0);
    for (const auto& constraint : constraints) {
        if (constraint.degree_of_freedom >= matrix.dimension) {
            throw std::out_of_range("ddl de Dirichlet hors limites");
        }
        if (!std::isfinite(constraint.value)) {
            throw std::invalid_argument("valeur de Dirichlet non finie");
        }
        const std::size_t degree_of_freedom = constraint.degree_of_freedom;
        if (constrained[degree_of_freedom]) {
            throw std::invalid_argument("ddl de Dirichlet dupliqué");
        }
        constrained[degree_of_freedom] = true;
        prescribed[degree_of_freedom] = constraint.value;
        diagonal[degree_of_freedom] = coefficient_validated(matrix, constraint.degree_of_freedom,
                                                            constraint.degree_of_freedom);
        if (!(diagonal[degree_of_freedom] > 0.0) || !std::isfinite(diagonal[degree_of_freedom])) {
            throw std::invalid_argument("diagonale non positive sur un ddl de Dirichlet");
        }
    }

    std::vector<double> adjusted_right_hand_side(right_hand_side.begin(), right_hand_side.end());
    for (std::size_t row = 0U; row < dimension; ++row) {
        if (constrained[row]) {
            adjusted_right_hand_side[row] = diagonal[row] * prescribed[row];
        } else {
            double correction = 0.0;
            const std::size_t begin = matrix.row_offsets[row];
            const std::size_t end = matrix.row_offsets[row + 1U];
            for (std::size_t entry = begin; entry < end; ++entry) {
                const std::size_t column = matrix.column_indices[entry];
                if (constrained[column]) {
                    correction += matrix.values[entry] * prescribed[column];
                }
            }
            adjusted_right_hand_side[row] -= correction;
        }
        if (!std::isfinite(adjusted_right_hand_side[row])) {
            throw std::runtime_error("second membre non fini après élimination de Dirichlet");
        }
    }

    for (std::size_t row = 0U; row < dimension; ++row) {
        const std::size_t begin = matrix.row_offsets[row];
        const std::size_t end = matrix.row_offsets[row + 1U];
        for (std::size_t entry = begin; entry < end; ++entry) {
            const std::size_t column = matrix.column_indices[entry];
            if (constrained[row]) {
                matrix.values[entry] = column == row ? diagonal[row] : 0.0;
            } else if (constrained[column]) {
                matrix.values[entry] = 0.0;
            }
        }
    }
    std::copy(adjusted_right_hand_side.begin(), adjusted_right_hand_side.end(),
              right_hand_side.begin());
}

void ConjugateGradientOptions::validate() const {
    if (maximum_iterations == 0U || !(relative_tolerance >= 0.0) || !(absolute_tolerance >= 0.0) ||
        !std::isfinite(relative_tolerance) || !std::isfinite(absolute_tolerance) ||
        !(relative_tolerance > 0.0 || absolute_tolerance > 0.0)) {
        throw std::invalid_argument("options du gradient conjugué invalides");
    }
}

ConjugateGradientResult solve_conjugate_gradient(const CsrMatrix& matrix,
                                                 std::span<const double> right_hand_side,
                                                 const ConjugateGradientOptions& options,
                                                 std::span<const double> initial_guess) {
    matrix.validate();
    options.validate();
    validate_symmetric(matrix);
    const std::size_t dimension = matrix.dimension;
    if (dimension == 0U || right_hand_side.size() != dimension) {
        throw std::invalid_argument("dimensions invalides pour le gradient conjugué");
    }
    if (!initial_guess.empty() && initial_guess.size() != dimension) {
        throw std::invalid_argument("estimation initiale incompatible avec le CG");
    }
    for (const double value : right_hand_side) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("second membre non fini pour le CG");
        }
    }

    ConjugateGradientResult result;
    result.solution.assign(dimension, 0.0);
    if (!initial_guess.empty()) {
        for (std::size_t index = 0U; index < dimension; ++index) {
            if (!std::isfinite(initial_guess[index])) {
                throw std::invalid_argument("estimation initiale non finie pour le CG");
            }
            result.solution[index] = initial_guess[index];
        }
    }

    std::vector<double> inverse_diagonal(dimension, 0.0);
    for (Index row = 0U; row < matrix.dimension; ++row) {
        const double diagonal = coefficient_validated(matrix, row, row);
        if (!(diagonal > 0.0) || !std::isfinite(diagonal)) {
            throw std::invalid_argument("le préconditionneur CG exige une diagonale positive");
        }
        inverse_diagonal[row] = 1.0 / diagonal;
    }

    std::vector<double> matrix_times_solution(dimension, 0.0);
    std::vector<double> residual(dimension, 0.0);
    std::vector<double> preconditioned_residual(dimension, 0.0);
    std::vector<double> direction(dimension, 0.0);
    std::vector<double> matrix_times_direction(dimension, 0.0);
    multiply_validated(matrix, result.solution, matrix_times_solution);
    for (std::size_t index = 0U; index < dimension; ++index) {
        residual[index] = right_hand_side[index] - matrix_times_solution[index];
    }

    result.initial_residual_norm = euclidean_norm(residual);
    result.final_residual_norm = result.initial_residual_norm;
    result.target_residual_norm = std::max(
        options.absolute_tolerance, options.relative_tolerance * euclidean_norm(right_hand_side));
    if (result.final_residual_norm <= result.target_residual_norm) {
        result.status = ConjugateGradientStatus::Converged;
        return result;
    }

    for (std::size_t index = 0U; index < dimension; ++index) {
        preconditioned_residual[index] = inverse_diagonal[index] * residual[index];
        direction[index] = preconditioned_residual[index];
    }
    double residual_product = dot_product(residual, preconditioned_residual);
    if (!(residual_product > 0.0)) {
        throw std::runtime_error("résidu préconditionné non positif dans le CG");
    }

    for (std::size_t iteration = 1U; iteration <= options.maximum_iterations; ++iteration) {
        multiply_validated(matrix, direction, matrix_times_direction);
        const double curvature = dot_product(direction, matrix_times_direction);
        if (!(curvature > 0.0)) {
            throw std::runtime_error("courbure non positive : la matrice du CG n'est pas SPD");
        }
        const double step = residual_product / curvature;
        if (!std::isfinite(step)) {
            throw std::runtime_error("pas non fini dans le CG");
        }
        for (std::size_t index = 0U; index < dimension; ++index) {
            result.solution[index] += step * direction[index];
            residual[index] -= step * matrix_times_direction[index];
        }
        result.iteration_count = iteration;
        result.final_residual_norm = euclidean_norm(residual);
        if (result.final_residual_norm <= result.target_residual_norm) {
            multiply_validated(matrix, result.solution, matrix_times_solution);
            for (std::size_t index = 0U; index < dimension; ++index) {
                residual[index] = right_hand_side[index] - matrix_times_solution[index];
            }
            result.final_residual_norm = euclidean_norm(residual);
            if (result.final_residual_norm <= result.target_residual_norm) {
                result.status = ConjugateGradientStatus::Converged;
                return result;
            }
            for (std::size_t index = 0U; index < dimension; ++index) {
                preconditioned_residual[index] = inverse_diagonal[index] * residual[index];
                direction[index] = preconditioned_residual[index];
            }
            residual_product = dot_product(residual, preconditioned_residual);
            if (!(residual_product > 0.0)) {
                throw std::runtime_error("résidu préconditionné non positif dans le CG");
            }
            continue;
        }

        for (std::size_t index = 0U; index < dimension; ++index) {
            preconditioned_residual[index] = inverse_diagonal[index] * residual[index];
        }
        const double next_residual_product = dot_product(residual, preconditioned_residual);
        if (!(next_residual_product > 0.0)) {
            throw std::runtime_error("résidu préconditionné non positif dans le CG");
        }
        const double direction_scale = next_residual_product / residual_product;
        if (!std::isfinite(direction_scale)) {
            throw std::runtime_error("coefficient de direction non fini dans le CG");
        }
        for (std::size_t index = 0U; index < dimension; ++index) {
            direction[index] = preconditioned_residual[index] + direction_scale * direction[index];
        }
        residual_product = next_residual_product;
    }

    multiply_validated(matrix, result.solution, matrix_times_solution);
    for (std::size_t index = 0U; index < dimension; ++index) {
        residual[index] = right_hand_side[index] - matrix_times_solution[index];
    }
    result.final_residual_norm = euclidean_norm(residual);
    result.status = result.final_residual_norm <= result.target_residual_norm
                        ? ConjugateGradientStatus::Converged
                        : ConjugateGradientStatus::MaximumIterations;
    return result;
}

}  // namespace pde::fem
