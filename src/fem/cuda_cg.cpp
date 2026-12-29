#include "pde/fem/cuda_cg.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cuda_cg_device.hpp"

namespace pde::fem {
namespace {

double norm_checked(std::span<const double> field) {
    double norm = 0.0;
    for (double value : field) norm = std::hypot(norm, value);
    if (!std::isfinite(norm)) throw std::invalid_argument("norme non finie dans le CG CUDA");
    return norm;
}

std::vector<double> check_system(const CsrMatrix& matrix) {
    matrix.validate();
    std::vector<double> diagonal(matrix.dimension);
    for (Index i = 0; i < matrix.dimension; ++i) {
        for (Index e = matrix.row_offsets[i]; e < matrix.row_offsets[i + 1]; ++e) {
            const Index j = matrix.column_indices[e];
            const double a = matrix.values[e];
            if (i == j) {
                if (!(a > 0)) throw std::invalid_argument("diagonale non positive dans le CG CUDA");
                diagonal[i] = 1.0 / a;
                continue;
            }
            const auto first = matrix.column_indices.begin() + matrix.row_offsets[j];
            const auto last = matrix.column_indices.begin() + matrix.row_offsets[j + 1];
            const auto found = std::lower_bound(first, last, i);
            const double b =
                found == last || *found != i
                    ? 0.0
                    : matrix
                          .values[static_cast<std::size_t>(found - matrix.column_indices.begin())];
            const double scale = std::max({1.0, std::abs(a), std::abs(b)});
            if (std::abs(a - b) > 128.0 * std::numeric_limits<double>::epsilon() * scale)
                throw std::invalid_argument("matrice non symétrique dans le CG CUDA");
        }
        if (!(diagonal[i] > 0) || !std::isfinite(diagonal[i]))
            throw std::invalid_argument("diagonale manquante ou non inversible dans le CG CUDA");
    }
    return diagonal;
}

}  // namespace

ConjugateGradientResult solve_conjugate_gradient_cuda(const CsrMatrix& matrix,
                                                      std::span<const double> rhs,
                                                      const ConjugateGradientOptions& options,
                                                      std::span<const double> guess) {
    options.validate();
    const auto n = matrix.dimension;
    if (n == 0 || rhs.size() != n || (!guess.empty() && guess.size() != n))
        throw std::invalid_argument("dimensions invalides pour le CG CUDA");
    const auto inverse = check_system(matrix);
    const detail::CgSystem system{n, matrix.row_offsets.data(), matrix.column_indices.data(),
                                  matrix.values.data(), inverse.data()};
    ConjugateGradientResult result;
    result.solution.resize(n);
    if (!guess.empty()) std::copy(guess.begin(), guess.end(), result.solution.begin());
    result.target_residual_norm =
        std::max(options.absolute_tolerance, options.relative_tolerance * norm_checked(rhs));
    if (!std::isfinite(result.target_residual_norm))
        throw std::invalid_argument("tolérance CG CUDA non finie");
    std::vector<double> residual(n);
    // Le même produit CSR côté hôte sert d'oracle avant et après le calcul.
    // Si le résidu récursif dérive, reprendre avec b-Ax et le budget restant.
    for (;;) {
        matrix.multiply(result.solution, residual);
        for (Index i = 0; i < n; ++i) residual[i] = rhs[i] - residual[i];
        result.final_residual_norm = norm_checked(residual);
        if (!result.iteration_count) result.initial_residual_norm = result.final_residual_norm;
        if (result.final_residual_norm <= result.target_residual_norm) {
            result.status = ConjugateGradientStatus::Converged;
            return result;
        }
        if (result.iteration_count == options.maximum_iterations) return result;
        result.iteration_count += detail::iterate_cg_cuda(
            system, residual.data(), result.solution.data(), result.target_residual_norm,
            options.maximum_iterations - result.iteration_count);
    }
}

}  // namespace pde::fem
