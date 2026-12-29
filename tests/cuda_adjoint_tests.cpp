#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cuda_adjoint.hpp"
#include "pde/optimization/discrete_adjoint.hpp"

namespace {
using pde::AdjointCsrMatrix;
using pde::app::solve_cuda_adjoint;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check_transpose() {
    // A non symétrique, second membre calculé à la main pour Aᵀ λ = b.
    const AdjointCsrMatrix matrix{
        {0, 2, 5, 7}, {0, 1, 0, 1, 2, 1, 2}, {4., -2., 1., 3., 5., -1., 2.}};
    constexpr std::array expected{-2., 0.5, 3.};
    constexpr std::array rhs{-7.5, 2.5, 8.5};
    const auto cpu = pde::solve_discrete_adjoint(matrix, rhs);
    const auto gpu = solve_cuda_adjoint(matrix, rhs);
    require(gpu.lambda.size() == expected.size() && gpu.relative_residual <= 1.e-8,
            "résidu ou dimension de l'adjoint CUDA incorrects");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        require(std::abs(gpu.lambda[i] - expected[i]) <= 1.e-8 * std::abs(expected[i]) &&
                    std::abs(gpu.lambda[i] - cpu.lambda.at(i)) <= 1.e-8 * std::abs(expected[i]),
                "adjoint CUDA incompatible avec la solution exacte ou le CPU");
    }
    const auto zero = solve_cuda_adjoint(matrix, std::array<double, 3>{});
    require(zero.lambda == std::vector<double>(3, 0.) && zero.relative_residual == 0.,
            "un second membre nul doit donner une solution nulle");
}

template <class Error>
void require_rejected(const AdjointCsrMatrix& matrix, const char* message) {
    try {
        (void)solve_cuda_adjoint(matrix, std::array{1., 0.});
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}
}  // namespace

int main() {
    try {
        check_transpose();
        require_rejected<std::invalid_argument>({{0, 1, 2}, {0, 2}, {1., 1.}},
                                                "colonne hors limites acceptée");
        require_rejected<std::invalid_argument>(
            {{0, 1, 2}, {0, 1}, {1., std::numeric_limits<double>::quiet_NaN()}},
            "coefficient non fini accepté");
        require_rejected<std::runtime_error>({{0, 2, 4}, {0, 1, 0, 1}, {1., 2., 2., 4.}},
                                             "système adjoint incompatible accepté");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
