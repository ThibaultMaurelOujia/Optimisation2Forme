#include <array>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "pde/optimization/discrete_adjoint.hpp"

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Exception, typename Callback>
void require_throw(Callback callback, std::string_view expected_message) {
    try {
        callback();
    } catch (const Exception& error) {
        require(std::string_view(error.what()).find(expected_message) != std::string_view::npos,
                "message d'erreur adjoint inattendu");
        return;
    }
    throw std::runtime_error("le système adjoint aurait dû échouer");
}

void check_adjoint_gradient() {
    // R(U, x) = A U - x b, b = [2, -1]. Résolution exacte du système direct.
    const pde::AdjointCsrMatrix matrix{{0U, 2U, 4U}, {0U, 1U, 0U, 1U}, {2.0, -3.0, 4.0, 1.0}};
    const auto objective = [](double x) {
        const double u0 = -x / 14.0;
        const double u1 = -10.0 * x / 14.0;
        return 0.5 * u0 * u0 + 2.0 * u1 + std::sin(x);
    };
    constexpr double central_design = 0.4;
    const std::array d_objective_d_state{-central_design / 14.0, 2.0};
    const auto result = pde::solve_discrete_adjoint(matrix, d_objective_d_state);
    const double adjoint_gradient =
        std::cos(central_design) + 2.0 * result.lambda[0] - result.lambda[1];
    constexpr double h = 1.0e-5;
    const double central_gradient =
        (objective(central_design + h) - objective(central_design - h)) / (2.0 * h);
    require(std::abs(adjoint_gradient - central_gradient) < 3.0e-10,
            "gradient adjoint différent de la différence finie du problème exact");
    require(result.relative_residual < 1.0e-13, "résidu adjoint trop grand sur le problème exact");
}

void check_restarted_gmres() {
    // Le stencil non symétrique à cinq points impose un remplissage hors
    // motif lors du LU exact. Il sollicite plusieurs cycles ILU(0)-GMRES(2).
    constexpr pde::Index width = 8U;
    constexpr pde::Index dimension = width * width;
    pde::AdjointCsrMatrix matrix;
    matrix.row_offsets.push_back(0U);
    const auto append = [&matrix](pde::Index column, double value) {
        matrix.columns.push_back(column);
        matrix.values.push_back(value);
    };
    for (pde::Index row = 0U; row < dimension; ++row) {
        const double scale = row % 2U == 0U ? 1.0e3 : 1.0e-2;
        if (row >= width) {
            append(row - width, -0.5 * scale);
        }
        if (row % width != 0U) {
            append(row - 1U, -1.1 * scale);
        }
        append(row, 4.0 * scale);
        if (row % width + 1U < width) {
            append(row + 1U, -0.4 * scale);
        }
        if (row + width < dimension) {
            append(row + width, -0.8 * scale);
        }
        matrix.row_offsets.push_back(matrix.values.size());
    }
    std::vector<double> expected(dimension);
    std::vector<double> rhs(dimension, 0.0);
    for (std::size_t row = 0U; row < dimension; ++row) {
        expected[row] = (1.0 + static_cast<double>(row % 12U)) / (row % 2U == 0U ? 1.0e3 : 1.0e-2);
        for (auto entry = matrix.row_offsets[row]; entry < matrix.row_offsets[row + 1U]; ++entry) {
            rhs[matrix.columns[entry]] += expected[row] * matrix.values[entry];
        }
    }

    const auto result = pde::solve_discrete_adjoint(matrix, rhs, {2U, 100U, 1.0e-11});
    const auto filled = pde::solve_discrete_adjoint(matrix, rhs, {2U, 100U, 1.e-11, true});
    require(filled.relative_residual <= 1.e-11 && filled.iterations < result.iterations,
            "résidu ou efficacité de ILU(1) incorrect sur le stencil à cinq points");
    for (std::size_t row = 0; row < dimension; ++row) {
        require(std::abs(filled.lambda[row] / expected[row] - 1.) < 1.e-8,
                "le remplissage modifie la solution du système original");
    }
    require(result.iterations > 2U, "le test n'a pas exercé de redémarrage GMRES");
    require(result.relative_residual <= 1.0e-11, "tolérance du vrai résidu GMRES non respectée");
    for (std::size_t row = 0U; row < dimension; ++row) {
        require(std::abs(result.lambda[row] / expected[row] - 1.0) < 1.0e-8,
                "solution GMRES redémarrée différente du vecteur manufacturé");
    }
    require_throw<std::runtime_error>(
        [&] {
            static_cast<void>(pde::solve_discrete_adjoint(matrix, rhs, {1U, 1U, 1.0e-11}));
        },
        "non convergé");
}

void check_contracts() {
    const pde::AdjointCsrMatrix matrix{{0U, 1U, 2U}, {1U, 0U}, {2.0, 3.0}};
    const std::array rhs{6.0, 8.0};
    // Le motif sans diagonale doit rester utilisable en GMRES sans ILU.
    const auto result = pde::solve_discrete_adjoint(matrix, rhs);
    require(std::abs(result.lambda[0] - 4.0) < 1.0e-13, "première inconnue adjointe incorrecte");
    require(std::abs(result.lambda[1] - 2.0) < 1.0e-13, "seconde inconnue adjointe incorrecte");
    const auto zero = pde::solve_discrete_adjoint(matrix, std::array{0.0, 0.0});
    require(zero.lambda == std::vector<double>{0.0, 0.0} && zero.iterations == 0U &&
                zero.relative_residual == 0.0,
            "le système adjoint homogène ne rend pas la solution nulle");

    const auto exact = pde::solve_direct_adjoint(
        matrix, rhs,
        [](const pde::AdjointCsrMatrix& a, std::span<const double> b, std::span<double> x) {
            require(a.values[0] == 1. && a.values[1] == 1. && b[0] == 2. && b[1] == 4.,
                    "transposée mal équilibrée");
            x[0] = b[1];
            x[1] = b[0];
        });
    require(exact.lambda == std::vector<double>{4., 2.} && exact.relative_residual == 0.,
            "adjoint direct incorrect");
    require_throw<std::runtime_error>(
        [&] {
            static_cast<void>(pde::solve_direct_adjoint(
                matrix, rhs,
                [](const pde::AdjointCsrMatrix&, std::span<const double>, std::span<double>) {}));
        },
        "résidu relatif vrai");
    const pde::AdjointCsrMatrix unsorted{{0U, 2U, 2U}, {1U, 0U}, {2.0, 3.0}};
    require_throw<std::invalid_argument>(
        [&] { static_cast<void>(pde::solve_discrete_adjoint(unsorted, rhs)); }, "colonnes");
    const pde::AdjointCsrMatrix nonfinite{
        {0U, 1U, 2U}, {1U, 0U}, {2.0, std::numeric_limits<double>::infinity()}};
    require_throw<std::invalid_argument>(
        [&] { static_cast<void>(pde::solve_discrete_adjoint(nonfinite, rhs)); }, "non fini");
    const pde::AdjointCsrMatrix singular{{0U, 1U, 2U}, {0U, 0U}, {2.0, 3.0}};
    require_throw<std::runtime_error>(
        [&] { static_cast<void>(pde::solve_discrete_adjoint(singular, rhs)); }, "colonne nulle");
}

}  // namespace

int main() {
    try {
        check_adjoint_gradient();
        check_restarted_gmres();
        check_contracts();
    } catch (const std::exception& error) {
        std::cerr << "Échec vérification de l'adjoint discret : " << error.what() << '\n';
        return 1;
    }
    std::cout << "Système transposé, gradient et contrats GMRES vérifiés\n";
    return 0;
}
