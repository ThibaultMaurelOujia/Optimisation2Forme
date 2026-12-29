#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "pde/fem/cuda_cg.hpp"
#include "pde/fem/elasticity3d.hpp"

namespace {
using namespace pde;
using namespace pde::fem;

void small_system() {
    // Référence exacte [1/11, 7/11].
    const CsrMatrix matrix{2, {0, 2, 4}, {0, 1, 0, 1}, {4, 1, 1, 3}};
    const std::array<double, 2> rhs{1, 2};
    const auto result = solve_conjugate_gradient_cuda(matrix, rhs);
    if (!result.converged() || std::abs(result.solution[0] - 1.0 / 11.0) > 1e-12 ||
        std::abs(result.solution[1] - 7.0 / 11.0) > 1e-12)
        throw std::runtime_error("solution inexacte du système 2×2");
    const auto limited = solve_conjugate_gradient_cuda(matrix, rhs, {1, 1e-12, 0});
    if (limited.converged() || limited.iteration_count != 1)
        throw std::runtime_error("limite CG CUDA ignorée");
    const auto warm = solve_conjugate_gradient_cuda(matrix, rhs, {}, result.solution);
    if (!warm.converged() || warm.iteration_count != 0)
        throw std::runtime_error("estimation initiale CG CUDA ignorée");
}

void volume(Index layers) {
    // Nombre de ddl non divisible par la taille d'un bloc de réduction.
    const auto mesh = extrude_mesh(make_unit_square_triangular_mesh(7, 6), layers, 0.5);
    const auto count = static_cast<Index>(mesh.node_count());
    auto matrix = assemble_elasticity3d(mesh, {10, 0.25});
    auto rhs = assemble_body_force3d(mesh, {0, -1, 0});
    std::vector<DirichletConstraint> bc;
    for (Index i = 0; i < count; ++i) {
        for (Index k = 0; k < 3; ++k) {
            if (mesh.node_x[i] == 0 || (k == 2 && layers == 1)) bc.push_back({i + k * count, 0});
        }
    }
    apply_elasticity3d_constraints(mesh, matrix, rhs, bc);
    const ConjugateGradientOptions options{1000, 1e-11, 0};
    const auto cpu = solve_conjugate_gradient(matrix, rhs, options);
    const auto gpu = solve_conjugate_gradient_cuda(matrix, rhs, options);
    if (!cpu.converged() || !gpu.converged()) throw std::runtime_error("CG non convergé");
    std::vector<double> reaction(rhs.size());
    matrix.multiply(gpu.solution, reaction);
    double error = 0, reference = 0, residual = 0;
    for (std::size_t i = 0; i < rhs.size(); ++i) {
        error = std::hypot(error, cpu.solution[i] - gpu.solution[i]);
        reference = std::hypot(reference, cpu.solution[i]);
        residual = std::hypot(residual, reaction[i] - rhs[i]);
    }
    if (!(error <= 1e-8 * reference) || !(residual <= gpu.target_residual_norm))
        throw std::runtime_error("écart du CG volumique CPU/CUDA");
}
}  // namespace

int main() {
    try {
        small_system();
        volume(1);
        volume(3);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
