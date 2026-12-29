#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "pde/core/parallel.hpp"
#include "pde/fem/cuda_cg.hpp"
#include "pde/volume/flow.hpp"

// Contrôle minimal de chargement des deux familles de noyaux. Aucun chronométrage.
int main() {
    using namespace pde;
    using namespace pde::volume;
    try {
        configure_parallel_execution(1);
        const auto m = extrude_mesh(make_unit_square_triangular_mesh(1, 1), 2, 1.0);
        Boundaries bc;
        for (const auto& item : m.boundary_names) bc.emplace(item.first, Boundary::Symmetry);
        Settings p;
        p.reference.u = 0;
        p.gas.mu = 1.8e-5;
        std::vector<State> initial(m.cell_count(), conservative(p.reference, p.gas));
        initial[0].energy *= 1.001;
        const auto device = solve_cuda(m, bc, p, initial, 1);
        if (!std::isfinite(device.time) || device.time <= 0 || std::abs(device.cells[0].mz) < 1e-10)
            throw std::runtime_error("absence de réponse volumique");
        for (const auto v : device.cells) {
            if (!valid(primitive(v, p.gas))) throw std::runtime_error("état CUDA non physique");
        }
        const fem::CsrMatrix a{2, {0, 2, 4}, {0, 1, 0, 1}, {4, 1, 1, 3}};
        const std::array<double, 2> b{1, 2};
        const auto result = fem::solve_conjugate_gradient_cuda(a, b);
        if (!result.converged() || !(std::abs(result.solution[0] - 1.0 / 11.0) < 1.e-12) ||
            !(std::abs(result.solution[1] - 7.0 / 11.0) < 1.e-12))
            throw std::runtime_error("échec du CG CUDA minimal");
        std::cout << "CUDA OK : 4 prismes, 1 pas CFD et 1 système CSR 2x2\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
