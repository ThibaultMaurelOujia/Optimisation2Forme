#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include "pde/core/parallel.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/compressible_fv.hpp"
#include "pde/numerics/compressible_solver.hpp"
#include "pde/numerics/subgrid_scale.hpp"
#include "pde/physics/compressible_flow.hpp"

#if PDE_HAS_OPENMP
#include <omp.h>
#endif

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

pde::BoundaryConditionMap farfield_boundaries(const pde::Mesh2d& mesh) {
    pde::BoundaryConditionMap boundaries;
    for (const auto& [tag, name] : mesh.boundary_names) {
        static_cast<void>(name);
        boundaries.set(tag, pde::BoundaryCondition::Farfield);
    }
    return boundaries;
}

pde::Field<pde::compressible_component_count> smooth_solution(const pde::Mesh2d& mesh,
                                                              const pde::IdealGas& gas) {
    pde::Field<pde::compressible_component_count> solution(mesh.cell_count());
    for (pde::Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        const double x = mesh.cell_x[cell];
        const double y = mesh.cell_y[cell];
        const pde::PrimitiveState state{
            1.0 + 0.03 * std::sin(2.0 * x) * std::cos(3.0 * y),
            32.0 + 1.5 * x - 0.8 * y,
            -3.0 + 0.4 * x + 0.7 * y,
            101325.0 + 120.0 * std::cos(x + 0.5 * y),
        };
        solution.set_value(cell, pde::primitive_to_conservative(state, gas));
    }
    return solution;
}

pde::Field<pde::compressible_component_count> advance_with_threads(
    const pde::Mesh2d& mesh, const pde::IdealGas& gas,
    const pde::Field<pde::compressible_component_count>& initial_solution,
    std::size_t thread_count) {
    pde::configure_parallel_execution(thread_count);
#if PDE_HAS_OPENMP
    int observed = 0;
#pragma omp parallel
    {
#pragma omp single
        observed = omp_get_num_threads();
    }
    require(static_cast<std::size_t>(observed) == thread_count,
            "le nombre de threads actifs ne correspond pas à la demande");
#endif
    const pde::PrimitiveState reference{1.0, 32.0, -3.0, 101325.0};
    const pde::SubgridScaleProperties vreman{pde::SubgridScaleModel::Vreman, 0.07, 0.7};
    pde::CompressibleFiniteVolumeOperator spatial_operator(
        mesh, gas, {1.8e-5, 0.72}, farfield_boundaries(mesh), reference, vreman);
    pde::CompressibleSolver solver(mesh, std::move(spatial_operator), gas);
    solver.restore(initial_solution, {});
    for (std::size_t step = 0U; step < 3U; ++step) {
        solver.advance(2.0e-7);
    }
    return solver.solution();
}

void require_bitwise_equal(const pde::Field<pde::compressible_component_count>& actual,
                           const pde::Field<pde::compressible_component_count>& expected) {
    require(actual.size() == expected.size(), "tailles de solutions OpenMP différentes");
    for (std::size_t component = 0U; component < pde::compressible_component_count; ++component) {
        for (std::size_t cell = 0U; cell < actual.size(); ++cell) {
            require(std::bit_cast<std::uint64_t>(actual(component, cell)) ==
                        std::bit_cast<std::uint64_t>(expected(component, cell)),
                    "la solution OpenMP diffère de l'oracle séquentiel");
        }
    }
}

}  // namespace

int main() {
    try {
        const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(24U, 18U);
        const pde::IdealGas gas{};
        const auto initial_solution = smooth_solution(mesh, gas);
        const auto sequential = advance_with_threads(mesh, gas, initial_solution, 1U);
        if (!pde::openmp_available()) {
            std::cout << "OpenMP absent : oracle séquentiel seul vérifié\n";
            return 0;
        }
        for (const auto count : {4U, 6U, 8U}) {
            const auto parallel = advance_with_threads(mesh, gas, initial_solution, count);
            require(pde::parallel_thread_count() == count,
                    "le runtime OpenMP n'applique pas le nombre de threads demandé");
            require_bitwise_equal(parallel, sequential);
        }
        pde::configure_parallel_execution(1U);
        std::cout << "OpenMP : solution identique bit à bit pour 1, 4, 6 et 8 threads actifs\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Échec de reproductibilité OpenMP : " << error.what() << '\n';
        return 1;
    }
}
