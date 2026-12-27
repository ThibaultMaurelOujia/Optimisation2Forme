#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pde/core/field.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/compressible_solver.hpp"
#include "pde/numerics/stationary_convergence.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(double actual, double expected, double tolerance, const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + " (attendu=" + std::to_string(expected) +
                                 ", obtenu=" + std::to_string(actual) + ")");
    }
}

pde::BoundaryConditionMap aerodynamic_square_boundaries() {
    pde::BoundaryConditionMap boundaries;
    boundaries.set(1, pde::BoundaryCondition::Farfield);
    boundaries.set(2, pde::BoundaryCondition::Farfield);
    boundaries.set(3, pde::BoundaryCondition::SlipWall);
    boundaries.set(4, pde::BoundaryCondition::Farfield);
    return boundaries;
}

pde::Mesh2d scaled_mesh(const pde::Mesh2d& source, double scale) {
    std::vector<double> node_x = source.node_x;
    std::vector<double> node_y = source.node_y;
    for (double& coordinate : node_x) {
        coordinate *= scale;
    }
    for (double& coordinate : node_y) {
        coordinate *= scale;
    }
    std::vector<std::vector<pde::Index>> cells;
    cells.reserve(source.cell_count());
    for (pde::Index cell = 0U; cell < source.cell_count(); ++cell) {
        const auto nodes = source.nodes_of_cell(cell);
        cells.emplace_back(nodes.begin(), nodes.end());
    }
    std::vector<pde::BoundaryEdge> boundaries;
    for (pde::Index face = 0U; face < source.face_count(); ++face) {
        if (source.face_neighbour[face] == pde::invalid_index) {
            boundaries.push_back({source.face_node_a[face], source.face_node_b[face],
                                  source.face_boundary_tag[face]});
        }
    }
    return pde::build_mesh_2d(std::move(node_x), std::move(node_y), cells, boundaries,
                              source.boundary_names);
}

pde::Field<pde::compressible_component_count> residual_with_prescribed_norms(
    const pde::Mesh2d& mesh, const pde::IdealGas& gas, const pde::AerodynamicReference& reference,
    const std::array<double, pde::compressible_component_count>& target_norms) {
    const double acoustic_speed = pde::sound_speed(reference.freestream, gas);
    const double convective_time = reference.reference_length / acoustic_speed;
    const double density = reference.freestream.density;
    const std::array<double, pde::compressible_component_count> scales{
        density, density * acoustic_speed, density * acoustic_speed,
        density * acoustic_speed * acoustic_speed};
    pde::Field<pde::compressible_component_count> residual(mesh.cell_count());
    for (std::size_t component = 0U; component < pde::compressible_component_count; ++component) {
        for (pde::Index cell = 0U; cell < mesh.cell_count(); ++cell) {
            residual(component, cell) = mesh.cell_area[cell] * target_norms[component] *
                                        scales[component] / convective_time;
        }
    }
    return residual;
}

void test_residual_normalization_invariance() {
    const pde::IdealGas gas{};
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(3U, 2U);
    const pde::PrimitiveState state{1.2, 40.0, -3.0, 101325.0};
    const pde::AerodynamicReference reference{state, 1.0};
    constexpr std::array<double, pde::compressible_component_count> target{1.0e-3, 2.0e-3, 3.0e-3,
                                                                           4.0e-3};
    const auto residual = residual_with_prescribed_norms(mesh, gas, reference, target);
    const auto norms = pde::compute_dimensionless_residual_norms(mesh, residual, gas, reference);
    for (std::size_t component = 0U; component < target.size(); ++component) {
        require_near(norms.component_l2[component], target[component], 2.0e-17,
                     "normalisation analytique du résidu incorrecte");
    }

    constexpr double geometric_scale = 7.5;
    const pde::Mesh2d enlarged_mesh = scaled_mesh(mesh, geometric_scale);
    pde::Field<pde::compressible_component_count> enlarged_residual(enlarged_mesh.cell_count());
    for (std::size_t component = 0U; component < pde::compressible_component_count; ++component) {
        for (pde::Index cell = 0U; cell < enlarged_mesh.cell_count(); ++cell) {
            enlarged_residual(component, cell) = geometric_scale * residual(component, cell);
        }
    }
    const pde::AerodynamicReference enlarged_reference{
        state, geometric_scale * reference.reference_length};
    const auto enlarged_norms = pde::compute_dimensionless_residual_norms(
        enlarged_mesh, enlarged_residual, gas, enlarged_reference);

    constexpr double thermodynamic_scale = 11.0;
    const pde::PrimitiveState scaled_state{thermodynamic_scale * state.density, state.velocity_x,
                                           state.velocity_y, thermodynamic_scale * state.pressure};
    const pde::AerodynamicReference scaled_reference{scaled_state, reference.reference_length};
    pde::Field<pde::compressible_component_count> scaled_residual(mesh.cell_count());
    for (std::size_t component = 0U; component < pde::compressible_component_count; ++component) {
        for (pde::Index cell = 0U; cell < mesh.cell_count(); ++cell) {
            scaled_residual(component, cell) = thermodynamic_scale * residual(component, cell);
        }
    }
    const auto scaled_norms =
        pde::compute_dimensionless_residual_norms(mesh, scaled_residual, gas, scaled_reference);
    for (std::size_t component = 0U; component < target.size(); ++component) {
        require_near(enlarged_norms.component_l2[component], norms.component_l2[component], 5.0e-17,
                     "la norme dépend de l'échelle géométrique");
        require_near(scaled_norms.component_l2[component], norms.component_l2[component], 5.0e-17,
                     "la norme dépend de l'échelle thermodynamique");
    }
}

pde::StationaryHistorySample synthetic_sample(std::uint64_t step, double residual,
                                              double lift_coefficient, double drag_coefficient) {
    pde::StationaryHistorySample sample;
    sample.accepted_step_count = step;
    sample.time = 0.1 * static_cast<double>(step);
    sample.residuals.component_l2.fill(residual);
    sample.loads.wall_face_count = 1U;
    sample.loads.total.lift_coefficient = lift_coefficient;
    sample.loads.total.drag_coefficient = drag_coefficient;
    return sample;
}

void test_oscillations_are_not_accepted() {
    pde::StationaryConvergenceOptions options;
    options.sampling_interval_steps = 1U;
    options.stability_window_size = 4U;
    options.residual_tolerance = 1.0e-6;
    options.lift_stability_tolerance = 1.0e-4;
    options.drag_stability_tolerance = 1.0e-4;
    pde::StationaryConvergenceMonitor force_monitor(options);
    for (std::uint64_t step = 1U; step <= 8U; ++step) {
        const double sign = (step & 1U) == 0U ? 1.0 : -1.0;
        require(!force_monitor.add_sample(
                    synthetic_sample(step, 1.0e-9, 0.01 * sign, 0.02 + 0.005 * sign)),
                "des forces oscillantes ont été déclarées stables");
    }

    pde::StationaryConvergenceMonitor residual_monitor(options);
    for (std::uint64_t step = 1U; step <= 8U; ++step) {
        const double residual = (step & 1U) == 0U ? 1.0e-9 : 1.0e-3;
        require(!residual_monitor.add_sample(synthetic_sample(step, residual, 0.2, 0.03)),
                "un résidu oscillant a été accepté sur son minimum instantané");
    }
}

void test_uniform_solver_converges_and_forwards_loads() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(5U, 4U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.2, 30.0, 0.0, 101325.0};
    pde::CompressibleFiniteVolumeOperator spatial_operator(mesh, gas, {0.0, 0.72},
                                                           aerodynamic_square_boundaries(), state);
    pde::CompressibleSolver solver(mesh, std::move(spatial_operator), gas);
    solver.initialize([state](pde::Vec2) { return state; });
    const pde::AerodynamicReference reference{state, 1.0};

    const auto forwarded_loads = solver.compute_aerodynamic_loads(reference);
    require(forwarded_loads.wall_face_count == 5U,
            "le solveur ne transmet pas les faces de paroi à l'intégrale de charges");
    const auto initial_residual = solver.compute_dimensionless_residual_norms(reference);
    require(initial_residual.maximum() < 1.0e-12,
            "l'état uniforme possède un résidu stationnaire non nul");

    pde::StationaryConvergenceOptions options;
    options.cfl = 0.2;
    options.maximum_steps = 4U;
    options.sampling_interval_steps = 1U;
    options.stability_window_size = 3U;
    options.residual_tolerance = 1.0e-10;
    options.lift_stability_tolerance = 1.0e-10;
    options.drag_stability_tolerance = 1.0e-10;
    const auto result = solver.run_until_stationary(options, reference);
    require(result.status == pde::StationaryRunStatus::Converged,
            "l'état uniforme n'est pas déclaré stationnaire");
    require(result.history.size() == options.stability_window_size,
            "l'historique uniforme ne contient pas la fenêtre complète");
    require(result.statistics.step_count == options.stability_window_size - 1U,
            "le solveur uniforme n'arrête pas dès la première fenêtre valide");
}

void test_non_stationary_solver_reaches_maximum_steps() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(6U, 5U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.2, 30.0, 0.0, 101325.0};
    pde::CompressibleFiniteVolumeOperator spatial_operator(mesh, gas, {0.0, 0.72},
                                                           aerodynamic_square_boundaries(), state);
    pde::CompressibleSolver solver(mesh, std::move(spatial_operator), gas);
    solver.initialize([state](pde::Vec2 point) {
        auto perturbed = state;
        const double dx = point.x - 0.4;
        const double dy = point.y - 0.55;
        perturbed.density *= 1.0 + 0.02 * std::exp(-(dx * dx + dy * dy) / 0.015);
        return perturbed;
    });

    pde::StationaryConvergenceOptions options;
    options.cfl = 0.15;
    options.maximum_steps = 2U;
    options.sampling_interval_steps = 1U;
    options.stability_window_size = 3U;
    options.residual_tolerance = 1.0e-14;
    options.lift_stability_tolerance = 1.0;
    options.drag_stability_tolerance = 1.0;
    const auto result = solver.run_until_stationary(options, pde::AerodynamicReference{state, 1.0});
    require(result.status == pde::StationaryRunStatus::MaximumStepsReached,
            "un champ non stationnaire a été déclaré convergé");
    require(result.statistics.step_count == options.maximum_steps,
            "le statut max_steps ne correspond pas au nombre de pas exécutés");
    require(std::any_of(result.history.begin(), result.history.end(),
                        [&](const auto& sample) {
                            return sample.residuals.maximum() > options.residual_tolerance;
                        }),
            "le cas non stationnaire ne contient aucun résidu au-dessus du seuil");
}

}  // namespace

int main() {
    try {
        test_residual_normalization_invariance();
        std::cout << "[OK] normalisation résiduelle et invariances d'échelle\n";
        test_oscillations_are_not_accepted();
        std::cout << "[OK] refus des oscillations de résidu et de forces\n";
        test_uniform_solver_converges_and_forwards_loads();
        std::cout << "[OK] état uniforme, forwarding des charges et arrêt convergé\n";
        test_non_stationary_solver_reaches_maximum_steps();
        std::cout << "[OK] statut max_steps du champ non stationnaire\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ECHEC] " << error.what() << '\n';
        return 1;
    }
}
