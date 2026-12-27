#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "pde/core/field.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/aerodynamic_loads.hpp"
#include "pde/numerics/compressible_fv.hpp"
#include "pde/numerics/reconstruction.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(double actual, double expected, double tolerance, const std::string& message) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + " (attendu=" + std::to_string(expected) +
                                 ", obtenu=" + std::to_string(actual) + ")");
    }
}

pde::BoundaryConditionMap square_boundaries(pde::BoundaryCondition left,
                                            pde::BoundaryCondition right,
                                            pde::BoundaryCondition bottom,
                                            pde::BoundaryCondition top);
pde::Field<pde::compressible_component_count> uniform_solution(const pde::Mesh2d& mesh,
                                                               const pde::PrimitiveState& state,
                                                               const pde::IdealGas& gas);

void test_uniform_reference_pressure_is_removed_face_by_face() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(4U, 3U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.3, 3.0, -1.0, 17.0};
    pde::CompressibleFiniteVolumeOperator spatial_operator(
        mesh, gas, {0.0, 0.72},
        square_boundaries(pde::BoundaryCondition::SlipWall, pde::BoundaryCondition::SlipWall,
                          pde::BoundaryCondition::SlipWall, pde::BoundaryCondition::SlipWall),
        state);
    const auto solution = uniform_solution(mesh, state, gas);
    std::vector<pde::WallFaceLoad> loads = spatial_operator.compute_wall_face_loads(solution);

    pde::subtract_uniform_reference_pressure(mesh, state.pressure, loads);
    for (const pde::WallFaceLoad& load : loads) {
        require_near(load.pressure_force.x, 0.0, 2.0e-14,
                     "la pression de référence laisse une charge x locale");
        require_near(load.pressure_force.y, 0.0, 2.0e-14,
                     "la pression de référence laisse une charge y locale");
        require_near(load.viscous_force.x, 0.0, 0.0,
                     "la correction de pression modifie la viscosité x");
        require_near(load.viscous_force.y, 0.0, 0.0,
                     "la correction de pression modifie la viscosité y");
    }

    bool rejected = false;
    try {
        pde::subtract_uniform_reference_pressure(mesh, -1.0, loads);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une pression de référence négative a été acceptée");
}

pde::BoundaryConditionMap square_boundaries(pde::BoundaryCondition left,
                                            pde::BoundaryCondition right,
                                            pde::BoundaryCondition bottom,
                                            pde::BoundaryCondition top) {
    pde::BoundaryConditionMap boundaries;
    boundaries.set(1, left);
    boundaries.set(2, right);
    boundaries.set(3, bottom);
    boundaries.set(4, top);
    return boundaries;
}

pde::Field<pde::compressible_component_count> uniform_solution(const pde::Mesh2d& mesh,
                                                               const pde::PrimitiveState& state,
                                                               const pde::IdealGas& gas) {
    pde::Field<pde::compressible_component_count> solution(mesh.cell_count());
    const pde::ConservativeState conservative = pde::primitive_to_conservative(state, gas);
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        solution.set_value(cell, conservative);
    }
    return solution;
}

void test_uniform_pressure_on_closed_contour() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(4U, 3U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.3, 3.0, -1.0, 17.0};
    pde::CompressibleFiniteVolumeOperator spatial_operator(
        mesh, gas, {0.0, 0.72},
        square_boundaries(pde::BoundaryCondition::SlipWall, pde::BoundaryCondition::SlipWall,
                          pde::BoundaryCondition::SlipWall, pde::BoundaryCondition::SlipWall),
        state);
    const auto solution = uniform_solution(mesh, state, gas);
    const pde::AerodynamicLoads loads =
        spatial_operator.compute_aerodynamic_loads(solution, pde::AerodynamicReference{state, 0.8});

    require(loads.wall_face_count == 14U, "nombre de faces du contour fermé incorrect");
    require_near(loads.pressure.force.x, 0.0, 1.0e-13,
                 "une pression uniforme crée une force horizontale sur un contour fermé");
    require_near(loads.pressure.force.y, 0.0, 1.0e-13,
                 "une pression uniforme crée une force verticale sur un contour fermé");
    require_near(loads.viscous.force.x, 0.0, 1.0e-15,
                 "une viscosité nulle crée une force visqueuse horizontale");
    require_near(loads.viscous.force.y, 0.0, 1.0e-15,
                 "une viscosité nulle crée une force visqueuse verticale");
    require_near(loads.total.drag_coefficient, 0.0, 1.0e-14,
                 "la traînée du contour uniforme n'est pas nulle");
    require_near(loads.total.lift_coefficient, 0.0, 1.0e-14,
                 "la portance du contour uniforme n'est pas nulle");
}

void test_wall_sign_and_incident_flow_projection() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(4U, 4U);
    const pde::IdealGas gas{};
    constexpr double angle = std::numbers::pi / 6.0;
    const pde::PrimitiveState state{2.0, 4.0 * std::cos(angle), 4.0 * std::sin(angle), 10.0};
    pde::CompressibleFiniteVolumeOperator spatial_operator(
        mesh, gas, {0.0, 0.72},
        square_boundaries(pde::BoundaryCondition::SlipWall, pde::BoundaryCondition::SlipWall,
                          pde::BoundaryCondition::SlipWall, pde::BoundaryCondition::SlipWall),
        state);
    const auto solution = uniform_solution(mesh, state, gas);
    constexpr std::array<std::int32_t, 1U> bottom_tag{3};
    const pde::AerodynamicLoads loads = spatial_operator.compute_aerodynamic_loads(
        solution, pde::AerodynamicReference{state, 2.0}, bottom_tag);
    const std::vector<pde::WallFaceLoad> face_loads =
        spatial_operator.compute_wall_face_loads(solution, bottom_tag);

    constexpr double reference_force = 32.0;
    require(loads.wall_face_count == 4U, "le filtre de tag n'isole pas la paroi basse");
    require(face_loads.size() == loads.wall_face_count,
            "les charges distribuées ne couvrent pas les faces intégrées");
    pde::Vec2 distributed_force{};
    for (const pde::WallFaceLoad& face_load : face_loads) {
        require(face_load.boundary_tag == bottom_tag.front(),
                "une charge distribuée porte le mauvais tag");
        distributed_force = distributed_force + face_load.total_force();
    }
    require_near(distributed_force.x, loads.total.force.x, 1.0e-13,
                 "les charges de face ne conservent pas la force horizontale");
    require_near(distributed_force.y, loads.total.force.y, 1.0e-13,
                 "les charges de face ne conservent pas la force verticale");
    require_near(loads.pressure.force.x, 0.0, 1.0e-13,
                 "la paroi horizontale produit une force tangentielle de pression");
    require_near(loads.pressure.force.y, -10.0, 1.0e-12,
                 "le signe de la force de pression sur la paroi basse est incorrect");
    require_near(loads.total.drag_coefficient, -5.0 / reference_force, 1.0e-13,
                 "projection de traînée incorrecte à incidence non nulle");
    require_near(loads.total.lift_coefficient, -10.0 * std::cos(angle) / reference_force, 1.0e-13,
                 "projection de portance incorrecte à incidence non nulle");
}

void test_linear_couette_wall_traction() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(6U, 6U);
    const pde::IdealGas gas{};
    constexpr double density = 1.3;
    constexpr double pressure = 100.0;
    constexpr double shear_rate = 2.5;
    constexpr double dynamic_viscosity = 0.4;
    const pde::PrimitiveState reference_state{density, 3.0, 0.0, pressure};
    pde::CompressibleFiniteVolumeOperator spatial_operator(
        mesh, gas, {dynamic_viscosity, 0.72},
        square_boundaries(
            pde::BoundaryCondition::Extrapolation, pde::BoundaryCondition::Extrapolation,
            pde::BoundaryCondition::AdiabaticNoSlipWall, pde::BoundaryCondition::Extrapolation),
        reference_state);

    pde::Field<pde::compressible_component_count> solution(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const double mean_y = mesh.cell_y[cell];
        const double mean_y_squared = mean_y * mean_y + mesh.cell_moment_yy[cell];
        const double mean_momentum_x = density * shear_rate * mean_y;
        const double mean_total_energy = pressure / (gas.heat_capacity_ratio - 1.0) +
                                         0.5 * density * shear_rate * shear_rate * mean_y_squared;
        solution.set_value(cell, {density, mean_momentum_x, 0.0, mean_total_energy});
    }

    constexpr std::array<std::int32_t, 1U> bottom_tag{3};
    const pde::AerodynamicLoads loads = spatial_operator.compute_aerodynamic_loads(
        solution, pde::AerodynamicReference{reference_state, 1.0}, bottom_tag);

    require(loads.wall_face_count == 6U, "nombre de faces Couette incorrect");
    require_near(loads.viscous.force.x, dynamic_viscosity * shear_rate, 2.0e-12,
                 "traction tangentielle de Couette incorrecte");
    require_near(loads.viscous.force.y, 0.0, 2.0e-12,
                 "Couette crée une traction visqueuse normale");
    require_near(loads.pressure.force.x, 0.0, 2.0e-12,
                 "Couette crée une force de pression tangentielle");
    require_near(loads.pressure.force.y, -pressure, 2.0e-11,
                 "force de pression Couette incorrecte");
}

void test_invalid_reference_and_empty_wall_selection_are_rejected() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(3U, 3U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.0, 2.0, 0.0, 10.0};
    pde::CompressibleFiniteVolumeOperator spatial_operator(
        mesh, gas, {0.0, 0.72},
        square_boundaries(pde::BoundaryCondition::SlipWall, pde::BoundaryCondition::SlipWall,
                          pde::BoundaryCondition::SlipWall, pde::BoundaryCondition::SlipWall),
        state);
    const auto solution = uniform_solution(mesh, state, gas);

    bool rejected = false;
    try {
        static_cast<void>(spatial_operator.compute_aerodynamic_loads(
            solution, pde::AerodynamicReference{{1.0, 0.0, 0.0, 10.0}, 1.0}));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une vitesse aérodynamique de référence nulle a été acceptée");

    rejected = false;
    constexpr std::array<std::int32_t, 1U> absent_tag{99};
    try {
        static_cast<void>(spatial_operator.compute_aerodynamic_loads(
            solution, pde::AerodynamicReference{state, 1.0}, absent_tag));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une sélection sans face de paroi a produit des coefficients nuls");

    rejected = false;
    try {
        static_cast<void>(spatial_operator.aerodynamic_face_state_stencils(absent_tag));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une sélection sans face de paroi a produit un graphe vide");
}

void test_state_stencils_cover_residual_and_wall_loads() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(8U, 6U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState reference{1.1, 2.0, 0.1, 12.0};
    pde::SubgridScaleProperties subgrid;
    subgrid.model = pde::SubgridScaleModel::Vreman;
    pde::CompressibleFiniteVolumeOperator spatial_operator(
        mesh, gas, {0.01, 0.72},
        square_boundaries(pde::BoundaryCondition::Farfield, pde::BoundaryCondition::Extrapolation,
                          pde::BoundaryCondition::AdiabaticNoSlipWall,
                          pde::BoundaryCondition::SlipWall),
        reference, subgrid);

    pde::Field<pde::compressible_component_count> solution(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto [x, y] = mesh.cell_center(cell);
        const pde::PrimitiveState state{
            1.1 + 0.05 * std::sin(5.0 * x + 3.0 * y), 1.8 + 0.3 * std::sin(3.0 * x - 5.0 * y),
            0.1 + 0.2 * std::cos(6.0 * x + 3.0 * y), 13.0 + 1.0 * std::sin(7.0 * x + 3.0 * y)};
        solution.set_value(cell, pde::primitive_to_conservative(state, gas));
    }
    pde::Field<pde::compressible_component_count> reference_residual(mesh.cell_count());
    pde::Field<pde::compressible_component_count> residual(mesh.cell_count());
    spatial_operator.compute(solution, reference_residual);
    require(spatial_operator.last_subgrid_scale_diagnostics().active_cell_count > 0U,
            "la fixture ne sollicite pas la viscosité SGS");
    constexpr std::array<std::int32_t, 2U> tags{4, 3};
    const auto reference_faces = spatial_operator.compute_wall_face_loads(solution, tags);
    const auto residual_stencil = spatial_operator.residual_state_stencil();
    const auto wall_stencils = spatial_operator.aerodynamic_face_state_stencils(tags);
    require(spatial_operator.aerodynamic_face_state_stencils() == wall_stencils,
            "la sélection des deux parois diffère de la sélection implicite");
    require(residual_stencil.size() == mesh.cell_count(), "nombre de stencils résiduels erroné");
    require(wall_stencils.size() == reference_faces.size(), "nombre de stencils de force erroné");
    constexpr std::array<std::int32_t, 1U> bottom_tag{3};
    std::vector<std::vector<pde::Index>> bottom_stencils;
    for (std::size_t wall = 0U; wall < reference_faces.size(); ++wall) {
        if (reference_faces[wall].boundary_tag == bottom_tag.front()) {
            bottom_stencils.push_back(wall_stencils[wall]);
        }
    }
    require(spatial_operator.aerodynamic_face_state_stencils(bottom_tag) == bottom_stencils,
            "les stencils de force ne préservent pas le filtre par tag");
    const auto check_stencil = [&](const std::vector<pde::Index>& stencil, pde::Index owner) {
        require(
            std::ranges::is_sorted(stencil) && std::ranges::adjacent_find(stencil) == stencil.end(),
            "un stencil contient des indices non triés ou dupliqués");
        require(std::ranges::binary_search(stencil, owner) && stencil.back() < mesh.cell_count(),
                "un stencil ne contient pas sa cellule ou contient un indice hors domaine");
        require(stencil.size() < mesh.cell_count(), "un stencil dense masque une régression");
    };
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        check_stencil(residual_stencil[cell], cell);
    }
    for (std::size_t wall = 0U; wall < reference_faces.size(); ++wall) {
        const pde::Index owner = mesh.face_owner[reference_faces[wall].face];
        check_stencil(wall_stencils[wall], owner);
        require(std::ranges::includes(residual_stencil[owner], wall_stencils[wall]),
                "une force utilise une dépendance absente du résidu voisin");
    }

    const pde::QuadraticCellAverageGradient quadratic_stencils(mesh);
    bool saw_limiter_dependency = false;
    for (pde::Index perturbed_cell = 0; perturbed_cell < mesh.cell_count(); ++perturbed_cell) {
        for (std::size_t component = 0; component < pde::compressible_component_count;
             ++component) {
            double& value = solution(component, perturbed_cell);
            const double original = value;
            value += 1.0e-3;
            spatial_operator.compute(solution, residual);
            const auto faces = spatial_operator.compute_wall_face_loads(solution, tags);
            value = original;

            for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
                if (residual.value(cell) != reference_residual.value(cell)) {
                    require(std::ranges::binary_search(residual_stencil[cell], perturbed_cell),
                            "une perturbation affecte un résidu en dehors de son stencil");
                }
            }
            for (std::size_t wall = 0U; wall < faces.size(); ++wall) {
                const auto& changed = faces[wall];
                const auto& original_load = reference_faces[wall];
                const bool pressure_changed =
                    changed.pressure_force.x != original_load.pressure_force.x ||
                    changed.pressure_force.y != original_load.pressure_force.y;
                const bool viscous_changed =
                    changed.viscous_force.x != original_load.viscous_force.x ||
                    changed.viscous_force.y != original_load.viscous_force.y;
                if (pressure_changed || viscous_changed) {
                    require(std::ranges::binary_search(wall_stencils[wall], perturbed_cell),
                            "une perturbation affecte une force en dehors de son stencil");
                }
                const pde::Index owner = mesh.face_owner[changed.face];
                const auto quadratic_stencil = quadratic_stencils.stencil(owner);
                if (pressure_changed && perturbed_cell != owner &&
                    std::ranges::find(quadratic_stencil, perturbed_cell) ==
                        quadratic_stencil.end()) {
                    saw_limiter_dependency = true;
                }
            }
        }
    }
    require(saw_limiter_dependency, "la fixture ne sollicite pas le stencil étendu du limiteur");
}

}  // namespace

int main() {
    try {
        test_uniform_pressure_on_closed_contour();
        std::cout << "[OK] pression uniforme sur contour fermé\n";
        test_uniform_reference_pressure_is_removed_face_by_face();
        std::cout << "[OK] retrait local de la pression uniforme de référence\n";
        test_wall_sign_and_incident_flow_projection();
        std::cout << "[OK] signe et projection dans le repère du courant\n";
        test_linear_couette_wall_traction();
        std::cout << "[OK] traction visqueuse de Couette linéaire\n";
        test_invalid_reference_and_empty_wall_selection_are_rejected();
        std::cout << "[OK] rejet des références et sélections invalides\n";
        test_state_stencils_cover_residual_and_wall_loads();
        std::cout << "[OK] stencils du résidu et des charges de paroi\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ECHEC] " << error.what() << '\n';
        return 1;
    }
}
