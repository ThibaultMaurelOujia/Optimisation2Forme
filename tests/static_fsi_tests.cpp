#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "pde/mesh/mesh.hpp"
#include "static_fsi.hpp"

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

pde::Mesh2d make_structural_square() {
    return pde::build_mesh_2d(
        {0.0, 1.0, 1.0, 0.0}, {0.0, 0.0, 1.0, 1.0}, {{0U, 1U, 2U}, {0U, 2U, 3U}},
        {{0U, 1U, 2}, {1U, 2U, 1}, {2U, 3U, 1}, {3U, 0U, 1}}, {{1, "Interface"}, {2, "Clamp"}});
}

std::vector<pde::WallFaceLoad> make_loads(const pde::Mesh2d& mesh, double scale) {
    std::vector<pde::WallFaceLoad> loads;
    for (pde::Index face = 0U; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] != pde::invalid_index) {
            continue;
        }
        const double x = mesh.face_x[face];
        const double y = mesh.face_y[face];
        loads.push_back({face, mesh.face_boundary_tag[face],
                         scale * pde::Vec2{0.4 + 0.2 * y, 1.0 + x},
                         scale * pde::Vec2{-0.05 * y, 0.03 * x}});
    }
    return loads;
}

void test_prepared_static_problem_tracks_two_load_frames() {
    const pde::Mesh2d mesh = make_structural_square();
    const std::vector<pde::WallFaceLoad> first_loads = make_loads(mesh, 1.0);
    pde::app::StaticFsiProblem problem(
        mesh, mesh, {70.0e9, 0.33, 0.2, pde::fem::PlaneElasticityModel::PlaneStress}, first_loads,
        1.0e-13);

    const pde::app::StaticFsiSolution first = problem.solve(first_loads);
    const pde::app::StaticFsiSolution second = problem.solve(make_loads(mesh, 2.0));
    require(problem.constrained_node_count() == 3U,
            "le groupe Clamp P2 ne bloque pas ses deux sommets et son milieu");
    require(problem.structural_space().node_count() == 9U && first.displacement.size() == 9U &&
                first.structural_force.size() == 9U,
            "le problème préparé n'utilise pas les ddl enrichis P2");
    require(problem.interface_map().face_pairs.size() == first_loads.size(),
            "la bijection d'interface préparée est incomplète");
    require(first.transfer.maximum_endpoint_gap == 0.0,
            "deux maillages identiques présentent un écart d'interface");

    const double first_displacement = pde::app::maximum_displacement(first.displacement);
    const double second_displacement = pde::app::maximum_displacement(second.displacement);
    const double first_stress =
        *std::max_element(first.cell_fields.von_mises.begin(), first.cell_fields.von_mises.end());
    const double second_stress =
        *std::max_element(second.cell_fields.von_mises.begin(), second.cell_fields.von_mises.end());
    const double first_cell_displacement =
        *std::max_element(first.cell_fields.displacement_magnitude.begin(),
                          first.cell_fields.displacement_magnitude.end());
    const double second_cell_displacement =
        *std::max_element(second.cell_fields.displacement_magnitude.begin(),
                          second.cell_fields.displacement_magnitude.end());
    require(first_displacement > 0.0 && first_stress > 0.0,
            "le problème structurel préparé produit un champ trivial");
    require_near(second_displacement, 2.0 * first_displacement, 2.0e-8 * second_displacement,
                 "le déplacement ne suit pas la linéarité du chargement");
    require_near(second_stress, 2.0 * first_stress, 2.0e-8 * second_stress,
                 "von Mises ne suit pas la linéarité du chargement");
    require(first_cell_displacement > 0.0, "le déplacement cellulaire affichable reste trivial");
    require_near(second_cell_displacement, 2.0 * first_cell_displacement,
                 2.0e-8 * second_cell_displacement,
                 "le déplacement cellulaire ne suit pas la linéarité du chargement");
    require(second.conjugate_gradient_iteration_count <= first.conjugate_gradient_iteration_count,
            "la reprise CG de l'image précédente n'aide pas le second instantané");
}

}  // namespace

int main() {
    try {
        test_prepared_static_problem_tracks_two_load_frames();
        std::cout << "FSI statique préparée : 1 groupe de tests réussi\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Échec du test FSI statique préparé : " << error.what() << '\n';
        return 1;
    }
}
