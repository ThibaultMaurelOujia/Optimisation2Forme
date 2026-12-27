#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pde/coupling/fluid_structure.hpp"
#include "pde/fem/linear_elasticity.hpp"
#include "pde/mesh/mesh.hpp"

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

std::vector<pde::WallFaceLoad> make_boundary_loads(const pde::Mesh2d& mesh);

void test_nonfinite_total_load_is_rejected() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(2U, 2U);
    std::vector<pde::WallFaceLoad> loads = make_boundary_loads(mesh);
    loads.front().pressure_force.x = std::numeric_limits<double>::max();
    loads.front().viscous_force.x = std::numeric_limits<double>::max();

    bool rejected = false;
    try {
        static_cast<void>(pde::transfer_conformal_wall_loads(mesh, loads, mesh));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une force totale non finie a été acceptée");
}

std::vector<pde::WallFaceLoad> make_boundary_loads(const pde::Mesh2d& mesh) {
    std::vector<pde::WallFaceLoad> loads;
    for (pde::Index face = 0; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] != pde::invalid_index) {
            continue;
        }
        const double x = mesh.face_x[face];
        const double y = mesh.face_y[face];
        loads.push_back(
            {face, mesh.face_boundary_tag[face], {1.0 + x, -2.0 + y}, {0.1 * y, -0.2 * x}});
    }
    return loads;
}

pde::Mesh2d translated_copy(const pde::Mesh2d& source, double translation_x) {
    std::vector<double> node_x = source.node_x;
    for (double& x : node_x) {
        x += translation_x;
    }
    std::vector<std::vector<pde::Index>> cells;
    cells.reserve(source.cell_count());
    for (pde::Index cell = 0; cell < source.cell_count(); ++cell) {
        const auto nodes = source.nodes_of_cell(cell);
        cells.emplace_back(nodes.begin(), nodes.end());
    }
    std::vector<pde::BoundaryEdge> boundaries;
    for (pde::Index face = 0; face < source.face_count(); ++face) {
        if (source.face_neighbour[face] == pde::invalid_index) {
            boundaries.push_back({source.face_node_a[face], source.face_node_b[face],
                                  source.face_boundary_tag[face]});
        }
    }
    return pde::build_mesh_2d(std::move(node_x), source.node_y, cells, boundaries,
                              source.boundary_names);
}

void test_conformal_transfer_conserves_force_and_moment() {
    const pde::Mesh2d fluid_mesh = pde::make_unit_square_triangular_mesh(3U, 2U);
    const pde::Mesh2d structural_mesh = translated_copy(fluid_mesh, 0.0);
    const std::vector<pde::WallFaceLoad> loads = make_boundary_loads(fluid_mesh);

    const pde::ConformalLoadTransferResult transfer =
        pde::transfer_conformal_wall_loads(fluid_mesh, loads, structural_mesh, {}, 1.0e-13);

    require(transfer.matched_face_count == loads.size(),
            "le transfert n'a pas apparié toute l'interface");
    require_near(transfer.maximum_endpoint_gap, 0.0, 0.0,
                 "une interface identique présente un écart géométrique");
    require_near(transfer.structural_force.x, transfer.fluid_force.x, 1.0e-13,
                 "la résultante x n'est pas conservée");
    require_near(transfer.structural_force.y, transfer.fluid_force.y, 1.0e-13,
                 "la résultante y n'est pas conservée");
    require_near(transfer.structural_moment_z, transfer.fluid_moment_z, 1.0e-13,
                 "le moment z n'est pas conservé");
}

void test_cached_interface_map_reuses_the_exact_bijection() {
    const pde::Mesh2d fluid_mesh = pde::make_unit_square_triangular_mesh(3U, 2U);
    const pde::Mesh2d structural_mesh = translated_copy(fluid_mesh, 0.0);
    const std::vector<pde::WallFaceLoad> first_loads = make_boundary_loads(fluid_mesh);
    const pde::ConformalInterfaceMap interface_map =
        pde::build_conformal_interface_map(fluid_mesh, first_loads, structural_mesh, {}, 1.0e-13);

    std::vector<pde::WallFaceLoad> second_loads = first_loads;
    for (pde::WallFaceLoad& load : second_loads) {
        load.pressure_force = 2.0 * load.pressure_force;
        load.viscous_force = 2.0 * load.viscous_force;
    }
    const pde::ConformalLoadTransferResult cached = pde::transfer_conformal_wall_loads(
        fluid_mesh, second_loads, structural_mesh, interface_map);
    const pde::ConformalLoadTransferResult rebuilt =
        pde::transfer_conformal_wall_loads(fluid_mesh, second_loads, structural_mesh, {}, 1.0e-13);

    require(interface_map.face_pairs.size() == first_loads.size(),
            "l'appariement mis en cache est incomplet");
    require_near(cached.structural_force.x, rebuilt.structural_force.x, 0.0,
                 "le cache modifie la force x transférée");
    require_near(cached.structural_force.y, rebuilt.structural_force.y, 0.0,
                 "le cache modifie la force y transférée");
    require_near(cached.structural_moment_z, rebuilt.structural_moment_z, 0.0,
                 "le cache modifie le moment transféré");

    std::reverse(second_loads.begin(), second_loads.end());
    bool reordered_loads_rejected = false;
    try {
        static_cast<void>(pde::transfer_conformal_wall_loads(fluid_mesh, second_loads,
                                                             structural_mesh, interface_map));
    } catch (const std::invalid_argument&) {
        reordered_loads_rejected = true;
    }
    require(reordered_loads_rejected,
            "un ordre de faces différent a réutilisé un appariement invalide");
}

void test_quadratic_interface_uses_consistent_edge_weights() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(1U, 1U);
    std::vector<pde::WallFaceLoad> loads = make_boundary_loads(mesh);
    for (pde::WallFaceLoad& load : loads) {
        load.pressure_force = {};
        load.viscous_force = {};
    }
    loads.front().pressure_force = {6.0, 12.0};
    const pde::ConformalInterfaceMap interface_map =
        pde::build_conformal_interface_map(mesh, loads, mesh, {}, 1.0e-13);
    const pde::fem::TriangleP2Space space = pde::fem::make_triangle_p2_space(mesh);
    const pde::ConformalLoadTransferResult transfer = pde::transfer_conformal_wall_loads_p2(
        mesh, loads, mesh, interface_map, {space.face_midpoint_node, space.node_x, space.node_y});

    const pde::Index face = interface_map.face_pairs.front().structural_face;
    const pde::Index node_a = mesh.face_node_a[face];
    const pde::Index node_b = mesh.face_node_b[face];
    const pde::Index midpoint = space.face_midpoint_node[face];
    require(transfer.nodal_force.size() == space.node_count(),
            "le transfert P2 n'alloue pas tous les ddl structurels");
    require_near(transfer.nodal_force(0U, node_a), 1.0, 1.0e-15,
                 "poids P2 1/6 incorrect au premier sommet");
    require_near(transfer.nodal_force(1U, node_a), 2.0, 1.0e-15,
                 "poids P2 1/6 incorrect au premier sommet en y");
    require_near(transfer.nodal_force(0U, node_b), 1.0, 1.0e-15,
                 "poids P2 1/6 incorrect au second sommet");
    require_near(transfer.nodal_force(1U, node_b), 2.0, 1.0e-15,
                 "poids P2 1/6 incorrect au second sommet en y");
    require_near(transfer.nodal_force(0U, midpoint), 4.0, 1.0e-15,
                 "poids P2 2/3 incorrect au milieu");
    require_near(transfer.nodal_force(1U, midpoint), 8.0, 1.0e-15,
                 "poids P2 2/3 incorrect au milieu en y");
    require_near(transfer.structural_force.x, transfer.fluid_force.x, 1.0e-14,
                 "le transfert P2 ne conserve pas la force");
    require_near(transfer.structural_moment_z, transfer.fluid_moment_z, 1.0e-14,
                 "le transfert P2 ne conserve pas le moment");
}

void test_nonconformal_interface_is_rejected() {
    const pde::Mesh2d fluid_mesh = pde::make_unit_square_triangular_mesh(2U, 2U);
    const pde::Mesh2d shifted_structure = translated_copy(fluid_mesh, 1.0e-3);
    const std::vector<pde::WallFaceLoad> loads = make_boundary_loads(fluid_mesh);

    bool rejected = false;
    try {
        static_cast<void>(
            pde::transfer_conformal_wall_loads(fluid_mesh, loads, shifted_structure, {}, 1.0e-8));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une interface géométriquement décalée a été acceptée");
}

void test_geometric_roundoff_has_a_bounded_moment_error() {
    const pde::Mesh2d fluid_mesh = pde::make_unit_square_triangular_mesh(3U, 2U);
    constexpr double translation_x = 1.0e-12;
    const pde::Mesh2d structural_mesh = translated_copy(fluid_mesh, translation_x);
    const std::vector<pde::WallFaceLoad> loads = make_boundary_loads(fluid_mesh);

    const pde::ConformalLoadTransferResult transfer =
        pde::transfer_conformal_wall_loads(fluid_mesh, loads, structural_mesh, {}, 2.0e-12);

    require_near(transfer.maximum_endpoint_gap, translation_x, 1.0e-15,
                 "l'écart géométrique d'interface est incorrect");
    require_near(transfer.structural_force.x, transfer.fluid_force.x, 1.0e-13,
                 "la force x n'est pas conservée sur des contours quasi confondus");
    require_near(transfer.structural_force.y, transfer.fluid_force.y, 1.0e-13,
                 "la force y n'est pas conservée sur des contours quasi confondus");
    require_near(transfer.structural_moment_z - transfer.fluid_moment_z,
                 translation_x * transfer.fluid_force.y, 1.0e-14,
                 "l'écart de moment ne suit pas la translation géométrique attendue");
}

void test_partial_interface_is_rejected() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(2U, 2U);
    std::vector<pde::WallFaceLoad> loads = make_boundary_loads(mesh);
    loads.pop_back();

    bool rejected = false;
    try {
        static_cast<void>(pde::transfer_conformal_wall_loads(mesh, loads, mesh));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une interface partiellement chargée a été acceptée");
}

}  // namespace

int main() {
    try {
        test_conformal_transfer_conserves_force_and_moment();
        std::cout << "[OK] transfert conforme conservatif en force et moment\n";
        test_cached_interface_map_reuses_the_exact_bijection();
        std::cout << "[OK] réutilisation déterministe de l'appariement conforme\n";
        test_quadratic_interface_uses_consistent_edge_weights();
        std::cout << "[OK] chargement d'arête P2 cohérent et conservatif\n";
        test_nonconformal_interface_is_rejected();
        std::cout << "[OK] rejet d'une interface décalée\n";
        test_geometric_roundoff_has_a_bounded_moment_error();
        std::cout << "[OK] moment borné pour deux interfaces quasi confondues\n";
        test_partial_interface_is_rejected();
        std::cout << "[OK] rejet d'une interface partielle\n";
        test_nonfinite_total_load_is_rejected();
        std::cout << "[OK] rejet d'une force totale non finie\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ECHEC] " << error.what() << '\n';
        return 1;
    }
}
