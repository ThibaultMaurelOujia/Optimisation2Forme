#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>

#include "gmsh_naca_runner.hpp"

#ifndef PDE_TEST_GMSH_EXECUTABLE
#error "PDE_TEST_GMSH_EXECUTABLE doit désigner le Gmsh trouvé par CMake"
#endif

#ifndef PDE_TEST_NACA_GEO
#error "PDE_TEST_NACA_GEO doit désigner la géométrie NACA paramétrée"
#endif

#ifndef PDE_TEST_HIGH_ANGLE_NACA_GEO
#error "PDE_TEST_HIGH_ANGLE_NACA_GEO doit désigner la géométrie NACA forte incidence"
#endif

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

class TemporaryDirectory {
   public:
    TemporaryDirectory() {
        namespace fs = std::filesystem;
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path root = fs::temp_directory_path();
        for (std::uint32_t attempt = 0; attempt < 100U; ++attempt) {
            const fs::path candidate =
                root / ("pde-gmsh-naca-" + std::to_string(tick) + "-" + std::to_string(attempt));
            std::error_code error;
            if (fs::create_directory(candidate, error)) {
                path_ = candidate;
                return;
            }
            if (error && error != std::errc::file_exists) {
                throw std::system_error(error, "création du dossier temporaire impossible");
            }
        }
        throw std::runtime_error("aucun dossier temporaire unique disponible");
    }

    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;

    ~TemporaryDirectory() {
        std::error_code error;
        static_cast<void>(std::filesystem::remove_all(path_, error));
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

   private:
    std::filesystem::path path_;
};

pde::app::GmshNacaMeshRequest make_request(const std::filesystem::path& output,
                                           pde::app::NacaMultiblockParameters parameters) {
    pde::app::GmshNacaMeshRequest request;
    request.gmsh_executable = PDE_TEST_GMSH_EXECUTABLE;
    request.geometry_path = PDE_TEST_NACA_GEO;
    request.output_path = output;
    request.parameters = parameters;
    return request;
}

pde::app::GmshNacaMeshRequest make_high_angle_request(const std::filesystem::path& output,
                                                      double global_rotation_degrees = 0.0) {
    pde::app::NacaMultiblockParameters parameters{};
    parameters.angle_degrees = 0.0;
    parameters.global_rotation_degrees = global_rotation_degrees;
    auto request = make_request(output, parameters);
    request.geometry_path = PDE_TEST_HIGH_ANGLE_NACA_GEO;
    return request;
}

void require_all_quads(const pde::Mesh2d& mesh) {
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        require(mesh.nodes_of_cell(cell).size() == 4U,
                "le maillage NACA contient une cellule non quadrangulaire");
    }
}

void require_same_topology(const pde::Mesh2d& first, const pde::Mesh2d& second) {
    require(first.node_count() == second.node_count(), "le nombre de nœuds dépend de la forme");
    require(first.cell_count() == second.cell_count(), "le nombre de cellules dépend de la forme");
    require(first.face_count() == second.face_count(), "le nombre de faces dépend de la forme");
    require(first.cell_node_offsets == second.cell_node_offsets,
            "les offsets cellule-nœud dépendent de la forme");
    require(first.cell_nodes == second.cell_nodes,
            "la connectivité cellule-nœud dépend de la forme");
    require(first.face_node_a == second.face_node_a && first.face_node_b == second.face_node_b,
            "la connectivité des faces dépend de la forme");
    require(first.face_owner == second.face_owner && first.face_neighbour == second.face_neighbour,
            "l'adjacence des faces dépend de la forme");
    require(first.face_boundary_tag == second.face_boundary_tag,
            "les tags de frontière dépendent de la forme");
    require(first.boundary_names == second.boundary_names,
            "les noms de frontières dépendent de la forme");
}

void require_node(const pde::Mesh2d& mesh, double expected_x, double expected_y,
                  const std::string& description) {
    constexpr double coordinate_tolerance = 2.0e-13;
    for (std::size_t node = 0; node < mesh.node_count(); ++node) {
        if (std::abs(mesh.node_x[node] - expected_x) <= coordinate_tolerance &&
            std::abs(mesh.node_y[node] - expected_y) <= coordinate_tolerance) {
            return;
        }
    }
    throw std::runtime_error("point sentinelle absent : " + description);
}

void require_reference_outlet(const pde::Mesh2d& mesh) {
    constexpr std::array<std::array<double, 2U>, 6U> outlet_points{{
        {{1.6, 1.0}},
        {{1.6, -1.0}},
        {{3.0, 1.0}},
        {{3.0, -1.0}},
        {{3.0, -0.030714540524002}},
        {{3.0, -0.034714540524002}},
    }};
    for (std::size_t point = 0; point < outlet_points.size(); ++point) {
        require_node(mesh, outlet_points[point][0], outlet_points[point][1],
                     "sortie de référence " + std::to_string(point));
    }
}

void require_rising_high_angle_outlet(const pde::Mesh2d& mesh) {
    constexpr double angle_radians = 25.0 * std::numbers::pi / 180.0;
    constexpr double outlet_x = 3.0;
    constexpr double trailing_edge_x = 1.5;
    constexpr double farfield_half_height = 1.1;
    constexpr double wake_half_height = 0.006;
    const double center_y = std::tan(angle_radians) * (outlet_x - trailing_edge_x);
    const double normal_x = -std::sin(angle_radians);
    const double normal_y = std::cos(angle_radians);
    const std::array<std::array<double, 2U>, 4U> outlet_points{{
        {{outlet_x + farfield_half_height * normal_x, center_y + farfield_half_height * normal_y}},
        {{outlet_x - farfield_half_height * normal_x, center_y - farfield_half_height * normal_y}},
        {{outlet_x + wake_half_height * normal_x, center_y + wake_half_height * normal_y}},
        {{outlet_x - wake_half_height * normal_x, center_y - wake_half_height * normal_y}},
    }};
    require(center_y > 0.0, "le sillage forte incidence ne monte pas vers la sortie");
    for (std::size_t point = 0; point < outlet_points.size(); ++point) {
        require_node(mesh, outlet_points[point][0], outlet_points[point][1],
                     "sortie montante forte incidence " + std::to_string(point));
    }
}

void test_two_shapes_keep_topology_and_change_geometry(const TemporaryDirectory& temporary) {
    const auto first_request =
        make_request(temporary.path() / "naca a & b.msh", pde::app::NacaMultiblockParameters{});
    const auto second_request =
        make_request(temporary.path() / "naca-b.msh", {0.035, 0.5, 0.14, -2.5, 1.0});

    const pde::Mesh2d first = pde::app::generate_naca_multiblock_mesh(first_request);
    const pde::Mesh2d second = pde::app::generate_naca_multiblock_mesh(second_request);
    first.validate();
    second.validate();
    require(first.cell_count() == 10'176U,
            "le niveau de référence ne contient plus 10 176 quadrilatères");
    require_all_quads(first);
    require_all_quads(second);
    require_same_topology(first, second);
    require_reference_outlet(first);

    double maximum_displacement = 0.0;
    for (std::size_t node = 0; node < first.node_count(); ++node) {
        const double displacement = std::hypot(first.node_x[node] - second.node_x[node],
                                               first.node_y[node] - second.node_y[node]);
        require(std::isfinite(displacement), "déplacement géométrique non fini");
        maximum_displacement = std::max(maximum_displacement, displacement);
    }
    require(maximum_displacement > 1.0e-4,
            "deux jeux de paramètres NACA produisent la même géométrie");
}

void test_refined_reference_cell_count(const TemporaryDirectory& temporary) {
    pde::app::NacaMultiblockParameters parameters{};
    parameters.resolution_factor = 2.0;
    const auto request = make_request(temporary.path() / "naca-refined.msh", parameters);
    const pde::Mesh2d mesh = pde::app::generate_naca_multiblock_mesh(request);
    mesh.validate();
    require_all_quads(mesh);
    require(mesh.cell_count() == 40'704U,
            "le niveau raffiné ne contient plus 40 704 quadrilatères");
    require_reference_outlet(mesh);
}

void test_high_angle_mesh_rises_with_the_incoming_flow(const TemporaryDirectory& temporary) {
    const auto request = make_high_angle_request(temporary.path() / "naca-high-angle.msh");
    const pde::Mesh2d mesh = pde::app::generate_naca_multiblock_mesh(request);
    mesh.validate();
    require_all_quads(mesh);
    require(mesh.cell_count() == 10'176U,
            "le maillage forte incidence ne contient plus 10 176 quadrilatères");
    require_rising_high_angle_outlet(mesh);
}

void test_high_angle_final_rotation_is_rigid(const TemporaryDirectory& temporary) {
    const pde::Mesh2d unrotated = pde::app::generate_naca_multiblock_mesh(
        make_high_angle_request(temporary.path() / "naca-high-angle-unrotated.msh"));
    const pde::Mesh2d rotated = pde::app::generate_naca_multiblock_mesh(
        make_high_angle_request(temporary.path() / "naca-high-angle-rotated.msh", -25.0));
    require_same_topology(unrotated, rotated);

    constexpr double pivot_x = 0.75;
    constexpr double angle = -25.0 * std::numbers::pi / 180.0;
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    double maximum_error = 0.0;
    for (std::size_t node = 0U; node < unrotated.node_count(); ++node) {
        const double delta_x = unrotated.node_x[node] - pivot_x;
        const double expected_x = pivot_x + cosine * delta_x - sine * unrotated.node_y[node];
        const double expected_y = sine * delta_x + cosine * unrotated.node_y[node];
        maximum_error = std::max({maximum_error, std::abs(rotated.node_x[node] - expected_x),
                                  std::abs(rotated.node_y[node] - expected_y)});
    }
    std::cout << "Erreur maximale de rotation rigide : " << std::scientific << std::setprecision(16)
              << maximum_error << '\n';
    require(maximum_error < 1.0e-8,
            "la transformation finale modifie autre chose qu'une rotation rigide : erreur=" +
                std::to_string(maximum_error));
}

void test_nonzero_exit_code_is_reported_and_partial_output_removed(
    const TemporaryDirectory& temporary, const std::filesystem::path& test_executable) {
    auto request = make_request(temporary.path() / "failed output.msh", {});
    request.gmsh_executable = test_executable;
    bool rejected = false;
    try {
        static_cast<void>(pde::app::generate_naca_multiblock_mesh(request));
    } catch (const pde::app::GmshExecutionError& error) {
        rejected = std::string{error.what()}.find("code 1") != std::string::npos;
    }
    require(rejected, "le code retour non nul du processus n'a pas été rapporté");
    require(!std::filesystem::exists(request.output_path),
            "une sortie partielle subsiste après l'échec de Gmsh");
}

void test_existing_output_is_preserved(const TemporaryDirectory& temporary) {
    auto request = make_request(temporary.path() / "existing.msh", {});
    {
        std::ofstream marker(request.output_path);
        marker << "ne-pas-ecraser";
    }

    bool rejected = false;
    try {
        static_cast<void>(pde::app::generate_naca_multiblock_mesh(request));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une sortie préexistante a été acceptée");

    std::ifstream marker(request.output_path);
    const std::string contents{std::istreambuf_iterator<char>{marker},
                               std::istreambuf_iterator<char>{}};
    require(contents == "ne-pas-ecraser", "la sortie préexistante a été modifiée");
}

}  // namespace

int main(int argc, char** argv) {
    // Ce même binaire peut jouer le rôle d'un Gmsh en échec, y compris sans /usr/bin/false.
    if (argc > 1 && std::string_view(argv[1]) == "-2") {
        for (int index = 2; index + 1 < argc; ++index) {
            if (std::string_view(argv[index]) == "-o") {
                std::ofstream partial(argv[index + 1]);
                partial << "maillage incomplet";
                partial.close();
                return partial ? 1 : 2;
            }
        }
        return 2;
    }
    try {
        const TemporaryDirectory temporary;
        test_two_shapes_keep_topology_and_change_geometry(temporary);
        std::cout << "[OK] référence figée, deux formes NACA et topologie fixe\n";
        test_refined_reference_cell_count(temporary);
        std::cout << "[OK] niveau raffiné et sortie de référence figés\n";
        test_high_angle_mesh_rises_with_the_incoming_flow(temporary);
        std::cout << "[OK] forte incidence montante et sortie inclinée vers le haut\n";
        test_high_angle_final_rotation_is_rigid(temporary);
        std::cout << "[OK] rotation finale rigide du cas forte incidence\n";
        test_nonzero_exit_code_is_reported_and_partial_output_removed(
            temporary, std::filesystem::absolute(argv[0]));
        std::cout << "[OK] code retour du processus et nettoyage partiel\n";
        test_existing_output_is_preserved(temporary);
        std::cout << "[OK] refus d'écraser une sortie existante\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ECHEC] " << error.what() << '\n';
        return 1;
    }
}
