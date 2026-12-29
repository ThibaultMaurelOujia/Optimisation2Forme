#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "free_form_output.hpp"
#include "pde/io/gmsh_reader.hpp"

namespace {

namespace fs = std::filesystem;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct TestDirectory {
    fs::path path = fs::temp_directory_path() /
                    ("pde-free-form-" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TestDirectory() {
        require(fs::create_directory(path), "création du dossier de test impossible");
    }
    ~TestDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void check_round_trip(const pde::Mesh2d& mesh, const fs::path& path) {
    pde::app::write_free_form_mesh(mesh, path);
    const auto copy = pde::GmshReader::read(path);
    require(copy.node_x == mesh.node_x && copy.node_y == mesh.node_y,
            "perte de précision des positions");
    require(copy.cell_nodes == mesh.cell_nodes &&
                copy.cell_node_offsets == mesh.cell_node_offsets &&
                copy.face_node_a == mesh.face_node_a && copy.face_node_b == mesh.face_node_b &&
                copy.face_owner == mesh.face_owner && copy.face_neighbour == mesh.face_neighbour &&
                copy.face_boundary_tag == mesh.face_boundary_tag &&
                copy.cell_face_offsets == mesh.cell_face_offsets &&
                copy.cell_faces == mesh.cell_faces && copy.boundary_names == mesh.boundary_names,
            "topologie ou identifiants de frontière altérés");
}

std::vector<pde::Vec2> read_points(const fs::path& path) {
    std::ifstream input(path);
    std::string line;
    require(std::getline(input, line) && line == "x,y", "colonnes CSV incorrectes");
    std::vector<pde::Vec2> points;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        pde::Vec2 point;
        char comma{};
        require((row >> point.x >> comma >> point.y) && comma == ',' && row.eof(),
                "ligne de coordonnées mal formée");
        points.push_back(point);
    }
    return points;
}

template <typename Write>
void require_preserved(const fs::path& path, Write write) {
    std::ofstream(path) << "témoin";
    bool rejected = false;
    try {
        write();
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    std::ifstream input(path);
    std::string line;
    require(rejected && std::getline(input, line) && line == "témoin" && input.eof(),
            "la sortie préexistante a été écrasée");
}

void check_controls(const fs::path& dir) {
    std::vector<pde::Vec2> points;
    for (double sign : {1., -1.}) {
        for (int i = 1; i <= 100; ++i) {
            const double x = i / 101.;
            points.push_back({x, sign * x * (1. - x)});
        }
    }
    const auto path = dir / "reperes.csv";
    pde::app::write_free_form_controls(points, path);
    const auto copy = read_points(path);
    require(copy.size() == points.size(), "le CSV doit contenir exactement 200 repères");
    for (std::size_t i = 0; i < points.size(); ++i) {
        require(copy[i].x == points[i].x && copy[i].y == points[i].y,
                "ordre ou précision des repères altérés");
    }
    require_preserved(path, [&] { pde::app::write_free_form_controls(points, path); });
    const auto invalid = dir / "invalide.csv";
    const auto check_invalid = [&] {
        bool rejected = false;
        try {
            pde::app::write_free_form_controls(points, invalid);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected && !fs::exists(invalid), "liste de repères invalide exportée");
    };
    points.back().y = std::numeric_limits<double>::quiet_NaN();
    check_invalid();
    points.clear();
    check_invalid();
}

void check_fixture(const fs::path& dir) {
    // Couronne mixte, frontière interne dans un ordre différent de celui des faces.
    auto mesh = pde::build_mesh_2d({0.0, 0.40246791357802468, 1.0, 0.3, -2.0, 0.4, 3.0, 0.3},
                                   {0.0, 0.11, 0.0, -0.08, 0.0, 2.0, 0.0, -2.0},
                                   {{2, 3, 7, 6}, {0, 1, 5, 4}, {3, 0, 4}, {1, 2, 6, 5}, {3, 4, 7}},
                                   {{0, 1, 7}, {1, 2, 7}, {2, 3, 7}, {3, 0, 7}, {5, 6, 12}},
                                   {{1, "Farfield"}, {7, "Airfoil"}, {12, "Outlet"}});
    check_round_trip(mesh, dir / "forme.msh");
    const auto contour = dir / "profil.csv";
    pde::app::write_free_form_contour(mesh, contour);
    const auto points = read_points(contour);
    require(points.size() == 5U, "nombre de sommets incorrect");
    for (std::size_t i = 0; i < points.size(); ++i) {
        require(points[i].x == mesh.node_x[i % 4U] && points[i].y == mesh.node_y[i % 4U],
                "parcours discontinu ou inversé");
    }
    const auto existing = dir / "existant";
    require_preserved(existing, [&] { pde::app::write_free_form_mesh(mesh, existing); });
    require_preserved(existing, [&] { pde::app::write_free_form_contour(mesh, existing); });

    mesh.face_boundary_tag[0] = 1;
    bool rejected = false;
    try {
        pde::app::write_free_form_contour(mesh, dir / "ouvert.csv");
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && !fs::exists(dir / "ouvert.csv"), "contour ouvert accepté");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const TestDirectory directory;
        check_fixture(directory.path);
        check_controls(directory.path);
        if (argc == 2) {
            const auto mesh = pde::GmshReader::read(argv[1]);
            check_round_trip(mesh, directory.path / "reel.msh");
            const auto contour = directory.path / "reel.csv";
            pde::app::write_free_form_contour(mesh, contour);
            const auto points = read_points(contour);
            require(points.size() > 3U && points.front().x == points.back().x &&
                        points.front().y == points.back().y && points[1].y > points.front().y,
                    "contour NACA mal orienté ou ouvert");
            std::cout << "[OK] " << mesh.cell_count() << " cellules et " << points.size() - 1U
                      << " sommets de profil\n";
        }
        std::cout << "[OK] Export MSH et CSV, fermeture et refus d'écrasement\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ECHEC] " << error.what() << '\n';
        return 1;
    }
}
