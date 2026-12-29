#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

#include "pde/io/volume_vtk.hpp"
#include "pde/mesh/extrusion.hpp"

namespace {

void require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

template <class F>
void must_reject(F action) {
    try {
        action();
    } catch (const std::logic_error&) {
        return;
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("donnée invalide acceptée");
}

void check_topology(const pde::Mesh2d& section) {
    const auto single = pde::extrude_mesh(section);
    require(single.node_count() == 10 && single.cell_count() == 2 && single.face_count() == 10,
            "effectif d'une couche");
    require(single.nodes_of_cell(0).size() == 8 && single.nodes_of_cell(1).size() == 6 &&
                single.cell_volume[0] == 1 && single.cell_volume[1] == 0.5,
            "hexaèdre et prisme");
    const auto mesh = pde::extrude_mesh(section, 2, 3.0);
    require(mesh.node_count() == 15 && mesh.cell_count() == 4 && mesh.face_count() == 18,
            "effectif de deux couches");
    require(std::accumulate(mesh.cell_volume.begin(), mesh.cell_volume.end(), 0.0) == 4.5,
            "volume de la section mixte");
    require(std::count(mesh.face_boundary_tag.begin(), mesh.face_boundary_tag.end(), 0) == 4 &&
                std::count(mesh.face_boundary_tag.begin(), mesh.face_boundary_tag.end(), 9) == 2,
            "faces intérieures et frontières extrudées");
    require(mesh.face_boundary_tag[12] == pde::z_min_tag &&
                mesh.face_boundary_tag[17] == pde::z_max_tag && mesh.face_owner[14] == 0 &&
                mesh.face_neighbour[14] == 2 && mesh.face_normal_z[14] == 1.0 &&
                mesh.face_z[14] == 1.5,
            "ordonnancement des plans z");

    // Théorème de Gauss, champ affine F=(x,2y,3z), divergence égale à 6.
    for (pde::Index c = 0; c < mesh.cell_count(); ++c) {
        double flux = 0;
        for (const pde::Index f : mesh.faces_of_cell(c)) {
            const double a = mesh.face_owner[f] == c ? mesh.face_area[f] : -mesh.face_area[f];
            flux += a * (mesh.face_normal_x[f] * mesh.face_x[f] +
                         2.0 * mesh.face_normal_y[f] * mesh.face_y[f] +
                         3.0 * mesh.face_normal_z[f] * mesh.face_z[f]);
        }
        require(std::abs(flux / mesh.cell_volume[c] - 6.0) < 1.e-13,
                "divergence discrète d'un champ affine");
    }
}

void check_rejections(pde::Mesh2d section) {
    must_reject([&] { (void)pde::extrude_mesh(section, 0); });
    must_reject([&] { (void)pde::extrude_mesh(section, 2, -1.0); });
    must_reject([&] { (void)pde::extrude_mesh(section, pde::invalid_index); });
    must_reject(
        [&] { (void)pde::extrude_mesh(section, 2, std::numeric_limits<double>::infinity()); });
    auto mesh = pde::extrude_mesh(section);
    mesh.face_normal_x[0] *= -1.0;
    mesh.face_normal_y[0] *= -1.0;
    must_reject([&] { mesh.validate(); });
    mesh = pde::extrude_mesh(section);
    mesh.cell_faces[0] = mesh.cell_faces[1];
    must_reject([&] { mesh.validate(); });
    mesh = pde::extrude_mesh(section);
    mesh.cell_nodes.back() = pde::invalid_index;
    must_reject([&] { mesh.validate(); });
    section.face_boundary_tag[0] = pde::z_min_tag;
    must_reject([&] { (void)pde::extrude_mesh(section); });
    section.cell_node_offsets[1] = pde::invalid_index;
    must_reject([&] { (void)pde::extrude_mesh(section); });
}

void check_vtk(const pde::Mesh3d& mesh) {
    const auto directory = std::filesystem::temp_directory_path() /
                           ("pde-volume-" + std::to_string(std::random_device{}()));
    require(std::filesystem::create_directory(directory), "répertoire VTK dédié");
    const auto path = directory / "mixed.vtk";
    const auto read = [&]() {
        std::ifstream in(path);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    pde::VolumeFields nodes{};
    nodes.vector_name = "displacement";
    nodes.x = mesh.node_x;
    nodes.y = mesh.node_y;
    nodes.z = mesh.node_z;
    pde::VolumeFields cells{};
    cells.scalar_name = "volume";
    cells.scalar = mesh.cell_volume;
    pde::write_volume_vtk(path, mesh, nodes, cells);
    const auto text = read();
    require(text.find("CELLS 2 16\n8 0 1 2 3 5 6 7 8\n6 1 4 2 6 9 7\nCELL_TYPES 2\n12\n13\n") !=
                    std::string::npos &&
                text.find("POINT_DATA 10\nVECTORS displacement double\n") != std::string::npos &&
                text.find("CELL_DATA 2\nSCALARS volume double 1\n") != std::string::npos,
            "connectivité, types et champs du VTK 3D");
    const std::array<double, 2> invalid{0, std::numeric_limits<double>::quiet_NaN()};
    cells.scalar = invalid;
    must_reject([&] { pde::write_volume_vtk(path, mesh, nodes, cells); });
    nodes.y = {};
    must_reject([&] { pde::write_volume_vtk(path, mesh, nodes); });
    require(read() == text, "sortie VTK précédente préservée");
    std::filesystem::remove(path);
    std::filesystem::remove(directory);
}

}  // namespace

int main() {
    try {
        const auto section = pde::build_mesh_2d({0, 1, 1, 0, 2}, {0, 0, 1, 1, 0},
                                                {{0, 1, 2, 3}, {1, 4, 2}}, {{0, 1, 9}});
        check_topology(section);
        check_rejections(section);
        check_vtk(pde::extrude_mesh(section));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
