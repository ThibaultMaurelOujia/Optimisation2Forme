#include "free_form_output.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace pde::app {
namespace {

// Le mode x réserve le nom de manière exclusive, sans fenêtre entre une
// vérification d'existence et l'ouverture. Une collision ne supprime rien.
void write_new_file(const std::filesystem::path& path, std::string_view contents) {
#if defined(_MSC_VER)
    std::FILE* output = nullptr;
    if (!path.empty()) {
        _wfopen_s(&output, path.c_str(), L"wbx");
    }
#elif defined(_WIN32)
    std::FILE* output = _wfopen(path.c_str(), L"wbx");
#else
    std::FILE* output = std::fopen(path.c_str(), "wbx");
#endif
    if (!output) {
        throw std::runtime_error("création exclusive impossible : " + path.string());
    }
    const auto count = std::fwrite(contents.data(), 1U, contents.size(), output);
    if (std::fclose(output) != 0 || count != contents.size()) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        throw std::runtime_error("écriture incomplète : " + path.string());
    }
}

void prepare_output(const Mesh2d& mesh, std::ostringstream& output) {
    mesh.validate();
    if (mesh.face_node_a.size() != mesh.face_count() ||
        mesh.face_node_b.size() != mesh.face_count()) {
        throw std::invalid_argument("connectivité des faces incomplète");
    }
    for (std::size_t node = 0; node < mesh.node_count(); ++node) {
        if (!std::isfinite(mesh.node_x[node]) || !std::isfinite(mesh.node_y[node])) {
            throw std::invalid_argument("coordonnée de nœud non finie");
        }
    }
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<double>::max_digits10);
}

bool is_airfoil(std::string name) {
    for (char& c : name) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return name == "airfoil";
}

// Les faces extérieures suivent la cellule propriétaire orientée. Suivre
// leurs extrémités évite de confondre deux points de même x au bord de fuite.
std::vector<Index> ordered_airfoil(const Mesh2d& mesh) {
    std::map<Index, Index> next;
    Index nose = invalid_index;
    for (std::size_t face = 0; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] != invalid_index) {
            continue;
        }
        const auto group = mesh.boundary_names.find(mesh.face_boundary_tag[face]);
        if (group == mesh.boundary_names.end() || !is_airfoil(group->second)) {
            continue;
        }
        const Index a = mesh.face_node_a[face];
        const Index b = mesh.face_node_b[face];
        if (a >= mesh.node_count() || b >= mesh.node_count() || !next.emplace(a, b).second) {
            throw std::invalid_argument("connectivité Airfoil invalide ou ramifiée");
        }
        if (nose == invalid_index || mesh.node_x[a] < mesh.node_x[nose] ||
            (mesh.node_x[a] == mesh.node_x[nose] && mesh.node_y[a] > mesh.node_y[nose])) {
            nose = a;
        }
    }
    if (next.size() < 3U) {
        throw std::invalid_argument("contour Airfoil absent ou incomplet");
    }
    std::vector<Index> nodes{nose};
    double signed_area_twice = 0.0;
    while (!next.empty()) {
        const Index a = nodes.back();
        const auto edge = next.find(a);
        if (edge == next.end()) {
            throw std::invalid_argument("contour Airfoil ouvert ou disjoint");
        }
        const Index b = edge->second;
        next.erase(edge);
        nodes.push_back(b);
        signed_area_twice +=
            (mesh.node_x[a] - mesh.node_x[nose]) * (mesh.node_y[b] - mesh.node_y[nose]) -
            (mesh.node_x[b] - mesh.node_x[nose]) * (mesh.node_y[a] - mesh.node_y[nose]);
    }
    if (nodes.back() != nose || signed_area_twice == 0.0 || !std::isfinite(signed_area_twice)) {
        throw std::invalid_argument("contour Airfoil ouvert ou dégénéré");
    }
    if (signed_area_twice > 0.0) {
        std::reverse(nodes.begin(), nodes.end());
    }
    return nodes;
}

}  // namespace

void write_free_form_mesh(const Mesh2d& mesh, const std::filesystem::path& path) {
    std::ostringstream output;
    prepare_output(mesh, output);
    output << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n";
    const std::map<std::int32_t, std::string> groups(mesh.boundary_names.begin(),
                                                     mesh.boundary_names.end());
    output << "$PhysicalNames\n" << groups.size() << '\n';
    for (const auto& [tag, name] : groups) {
        if (tag <= 0 || name.find_first_of("\r\n") != std::string::npos) {
            throw std::invalid_argument("groupe physique MSH invalide");
        }
        output << "1 " << tag << ' ' << std::quoted(name) << '\n';
    }
    output << "$EndPhysicalNames\n$Nodes\n" << mesh.node_count() << '\n';
    for (std::size_t node = 0; node < mesh.node_count(); ++node) {
        output << node + 1U << ' ' << mesh.node_x[node] << ' ' << mesh.node_y[node] << " 0\n";
    }
    const auto boundaries = static_cast<std::size_t>(
        std::count(mesh.face_neighbour.begin(), mesh.face_neighbour.end(), invalid_index));
    output << "$EndNodes\n$Elements\n" << mesh.cell_count() + boundaries << '\n';
    std::size_t id = 0;
    for (std::size_t face = 0; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] == invalid_index) {
            const auto tag = mesh.face_boundary_tag[face];
            if (tag <= 0 || mesh.face_node_a[face] >= mesh.node_count() ||
                mesh.face_node_b[face] >= mesh.node_count()) {
                throw std::invalid_argument("arête frontière MSH invalide");
            }
            output << ++id << " 1 2 " << tag << ' ' << tag << ' ' << mesh.face_node_a[face] + 1U
                   << ' ' << mesh.face_node_b[face] + 1U << '\n';
        }
    }
    for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        if (nodes.size() != 3U && nodes.size() != 4U) {
            throw std::invalid_argument(
                "MSH 2.2 : seuls les triangles et quadrilatères sont gérés");
        }
        // Mesh2d ne conserve pas de groupe physique volumique.
        output << ++id << (nodes.size() == 3U ? " 2" : " 3") << " 2 0 1";
        for (const auto node : nodes) {
            if (node >= mesh.node_count()) {
                throw std::invalid_argument("nœud de cellule MSH hors bornes");
            }
            output << ' ' << node + 1U;
        }
        output << '\n';
    }
    output << "$EndElements\n";
    write_new_file(path, output.view());
}

void write_free_form_contour(const Mesh2d& mesh, const std::filesystem::path& path) {
    std::ostringstream output;
    prepare_output(mesh, output);
    output << "x,y\n";
    for (const Index node : ordered_airfoil(mesh)) {
        output << mesh.node_x[node] << ',' << mesh.node_y[node] << '\n';
    }
    write_new_file(path, output.view());
}

void write_free_form_controls(std::span<const Vec2> points, const std::filesystem::path& path) {
    if (points.empty()) throw std::invalid_argument("repères de forme absents");
    std::ostringstream output;
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.imbue(std::locale::classic());
    output << std::setprecision(std::numeric_limits<double>::max_digits10) << "x,y\n";
    for (const auto point : points) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y))
            throw std::invalid_argument("repère de forme non fini");
        output << point.x << ',' << point.y << '\n';
    }
    write_new_file(path, output.view());
}

}  // namespace pde::app
