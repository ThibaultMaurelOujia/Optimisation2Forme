#include "pde/mesh/mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>

namespace pde {
namespace {

[[nodiscard]] std::uint64_t edge_key(Index node_a, Index node_b) noexcept {
    const auto low = std::min(node_a, node_b);
    const auto high = std::max(node_a, node_b);
    return (static_cast<std::uint64_t>(low) << 32U) | static_cast<std::uint64_t>(high);
}

struct PendingFace {
    Index node_a;
    Index node_b;
    Index owner;
    Index neighbour{invalid_index};
};

}  // namespace

std::span<const Index> Mesh2d::nodes_of_cell(Index cell) const {
    const auto begin = cell_node_offsets.at(cell);
    const auto end = cell_node_offsets.at(static_cast<std::size_t>(cell) + 1U);
    return {cell_nodes.data() + begin, static_cast<std::size_t>(end - begin)};
}

std::span<const Index> Mesh2d::faces_of_cell(Index cell) const {
    const auto begin = cell_face_offsets.at(cell);
    const auto end = cell_face_offsets.at(static_cast<std::size_t>(cell) + 1U);
    return {cell_faces.data() + begin, static_cast<std::size_t>(end - begin)};
}

Vec2 Mesh2d::cell_center(Index cell) const noexcept { return {cell_x[cell], cell_y[cell]}; }
Vec2 Mesh2d::face_center(Index face) const noexcept { return {face_x[face], face_y[face]}; }
Vec2 Mesh2d::face_normal(Index face) const noexcept {
    return {face_normal_x[face], face_normal_y[face]};
}

void Mesh2d::validate() const {
    if (node_x.size() != node_y.size()) {
        throw std::runtime_error("maillage invalide : coordonnées de nœuds incohérentes");
    }
    if (cell_node_offsets.size() != cell_count() + 1U ||
        cell_face_offsets.size() != cell_count() + 1U || cell_area.size() != cell_count() ||
        cell_moment_xx.size() != cell_count() || cell_moment_xy.size() != cell_count() ||
        cell_moment_yy.size() != cell_count()) {
        throw std::runtime_error("maillage invalide : tableaux de cellules incohérents");
    }
    if (face_owner.size() != face_count() || face_neighbour.size() != face_count() ||
        face_normal_x.size() != face_count() || face_normal_y.size() != face_count() ||
        face_length.size() != face_count() || face_boundary_tag.size() != face_count()) {
        throw std::runtime_error("maillage invalide : tableaux de faces incohérents");
    }
    for (Index cell = 0; cell < cell_count(); ++cell) {
        if (!(cell_area[cell] > 0.0) || !std::isfinite(cell_area[cell])) {
            throw std::runtime_error("maillage invalide : aire de cellule non positive");
        }
        if (!(cell_moment_xx[cell] >= 0.0) || !(cell_moment_yy[cell] >= 0.0) ||
            !std::isfinite(cell_moment_xx[cell]) || !std::isfinite(cell_moment_xy[cell]) ||
            !std::isfinite(cell_moment_yy[cell])) {
            throw std::runtime_error("maillage invalide : moments de cellule incorrects");
        }
        if (nodes_of_cell(cell).size() < 3U) {
            throw std::runtime_error("maillage invalide : cellule avec moins de trois nœuds");
        }
    }
    for (Index face = 0; face < face_count(); ++face) {
        if (face_owner[face] >= cell_count() ||
            (face_neighbour[face] != invalid_index && face_neighbour[face] >= cell_count())) {
            throw std::runtime_error("maillage invalide : connectivité de face hors bornes");
        }
        if (!(face_length[face] > 0.0) ||
            std::abs(std::hypot(face_normal_x[face], face_normal_y[face]) - 1.0) > 1.0e-12) {
            throw std::runtime_error("maillage invalide : normale de face incorrecte");
        }
        const bool is_boundary = face_neighbour[face] == invalid_index;
        if (is_boundary != (face_boundary_tag[face] != 0)) {
            throw std::runtime_error("maillage invalide : étiquette de frontière incohérente");
        }
    }
}

Mesh2d build_mesh_2d(std::vector<double> node_x, std::vector<double> node_y,
                     const std::vector<std::vector<Index>>& input_cells,
                     const std::vector<BoundaryEdge>& boundary_edges,
                     std::unordered_map<std::int32_t, std::string> boundary_names) {
    if (node_x.size() != node_y.size() || node_x.empty()) {
        throw std::invalid_argument("les coordonnées du maillage sont vides ou incohérentes");
    }
    if (input_cells.empty()) {
        throw std::invalid_argument("le maillage ne contient aucune cellule 2D");
    }

    Mesh2d mesh;
    mesh.node_x = std::move(node_x);
    mesh.node_y = std::move(node_y);
    mesh.boundary_names = std::move(boundary_names);
    mesh.cell_node_offsets.reserve(input_cells.size() + 1U);
    mesh.cell_node_offsets.push_back(0U);
    mesh.cell_x.reserve(input_cells.size());
    mesh.cell_y.reserve(input_cells.size());
    mesh.cell_area.reserve(input_cells.size());
    mesh.cell_moment_xx.reserve(input_cells.size());
    mesh.cell_moment_xy.reserve(input_cells.size());
    mesh.cell_moment_yy.reserve(input_cells.size());

    std::vector<std::vector<Index>> cells = input_cells;
    for (auto& nodes : cells) {
        if (nodes.size() < 3U) {
            throw std::invalid_argument("une cellule possède moins de trois nœuds");
        }
        double twice_area = 0.0;
        double centroid_x_numerator = 0.0;
        double centroid_y_numerator = 0.0;
        for (std::size_t local = 0; local < nodes.size(); ++local) {
            const Index current = nodes[local];
            const Index next = nodes[(local + 1U) % nodes.size()];
            if (current >= mesh.node_count() || next >= mesh.node_count()) {
                throw std::invalid_argument("une cellule référence un nœud hors bornes");
            }
            const double cross =
                mesh.node_x[current] * mesh.node_y[next] - mesh.node_x[next] * mesh.node_y[current];
            twice_area += cross;
            centroid_x_numerator += (mesh.node_x[current] + mesh.node_x[next]) * cross;
            centroid_y_numerator += (mesh.node_y[current] + mesh.node_y[next]) * cross;
        }
        if (std::abs(twice_area) <= 1.0e-15) {
            throw std::invalid_argument("une cellule a une aire nulle");
        }
        if (twice_area < 0.0) {
            std::reverse(nodes.begin(), nodes.end());
            twice_area = -twice_area;
            centroid_x_numerator = -centroid_x_numerator;
            centroid_y_numerator = -centroid_y_numerator;
        }
        const double centroid_x = centroid_x_numerator / (3.0 * twice_area);
        const double centroid_y = centroid_y_numerator / (3.0 * twice_area);
        mesh.cell_x.push_back(centroid_x);
        mesh.cell_y.push_back(centroid_y);
        mesh.cell_area.push_back(0.5 * twice_area);

        double moment_xx_numerator = 0.0;
        double moment_xy_numerator = 0.0;
        double moment_yy_numerator = 0.0;
        double local_twice_area = 0.0;
        for (std::size_t local = 0; local < nodes.size(); ++local) {
            const Index current = nodes[local];
            const Index next = nodes[(local + 1U) % nodes.size()];
            const double current_x = mesh.node_x[current] - centroid_x;
            const double current_y = mesh.node_y[current] - centroid_y;
            const double next_x = mesh.node_x[next] - centroid_x;
            const double next_y = mesh.node_y[next] - centroid_y;
            const double cross = current_x * next_y - next_x * current_y;
            local_twice_area += cross;
            moment_xx_numerator +=
                cross * (current_x * current_x + current_x * next_x + next_x * next_x);
            moment_xy_numerator += cross * (2.0 * current_x * current_y + current_x * next_y +
                                            next_x * current_y + 2.0 * next_x * next_y);
            moment_yy_numerator +=
                cross * (current_y * current_y + current_y * next_y + next_y * next_y);
        }
        if (!(local_twice_area > 0.0)) {
            throw std::invalid_argument("orientation interne de cellule incohérente");
        }
        mesh.cell_moment_xx.push_back(moment_xx_numerator / (6.0 * local_twice_area));
        mesh.cell_moment_xy.push_back(moment_xy_numerator / (12.0 * local_twice_area));
        mesh.cell_moment_yy.push_back(moment_yy_numerator / (6.0 * local_twice_area));
        mesh.cell_nodes.insert(mesh.cell_nodes.end(), nodes.begin(), nodes.end());
        mesh.cell_node_offsets.push_back(static_cast<Index>(mesh.cell_nodes.size()));
    }

    std::unordered_map<std::uint64_t, std::int32_t> boundary_by_edge;
    boundary_by_edge.reserve(boundary_edges.size());
    for (const auto& edge : boundary_edges) {
        if (edge.tag == 0) {
            throw std::invalid_argument("l'étiquette zéro est réservée aux faces intérieures");
        }
        boundary_by_edge[edge_key(edge.node_a, edge.node_b)] = edge.tag;
    }

    std::vector<PendingFace> pending_faces;
    std::unordered_map<std::uint64_t, Index> face_by_edge;
    for (Index cell = 0; cell < cells.size(); ++cell) {
        const auto& nodes = cells[cell];
        for (std::size_t local = 0; local < nodes.size(); ++local) {
            const Index node_a = nodes[local];
            const Index node_b = nodes[(local + 1U) % nodes.size()];
            const auto key = edge_key(node_a, node_b);
            const auto [iterator, inserted] =
                face_by_edge.emplace(key, static_cast<Index>(pending_faces.size()));
            if (inserted) {
                pending_faces.push_back({node_a, node_b, cell, invalid_index});
            } else {
                auto& face = pending_faces[iterator->second];
                if (face.neighbour != invalid_index) {
                    throw std::invalid_argument(
                        "maillage non-manifold : plus de deux cellules par face");
                }
                face.neighbour = cell;
            }
        }
    }

    mesh.face_node_a.reserve(pending_faces.size());
    mesh.face_node_b.reserve(pending_faces.size());
    mesh.face_owner.reserve(pending_faces.size());
    mesh.face_neighbour.reserve(pending_faces.size());
    mesh.face_x.reserve(pending_faces.size());
    mesh.face_y.reserve(pending_faces.size());
    mesh.face_normal_x.reserve(pending_faces.size());
    mesh.face_normal_y.reserve(pending_faces.size());
    mesh.face_length.reserve(pending_faces.size());
    mesh.face_boundary_tag.reserve(pending_faces.size());

    std::vector<std::vector<Index>> cell_faces(cells.size());
    for (Index face_id = 0; face_id < pending_faces.size(); ++face_id) {
        const auto& face = pending_faces[face_id];
        const double dx = mesh.node_x[face.node_b] - mesh.node_x[face.node_a];
        const double dy = mesh.node_y[face.node_b] - mesh.node_y[face.node_a];
        const double length = std::hypot(dx, dy);
        if (!(length > 0.0)) {
            throw std::invalid_argument("face de longueur nulle");
        }
        mesh.face_node_a.push_back(face.node_a);
        mesh.face_node_b.push_back(face.node_b);
        mesh.face_owner.push_back(face.owner);
        mesh.face_neighbour.push_back(face.neighbour);
        mesh.face_x.push_back(0.5 * (mesh.node_x[face.node_a] + mesh.node_x[face.node_b]));
        mesh.face_y.push_back(0.5 * (mesh.node_y[face.node_a] + mesh.node_y[face.node_b]));
        mesh.face_normal_x.push_back(dy / length);
        mesh.face_normal_y.push_back(-dx / length);
        mesh.face_length.push_back(length);
        if (face.neighbour == invalid_index) {
            const auto boundary = boundary_by_edge.find(edge_key(face.node_a, face.node_b));
            mesh.face_boundary_tag.push_back(boundary == boundary_by_edge.end() ? 1
                                                                                : boundary->second);
        } else {
            if (boundary_by_edge.contains(edge_key(face.node_a, face.node_b))) {
                throw std::invalid_argument("une face intérieure est déclarée comme frontière");
            }
            mesh.face_boundary_tag.push_back(0);
        }
        cell_faces[face.owner].push_back(face_id);
        if (face.neighbour != invalid_index) {
            cell_faces[face.neighbour].push_back(face_id);
        }
    }

    mesh.cell_face_offsets.reserve(cells.size() + 1U);
    mesh.cell_face_offsets.push_back(0U);
    for (const auto& faces : cell_faces) {
        mesh.cell_faces.insert(mesh.cell_faces.end(), faces.begin(), faces.end());
        mesh.cell_face_offsets.push_back(static_cast<Index>(mesh.cell_faces.size()));
    }
    if (mesh.boundary_names.empty()) {
        mesh.boundary_names.emplace(1, "Boundary");
    }
    mesh.validate();
    return mesh;
}

Mesh2d make_unit_square_triangular_mesh(Index cells_x, Index cells_y) {
    if (cells_x == 0U || cells_y == 0U) {
        throw std::invalid_argument("la résolution du maillage doit être strictement positive");
    }
    const Index nodes_x = cells_x + 1U;
    const Index nodes_y = cells_y + 1U;
    std::vector<double> node_x(static_cast<std::size_t>(nodes_x) * nodes_y);
    std::vector<double> node_y(node_x.size());
    const auto node_id = [nodes_x](Index i, Index j) { return j * nodes_x + i; };
    for (Index j = 0; j < nodes_y; ++j) {
        for (Index i = 0; i < nodes_x; ++i) {
            node_x[node_id(i, j)] = static_cast<double>(i) / cells_x;
            node_y[node_id(i, j)] = static_cast<double>(j) / cells_y;
        }
    }

    std::vector<std::vector<Index>> cells;
    cells.reserve(static_cast<std::size_t>(2U) * cells_x * cells_y);
    for (Index j = 0; j < cells_y; ++j) {
        for (Index i = 0; i < cells_x; ++i) {
            const Index n00 = node_id(i, j);
            const Index n10 = node_id(i + 1U, j);
            const Index n01 = node_id(i, j + 1U);
            const Index n11 = node_id(i + 1U, j + 1U);
            if (((i + j) & 1U) == 0U) {
                cells.push_back({n00, n10, n11});
                cells.push_back({n00, n11, n01});
            } else {
                cells.push_back({n00, n10, n01});
                cells.push_back({n10, n11, n01});
            }
        }
    }

    std::vector<BoundaryEdge> boundaries;
    boundaries.reserve(static_cast<std::size_t>(2U) * (cells_x + cells_y));
    for (Index j = 0; j < cells_y; ++j) {
        boundaries.push_back({node_id(0U, j), node_id(0U, j + 1U), 1});
        boundaries.push_back({node_id(cells_x, j), node_id(cells_x, j + 1U), 2});
    }
    for (Index i = 0; i < cells_x; ++i) {
        boundaries.push_back({node_id(i, 0U), node_id(i + 1U, 0U), 3});
        boundaries.push_back({node_id(i, cells_y), node_id(i + 1U, cells_y), 4});
    }
    return build_mesh_2d(std::move(node_x), std::move(node_y), cells, boundaries,
                         {{1, "Left"}, {2, "Right"}, {3, "Bottom"}, {4, "Top"}});
}

}  // namespace pde
