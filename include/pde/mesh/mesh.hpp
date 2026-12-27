#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pde/core/types.hpp"

namespace pde {

struct BoundaryEdge {
    Index node_a{invalid_index};
    Index node_b{invalid_index};
    std::int32_t tag{0};
};

// Maillage 2D orienté données. Les tableaux d'une même grandeur sont contigus.
struct Mesh2d {
    std::vector<double> node_x;
    std::vector<double> node_y;

    std::vector<Index> cell_node_offsets;
    std::vector<Index> cell_nodes;
    std::vector<double> cell_x;
    std::vector<double> cell_y;
    std::vector<double> cell_area;
    // Moments centraux surfaciques moyens : <(x-xc)^2>, <(x-xc)(y-yc)>,
    // <(y-yc)^2>. Ils servent aux reconstructions conservatives k-exactes.
    std::vector<double> cell_moment_xx;
    std::vector<double> cell_moment_xy;
    std::vector<double> cell_moment_yy;

    std::vector<Index> face_node_a;
    std::vector<Index> face_node_b;
    std::vector<Index> face_owner;
    std::vector<Index> face_neighbour;
    std::vector<double> face_x;
    std::vector<double> face_y;
    std::vector<double> face_normal_x;
    std::vector<double> face_normal_y;
    std::vector<double> face_length;
    std::vector<std::int32_t> face_boundary_tag;

    std::vector<Index> cell_face_offsets;
    std::vector<Index> cell_faces;

    std::unordered_map<std::int32_t, std::string> boundary_names;

    [[nodiscard]] std::size_t node_count() const noexcept { return node_x.size(); }
    [[nodiscard]] std::size_t cell_count() const noexcept { return cell_x.size(); }
    [[nodiscard]] std::size_t face_count() const noexcept { return face_x.size(); }

    [[nodiscard]] std::span<const Index> nodes_of_cell(Index cell) const;
    [[nodiscard]] std::span<const Index> faces_of_cell(Index cell) const;
    [[nodiscard]] Vec2 cell_center(Index cell) const noexcept;
    [[nodiscard]] Vec2 face_center(Index face) const noexcept;
    [[nodiscard]] Vec2 face_normal(Index face) const noexcept;

    // Lève une exception descriptive si la topologie ou la géométrie est invalide.
    void validate() const;
};

[[nodiscard]] Mesh2d build_mesh_2d(
    std::vector<double> node_x, std::vector<double> node_y,
    const std::vector<std::vector<Index>>& cells,
    const std::vector<BoundaryEdge>& boundary_edges = {},
    std::unordered_map<std::int32_t, std::string> boundary_names = {});

// Générateur de validation. Chaque quadrilatère logique est scindé en triangles
// avec diagonales alternées afin d'éviter un biais directionnel uniforme.
[[nodiscard]] Mesh2d make_unit_square_triangular_mesh(Index cells_x, Index cells_y);

}  // namespace pde
