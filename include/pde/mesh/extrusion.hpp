#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "pde/mesh/mesh.hpp"

namespace pde {

// Les étiquettes latérales sont celles de la section 2D. Ces deux valeurs
// réservées identifient les plans extrêmes, indépendamment des noms Gmsh.
inline constexpr std::int32_t z_min_tag = std::numeric_limits<std::int32_t>::min();
inline constexpr std::int32_t z_max_tag = z_min_tag + 1;

// Extrusion droite suivant +z. Une section en triangles ou quadrilatères donne
// des prismes ou hexaèdres linéaires. L'ordre des indices de la section est
// préservé dans chaque couche. Chaque volume énumère la base trigonométrique
// puis les mêmes sommets sur le plan suivant. Les faces latérales de toutes
// les couches précèdent les plans z, de bas en haut. Une face intérieure est
// unique et sa normale pointe du propriétaire vers le voisin.
struct Mesh3d {
    Index layers{};
    Index nodes_per_plane{};
    Index cells_per_layer{};
    Index faces_per_layer{};  // Faces latérales uniquement.
    double depth{};

    std::vector<double> node_x, node_y, node_z;
    std::vector<double> cell_x, cell_y, cell_z, cell_volume;
    std::vector<double> face_x, face_y, face_z, face_area;
    std::vector<double> face_normal_x, face_normal_y, face_normal_z;
    std::vector<Index> face_owner, face_neighbour;
    std::vector<std::int32_t> face_boundary_tag;
    std::vector<Index> cell_node_offsets, cell_nodes;
    std::vector<Index> cell_face_offsets, cell_faces;
    std::vector<Index> face_node_offsets, face_nodes;
    std::unordered_map<std::int32_t, std::string> boundary_names;

    [[nodiscard]] std::size_t node_count() const noexcept { return node_x.size(); }
    [[nodiscard]] std::size_t cell_count() const noexcept { return cell_x.size(); }
    [[nodiscard]] std::size_t face_count() const noexcept { return face_x.size(); }
    [[nodiscard]] std::span<const Index> nodes_of_cell(Index cell) const;
    [[nodiscard]] std::span<const Index> faces_of_cell(Index cell) const;
    [[nodiscard]] std::span<const Index> nodes_of_face(Index face) const;
    void validate() const;
};

[[nodiscard]] Mesh3d extrude_mesh(const Mesh2d& section, Index layers = 1U, double depth = 1.0);

}  // namespace pde
