#pragma once

#include <stdexcept>

#include "free_form_profile.hpp"
#include "resident_geometry.hpp"

namespace pde::app {

// Exporter les coefficients déjà calculés pour le chemin CPU évite de
// redifférencier numériquement le profil à partir de maillages perturbés.
inline volume::detail::GeometryInput make_geometry_input(const FreeFormProfile& profile) {
    volume::detail::GeometryInput input;
    const auto& mesh = profile.reference_;
    mesh.validate();
    for (Index c = 0; c < mesh.cell_count(); ++c) {
        if (mesh.nodes_of_cell(c).size() != 4)
            throw std::invalid_argument("la déformation CUDA exige des quadrilatères");
    }
    input.controls_per_side = static_cast<Index>(profile.count_);
    input.x = mesh.node_x;
    input.y = mesh.node_y;
    input.upper = profile.upper_;
    input.lower = profile.lower_;
    input.basis = profile.basis_;
    input.quads = mesh.cell_nodes;
    input.face_a = mesh.face_node_a;
    input.face_b = mesh.face_node_b;
    // Repères puis contour fermé orienté. Conserver les nœuds de la
    // fermeture du bord de fuite, même si les deux côtés ne se touchent pas.
    for (const auto& v : profile.stations_) input.display.push_back({v.left, v.right, v.fraction});
    std::vector<Index> next(mesh.node_count(), invalid_index);
    for (const auto& [a, b, tag] : profile.boundaries_) {
        static_cast<void>(tag);
        next[a] = b;
    }
    const Index start = input.upper.front();
    auto i = start;
    do {
        if (i == invalid_index ||
            input.display.size() > mesh.node_count() + profile.stations_.size())
            throw std::invalid_argument("contour de sortie invalide");
        input.display.push_back({i, i, 0.});
        i = next[i];
    } while (i != start);
    input.display.push_back({start, start, 0.});
    input.wall.reserve(profile.wall_.size());
    for (const auto& w : profile.wall_)
        input.wall.push_back({w.node, static_cast<Index>(w.offset), w.normal.x, w.normal.y});
    input.extension.reserve(profile.extension_.size());
    for (const auto& e : profile.extension_)
        input.extension.push_back({e.node, e.left, e.right, e.weight_left, e.weight_right});
    return input;
}

}  // namespace pde::app
