#include "pde/mesh/extrusion.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pde {
namespace {

void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

Index checked_index(std::uint64_t size) {
    if (size >= invalid_index) {
        throw std::length_error("extrusion au-delà de la capacité des indices 32 bits");
    }
    return static_cast<Index>(size);
}

void check_csr(const std::vector<Index>& offsets, const std::vector<Index>& ids, std::size_t rows,
               std::size_t bound) {
    require(offsets.size() == rows + 1U && offsets.front() == 0U && offsets.back() == ids.size() &&
                std::is_sorted(offsets.begin(), offsets.end()) &&
                std::all_of(ids.begin(), ids.end(), [bound](Index id) { return id < bound; }),
            "connectivité CSR invalide pour l'extrusion");
}

std::span<const Index> row(const std::vector<Index>& offsets, const std::vector<Index>& ids,
                           Index id) {
    const auto begin = offsets.at(id);
    const auto end = offsets.at(static_cast<std::size_t>(id) + 1U);
    require(begin <= end && end <= ids.size(), "indices de ligne CSR invalides");
    return std::span<const Index>(ids).subspan(begin, end - begin);
}

bool finite_point(double x, double y, double z) {
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
}

bool is_cap(std::int32_t tag) { return tag == z_min_tag || tag == z_max_tag; }

}  // namespace

std::span<const Index> Mesh3d::nodes_of_cell(Index cell) const {
    return row(cell_node_offsets, cell_nodes, cell);
}

std::span<const Index> Mesh3d::faces_of_cell(Index cell) const {
    return row(cell_face_offsets, cell_faces, cell);
}

std::span<const Index> Mesh3d::nodes_of_face(Index face) const {
    return row(face_node_offsets, face_nodes, face);
}

Mesh3d extrude_mesh(const Mesh2d& section, Index layers, double depth) {
    require(layers > 0 && depth > 0 && std::isfinite(depth) && depth / layers > 0,
            "l'extrusion requiert une profondeur finie et des couches strictement positives");
    const auto nodes = checked_index(section.node_count());
    const auto cells = checked_index(section.cell_count());
    const auto sides = checked_index(section.face_count());
    require(nodes && cells && sides && section.cell_y.size() == cells &&
                section.face_y.size() == sides && section.face_node_a.size() == sides &&
                section.face_node_b.size() == sides,
            "section vide ou incomplète");
    check_csr(section.cell_node_offsets, section.cell_nodes, cells, nodes);
    check_csr(section.cell_face_offsets, section.cell_faces, cells, sides);
    section.validate();
    require(!section.boundary_names.contains(z_min_tag) &&
                !section.boundary_names.contains(z_max_tag) &&
                std::none_of(section.face_boundary_tag.begin(), section.face_boundary_tag.end(),
                             is_cap),
            "étiquette de section réservée à une extrémité de l'extrusion");

    // Borne chaque tableau avant toute allocation ou multiplication d'indices 32 bits.
    const std::uint64_t nz = layers;
    const auto nn = checked_index(nodes * (nz + 1U));
    const auto nc = checked_index(cells * nz);
    const auto lateral = checked_index(sides * nz);
    const auto nf = checked_index(lateral + cells * (nz + 1U));
    const auto cell_node_count = checked_index(section.cell_nodes.size() * nz * 2U);
    const auto cell_face_count = checked_index((section.cell_faces.size() + 2ULL * cells) * nz);
    const auto face_node_count =
        checked_index(4ULL * lateral + section.cell_nodes.size() * (nz + 1U));

    Mesh3d m;
    m.layers = layers;
    m.depth = depth;
    m.nodes_per_plane = nodes;
    m.cells_per_layer = cells;
    m.faces_per_layer = sides;
    m.boundary_names = section.boundary_names;
    m.boundary_names.emplace(z_min_tag, "ZMin");
    m.boundary_names.emplace(z_max_tag, "ZMax");
    m.node_x.reserve(nn);
    m.node_y.reserve(nn);
    m.node_z.reserve(nn);
    m.cell_x.reserve(nc);
    m.cell_y.reserve(nc);
    m.cell_z.reserve(nc);
    m.cell_volume.reserve(nc);
    m.cell_nodes.reserve(cell_node_count);
    m.cell_node_offsets.reserve(nc + 1U);
    m.cell_node_offsets.push_back(0);
    m.cell_faces.reserve(cell_face_count);
    m.cell_face_offsets.reserve(nc + 1U);
    m.cell_face_offsets.push_back(0);
    m.face_nodes.reserve(face_node_count);
    m.face_node_offsets.reserve(nf + 1U);
    m.face_node_offsets.push_back(0);
    m.face_x.reserve(nf);
    m.face_y.reserve(nf);
    m.face_z.reserve(nf);
    m.face_normal_x.reserve(nf);
    m.face_normal_y.reserve(nf);
    m.face_normal_z.reserve(nf);
    m.face_area.reserve(nf);
    m.face_owner.reserve(nf);
    m.face_neighbour.reserve(nf);
    m.face_boundary_tag.reserve(nf);

    const double dz = depth / layers;
    const auto plane_z = [&](Index k) { return k == layers ? depth : k * dz; };
    for (Index k = 0; k <= layers; ++k) {
        m.node_x.insert(m.node_x.end(), section.node_x.begin(), section.node_x.end());
        m.node_y.insert(m.node_y.end(), section.node_y.begin(), section.node_y.end());
        m.node_z.insert(m.node_z.end(), nodes, plane_z(k));
    }
    for (Index k = 0; k < layers; ++k) {
        const double z = (k + 0.5) * dz;
        for (Index c = 0; c < cells; ++c) {
            const auto base = section.nodes_of_cell(c);
            require(base.size() == 3 || base.size() == 4,
                    "seuls les triangles et quadrilatères peuvent être extrudés");
            for (const Index plane : {k, k + 1U}) {
                for (const Index n : base) {
                    m.cell_nodes.push_back(plane * nodes + n);
                }
            }
            m.cell_node_offsets.push_back(static_cast<Index>(m.cell_nodes.size()));
            m.cell_x.push_back(section.cell_x[c]);
            m.cell_y.push_back(section.cell_y[c]);
            m.cell_z.push_back(z);
            m.cell_volume.push_back(section.cell_area[c] * dz);
            for (const Index f : section.faces_of_cell(c)) {
                m.cell_faces.push_back(k * sides + f);
            }
            m.cell_faces.push_back(lateral + k * cells + c);
            m.cell_faces.push_back(lateral + (k + 1U) * cells + c);
            m.cell_face_offsets.push_back(static_cast<Index>(m.cell_faces.size()));
        }
        for (Index f = 0; f < sides; ++f) {
            require(section.face_node_a[f] < nodes && section.face_node_b[f] < nodes,
                    "sommet de face latérale hors section");
            const Index a = k * nodes + section.face_node_a[f];
            const Index b = k * nodes + section.face_node_b[f];
            m.face_nodes.insert(m.face_nodes.end(), {a, b, b + nodes, a + nodes});
            m.face_node_offsets.push_back(static_cast<Index>(m.face_nodes.size()));
            m.face_x.push_back(section.face_x[f]);
            m.face_y.push_back(section.face_y[f]);
            m.face_z.push_back(z);
            m.face_normal_x.push_back(section.face_normal_x[f]);
            m.face_normal_y.push_back(section.face_normal_y[f]);
            m.face_normal_z.push_back(0.0);
            m.face_area.push_back(section.face_length[f] * dz);
            m.face_owner.push_back(k * cells + section.face_owner[f]);
            const Index other = section.face_neighbour[f];
            m.face_neighbour.push_back(other == invalid_index ? invalid_index : k * cells + other);
            m.face_boundary_tag.push_back(section.face_boundary_tag[f]);
        }
    }
    // Une seule face partagée entre deux couches. La première base, orientée
    // vers -z, est la seule dont l'ordre des nœuds doit être inversé.
    for (Index k = 0; k <= layers; ++k) {
        for (Index c = 0; c < cells; ++c) {
            const auto base = section.nodes_of_cell(c);
            for (std::size_t i = 0; i < base.size(); ++i) {
                m.face_nodes.push_back(k * nodes + base[k == 0 ? base.size() - i - 1U : i]);
            }
            m.face_node_offsets.push_back(static_cast<Index>(m.face_nodes.size()));
            m.face_x.push_back(section.cell_x[c]);
            m.face_y.push_back(section.cell_y[c]);
            m.face_z.push_back(plane_z(k));
            m.face_normal_x.push_back(0.0);
            m.face_normal_y.push_back(0.0);
            m.face_normal_z.push_back(k == 0 ? -1.0 : 1.0);
            m.face_area.push_back(section.cell_area[c]);
            m.face_owner.push_back(k == 0 ? c : (k - 1U) * cells + c);
            m.face_neighbour.push_back(k == 0 || k == layers ? invalid_index : k * cells + c);
            m.face_boundary_tag.push_back(k == 0 ? z_min_tag : k == layers ? z_max_tag : 0);
        }
    }
    m.validate();
    return m;
}

void Mesh3d::validate() const {
    const std::uint64_t nz = layers;
    const auto nn = node_count();
    const auto nc = cell_count();
    const auto nf = face_count();
    const auto lateral = static_cast<std::uint64_t>(faces_per_layer) * nz;
    require(layers && nodes_per_plane && cells_per_layer && faces_per_layer && depth > 0 &&
                std::isfinite(depth) && nn < invalid_index && nc < invalid_index &&
                nf < invalid_index && nn == (nz + 1U) * nodes_per_plane &&
                nc == nz * cells_per_layer && lateral < nf &&
                nf == lateral + (nz + 1U) * cells_per_layer,
            "dimensions d'extrusion incohérentes");
    require(node_y.size() == nn && node_z.size() == nn && cell_y.size() == nc &&
                cell_z.size() == nc && cell_volume.size() == nc && face_y.size() == nf &&
                face_z.size() == nf && face_area.size() == nf && face_normal_x.size() == nf &&
                face_normal_y.size() == nf && face_normal_z.size() == nf &&
                face_owner.size() == nf && face_neighbour.size() == nf &&
                face_boundary_tag.size() == nf,
            "taille de tableau 3D incohérente");
    check_csr(cell_node_offsets, cell_nodes, nc, nn);
    check_csr(cell_face_offsets, cell_faces, nc, nf);
    check_csr(face_node_offsets, face_nodes, nf, nn);

    const double dz = depth / layers;
    for (Index n = 0; n < nn; ++n) {
        const Index plane = n / nodes_per_plane;
        const Index base = n % nodes_per_plane;
        require(finite_point(node_x[n], node_y[n], node_z[n]) && node_x[n] == node_x[base] &&
                    node_y[n] == node_y[base] &&
                    node_z[n] == (plane == layers ? depth : plane * dz),
                "coordonnées incompatibles avec une extrusion droite");
    }
    for (Index f = 0; f < nf; ++f) {
        const Index owner = face_owner[f];
        const Index other = face_neighbour[f];
        const bool boundary = other == invalid_index;
        const auto tag = face_boundary_tag[f];
        const auto vertices = nodes_of_face(f);
        require(owner < nc && other != owner && (boundary || other < nc) &&
                    boundary == (tag != 0) && (vertices.size() == 3 || vertices.size() == 4),
                "face 3D sans propriétaire, voisine ou étiquette cohérente");
        require(face_area[f] > 0.0 && std::isfinite(face_area[f]) &&
                    finite_point(face_x[f], face_y[f], face_z[f]) &&
                    std::abs(std::hypot(face_normal_x[f], face_normal_y[f], face_normal_z[f]) -
                             1.0) < 1.e-12,
                "géométrie de face 3D invalide");
        if (f < lateral) {
            require(!is_cap(tag) && face_normal_z[f] == 0.0 && vertices.size() == 4,
                    "face latérale invalide");
        } else {
            const auto plane = (f - lateral) / cells_per_layer;
            const auto expected = plane == 0 ? z_min_tag : plane == layers ? z_max_tag : 0;
            require(tag == expected && face_normal_z[f] == (plane == 0 ? -1.0 : 1.0),
                    "plan d'extrusion incohérent");
        }
    }

    // Le masque de visite atteste que chaque face interne est référencée
    // exactement une fois par chacune des deux cellules incidentes.
    std::vector<std::uint8_t> visits(nf, 0);
    for (Index c = 0; c < nc; ++c) {
        const auto vertices = nodes_of_cell(c);
        const auto faces = faces_of_cell(c);
        const std::size_t count = vertices.size() / 2U;
        require((vertices.size() == 6 || vertices.size() == 8) && faces.size() == count + 2U &&
                    cell_volume[c] > 0.0 && std::isfinite(cell_volume[c]) &&
                    finite_point(cell_x[c], cell_y[c], cell_z[c]),
                "volume 3D invalide");
        for (std::size_t i = 0; i < count; ++i) {
            const Index a = vertices[i];
            const Index b = vertices[(i + 1U) % count];
            const Index d = vertices[(i + 2U) % count];
            require(a / nodes_per_plane == c / cells_per_layer &&
                        vertices[i + count] == a + nodes_per_plane &&
                        (node_x[b] - node_x[a]) * (node_y[d] - node_y[a]) >
                            (node_x[d] - node_x[a]) * (node_y[b] - node_y[a]),
                    "extrusion non convexe, inversée ou dégénérée");
        }
        double sx = 0, sy = 0, sz = 0, surface = 0;
        for (const Index f : faces) {
            const bool owner = face_owner[f] == c;
            const std::uint8_t bit = owner ? 1U : 2U;
            require((owner || c == face_neighbour[f]) && !(visits[f] & bit),
                    "relation face-cellule 3D invalide ou dupliquée");
            visits[f] |= bit;
            for (const Index n : nodes_of_face(f)) {
                require(std::find(vertices.begin(), vertices.end(), n) != vertices.end(),
                        "sommet de face absent du volume incident");
            }
            const double sign = owner ? 1.0 : -1.0;
            const double distance = (face_x[f] - cell_x[c]) * face_normal_x[f] +
                                    (face_y[f] - cell_y[c]) * face_normal_y[f] +
                                    (face_z[f] - cell_z[c]) * face_normal_z[f];
            require(sign * distance > 0, "normale mal orientée dans le volume");
            sx += sign * face_area[f] * face_normal_x[f];
            sy += sign * face_area[f] * face_normal_y[f];
            sz += sign * face_area[f] * face_normal_z[f];
            surface += face_area[f];
        }
        require(std::hypot(sx, sy, sz) <= 1.e-12 * surface, "volume 3D non fermé");
    }
    for (Index f = 0; f < nf; ++f) {
        require(visits[f] == (face_neighbour[f] == invalid_index ? 1U : 3U),
                "face orpheline du maillage 3D");
    }
}

}  // namespace pde
