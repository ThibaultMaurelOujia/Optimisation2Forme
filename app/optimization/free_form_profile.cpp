#include "free_form_profile.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include <utility>

namespace pde::app {
namespace {

using Side = std::vector<Index>;
using Coordinates = std::vector<double>;

bool airfoil(std::string name) {
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return name == "airfoil";
}

void check_order(const Side& side, const Coordinates& x) {
    for (std::size_t i = 1; i < side.size(); ++i) {
        if (!(x[side[i]] > x[side[i - 1]])) {
            throw FreeFormInfeasible("retournement local du contour de profil");
        }
    }
}

// Les faces sont orientées avec le fluide à gauche. Sur le trou Airfoil,
// le parcours va donc du nez vers l'extrados puis descend le bord de fuite.
// La fermeture peut être oblique et contenir plusieurs arêtes.
std::pair<Side, Side> trace_sides(const Mesh2d& mesh, const std::vector<BoundaryEdge>& boundaries) {
    const auto& x = mesh.node_x;
    const auto& y = mesh.node_y;
    std::vector<Index> next(x.size(), invalid_index);
    Index nose = invalid_index;
    Index aft = invalid_index;
    std::size_t edges = 0;
    for (const auto& [a, b, tag] : boundaries) {
        const auto group = mesh.boundary_names.find(tag);
        if (group == mesh.boundary_names.end() || !airfoil(group->second)) {
            continue;
        }
        if (next[a] != invalid_index) {
            throw FreeFormInfeasible("bifurcation de la paroi Airfoil");
        }
        next[a] = b;
        ++edges;
        if (nose == invalid_index || x[a] < x[nose]) {
            nose = a;
        }
        if (aft == invalid_index || x[a] > x[aft]) {
            aft = a;
        }
    }
    if (nose == invalid_index || !(x[aft] > x[nose])) {
        throw FreeFormInfeasible("paroi Airfoil absente ou dégénérée");
    }

    Side contour;
    Index node = nose;
    do {
        if (node == invalid_index || contour.size() == edges) {
            throw FreeFormInfeasible("paroi Airfoil ouverte ou incohérente");
        }
        contour.push_back(node);
        node = next[node];
    } while (node != nose);
    if (contour.size() != edges) {
        throw FreeFormInfeasible("plusieurs composantes Airfoil");
    }
    contour.push_back(nose);
    const double limit = x[aft] - 0.01 * (x[aft] - x[nose]);
    std::size_t first = edges;
    std::size_t last = 0;
    for (std::size_t i = 0; i < edges; ++i) {
        const Index a = contour[i];
        const Index b = contour[i + 1];
        if (std::min(x[a], x[b]) >= limit && y[a] - y[b] > std::abs(x[b] - x[a])) {
            first = std::min(first, i);
            last = i + 1;
        }
    }
    if (first >= last) {
        throw FreeFormInfeasible("bord de fuite fini introuvable sur Airfoil");
    }
    Side upper(contour.begin(), contour.begin() + static_cast<std::ptrdiff_t>(first + 1));
    Side lower(contour.rbegin(), contour.rbegin() + static_cast<std::ptrdiff_t>(edges - last + 1));
    check_order(upper, x);
    check_order(lower, x);
    return {std::move(upper), std::move(lower)};
}

// N nœuds intérieurs répartis selon les stations de paroi, pour desservir
// aussi les zones raffinées du nez et du bord de fuite sur le maillage léger.
Coordinates spline_knots(const Side& side, const Coordinates& x, std::size_t count) {
    Coordinates knots(4U, x[side.front()]);
    for (std::size_t j = 1; j <= count; ++j) {
        const double rank =
            static_cast<double>(j * (side.size() - 1)) / static_cast<double>(count + 1);
        const auto left = static_cast<std::size_t>(rank);
        knots.push_back(
            std::lerp(x[side[left]], x[side[left + 1]], rank - static_cast<double>(left)));
    }
    knots.insert(knots.end(), 4U, x[side.back()]);
    return knots;
}

// Récurrence de Cox-de Boor. Deux coefficients nuls à chaque extrémité
// imposent un déplacement et une pente nuls. Les bases restantes sont positives
// et leur somme ne dépasse pas un.
void append_basis(Coordinates& result, double x, const Coordinates& knots) {
    Coordinates weights(knots.size() - 1, 0.0);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = knots[i] <= x && x < knots[i + 1] ? 1.0 : 0.0;
    }
    for (std::size_t degree = 1; degree <= 3; ++degree) {
        for (std::size_t i = 0; i + degree < weights.size(); ++i) {
            const double a = knots[i + degree] - knots[i];
            const double b = knots[i + degree + 1] - knots[i + 1];
            weights[i] = (a > 0.0 ? weights[i] * (x - knots[i]) / a : 0.0) +
                         (b > 0.0 ? weights[i + 1] * (knots[i + degree + 1] - x) / b : 0.0);
        }
    }
    // Au degré trois, les trois derniers emplacements de travail sont inutilisés.
    const auto count = knots.size() - 8;
    for (std::size_t i = 0; i < count; ++i) {
        result.push_back(weights[i + 2]);
    }
}

// Interpolation sur le contour polygonal, à l'intérieur de sa projection.
struct Segment {
    Index a;
    Index b;
    double fraction;
    double height;
};

Segment interpolate(const Side& side, const Coordinates& x, const Coordinates& y, double station) {
    const auto right = std::lower_bound(side.begin() + 1, side.end(), station,
                                        [&](Index id, double s) { return x[id] < s; });
    const Index a = *(right - 1);
    const Index b = *right;
    const double fraction = (station - x[a]) / (x[b] - x[a]);
    return {a, b, fraction, std::lerp(y[a], y[b], fraction)};
}

void check_thickness(const Side& upper, const Side& lower, const Mesh2d& reference,
                     const Coordinates& x, const Coordinates& y) {
    const auto& x0 = reference.node_x;
    const auto& y0 = reference.node_y;
    // Si la fermeture est oblique, elle complète le côté le plus court
    // jusqu'à la dernière abscisse, y compris si une station s'en approche.
    const Index tip = x0[upper.back()] > x0[lower.back()] ? upper.back() : lower.back();
    const auto height = [&](const Side& side, const Coordinates& xx, const Coordinates& yy,
                            double s) {
        const Index last = side.back();
        if (s > xx[last]) {
            return std::lerp(yy[last], yy[tip], (s - xx[last]) / (xx[tip] - xx[last]));
        }
        return interpolate(side, xx, yy, s).height;
    };
    // L'écart entre deux épaisseurs polygonales est affine par morceaux.
    // Ses minima sont atteints aux sommets des quatre graphes réunis.
    for (const auto* side : {&upper, &lower}) {
        for (Index id : *side) {
            for (double s : {x0[id], x[id]}) {
                if (s <= x0[upper.front()] || s >= x0[tip]) {
                    continue;
                }
                const double original = height(upper, x0, y0, s) - height(lower, x0, y0, s);
                const double current = height(upper, x, y, s) - height(lower, x, y, s);
                if (!(original > 0.0 && current >= 0.5 * original)) {
                    throw FreeFormInfeasible(
                        "épaisseur locale inférieure à la moitié de la référence");
                }
            }
        }
    }
}

}  // namespace

FreeFormProfile::FreeFormProfile(Mesh2d reference, std::size_t controls_per_side,
                                 double max_displacement)
    : reference_(std::move(reference)), count_(controls_per_side) {
    if (count_ < 3 || count_ > 100 || !(max_displacement > 0.0 && max_displacement <= 0.1)) {
        throw std::invalid_argument("paramètres de déformation libre invalides");
    }
    const auto& mesh = reference_;
    if (mesh.face_node_a.size() != mesh.face_count() ||
        mesh.face_node_b.size() != mesh.face_count() || mesh.cell_node_offsets.empty() ||
        mesh.cell_node_offsets.front() != 0 ||
        mesh.cell_node_offsets.back() != mesh.cell_nodes.size() ||
        !std::is_sorted(mesh.cell_node_offsets.begin(), mesh.cell_node_offsets.end())) {
        throw FreeFormInfeasible("connectivité incomplète du maillage de référence");
    }
    for (const auto* ids : {&mesh.cell_nodes, &mesh.face_node_a, &mesh.face_node_b}) {
        if (std::any_of(ids->begin(), ids->end(),
                        [&](Index id) { return id >= mesh.node_count(); })) {
            throw FreeFormInfeasible("nœud de référence hors limites");
        }
    }
    try {
        mesh.validate();
    } catch (const std::runtime_error& error) {
        throw FreeFormInfeasible(error.what());
    }
    const auto& x = mesh.node_x;
    const auto& y = mesh.node_y;
    std::vector<bool> boundary(x.size(), false);
    for (Index face = 0; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] == invalid_index) {
            const Index a = mesh.face_node_a[face];
            const Index b = mesh.face_node_b[face];
            boundaries_.push_back({a, b, mesh.face_boundary_tag[face]});
            boundary[a] = boundary[b] = true;
        }
    }
    auto [upper, lower] = trace_sides(mesh, boundaries_);
    upper_ = std::move(upper);
    lower_ = std::move(lower);
    check_thickness(upper_, lower_, mesh, x, y);
    const double start = x[upper_.front()];
    const double end = std::min(x[upper_.back()], x[lower_.back()]);
    const double chord = 0.5 * (x[upper_.back()] + x[lower_.back()]) - start;
    for (const auto* side : {&upper_, &lower_}) {
        if (side->size() < count_ + 2) {
            throw FreeFormInfeasible("seulement " + std::to_string(side->size() - 2) +
                                     " stations mobiles pour " + std::to_string(count_) +
                                     " contrôles par côté, augmenter --resolution");
        }
        const bool top = side == &upper_;
        const auto knots = spline_knots(*side, x, count_);
        // Les deux premières bases sont bloquées. Pour la base i=j+2,
        // l'abscisse de Greville est la moyenne des nœuds i+1 à i+3.
        for (std::size_t j = 0; j < count_; ++j) {
            const double station = (knots[j + 3] + knots[j + 4] + knots[j + 5]) / 3.;
            const auto part = interpolate(*side, x, y, station);
            stations_.push_back({part.a, part.b, part.fraction});
        }
        const auto unit = [&](Index a, Index b) {
            const Vec2 tangent{x[b] - x[a], y[b] - y[a]};
            return (1.0 / norm(tangent)) * tangent;
        };
        for (std::size_t i = 1; i + 1 < side->size(); ++i) {
            const Index node = (*side)[i];
            const Vec2 tangent = unit((*side)[i - 1], node) + unit(node, (*side)[i + 1]);
            const double scale = (top ? 1.0 : -1.0) * max_displacement * chord / norm(tangent);
            wall_.push_back({node, top ? 0U : count_, scale * Vec2{-tangent.y, tangent.x}});
            append_basis(basis_, x[node], knots);
        }
    }

    // Prolongement vertical de la paroi au fluide. La pondération quintique
    // a deux dérivées nulles à la paroi et à la coupure de 0,4 corde.
    for (Index node = 0; node < mesh.node_count(); ++node) {
        if (boundary[node] || x[node] <= start || x[node] >= end) {
            continue;
        }
        const auto top = interpolate(upper_, x, y, x[node]);
        const auto bottom = interpolate(lower_, x, y, x[node]);
        const auto& segment = y[node] >= 0.5 * (top.height + bottom.height) ? top : bottom;
        const double t = 1.0 - std::abs(y[node] - segment.height) / (0.4 * chord);
        if (t > 0.0) {
            const double weight = t * t * t * (10.0 + t * (6.0 * t - 15.0));
            extension_.push_back({node, segment.a, segment.b, weight * (1.0 - segment.fraction),
                                  weight * segment.fraction});
        }
    }
}

std::vector<double> FreeFormProfile::roughness_matrix() const {
    const auto& x = reference_.node_x;
    const double chord = 0.5 * (x[upper_.back()] + x[lower_.back()]) - x[upper_.front()];
    const std::size_t n = 2 * count_;
    std::vector<double> q(n * n, 0.0);
    std::vector<double> curvature(count_);
    std::size_t first = 0;
    for (const auto* side : {&upper_, &lower_}) {
        // wall_ et basis_ contiennent uniquement les stations mobiles, dans
        // l'ordre de parcours de chaque côté. Le nez et la fuite restent fixes.
        const std::size_t offset = wall_[first].offset;
        const auto vertical = [&](std::size_t i, std::size_t j) {
            if (i == 0 || i + 1 == side->size()) return 0.0;
            const std::size_t row = first + i - 1;
            return 2.0 * wall_[row].normal.y * basis_[row * count_ + j] / chord;
        };
        for (std::size_t i = 1; i + 1 < side->size(); ++i) {
            const double left = (x[(*side)[i]] - x[(*side)[i - 1]]) / chord;
            const double right = (x[(*side)[i + 1]] - x[(*side)[i]]) / chord;
            const double weight = 0.5 * (left + right);
            for (std::size_t j = 0; j < count_; ++j) {
                const double y = vertical(i, j);
                curvature[j] =
                    ((vertical(i + 1, j) - y) / right - (y - vertical(i - 1, j)) / left) / weight;
            }
            // Produit extérieur pondéré de la ligne des dérivées secondes.
            for (std::size_t j = 0; j < count_; ++j) {
                if (curvature[j] == 0.0) continue;
                for (std::size_t k = j; k < count_; ++k) {
                    const auto a = offset + j, b = offset + k;
                    q[a * n + b] += weight * curvature[j] * curvature[k];
                    q[b * n + a] = q[a * n + b];
                }
            }
        }
        first += side->size() - 2;
    }
    return q;
}

std::vector<Vec2> FreeFormProfile::control_points(const Mesh2d& mesh) const {
    if (mesh.node_x.size() != reference_.node_x.size() ||
        mesh.node_y.size() != reference_.node_y.size() ||
        mesh.face_node_a != reference_.face_node_a || mesh.face_node_b != reference_.face_node_b)
        throw std::invalid_argument("maillage incompatible avec les repères du profil");
    std::vector<Vec2> result;
    result.reserve(stations_.size());
    for (const auto& [a, b, f] : stations_) {
        result.push_back({std::lerp(mesh.node_x[a], mesh.node_x[b], f),
                          std::lerp(mesh.node_y[a], mesh.node_y[b], f)});
    }
    return result;
}

Mesh2d FreeFormProfile::deform(std::span<const double> normalized) const {
    if (normalized.size() != 2 * count_ ||
        !std::all_of(normalized.begin(), normalized.end(),
                     [](double v) { return v >= 0.0 && v <= 1.0; })) {
        throw std::invalid_argument("vecteur de déformation libre invalide");
    }
    if (std::all_of(normalized.begin(), normalized.end(), [](double v) { return v == 0.5; })) {
        return reference_;
    }
    auto x = reference_.node_x;
    auto y = reference_.node_y;
    std::size_t entry = 0;
    for (const auto& [node, offset, normal] : wall_) {
        double amplitude = 0.0;
        for (std::size_t j = 0; j < count_; ++j) {
            amplitude += basis_[entry++] * (2.0 * normalized[offset + j] - 1.0);
        }
        x[node] += amplitude * normal.x;
        y[node] += amplitude * normal.y;
    }
    check_order(upper_, x);
    check_order(lower_, x);
    check_thickness(upper_, lower_, reference_, x, y);
    for (const auto& [node, a, b, wa, wb] : extension_) {
        x[node] += wa * (x[a] - reference_.node_x[a]) + wb * (x[b] - reference_.node_x[b]);
        y[node] += wa * (y[a] - reference_.node_y[a]) + wb * (y[b] - reference_.node_y[b]);
    }
    std::vector<std::vector<Index>> cells;
    cells.reserve(reference_.cell_count());
    for (Index cell = 0; cell < reference_.cell_count(); ++cell) {
        const auto nodes = reference_.nodes_of_cell(cell);
        for (std::size_t j = 0; j < nodes.size(); ++j) {
            const Index a = nodes[j];
            const Index b = nodes[(j + 1) % nodes.size()];
            const Index c = nodes[(j + 2) % nodes.size()];
            if (!((x[b] - x[a]) * (y[c] - y[b]) > (y[b] - y[a]) * (x[c] - x[b]))) {
                throw FreeFormInfeasible("cellule non convexe ou inversée après déformation");
            }
        }
        cells.emplace_back(nodes.begin(), nodes.end());
    }
    try {
        auto mesh = build_mesh_2d(std::move(x), std::move(y), cells, boundaries_,
                                  reference_.boundary_names);
        if (mesh.cell_nodes != reference_.cell_nodes ||
            mesh.face_node_a != reference_.face_node_a ||
            mesh.face_node_b != reference_.face_node_b ||
            mesh.face_boundary_tag != reference_.face_boundary_tag) {
            throw FreeFormInfeasible("connectivité modifiée par la déformation libre");
        }
        return mesh;
    } catch (const std::invalid_argument& error) {
        throw FreeFormInfeasible(error.what());
    } catch (const std::runtime_error& error) {
        throw FreeFormInfeasible(error.what());
    }
}

}  // namespace pde::app
