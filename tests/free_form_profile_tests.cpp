#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "free_form_profile.hpp"

namespace {

using pde::Index;
using pde::Mesh2d;
using pde::Vec2;
using pde::app::FreeFormInfeasible;
using pde::app::FreeFormProfile;

void require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

template <typename Exception, typename Action>
void require_rejected(Action action) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("un cas invalide a été accepté");
}

constexpr Index intervals = 30;
constexpr Index ring = 2 * intervals + 2;

// Profil cambré, fermeture inclinée à deux arêtes et deux couches fluides.
// Les indices 0 et 30, 31, 32 sont respectivement le nez et la fermeture.
Mesh2d fixture() {
    std::vector<double> x;
    std::vector<double> y;
    for (double scale : {1.0, 1.4, 2.0}) {
        for (Index i = 0; i < ring; ++i) {
            const bool upper = i <= intervals;
            const double s = static_cast<double>(upper ? i : ring - i) / intervals;
            double a = s;
            double b = upper ? 0.38 * s * (1.0 - s) + 0.01 * s : -0.26 * s * (1.0 - s) - 0.01 * s;
            if (i == intervals || i == intervals + 2) {
                a += upper ? 0.002 : -0.002;
            }
            if (i == intervals + 1) {
                a = 1.0;
                b = 0.0;
            }
            x.push_back(0.5 + scale * (a - 0.5));
            y.push_back(scale * b);
        }
    }
    std::vector<std::vector<Index>> cells;
    std::vector<pde::BoundaryEdge> boundaries;
    for (Index i = 0; i < ring; ++i) {
        const Index j = (i + 1) % ring;
        cells.push_back({i, j, j + ring, i + ring});
        cells.push_back({i + ring, j + ring, j + 2 * ring, i + 2 * ring});
        boundaries.push_back({i, j, 23});
        boundaries.push_back({i + 2 * ring, j + 2 * ring, i == 30 ? 9 : 7});
    }
    return pde::build_mesh_2d(std::move(x), std::move(y), cells, boundaries,
                              {{23, "Airfoil"}, {7, "Farfield"}, {9, "Outlet"}});
}

void check_topology(const Mesh2d& a, const Mesh2d& b) {
    require(a.cell_node_offsets == b.cell_node_offsets && a.cell_nodes == b.cell_nodes &&
                a.cell_face_offsets == b.cell_face_offsets && a.cell_faces == b.cell_faces &&
                a.face_owner == b.face_owner && a.face_neighbour == b.face_neighbour &&
                a.face_node_a == b.face_node_a && a.face_node_b == b.face_node_b &&
                a.face_boundary_tag == b.face_boundary_tag && a.boundary_names == b.boundary_names,
            "la topologie ou les groupes ont changé");
}

void check_controls(const Mesh2d& original, std::size_t count) {
    const FreeFormProfile profile(original, count, 0.03);
    std::vector<double> variables(2 * count, 0.5);
    const auto neutral = profile.deform(variables);
    require(neutral.node_x == original.node_x && neutral.node_y == original.node_y,
            "la forme neutre diffère de la référence");
    const auto tangent = [&](Index a, Index b) {
        const Vec2 v{original.node_x[b] - original.node_x[a],
                     original.node_y[b] - original.node_y[a]};
        return (1.0 / pde::norm(v)) * v;
    };
    for (std::size_t j = 0; j < variables.size(); ++j) {
        variables[j] = 0.51;
        const auto candidate = profile.deform(variables);
        variables[j] = 0.5;
        check_topology(original, candidate);
        bool moved_wall = false;
        bool moved_fluid = false;
        for (Index i = 0; i < original.node_count(); ++i) {
            const Vec2 d{candidate.node_x[i] - original.node_x[i],
                         candidate.node_y[i] - original.node_y[i]};
            if (pde::norm(d) == 0.0) {
                continue;
            }
            require(i < 2 * ring, "frontière externe déplacée");
            if (i >= ring) {
                moved_fluid = true;
                continue;
            }
            moved_wall = true;
            require(i != 0 && (i < intervals || i > intervals + 2), "nez ou fermeture déplacé");
            require(j < count ? i < intervals && d.y > 0.0 : i > intervals + 2 && d.y < 0.0,
                    "mauvais côté ou déplacement vers l'intérieur");
            require(pde::norm(d) <= 6.0e-4 + 1.0e-15, "amplitude de déplacement excessive");
            const Vec2 t = tangent(i - 1, i) + tangent(i, (i + 1) % ring);
            require(std::abs(pde::dot(t, d)) < 1.0e-15, "déplacement non normal");
        }
        require(moved_wall, "contrôle sans effet sur la paroi");
        if (j == count / 2) {
            require(moved_fluid, "déformation non prolongée dans le fluide");
        }
    }
}

void check_rejections(const Mesh2d& original) {
    require_rejected<std::invalid_argument>([&] { FreeFormProfile p(original, 2, 0.03); });
    require_rejected<std::invalid_argument>([&] { FreeFormProfile p(original, 25, 0.03); });
    require_rejected<std::invalid_argument>([&] { FreeFormProfile p(original, 10, 0.0); });
    require_rejected<std::invalid_argument>([&] { FreeFormProfile p(original, 10, 0.101); });
    Mesh2d wrong = original;
    wrong.boundary_names.erase(23);
    require_rejected<FreeFormInfeasible>([&] { FreeFormProfile p(wrong, 10, 0.1); });
    wrong = original;
    wrong.face_node_b.clear();
    require_rejected<FreeFormInfeasible>([&] { FreeFormProfile p(wrong, 10, 0.1); });
    const FreeFormProfile profile(original, 10, 0.1);
    std::vector<double> variables(20, 0.5);
    for (double value : {-0.01, 1.01, std::numeric_limits<double>::quiet_NaN()}) {
        variables.front() = value;
        require_rejected<std::invalid_argument>(
            [&] { static_cast<void>(profile.deform(variables)); });
    }
    // Au milieu, l'épaisseur initiale vaut 0,17. Deux déplacements
    // d'environ 0,06 l'amènent sous 50 % sans que les deux peaux se touchent.
    for (double value : {0.20, 0.0}) {
        std::fill(variables.begin(), variables.end(), value);
        require_rejected<FreeFormInfeasible>([&] { static_cast<void>(profile.deform(variables)); });
    }
    variables.pop_back();
    require_rejected<std::invalid_argument>([&] { static_cast<void>(profile.deform(variables)); });
}

}  // namespace

int main() {
    try {
        const Mesh2d mesh = fixture();
        for (std::size_t n : {3U, 10U, 24U}) {
            check_controls(mesh, n);
        }
        check_rejections(mesh);
        std::cout << "[OK] déformation normale, indépendance, ancrages, topologie et épaisseur\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ÉCHEC] " << error.what() << '\n';
        return 1;
    }
}
