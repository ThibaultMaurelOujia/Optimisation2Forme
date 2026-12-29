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

// Profil cambré, fermeture à deux arêtes et deux couches fluides.
// Le nez porte l'indice 0 et la fermeture débute à l'indice intervals.
Mesh2d fixture(Index intervals, double tilt, double chord = 1.0, double grading = 0.0) {
    const Index ring = 2 * intervals + 2;
    std::vector<double> x;
    std::vector<double> y;
    for (double scale : {1.0, 1.4, 2.0}) {
        for (Index i = 0; i < ring; ++i) {
            const bool upper = i <= intervals;
            const double t = static_cast<double>(upper ? i : ring - i) / intervals;
            const double s = t * (1.0 + grading * (t - 1.0));
            double a = s;
            double b = upper ? 0.38 * s * (1.0 - s) + 0.01 * s : -0.26 * s * (1.0 - s) - 0.01 * s;
            if (i == intervals || i == intervals + 2) {
                a += upper ? tilt : -tilt;
            }
            if (i == intervals + 1) {
                a = 1.0;
                b = 0.0;
            }
            x.push_back(chord * (0.5 + scale * (a - 0.5)));
            y.push_back(chord * scale * b);
        }
    }
    std::vector<std::vector<Index>> cells;
    std::vector<pde::BoundaryEdge> boundaries;
    for (Index i = 0; i < ring; ++i) {
        const Index j = (i + 1) % ring;
        cells.push_back({i, j, j + ring, i + ring});
        cells.push_back({i + ring, j + ring, j + 2 * ring, i + 2 * ring});
        boundaries.push_back({i, j, 23});
        boundaries.push_back({i + 2 * ring, j + 2 * ring, i == intervals ? 9 : 7});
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

void check_controls(const Mesh2d& original, Index intervals, std::size_t count) {
    const Index ring = 2 * intervals + 2;
    const FreeFormProfile profile(original, count, 0.03);
    std::vector<double> variables(2 * count, 0.5);
    const auto neutral = profile.deform(variables);
    require(neutral.node_x == original.node_x && neutral.node_y == original.node_y,
            "la forme neutre diffère de la référence");
    const auto points = profile.control_points(neutral);
    require(points.size() == variables.size(), "nombre de repères de contrôle incorrect");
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
        const auto moved = profile.control_points(candidate);
        require(moved.size() == points.size(), "repères manquants après déformation");
        if (count + 1 == intervals) {
            // Sur la grille uniforme de 101 intervalles, les abscisses de Greville
            // coïncident avec les 100 stations intérieures de chaque côté.
            // La dominance diagonale stricte par colonne garantit le rang plein.
            double others = 0.0;
            for (std::size_t k = 0; k < moved.size(); ++k) {
                const auto node = k < count ? k + 1 : ring - (k - count + 1);
                const Vec2 expected{candidate.node_x[node], candidate.node_y[node]};
                require(pde::norm(moved[k] - expected) < 1.e-14,
                        "repère décalé par rapport à la station de paroi");
                if (k != j) others += pde::norm(moved[k] - points[k]);
            }
            require(pde::norm(moved[j] - points[j]) > others,
                    "contrôles de la grille uniforme non indépendants");
        }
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

void check_greville(const Mesh2d& original) {
    // Pour trois coefficients, les nœuds intérieurs valent 1/4, 1/2, 3/4.
    // La fermeture inclinée décale le dernier repère de ±0,002 / 3.
    const FreeFormProfile profile(original, 3, 0.03);
    const auto deformed = profile.deform(std::vector<double>(6, 0.51));
    const auto points = profile.control_points(deformed);
    require(points.size() == 6, "six stations de Greville attendues");
    const auto segment = [&](Index a, Index b, double fraction) {
        return Vec2{std::lerp(deformed.node_x[a], deformed.node_x[b], fraction),
                    std::lerp(deformed.node_y[a], deformed.node_y[b], fraction)};
    };
    // Les segments sont numérotés du nez vers la fuite sur chaque face.
    const std::vector<Vec2> expected{segment(7, 8, 0.5),    segment(15, 16, 0.0),
                                     segment(22, 23, 0.52), segment(55, 54, 0.5),
                                     segment(47, 46, 0.0),  segment(40, 39, 0.48)};
    for (std::size_t i = 0; i < points.size(); ++i) {
        require(pde::norm(points[i] - expected[i]) < 1.e-14,
                "mauvaise interpolation du repère de Greville sur le contour déformé");
    }
}

// Calcul indépendant à partir des déplacements mesurés sur le contour.
// Les pentes sont prises en coordonnées physiques sur la grille d'origine.
double measured_roughness(const Mesh2d& initial, const Mesh2d& moved, Index intervals) {
    const auto& x = initial.node_x;
    const double chord = 0.5 * (x[intervals] + x[intervals + 2]) - x[0];
    const auto displacement = [&](Index node) { return moved.node_y[node] - initial.node_y[node]; };
    double result = 0.0;
    for (bool upper : {true, false}) {
        const auto node = [&](Index i) { return upper || i == 0 ? i : 2 * intervals + 2 - i; };
        const auto slope = [&](Index a, Index b) {
            return (displacement(b) - displacement(a)) / (x[b] - x[a]);
        };
        for (Index i = 1; i < intervals; ++i) {
            const Index a = node(i - 1), b = node(i), c = node(i + 1);
            const double jump = slope(b, c) - slope(a, b);
            result += 2.0 * chord * jump * jump / (x[c] - x[a]);
        }
    }
    return result;
}

void check_roughness() {
    constexpr Index intervals = 30;
    constexpr std::size_t count = 25, n = 2 * count;
    const auto mesh = fixture(intervals, 0.002, 2.5, 0.2);
    const FreeFormProfile profile(mesh, count, 0.02);
    const auto q = profile.roughness_matrix();
    require(q.size() == n * n, "taille de la matrice de rugosité");
    std::vector<double> u(n);
    for (std::size_t i = 0; i < n; ++i) u[i] = 0.5 + 0.01 * std::cos(1.1 * static_cast<double>(i));
    const auto measure = [&] { return measured_roughness(mesh, profile.deform(u), intervals); };
    double value = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double product = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            const double entry = q[i * n + j];
            require(entry == q[j * n + i], "matrice de rugosité non symétrique");
            if ((i < count) != (j < count))
                require(entry == 0.0, "couplage de rugosité entre les deux faces");
            product += entry * (u[j] - 0.5);
        }
        value += (u[i] - 0.5) * product;
        constexpr double h = 1.e-4;
        const double saved = u[i];
        u[i] = saved + h;
        const double plus = measure();
        u[i] = saved - h;
        const double minus = measure();
        u[i] = saved;
        const double fd = (plus - minus) / (2.0 * h);
        require(std::abs(fd - 2.0 * product) < 1.e-8 * std::max(1.0, std::abs(fd)),
                "gradient de rugosité incompatible avec le contour");
    }
    require(value > 0.0 && std::abs(measure() - value) < 1.e-10 * value,
            "rugosité incompatible avec la quadrature du contour");
    std::fill(u.begin(), u.end(), 0.5);
    require(measure() == 0.0, "rugosité non nulle sur le profil de référence");
}

void check_rejections(const Mesh2d& original) {
    require_rejected<std::invalid_argument>([&] { FreeFormProfile p(original, 2, 0.03); });
    require_rejected<std::invalid_argument>([&] { FreeFormProfile p(original, 101, 0.03); });
    require_rejected<FreeFormInfeasible>([&] { FreeFormProfile p(original, 30, 0.03); });
    require_rejected<FreeFormInfeasible>([&] { FreeFormProfile p(original, 100, 0.03); });
    require_rejected<std::invalid_argument>([&] { FreeFormProfile p(original, 10, 0.0); });
    require_rejected<std::invalid_argument>([&] { FreeFormProfile p(original, 10, 0.101); });
    Mesh2d wrong = original;
    wrong.boundary_names.erase(23);
    require_rejected<FreeFormInfeasible>([&] { FreeFormProfile p(wrong, 10, 0.1); });
    wrong = original;
    wrong.face_node_b.clear();
    require_rejected<FreeFormInfeasible>([&] { FreeFormProfile p(wrong, 10, 0.1); });
    const FreeFormProfile profile(original, 10, 0.1);
    require_rejected<std::invalid_argument>(
        [&] { static_cast<void>(profile.control_points(wrong)); });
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
        const Mesh2d mesh = fixture(30, 0.002);
        for (std::size_t n : {3U, 10U, 24U, 25U}) {
            check_controls(mesh, 30, n);
        }
        check_controls(fixture(101, 0.0), 101, 100);
        check_greville(mesh);
        check_roughness();
        check_rejections(mesh);
        std::cout << "[OK] déformation normale, indépendance, ancrages, topologie et épaisseur\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ÉCHEC] " << error.what() << '\n';
        return 1;
    }
}
