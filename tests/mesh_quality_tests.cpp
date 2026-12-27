#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pde/mesh/mesh.hpp"
#include "pde/mesh/mesh_quality.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(double actual, double expected, double tolerance, const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + " (attendu=" + std::to_string(expected) +
                                 ", obtenu=" + std::to_string(actual) + ")");
    }
}

pde::Mesh2d make_orthogonal_quad_strip() {
    constexpr pde::Index cells_x = 3U;
    constexpr double height = 0.25;
    const auto node = [](pde::Index i, pde::Index j) { return j * (cells_x + 1U) + i; };
    std::vector<double> node_x(2U * (cells_x + 1U));
    std::vector<double> node_y(node_x.size());
    for (pde::Index j = 0; j < 2U; ++j) {
        for (pde::Index i = 0; i <= cells_x; ++i) {
            node_x[node(i, j)] = static_cast<double>(i);
            node_y[node(i, j)] = static_cast<double>(j) * height;
        }
    }
    std::vector<std::vector<pde::Index>> cells;
    for (pde::Index i = 0; i < cells_x; ++i) {
        cells.push_back({node(i, 0U), node(i + 1U, 0U), node(i + 1U, 1U), node(i, 1U)});
    }
    std::vector<pde::BoundaryEdge> boundaries;
    for (pde::Index i = 0; i < cells_x; ++i) {
        boundaries.push_back({node(i, 0U), node(i + 1U, 0U), i == 0U ? 5 : 1});
        boundaries.push_back({node(i, 1U), node(i + 1U, 1U), 1});
    }
    boundaries.push_back({node(0U, 0U), node(0U, 1U), 1});
    boundaries.push_back({node(cells_x, 0U), node(cells_x, 1U), 1});
    return pde::build_mesh_2d(std::move(node_x), std::move(node_y), cells, boundaries,
                              {{1, "Farfield"}, {5, "Airfoil"}});
}

pde::Mesh2d make_skewed_quad_pair() {
    std::vector<double> node_x{0.0, 1.0, 2.0, 0.0, 1.0, 2.0};
    std::vector<double> node_y{0.0, 0.0, 0.0, 2.0, 1.0, 1.0};
    const std::vector<std::vector<pde::Index>> cells{{0U, 1U, 4U, 3U}, {1U, 2U, 5U, 4U}};
    const std::vector<pde::BoundaryEdge> boundaries{{0U, 1U, 1}, {1U, 2U, 1}, {2U, 5U, 1},
                                                    {5U, 4U, 1}, {4U, 3U, 1}, {3U, 0U, 1}};
    return pde::build_mesh_2d(std::move(node_x), std::move(node_y), cells, boundaries,
                              {{1, "Farfield"}});
}

void test_native_triangle_quality() {
    const double height = 0.5 * std::sqrt(3.0);
    const auto mesh =
        pde::build_mesh_2d({0.0, 1.0, 0.5}, {0.0, 0.0, height}, {{0U, 1U, 2U}},
                           {{0U, 1U, 1}, {1U, 2U, 1}, {2U, 0U, 1}}, {{1, "Farfield"}});
    const auto report = pde::analyze_mesh_quality(mesh);
    require(report.triangle_count == 1U && report.quadrilateral_count == 0U,
            "le type de l'élément équilatéral est incorrect");
    require_near(report.triangle_native_quality.minimum, 1.0, 1.0e-14,
                 "la qualité native du triangle équilatéral n'est pas unitaire");
    require_near(report.minimum_cell_angle_degrees.minimum, 60.0, 1.0e-12,
                 "l'angle minimal du triangle équilatéral est incorrect");
    require_near(report.maximum_cell_angle_degrees.maximum, 60.0, 1.0e-12,
                 "l'angle maximal du triangle équilatéral est incorrect");
}

void test_orthogonal_quad_metrics_and_alignment() {
    const auto report = pde::analyze_mesh_quality(make_orthogonal_quad_strip());
    require(report.quadrilateral_count == 3U && report.triangle_count == 0U,
            "le ruban orthogonal n'est pas composé de trois quadrilatères");
    require_near(report.quadrilateral_native_quality.minimum, 1.0, 1.0e-14,
                 "la qualité d'un rectangle orthogonal n'est pas unitaire");
    require(report.minimum_quadrilateral_native_quality_location.valid &&
                report.minimum_quadrilateral_native_quality_location.cell == 0U,
            "la première cellule de qualité minimale n'est pas localisée déterministement");
    require_near(report.minimum_quadrilateral_native_quality_location.position.x, 0.5, 1.0e-14,
                 "le centre de la cellule critique est incorrect");
    require_near(report.internal_nonorthogonality_degrees.maximum, 0.0, 1.0e-12,
                 "une face orthogonale est déclarée non orthogonale");
    require_near(report.internal_skewness.maximum, 0.0, 1.0e-14,
                 "une face centrée possède une skewness non nulle");
    require_near(report.internal_normal_expansion_ratio.maximum, 1.0, 1.0e-14,
                 "des cellules identiques possèdent une expansion non unitaire");
    require(report.wall_face_count == 1U, "la paroi Airfoil n'a pas été reconnue");
    require_near(report.wall_principal_axis_alignment_degrees.maximum, 0.0, 1.0e-12,
                 "le grand axe du rectangle n'est pas aligné avec la paroi");
    require(report.maximum_internal_nonorthogonality_location.valid &&
                report.maximum_internal_skewness_location.valid &&
                report.maximum_internal_normal_expansion_location.valid,
            "les extrema des faces intérieures orthogonales ne sont pas localisés");
    require(report.maximum_wall_nonorthogonality_location.valid &&
                report.maximum_wall_nonorthogonality_location.neighbour == pde::invalid_index &&
                report.maximum_wall_principal_axis_alignment_location.valid,
            "les extrema de paroi ne sont pas localisés");
    require(report.has_trailing_edge, "le bord de fuite de la paroi n'a pas été identifié");
    require(report.wake_cell_count == 2U && report.wake_quadrilateral_count == 2U &&
                report.wake_anisotropic_cell_count == 2U,
            "la sélection du sillage orthogonal est incorrecte");
    require_near(report.wake_principal_axis_alignment_degrees.maximum, 0.0, 1.0e-12,
                 "les cellules du sillage ne sont pas alignées avec le courant");
}

void test_skewness_nonorthogonality_and_expansion() {
    const auto report = pde::analyze_mesh_quality(make_skewed_quad_pair());
    require(report.internal_nonorthogonality_degrees.maximum > 10.0,
            "la non-orthogonalité du raccord déformé n'est pas détectée");
    require(report.internal_skewness.maximum > 0.1,
            "la skewness du raccord déformé n'est pas détectée");
    require_near(report.internal_normal_expansion_ratio.maximum, 1.5, 1.0e-14,
                 "le rapport d'expansion des deux cellules est incorrect");
    const auto check_shared_face = [](const pde::FaceMetricLocation& location,
                                      const std::string& metric) {
        require(location.valid && location.face == 1U && location.node_a == 1U &&
                    location.node_b == 4U && location.owner == 0U && location.neighbour == 1U,
                "la face critique de " + metric + " est mal localisée");
    };
    check_shared_face(report.maximum_internal_nonorthogonality_location, "non-orthogonalité");
    check_shared_face(report.maximum_internal_skewness_location, "skewness");
    check_shared_face(report.maximum_internal_normal_expansion_location, "expansion");
    require_near(report.maximum_internal_skewness_location.value, report.internal_skewness.maximum,
                 1.0e-14, "la valeur localisée de skewness diffère du résumé");
}

void test_invalid_options_are_rejected() {
    pde::MeshQualityOptions options;
    options.flow_direction = {0.0, 0.0};
    bool rejected = false;
    try {
        static_cast<void>(pde::analyze_mesh_quality(make_orthogonal_quad_strip(), options));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une direction d'écoulement nulle a été acceptée");
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, void (*)()>> tests{
        {"qualité native du triangle", test_native_triangle_quality},
        {"ruban quadrilatéral orthogonal", test_orthogonal_quad_metrics_and_alignment},
        {"raccord déformé", test_skewness_nonorthogonality_and_expansion},
        {"options invalides", test_invalid_options_are_rejected}};
    std::size_t failures = 0U;
    for (const auto& [name, test] : tests) {
        try {
            test();
            std::cout << "[OK] " << name << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "[ECHEC] " << name << " : " << error.what() << '\n';
        }
    }
    std::cout << tests.size() - failures << '/' << tests.size() << " tests réussis\n";
    return failures == 0U ? 0 : 1;
}
