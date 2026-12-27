#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pde/core/field.hpp"
#include "pde/io/gmsh_reader.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/compressible_fv.hpp"
#include "pde/numerics/compressible_solver.hpp"
#include "pde/numerics/flow_diagnostics.hpp"
#include "pde/numerics/reconstruction.hpp"
#include "pde/numerics/subgrid_scale.hpp"
#include "pde/optimization/shape_optimization.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace {

using TestFunction = std::function<void()>;

struct TestCase {
    std::string name;
    TestFunction function;
};

std::vector<TestCase>& test_cases() {
    static std::vector<TestCase> tests;
    return tests;
}

struct RegisterTest {
    RegisterTest(std::string name, TestFunction function) {
        test_cases().push_back({std::move(name), std::move(function)});
    }
};

#define PDE_JOIN_IMPL(a, b) a##b
#define PDE_JOIN(a, b) PDE_JOIN_IMPL(a, b)
#define PDE_TEST(name)                                                                     \
    void PDE_JOIN(test_, __LINE__)();                                                      \
    const RegisterTest PDE_JOIN(registration_, __LINE__){name, PDE_JOIN(test_, __LINE__)}; \
    void PDE_JOIN(test_, __LINE__)()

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

pde::BoundaryConditionMap all_farfield_boundaries(const pde::Mesh2d& mesh) {
    pde::BoundaryConditionMap result;
    for (pde::Index face = 0; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] == pde::invalid_index) {
            result.set(mesh.face_boundary_tag[face], pde::BoundaryCondition::Farfield);
        }
    }
    return result;
}

pde::BoundaryConditionMap all_boundaries(const pde::Mesh2d& mesh,
                                         pde::BoundaryCondition condition) {
    pde::BoundaryConditionMap result;
    for (pde::Index face = 0; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] == pde::invalid_index) {
            result.set(mesh.face_boundary_tag[face], condition);
        }
    }
    return result;
}

struct QuadraticPolynomial {
    double constant{0.0};
    double x{0.0};
    double y{0.0};
    double xx{0.0};
    double xy{0.0};
    double yy{0.0};
};

double point_value(const QuadraticPolynomial& polynomial, double x, double y) {
    return polynomial.constant + polynomial.x * x + polynomial.y * y + 0.5 * polynomial.xx * x * x +
           polynomial.xy * x * y + 0.5 * polynomial.yy * y * y;
}

double cell_average(const QuadraticPolynomial& polynomial, const pde::Mesh2d& mesh,
                    pde::Index cell) {
    return point_value(polynomial, mesh.cell_x[cell], mesh.cell_y[cell]) +
           0.5 * polynomial.xx * mesh.cell_moment_xx[cell] +
           polynomial.xy * mesh.cell_moment_xy[cell] +
           0.5 * polynomial.yy * mesh.cell_moment_yy[cell];
}

pde::Vec2 exact_gradient(const QuadraticPolynomial& polynomial, double x, double y) {
    return {polynomial.x + polynomial.xx * x + polynomial.xy * y,
            polynomial.y + polynomial.xy * x + polynomial.yy * y};
}

pde::Mesh2d make_anisotropic_triangular_mesh(pde::Index cells_x, pde::Index cells_y,
                                             double y_scale) {
    const auto source = pde::make_unit_square_triangular_mesh(cells_x, cells_y);
    std::vector<double> node_y = source.node_y;
    for (double& coordinate : node_y) {
        coordinate *= y_scale;
    }
    std::vector<std::vector<pde::Index>> cells;
    cells.reserve(source.cell_count());
    for (pde::Index cell = 0; cell < source.cell_count(); ++cell) {
        const auto nodes = source.nodes_of_cell(cell);
        cells.emplace_back(nodes.begin(), nodes.end());
    }
    return pde::build_mesh_2d(source.node_x, std::move(node_y), cells);
}

pde::Mesh2d make_mesh_with_rectangular_obstacle() {
    constexpr pde::Index cells_x = 18U;
    constexpr pde::Index cells_y = 12U;
    constexpr pde::Index hole_i_begin = 5U;
    constexpr pde::Index hole_i_end = 13U;
    constexpr pde::Index hole_j_begin = 5U;
    constexpr pde::Index hole_j_end = 7U;
    constexpr pde::Index nodes_x = cells_x + 1U;
    const auto node = [](pde::Index i, pde::Index j) { return j * nodes_x + i; };

    std::vector<double> node_x(static_cast<std::size_t>(nodes_x) * (cells_y + 1U));
    std::vector<double> node_y(node_x.size());
    for (pde::Index j = 0; j <= cells_y; ++j) {
        for (pde::Index i = 0; i <= cells_x; ++i) {
            node_x[node(i, j)] = static_cast<double>(i) / static_cast<double>(cells_x);
            node_y[node(i, j)] = static_cast<double>(j) / static_cast<double>(cells_y);
        }
    }

    std::vector<std::vector<pde::Index>> cells;
    for (pde::Index j = 0; j < cells_y; ++j) {
        for (pde::Index i = 0; i < cells_x; ++i) {
            const bool inside_hole =
                i >= hole_i_begin && i < hole_i_end && j >= hole_j_begin && j < hole_j_end;
            if (inside_hole) {
                continue;
            }
            const pde::Index n00 = node(i, j);
            const pde::Index n10 = node(i + 1U, j);
            const pde::Index n01 = node(i, j + 1U);
            const pde::Index n11 = node(i + 1U, j + 1U);
            cells.push_back({n00, n10, n11});
            cells.push_back({n00, n11, n01});
        }
    }

    std::vector<pde::BoundaryEdge> boundaries;
    for (pde::Index i = 0; i < cells_x; ++i) {
        boundaries.push_back({node(i, 0U), node(i + 1U, 0U), 1});
        boundaries.push_back({node(i, cells_y), node(i + 1U, cells_y), 2});
    }
    for (pde::Index j = 0; j < cells_y; ++j) {
        boundaries.push_back({node(0U, j), node(0U, j + 1U), 3});
        boundaries.push_back({node(cells_x, j), node(cells_x, j + 1U), 4});
    }
    for (pde::Index i = hole_i_begin; i < hole_i_end; ++i) {
        boundaries.push_back({node(i, hole_j_begin), node(i + 1U, hole_j_begin), 5});
        boundaries.push_back({node(i, hole_j_end), node(i + 1U, hole_j_end), 5});
    }
    for (pde::Index j = hole_j_begin; j < hole_j_end; ++j) {
        boundaries.push_back({node(hole_i_begin, j), node(hole_i_begin, j + 1U), 5});
        boundaries.push_back({node(hole_i_end, j), node(hole_i_end, j + 1U), 5});
    }
    return pde::build_mesh_2d(
        std::move(node_x), std::move(node_y), cells, boundaries,
        {{1, "Bottom"}, {2, "Top"}, {3, "Left"}, {4, "Right"}, {5, "Obstacle"}});
}

PDE_TEST("Field conserve un stockage SoA contigu") {
    pde::Field<4> field(3U);
    field.set_value(1U, {1.0, 2.0, 3.0, 4.0});
    require(field.component(0U).size() == 3U, "taille de composante incorrecte");
    require_near(field.component(2U)[1U], 3.0, 0.0, "accès SoA incorrect");
    field.component(3U)[1U] = 9.0;
    require_near(field.value(1U)[3U], 9.0, 0.0, "vue de composante non modifiable");
}

PDE_TEST("Le générateur construit une topologie orientée valide") {
    const auto mesh = pde::make_unit_square_triangular_mesh(2U, 1U);
    require(mesh.node_count() == 6U, "nombre de nœuds incorrect");
    require(mesh.cell_count() == 4U, "nombre de cellules incorrect");
    require(mesh.face_count() == 9U, "nombre de faces incorrect");
    for (pde::Index face = 0; face < mesh.face_count(); ++face) {
        const pde::Vec2 owner_to_face =
            mesh.face_center(face) - mesh.cell_center(mesh.face_owner[face]);
        require(pde::dot(owner_to_face, mesh.face_normal(face)) > 0.0,
                "la normale ne pointe pas vers l'extérieur de la cellule propriétaire");
    }
}

PDE_TEST("Le lecteur importe un maillage Gmsh 4.1 avec ses frontières") {
    const auto path = std::filesystem::path(PDE_TEST_DATA_DIR) / "unit_square_v4.msh";
    const auto mesh = pde::GmshReader::read(path);
    require(mesh.node_count() == 4U, "nombre de nœuds Gmsh incorrect");
    require(mesh.cell_count() == 2U, "nombre de cellules Gmsh incorrect");
    require(mesh.face_count() == 5U, "nombre de faces Gmsh incorrect");
    require(mesh.boundary_names.at(1) == "Left", "nom physique Gmsh perdu");
    std::size_t boundary_count = 0U;
    for (const pde::Index neighbour : mesh.face_neighbour) {
        boundary_count += neighbour == pde::invalid_index ? 1U : 0U;
    }
    require(boundary_count == 4U, "frontières Gmsh incorrectes");
}

PDE_TEST("Le lecteur importe également le format Gmsh 2.2") {
    const auto path = std::filesystem::path(PDE_TEST_DATA_DIR) / "unit_square_v2.msh";
    const auto mesh = pde::GmshReader::read(path);
    require(mesh.node_count() == 4U, "nombre de nœuds Gmsh 2.2 incorrect");
    require(mesh.cell_count() == 2U, "nombre de cellules Gmsh 2.2 incorrect");
    require(mesh.face_count() == 5U, "nombre de faces Gmsh 2.2 incorrect");
    require(mesh.boundary_names.at(4) == "Top", "nom physique Gmsh 2.2 perdu");
}

PDE_TEST("Les conversions gaz parfait font un aller-retour stable") {
    const pde::IdealGas gas{};
    const pde::PrimitiveState primitive{1.2, 80.0, -7.0, 101000.0};
    const auto recovered =
        pde::conservative_to_primitive(pde::primitive_to_conservative(primitive, gas), gas);
    require_near(recovered.density, primitive.density, 1.0e-14, "densité altérée");
    require_near(recovered.velocity_x, primitive.velocity_x, 1.0e-14, "vitesse x altérée");
    require_near(recovered.velocity_y, primitive.velocity_y, 1.0e-14, "vitesse y altérée");
    require_near(recovered.pressure, primitive.pressure, 1.0e-9, "pression altérée");
}

PDE_TEST("HLLC est consistant sur deux états identiques") {
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.0, 120.0, 15.0, 100000.0};
    const pde::Vec2 normal{0.6, 0.8};
    const auto expected = pde::inviscid_flux(state, normal, gas);
    const auto actual = pde::hllc_flux(state, state, normal, gas);
    for (std::size_t component = 0; component < expected.size(); ++component) {
        require_near(actual[component], expected[component],
                     1.0e-11 * std::max(1.0, std::abs(expected[component])),
                     "flux HLLC inconsistant");
    }
}

PDE_TEST("Le flux de paroi impose exactement l'imperméabilité") {
    const pde::PrimitiveState state{1.2, 80.0, -15.0, 101000.0};
    const pde::Vec2 normal{0.6, 0.8};
    const auto flux = pde::inviscid_wall_flux(state, normal);
    require_near(flux[0], 0.0, 0.0, "une paroi laisse passer de la masse");
    require_near(flux[1], state.pressure * normal.x, 0.0,
                 "traction de pression x incorrecte à la paroi");
    require_near(flux[2], state.pressure * normal.y, 0.0,
                 "traction de pression y incorrecte à la paroi");
    require_near(flux[3], 0.0, 0.0, "une paroi fixe laisse passer de l'énergie convective");
}

PDE_TEST("L'opérateur emploie le flux exact sur ses deux types de paroi") {
    const auto mesh = pde::make_unit_square_triangular_mesh(5U, 4U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState reference{1.0, 35.0, -4.0, 100000.0};
    pde::Field<4> solution(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const pde::PrimitiveState state{
            1.0 + 0.04 * mesh.cell_x[cell], 35.0 + 2.0 * mesh.cell_y[cell],
            -4.0 + mesh.cell_x[cell],
            100000.0 + 200.0 * mesh.cell_x[cell] - 70.0 * mesh.cell_y[cell]};
        solution.set_value(cell, pde::primitive_to_conservative(state, gas));
    }

    pde::MusclReconstruction reconstruction(mesh);
    reconstruction.compute(solution, gas);
    std::array<double, 2U> expected_momentum_residual{};
    for (pde::Index face = 0; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] != pde::invalid_index) {
            continue;
        }
        const pde::Index owner = mesh.face_owner[face];
        const auto offset = mesh.face_center(face) - mesh.cell_center(owner);
        const auto state = reconstruction.reconstruct(owner, offset);
        const auto normal = mesh.face_normal(face);
        expected_momentum_residual[0] -= state.pressure * normal.x * mesh.face_length[face];
        expected_momentum_residual[1] -= state.pressure * normal.y * mesh.face_length[face];
    }

    const std::array<pde::BoundaryCondition, 2U> wall_conditions{
        pde::BoundaryCondition::SlipWall, pde::BoundaryCondition::AdiabaticNoSlipWall};
    for (const auto condition : wall_conditions) {
        pde::Field<4> residual(mesh.cell_count());
        pde::CompressibleFiniteVolumeOperator spatial_operator(
            mesh, gas, {0.0, 0.72}, all_boundaries(mesh, condition), reference);
        spatial_operator.compute(solution, residual);

        std::array<double, 4U> integrated_residual{};
        for (std::size_t component = 0; component < integrated_residual.size(); ++component) {
            for (const double value : residual.component(component)) {
                integrated_residual[component] += value;
            }
        }
        require_near(integrated_residual[0], 0.0, 1.0e-12,
                     "le parcours de paroi laisse passer une masse globale");
        require_near(integrated_residual[1], expected_momentum_residual[0], 1.0e-9,
                     "le parcours de paroi n'applique pas la traction exacte en x");
        require_near(integrated_residual[2], expected_momentum_residual[1], 1.0e-9,
                     "le parcours de paroi n'applique pas la traction exacte en y");
        require_near(integrated_residual[3], 0.0, 1.0e-7,
                     "le parcours de paroi laisse passer une énergie convective globale");
    }
}

PDE_TEST("Le farfield caractéristique sélectionne les informations entrantes") {
    const pde::IdealGas gas{};
    const auto normal_velocity = [](const pde::PrimitiveState& state, pde::Vec2 normal) {
        return state.velocity_x * normal.x + state.velocity_y * normal.y;
    };
    const auto entropy_constant = [&](const pde::PrimitiveState& state) {
        return state.pressure / std::pow(state.density, gas.heat_capacity_ratio);
    };
    const auto outgoing_invariant = [&](const pde::PrimitiveState& state, pde::Vec2 normal) {
        return normal_velocity(state, normal) +
               2.0 * pde::sound_speed(state, gas) / (gas.heat_capacity_ratio - 1.0);
    };
    const auto incoming_invariant = [&](const pde::PrimitiveState& state, pde::Vec2 normal) {
        return normal_velocity(state, normal) -
               2.0 * pde::sound_speed(state, gas) / (gas.heat_capacity_ratio - 1.0);
    };

    const pde::PrimitiveState reference{1.1, 30.0, 5.0, 100000.0};
    const pde::Vec2 outflow_normal{1.0, 0.0};
    const pde::PrimitiveState outflow_inside{0.9, 80.0, -7.0, 90000.0};
    const auto outflow = pde::boundary_ghost_state(pde::BoundaryCondition::Farfield, outflow_inside,
                                                   reference, outflow_normal, gas);
    require_near(outgoing_invariant(outflow, outflow_normal),
                 outgoing_invariant(outflow_inside, outflow_normal), 1.0e-11,
                 "le farfield perd l'onde acoustique sortante");
    require_near(incoming_invariant(outflow, outflow_normal),
                 incoming_invariant(reference, outflow_normal), 1.0e-11,
                 "le farfield n'impose pas l'onde acoustique entrante");
    require_near(outflow.velocity_y, outflow_inside.velocity_y, 1.0e-14,
                 "le farfield de sortie altère la vitesse tangentielle sortante");
    require_near(entropy_constant(outflow), entropy_constant(outflow_inside), 1.0e-10,
                 "le farfield de sortie altère l'entropie sortante");

    const pde::Vec2 inflow_normal{-1.0, 0.0};
    const pde::PrimitiveState inflow_inside{0.95, 100.0, -8.0, 95000.0};
    const auto inflow = pde::boundary_ghost_state(pde::BoundaryCondition::Farfield, inflow_inside,
                                                  reference, inflow_normal, gas);
    require_near(outgoing_invariant(inflow, inflow_normal),
                 outgoing_invariant(inflow_inside, inflow_normal), 1.0e-11,
                 "le farfield d'entrée perd l'onde acoustique sortante");
    require_near(incoming_invariant(inflow, inflow_normal),
                 incoming_invariant(reference, inflow_normal), 1.0e-11,
                 "le farfield d'entrée n'impose pas l'onde acoustique entrante");
    require_near(inflow.velocity_y, reference.velocity_y, 1.0e-14,
                 "le farfield d'entrée n'impose pas la vitesse tangentielle");
    require_near(entropy_constant(inflow), entropy_constant(reference), 1.0e-10,
                 "le farfield d'entrée n'impose pas l'entropie");

    const auto uniform = pde::boundary_ghost_state(pde::BoundaryCondition::Farfield, reference,
                                                   reference, outflow_normal, gas);
    require_near(uniform.density, reference.density, 1.0e-14,
                 "le farfield altère une densité uniforme");
    require_near(uniform.pressure, reference.pressure, 1.0e-9,
                 "le farfield altère une pression uniforme");

    const pde::PrimitiveState supersonic_outflow{1.0, 500.0, -9.0, 100000.0};
    const auto extrapolated = pde::boundary_ghost_state(
        pde::BoundaryCondition::Farfield, supersonic_outflow, reference, outflow_normal, gas);
    require_near(extrapolated.density, supersonic_outflow.density, 0.0,
                 "le farfield supersonique sortant n'extrapole pas la densité");
    require_near(extrapolated.velocity_x, supersonic_outflow.velocity_x, 0.0,
                 "le farfield supersonique sortant n'extrapole pas la vitesse");

    const pde::PrimitiveState supersonic_inflow{1.0, -500.0, 11.0, 100000.0};
    const auto imposed = pde::boundary_ghost_state(
        pde::BoundaryCondition::Farfield, supersonic_inflow, reference, outflow_normal, gas);
    require_near(imposed.density, reference.density, 0.0,
                 "le farfield supersonique entrant n'impose pas la densité de référence");
    require_near(imposed.velocity_x, reference.velocity_x, 0.0,
                 "le farfield supersonique entrant n'impose pas la vitesse de référence");
}

PDE_TEST("Le farfield choisit entropie et tangente selon le sens frontière") {
    const pde::IdealGas gas{};
    const pde::Vec2 normal{0.6, 0.8};
    const pde::Vec2 tangent{-normal.y, normal.x};
    const auto state_from_normal_tangent = [&](double density, double normal_velocity,
                                               double tangent_velocity, double pressure) {
        return pde::PrimitiveState{
            density, normal_velocity * normal.x + tangent_velocity * tangent.x,
            normal_velocity * normal.y + tangent_velocity * tangent.y, pressure};
    };
    const auto entropy_constant = [&](const pde::PrimitiveState& state) {
        return state.pressure / std::pow(state.density, gas.heat_capacity_ratio);
    };

    // Malgré u_n intérieur > 0, l'onde imposée par le lointain rend l'état
    // frontière entrant. Les deux invariants convectifs doivent alors venir du
    // lointain.
    const auto inside = state_from_normal_tangent(2.0, 10.0, -17.0, 100000.0);
    const auto reference = state_from_normal_tangent(1.0, -200.0, 35.0, 100000.0);
    const auto boundary =
        pde::boundary_ghost_state(pde::BoundaryCondition::Farfield, inside, reference, normal, gas);
    const double boundary_normal_velocity =
        boundary.velocity_x * normal.x + boundary.velocity_y * normal.y;
    const double boundary_tangent_velocity =
        boundary.velocity_x * tangent.x + boundary.velocity_y * tangent.y;
    require(boundary_normal_velocity < 0.0,
            "le cas de régression n'a pas inversé le sens du courant frontière");
    require_near(boundary_tangent_velocity, 35.0, 1.0e-13,
                 "le farfield entrant n'impose pas la tangente lointaine");
    require_near(entropy_constant(boundary), entropy_constant(reference), 1.0e-10,
                 "le farfield entrant n'impose pas l'entropie lointaine");
}

PDE_TEST("Le modèle Vreman respecte ses invariants analytiques 2D") {
    const pde::FilterMetric2d isotropic_metric{0.04, 0.0, 0.04};
    require_near(pde::vreman_eddy_kinematic_viscosity({}, isotropic_metric, 0.07), 0.0, 0.0,
                 "Vreman non nul pour un gradient nul");
    const pde::VelocityGradient2d pure_shear{0.0, 3.0, 0.0, 0.0};
    require_near(pde::vreman_eddy_kinematic_viscosity(pure_shear, isotropic_metric, 0.07), 0.0,
                 1.0e-16, "Vreman doit s'annuler pour un cisaillement de rang un");

    const double strain_rate = 2.5;
    const pde::VelocityGradient2d extension{strain_rate, 0.0, 0.0, -strain_rate};
    const double actual = pde::vreman_eddy_kinematic_viscosity(extension, isotropic_metric, 0.07);
    const double expected = 0.07 * isotropic_metric.xx * strain_rate / std::sqrt(2.0);
    require_near(actual, expected, 1.0e-15, "valeur Vreman incorrecte en extension plane");

    const pde::VelocityGradient2d general{1.0, 2.0, 3.0, 4.0};
    const pde::FilterMetric2d anisotropic{4.0, 1.0, 2.0};
    const pde::VelocityGradient2d rotated{4.0, -3.0, -2.0, 1.0};
    const pde::FilterMetric2d rotated_metric{2.0, -1.0, 4.0};
    const double original_value = pde::vreman_eddy_kinematic_viscosity(general, anisotropic, 0.07);
    const double rotated_value =
        pde::vreman_eddy_kinematic_viscosity(rotated, rotated_metric, 0.07);
    require_near(rotated_value, original_value, 2.0e-15, "Vreman n'est pas invariant par rotation");
    const pde::FilterMetric2d enlarged_metric{16.0, 4.0, 8.0};
    require_near(pde::vreman_eddy_kinematic_viscosity(general, enlarged_metric, 0.07),
                 4.0 * original_value, 2.0e-15,
                 "Vreman ne suit pas le carré de la largeur de filtre");
}

PDE_TEST("Le modèle Vreman refuse les paramètres et métriques invalides") {
    const pde::VelocityGradient2d gradient{1.0, 0.2, -0.3, -0.7};
    const std::array<pde::FilterMetric2d, 4U> invalid_metrics{
        pde::FilterMetric2d{1.0, 2.0, 1.0}, pde::FilterMetric2d{0.0, 0.0, 1.0},
        pde::FilterMetric2d{1.0, 1.0, 1.0},
        pde::FilterMetric2d{std::numeric_limits<double>::infinity(), 0.0, 1.0}};
    for (const auto& metric : invalid_metrics) {
        bool rejected = false;
        try {
            static_cast<void>(pde::vreman_eddy_kinematic_viscosity(gradient, metric, 0.07));
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "Vreman a accepté une métrique de filtre invalide");
    }

    const std::array<pde::SubgridScaleProperties, 2U> invalid_properties{
        pde::SubgridScaleProperties{static_cast<pde::SubgridScaleModel>(255U), 0.07, 0.7},
        pde::SubgridScaleProperties{pde::SubgridScaleModel::Vreman, 0.0, 0.7}};
    for (const auto& properties : invalid_properties) {
        bool rejected = false;
        try {
            properties.validate();
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "Vreman a accepté des propriétés sous-maille invalides");
    }
}

PDE_TEST("Le gradient k-exact reproduit toutes les moyennes quadratiques") {
    const auto mesh = pde::make_unit_square_triangular_mesh(8U, 7U);
    const std::array<QuadraticPolynomial, 6U> monomials{
        QuadraticPolynomial{1.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        QuadraticPolynomial{0.0, 1.0, 0.0, 0.0, 0.0, 0.0},
        QuadraticPolynomial{0.0, 0.0, 1.0, 0.0, 0.0, 0.0},
        QuadraticPolynomial{0.0, 0.0, 0.0, 2.0, 0.0, 0.0},
        QuadraticPolynomial{0.0, 0.0, 0.0, 0.0, 1.0, 0.0},
        QuadraticPolynomial{0.0, 0.0, 0.0, 0.0, 0.0, 2.0}};
    const pde::QuadraticCellAverageGradient gradient_operator(mesh);
    std::vector<double> averages(mesh.cell_count());
    std::vector<double> centers(mesh.cell_count());
    std::vector<double> gradient_x(mesh.cell_count());
    std::vector<double> gradient_y(mesh.cell_count());
    for (const auto& monomial : monomials) {
        for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
            averages[cell] = cell_average(monomial, mesh, cell);
        }
        gradient_operator.compute(averages, centers, gradient_x, gradient_y);
        for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
            const auto expected = exact_gradient(monomial, mesh.cell_x[cell], mesh.cell_y[cell]);
            require_near(centers[cell], point_value(monomial, mesh.cell_x[cell], mesh.cell_y[cell]),
                         2.0e-12, "déconvolution P2 inexacte");
            require_near(gradient_x[cell], expected.x, 2.0e-11, "gradient P2 en x inexact");
            require_near(gradient_y[cell], expected.y, 2.0e-11, "gradient P2 en y inexact");
        }
    }
    require(gradient_operator.statistics().minimum_stencil_size >= 15U,
            "le stencil P2 nominal n'est pas respecté");
    require(std::isfinite(gradient_operator.statistics().maximum_qr_diagonal_ratio),
            "diagnostic QR P2 non fini");
}

PDE_TEST("Le stencil de paroi ne contourne pas une arête vive") {
    const auto mesh = make_mesh_with_rectangular_obstacle();
    const pde::QuadraticCellAverageGradient gradient_operator(mesh);
    pde::Index upper_trailing_cell = pde::invalid_index;
    pde::Index lower_trailing_cell = pde::invalid_index;
    double greatest_horizontal_face_x = -1.0;
    for (pde::Index face = 0; face < mesh.face_count(); ++face) {
        if (mesh.face_boundary_tag[face] != 5 || std::abs(mesh.face_normal_y[face]) < 0.9) {
            continue;
        }
        if (mesh.face_x[face] + 1.0e-14 < greatest_horizontal_face_x) {
            continue;
        }
        greatest_horizontal_face_x = mesh.face_x[face];
        if (mesh.face_normal_y[face] < 0.0) {
            upper_trailing_cell = mesh.face_owner[face];
        } else {
            lower_trailing_cell = mesh.face_owner[face];
        }
    }
    require(upper_trailing_cell != pde::invalid_index && lower_trailing_cell != pde::invalid_index,
            "cellules de contrôle de l'arête vive introuvables");

    const auto upper_stencil = gradient_operator.stencil(upper_trailing_cell);
    const auto lower_stencil = gradient_operator.stencil(lower_trailing_cell);
    require(std::find(upper_stencil.begin(), upper_stencil.end(), lower_trailing_cell) ==
                upper_stencil.end(),
            "le stencil supérieur contourne l'arête vive");
    require(std::find(lower_stencil.begin(), lower_stencil.end(), upper_trailing_cell) ==
                lower_stencil.end(),
            "le stencil inférieur contourne l'arête vive");
    require(gradient_operator.statistics().boundary_filtered_candidate_count > 0U,
            "le filtre de demi-espace de paroi n'a jamais été exercé");
}

PDE_TEST("La normalisation affine préserve P2 sur un maillage très anisotrope") {
    const auto mesh = make_anisotropic_triangular_mesh(10U, 5U, 1.0e-4);
    const QuadraticPolynomial polynomial{1.0, 0.7, -0.4, 0.3, -0.2, 0.5};
    const pde::QuadraticCellAverageGradient gradient_operator(mesh);
    std::vector<double> averages(mesh.cell_count());
    std::vector<double> centers(mesh.cell_count());
    std::vector<double> gradient_x(mesh.cell_count());
    std::vector<double> gradient_y(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        averages[cell] = cell_average(polynomial, mesh, cell);
    }
    gradient_operator.compute(averages, centers, gradient_x, gradient_y);
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto expected = exact_gradient(polynomial, mesh.cell_x[cell], mesh.cell_y[cell]);
        require_near(gradient_x[cell], expected.x, 2.0e-9,
                     "gradient x P2 inexact sur maillage anisotrope");
        require_near(gradient_y[cell], expected.y, 2.0e-7,
                     "gradient y P2 inexact sur maillage anisotrope");
    }
    require(gradient_operator.statistics().maximum_qr_diagonal_ratio < 10.0,
            "la normalisation affine laisse un stencil P2 mal conditionné");
}

PDE_TEST("La reconstruction transforme exactement les gradients conservatifs en primitifs") {
    const auto mesh = pde::make_unit_square_triangular_mesh(8U, 8U);
    const pde::IdealGas gas{};
    const std::array<QuadraticPolynomial, 4U> conservative_polynomials{
        QuadraticPolynomial{1.2, 0.04, -0.03, 0.02, -0.01, 0.03},
        QuadraticPolynomial{42.0, 0.7, -0.4, 0.3, 0.1, -0.2},
        QuadraticPolynomial{-3.0, 0.2, 0.3, -0.1, 0.05, 0.08},
        QuadraticPolynomial{260000.0, 900.0, -500.0, 300.0, -120.0, 180.0}};
    pde::Field<4> field(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        for (std::size_t component = 0; component < conservative_polynomials.size(); ++component) {
            field(component, cell) = cell_average(conservative_polynomials[component], mesh, cell);
        }
    }
    pde::MusclReconstruction reconstruction(mesh);
    reconstruction.compute(field, gas);
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        pde::ConservativeState conservative_center{};
        std::array<pde::Vec2, 4U> conservative_gradient{};
        for (std::size_t component = 0; component < conservative_polynomials.size(); ++component) {
            conservative_center[component] = point_value(conservative_polynomials[component],
                                                         mesh.cell_x[cell], mesh.cell_y[cell]);
            conservative_gradient[component] = exact_gradient(conservative_polynomials[component],
                                                              mesh.cell_x[cell], mesh.cell_y[cell]);
        }
        const auto primitive = pde::conservative_to_primitive(conservative_center, gas);
        const double velocity_squared = primitive.velocity_x * primitive.velocity_x +
                                        primitive.velocity_y * primitive.velocity_y;
        for (const auto direction : {0U, 1U}) {
            const auto component = [&](std::size_t id) {
                return direction == 0U ? conservative_gradient[id].x : conservative_gradient[id].y;
            };
            const double density_gradient = component(0U);
            const std::array<double, 4U> expected{
                density_gradient,
                (component(1U) - primitive.velocity_x * density_gradient) / primitive.density,
                (component(2U) - primitive.velocity_y * density_gradient) / primitive.density,
                (gas.heat_capacity_ratio - 1.0) *
                    (component(3U) - primitive.velocity_x * component(1U) -
                     primitive.velocity_y * component(2U) +
                     0.5 * velocity_squared * density_gradient)};
            for (std::size_t primitive_component = 0U; primitive_component < expected.size();
                 ++primitive_component) {
                const double actual = direction == 0U
                                          ? reconstruction.gradient_x(primitive_component, cell)
                                          : reconstruction.gradient_y(primitive_component, cell);
                const double tolerance =
                    2.0e-9 * std::max(1.0, std::abs(expected[primitive_component]));
                require_near(actual, expected[primitive_component], tolerance,
                             "transformation du gradient primitif inexacte");
            }
        }
    }
}

PDE_TEST("Le Schlieren P2 reproduit le gradient d'une densité quadratique") {
    const auto mesh = pde::make_unit_square_triangular_mesh(8U, 8U);
    const pde::IdealGas gas{};
    const QuadraticPolynomial density{1.2, 0.2, -0.1, 0.04, 0.02, 0.06};
    constexpr double velocity_x = 30.0;
    constexpr double velocity_y = -4.0;
    constexpr double pressure = 100000.0;
    constexpr double kinetic_energy = 0.5 * (velocity_x * velocity_x + velocity_y * velocity_y);
    pde::Field<4> solution(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const double average_density = cell_average(density, mesh, cell);
        solution.set_value(
            cell, {average_density, average_density * velocity_x, average_density * velocity_y,
                   pressure / (gas.heat_capacity_ratio - 1.0) + kinetic_energy * average_density});
    }

    pde::CompressibleFlowDiagnostics diagnostics(mesh);
    diagnostics.update(solution, gas);
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto gradient = exact_gradient(density, mesh.cell_x[cell], mesh.cell_y[cell]);
        require_near(diagnostics.density_gradient_magnitude()[cell],
                     std::hypot(gradient.x, gradient.y), 2.0e-10,
                     "module du gradient de densité P2 inexact");
        require_near(diagnostics.vorticity()[cell], 0.0, 2.0e-10,
                     "un courant uniforme produit de la vorticité");
    }
    require(diagnostics.center_fallback_count() == 0U,
            "le diagnostic lisse a déclenché un repli de centre");
}

PDE_TEST("La vorticité P2 est positive pour une rotation solide anti-horaire") {
    const auto mesh = pde::make_unit_square_triangular_mesh(8U, 8U);
    const pde::IdealGas gas{};
    constexpr double density = 1.2;
    constexpr double pressure = 100000.0;
    constexpr double angular_velocity = 3.5;
    pde::Field<4> solution(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const double x = mesh.cell_x[cell];
        const double y = mesh.cell_y[cell];
        const double average_radius_squared =
            x * x + y * y + mesh.cell_moment_xx[cell] + mesh.cell_moment_yy[cell];
        solution.set_value(
            cell,
            {density, -density * angular_velocity * y, density * angular_velocity * x,
             pressure / (gas.heat_capacity_ratio - 1.0) +
                 0.5 * density * angular_velocity * angular_velocity * average_radius_squared});
    }

    pde::CompressibleFlowDiagnostics diagnostics(mesh);
    diagnostics.update(solution, gas);
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        require_near(diagnostics.density_gradient_magnitude()[cell], 0.0, 2.0e-11,
                     "une densité constante produit un Schlieren non nul");
        require_near(diagnostics.vorticity()[cell], 2.0 * angular_velocity, 2.0e-9,
                     "signe ou amplitude de la vorticité P2 incorrect");
    }
}

PDE_TEST("Une déconvolution non physique se replie explicitement vers la moyenne") {
    const auto mesh = pde::make_unit_square_triangular_mesh(6U, 6U);
    const pde::IdealGas gas{};
    pde::Field<4> field(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const double density = (cell & 1U) == 0U ? 0.02 : 20.0;
        field.set_value(cell, {density, 0.0, 0.0, 250000.0});
    }
    pde::MusclReconstruction reconstruction(mesh);
    reconstruction.compute(field, gas);
    require(reconstruction.center_fallback_count() > 0U,
            "le cas oscillant n'a déclenché aucun repli P2 mesurable");
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        require(reconstruction.cell_value(cell).density > 0.0,
                "le repli P2 a laissé une densité centrale non physique");
    }
}

PDE_TEST("Un maillage trop petit refuse explicitement le stencil P2") {
    const auto mesh = pde::make_unit_square_triangular_mesh(2U, 1U);
    bool rejected = false;
    try {
        static_cast<void>(pde::QuadraticCellAverageGradient(mesh));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "le gradient P2 a accepté moins de six cellules");
}

PDE_TEST("L'initialisation projette la condition initiale en moyenne de cellule") {
    const auto mesh = pde::make_unit_square_triangular_mesh(5U, 4U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState reference{1.0, 0.0, 0.0, 100000.0};
    pde::CompressibleFiniteVolumeOperator spatial_operator(
        mesh, gas, {0.0, 0.72}, all_farfield_boundaries(mesh), reference);
    pde::CompressibleSolver solver(mesh, std::move(spatial_operator), gas);
    const QuadraticPolynomial density{1.0, 0.1, -0.04, 0.2, -0.06, 0.1};
    solver.initialize([&](pde::Vec2 point) {
        return pde::PrimitiveState{point_value(density, point.x, point.y), 0.0, 0.0,
                                   reference.pressure};
    });
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        require_near(solver.solution()(0U, cell), cell_average(density, mesh, cell), 2.0e-13,
                     "projection FV de la densité inexacte");
    }
}

PDE_TEST("Un écoulement uniforme possède un résidu nul") {
    const auto mesh = pde::make_unit_square_triangular_mesh(5U, 4U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.2, 45.0, -3.0, 101325.0};
    pde::Field<4> solution(mesh.cell_count());
    pde::Field<4> residual(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        solution.set_value(cell, pde::primitive_to_conservative(state, gas));
    }
    pde::CompressibleFiniteVolumeOperator spatial_operator(mesh, gas, {0.0, 0.72},
                                                           all_farfield_boundaries(mesh), state);
    spatial_operator.compute(solution, residual);
    double maximum = 0.0;
    for (std::size_t component = 0; component < 4U; ++component) {
        for (const double value : residual.component(component)) {
            maximum = std::max(maximum, std::abs(value));
        }
    }
    require(maximum < 1.0e-7, "résidu uniforme non nul : " + std::to_string(maximum));
}

PDE_TEST("Vreman conserve un état uniforme et reste inactif") {
    const auto mesh = pde::make_unit_square_triangular_mesh(5U, 4U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.2, 45.0, -3.0, 101325.0};
    pde::Field<4> solution(mesh.cell_count());
    pde::Field<4> residual(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        solution.set_value(cell, pde::primitive_to_conservative(state, gas));
    }
    const pde::SubgridScaleProperties vreman{pde::SubgridScaleModel::Vreman, 0.07, 0.7};
    pde::CompressibleFiniteVolumeOperator spatial_operator(
        mesh, gas, {0.0, 0.72}, all_farfield_boundaries(mesh), state, vreman);
    spatial_operator.compute(solution, residual);

    double maximum = 0.0;
    for (std::size_t component = 0; component < 4U; ++component) {
        for (const double value : residual.component(component)) {
            maximum = std::max(maximum, std::abs(value));
        }
    }
    require(maximum < 1.0e-7,
            "Vreman produit un résidu sur l'état uniforme : " + std::to_string(maximum));
    require_near(spatial_operator.last_maximum_subgrid_dynamic_viscosity(), 0.0, 0.0,
                 "Vreman produit une viscosité sous-maille sur l'état uniforme");
}

PDE_TEST("Le modèle SGS None est exactement identique au chemin par défaut") {
    const auto mesh = pde::make_unit_square_triangular_mesh(6U, 5U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState reference{1.1, 25.0, -1.0, 100000.0};
    pde::Field<4> solution(mesh.cell_count());
    pde::Field<4> default_residual(mesh.cell_count());
    pde::Field<4> explicit_none_residual(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const double x = mesh.cell_x[cell];
        const double y = mesh.cell_y[cell];
        const pde::PrimitiveState state{1.0 + 0.08 * x + 0.03 * y, 20.0 + 1.5 * x - 0.4 * y,
                                        -2.0 + 0.2 * x + 0.6 * y, 100000.0 + 120.0 * x + 70.0 * y};
        solution.set_value(cell, pde::primitive_to_conservative(state, gas));
    }

    pde::CompressibleFiniteVolumeOperator default_operator(
        mesh, gas, {1.8e-5, 0.72}, all_farfield_boundaries(mesh), reference);
    const pde::SubgridScaleProperties none{pde::SubgridScaleModel::None, 0.07, 0.7};
    pde::CompressibleFiniteVolumeOperator explicit_none_operator(
        mesh, gas, {1.8e-5, 0.72}, all_farfield_boundaries(mesh), reference, none);

    default_operator.compute(solution, default_residual);
    explicit_none_operator.compute(solution, explicit_none_residual);
    for (std::size_t component = 0; component < 4U; ++component) {
        for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
            require(default_residual(component, cell) == explicit_none_residual(component, cell),
                    "SGS None modifie le résidu du chemin par défaut");
        }
    }
    const double default_time_step = default_operator.stable_time_step(solution, 0.4);
    const double explicit_none_time_step = explicit_none_operator.stable_time_step(solution, 0.4);
    require(default_time_step == explicit_none_time_step,
            "SGS None modifie le pas stable du chemin par défaut");
}

PDE_TEST("Le pas stable inclut la diffusion sous-maille Vreman") {
    const auto mesh = pde::make_unit_square_triangular_mesh(6U, 6U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState reference{1.0, 0.0, 0.0, 1.0};
    pde::Field<4> solution(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const pde::PrimitiveState state{1.0, mesh.cell_x[cell] - 0.5, 0.5 - mesh.cell_y[cell], 1.0};
        solution.set_value(cell, pde::primitive_to_conservative(state, gas));
    }

    pde::CompressibleFiniteVolumeOperator none_operator(mesh, gas, {0.0, 0.72},
                                                        all_farfield_boundaries(mesh), reference);
    const pde::SubgridScaleProperties vreman{pde::SubgridScaleModel::Vreman, 0.07, 0.7};
    pde::CompressibleFiniteVolumeOperator vreman_operator(
        mesh, gas, {0.0, 0.72}, all_farfield_boundaries(mesh), reference, vreman);
    const double none_time_step = none_operator.stable_time_step(solution, 0.4);
    const double vreman_time_step = vreman_operator.stable_time_step(solution, 0.4);

    require(vreman_operator.last_maximum_subgrid_dynamic_viscosity() > 0.0,
            "le champ d'extension n'a pas activé Vreman");
    const auto& diagnostics = vreman_operator.last_subgrid_scale_diagnostics();
    require(diagnostics.active_cell_count > 0U, "aucune cellule SGS active n'est comptée");
    require(diagnostics.area_weighted_mean_kinematic_viscosity > 0.0 &&
                diagnostics.area_weighted_mean_kinematic_viscosity <=
                    diagnostics.maximum_kinematic_viscosity * (1.0 + 1.0e-12),
            "moyenne surfacique de nu_t invalide");
    require(diagnostics.integrated_dissipation > 0.0,
            "la dissipation SGS d'une extension plane n'est pas positive");
    require(vreman_time_step < none_time_step,
            "la viscosité sous-maille n'a pas resserré le pas stable");
}

PDE_TEST("Le terme visqueux préserve un état uniforme au repos") {
    const auto mesh = pde::make_unit_square_triangular_mesh(4U, 4U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.2, 0.0, 0.0, 101325.0};
    pde::Field<4> solution(mesh.cell_count());
    pde::Field<4> residual(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        solution.set_value(cell, pde::primitive_to_conservative(state, gas));
    }
    pde::CompressibleFiniteVolumeOperator spatial_operator(mesh, gas, {1.8e-5, 0.72},
                                                           all_farfield_boundaries(mesh), state);
    spatial_operator.compute(solution, residual);
    for (std::size_t component = 0; component < 4U; ++component) {
        for (const double value : residual.component(component)) {
            require(std::abs(value) < 1.0e-8, "le résidu visqueux uniforme n'est pas nul");
        }
    }
}

PDE_TEST("SSP-RK2 préserve exactement le champ uniforme") {
    const auto mesh = pde::make_unit_square_triangular_mesh(4U, 3U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.0, 20.0, 2.0, 100000.0};
    pde::CompressibleFiniteVolumeOperator spatial_operator(mesh, gas, {0.0, 0.72},
                                                           all_farfield_boundaries(mesh), state);
    pde::CompressibleSolver solver(mesh, std::move(spatial_operator), gas);
    solver.initialize([&](pde::Vec2) { return state; });
    const auto initial = solver.solution();
    const auto statistics = solver.run({0.4, 1.0e-5, 100U});
    require(statistics.step_count > 0U, "aucun pas temporel exécuté");
    require(statistics.center_fallback_count == 0U,
            "un état uniforme a déclenché un repli de déconvolution");
    for (std::size_t component = 0; component < 4U; ++component) {
        for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
            require_near(solver.solution()(component, cell), initial(component, cell),
                         1.0e-10 * std::max(1.0, std::abs(initial(component, cell))),
                         "SSP-RK2 altère un champ uniforme");
        }
    }
}

PDE_TEST("L'observateur temporel reçoit l'état initial et chaque pas terminé") {
    const auto mesh = pde::make_unit_square_triangular_mesh(3U, 2U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.0, 10.0, 0.0, 100000.0};
    pde::CompressibleFiniteVolumeOperator spatial_operator(mesh, gas, {0.0, 0.72},
                                                           all_farfield_boundaries(mesh), state);
    pde::CompressibleSolver solver(mesh, std::move(spatial_operator), gas);
    solver.initialize([&](pde::Vec2) { return state; });

    std::size_t observer_call_count = 0U;
    std::size_t last_step = 0U;
    double last_time = 0.0;
    const auto statistics =
        solver.run({0.4, 1.0e-5, 100U},
                   [&](std::size_t step, double time, const pde::Field<4>& observed_solution) {
                       require(observed_solution.size() == mesh.cell_count(),
                               "l'observateur reçoit un champ de taille incorrecte");
                       ++observer_call_count;
                       last_step = step;
                       last_time = time;
                   });

    require(observer_call_count == statistics.step_count + 1U,
            "l'observateur n'a pas reçu chaque état temporel");
    require(last_step == statistics.step_count, "le dernier numéro de pas observé est incorrect");
    require_near(last_time, statistics.final_time, 1.0e-16,
                 "le dernier temps observé est incorrect");
}

PDE_TEST("La référence temporelle est évaluée aux deux étages SSP-RK2") {
    const auto mesh = pde::make_unit_square_triangular_mesh(4U, 3U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.0, 0.0, 0.0, 100000.0};
    const pde::PrimitiveState stale_reference{0.9, 25.0, -8.0, 90000.0};
    pde::CompressibleFiniteVolumeOperator spatial_operator(
        mesh, gas, {0.0, 0.72}, all_farfield_boundaries(mesh), stale_reference);
    pde::CompressibleSolver solver(mesh, std::move(spatial_operator), gas);
    solver.initialize([&](pde::Vec2) { return state; });
    const auto initial_solution = solver.solution();

    std::vector<double> observed_times;
    std::vector<double> schedule_times;
    const auto statistics = solver.run(
        {0.4, 1.0e-5, 100U},
        [&](std::size_t, double time, const pde::Field<4>&) { observed_times.push_back(time); },
        [&](double time) {
            schedule_times.push_back(time);
            return state;
        });
    require(observed_times.size() == statistics.step_count + 1U,
            "les temps terminés manquent pour contrôler le schedule");
    require(schedule_times.size() == 2U * statistics.step_count,
            "le schedule n'est pas évalué exactement une fois par étage RK");
    for (std::size_t step = 0; step < statistics.step_count; ++step) {
        require_near(schedule_times[2U * step], observed_times[step], 1.0e-16,
                     "la référence du premier étage n'est pas évaluée à t_n");
        require_near(schedule_times[2U * step + 1U], observed_times[step + 1U], 1.0e-16,
                     "la référence du second étage n'est pas évaluée à t_n+dt");
    }
    for (std::size_t component = 0; component < 4U; ++component) {
        for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
            require_near(solver.solution()(component, cell), initial_solution(component, cell),
                         1.0e-10 * std::max(1.0, std::abs(initial_solution(component, cell))),
                         "la valeur retournée par le schedule n'est pas appliquée aux étages");
        }
    }
}

PDE_TEST("La référence temporelle non physique est refusée avant le résidu") {
    const auto mesh = pde::make_unit_square_triangular_mesh(4U, 3U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState state{1.0, 0.0, 0.0, 100000.0};
    pde::CompressibleFiniteVolumeOperator spatial_operator(mesh, gas, {0.0, 0.72},
                                                           all_farfield_boundaries(mesh), state);
    pde::CompressibleSolver solver(mesh, std::move(spatial_operator), gas);
    solver.initialize([&](pde::Vec2) { return state; });

    bool rejected = false;
    try {
        static_cast<void>(solver.run({0.4, 1.0e-5, 100U}, {}, [](double) {
            return pde::PrimitiveState{0.0, 0.0, 0.0, 100000.0};
        }));
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "un schedule a injecté une référence de densité nulle");
}

PDE_TEST("L-BFGS projeté atteint l'optimum borné d'un objectif quadratique") {
    const pde::DifferentiableObjective objective = [](std::span<const double> variables) {
        const double first_error = variables[0] - 2.0;
        const double second_error = variables[1] + 1.0;
        return pde::ObjectiveEvaluation{
            first_error * first_error + 3.0 * second_error * second_error,
            {2.0 * first_error, 6.0 * second_error}};
    };
    const std::array<double, 2U> initial{-0.5, 1.5};
    const std::array<pde::VariableBounds, 2U> bounds{{{-1.0, 1.0}, {-2.0, 2.0}}};
    const auto result = pde::minimize_bounded_lbfgs(objective, initial, bounds);
    require(result.status == pde::OptimizationStatus::ConvergedProjectedGradient,
            "L-BFGS projeté n'a pas convergé sur l'objectif quadratique");
    require_near(result.variables[0], 1.0, 1.0e-10, "borne active incorrecte");
    require_near(result.variables[1], -1.0, 1.0e-9, "optimum intérieur incorrect");
    require_near(result.evaluation.value, 1.0, 1.0e-12, "objectif borné incorrect");
}

PDE_TEST("L-BFGS projeté reste robuste quand l'ensemble actif change") {
    {
        const pde::DifferentiableObjective objective = [](std::span<const double> variables) {
            const double first = variables[0] + 3.0;
            const double second = variables[1];
            constexpr double q11 = 0.05;
            constexpr double q12 = -0.04;
            constexpr double q22 = 0.05;
            return pde::ObjectiveEvaluation{
                0.5 * (q11 * first * first + 2.0 * q12 * first * second + q22 * second * second),
                {q11 * first + q12 * second, q12 * first + q22 * second}};
        };
        const std::array<double, 2U> initial{-0.8, -0.8};
        const std::array<pde::VariableBounds, 2U> bounds{{{-1.0, 1.0}, {-1.0, 1.0}}};
        const auto result = pde::minimize_bounded_lbfgs(objective, initial, bounds);
        require(result.status == pde::OptimizationStatus::ConvergedProjectedGradient,
                "L-BFGS projeté échoue après activation de la borne inférieure");
        require_near(result.variables[0], -1.0, 1.0e-8, "première borne active incorrecte");
        require_near(result.variables[1], 1.0, 1.0e-7, "seconde borne active incorrecte");
    }

    {
        constexpr double q11 = 0.05;
        const double q12 = -0.5 * std::sqrt(0.005);
        constexpr double q22 = 0.1;
        const pde::DifferentiableObjective objective = [q12](std::span<const double> variables) {
            const double first = variables[0] + 2.0;
            const double second = variables[1] + 0.5;
            return pde::ObjectiveEvaluation{
                0.5 * (q11 * first * first + 2.0 * q12 * first * second + q22 * second * second),
                {q11 * first + q12 * second, q12 * first + q22 * second}};
        };
        const std::array<double, 2U> initial{0.0, 0.25};
        const std::array<pde::VariableBounds, 2U> bounds{{{-1.0, 1.0}, {-1.0, 1.0}}};
        const auto result = pde::minimize_bounded_lbfgs(objective, initial, bounds);
        require(result.status == pde::OptimizationStatus::ConvergedProjectedGradient,
                "L-BFGS projeté reste bloqué après un changement d'ensemble actif");
        require_near(result.variables[0], -1.0, 1.0e-8, "borne active du second cas incorrecte");
        require_near(result.variables[1], -0.1464466094, 2.0e-7,
                     "optimum libre du second cas incorrect");
    }
}

PDE_TEST("La recherche linéaire par défaut absorbe une forte courbure") {
    const pde::DifferentiableObjective objective = [](std::span<const double> variables) {
        constexpr double curvature = 1.0e12;
        return pde::ObjectiveEvaluation{0.5 * curvature * variables[0] * variables[0],
                                        {curvature * variables[0]}};
    };
    const std::array<double, 1U> initial{1.0};
    const std::array<pde::VariableBounds, 1U> bounds{{{-2.0, 2.0}}};
    const auto result = pde::minimize_bounded_lbfgs(objective, initial, bounds);
    require(result.status == pde::OptimizationStatus::ConvergedProjectedGradient,
            "la recherche linéaire s'arrête avant son pas minimal documenté");
    require_near(result.variables[0], 0.0, 1.0e-10, "optimum raide incorrect");
}

PDE_TEST("Les options d'optimisation non finies sont refusées") {
    pde::BoundedLbfgsOptions lbfgs_options;
    lbfgs_options.projected_gradient_tolerance = std::numeric_limits<double>::infinity();
    bool rejected = false;
    try {
        lbfgs_options.validate();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une tolérance L-BFGS infinie a été acceptée");

    lbfgs_options = {};
    lbfgs_options.minimum_step = 2.0;
    rejected = false;
    try {
        lbfgs_options.validate();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "un pas minimal supérieur à un a été accepté");

    pde::GradientCheckOptions gradient_options;
    gradient_options.absolute_tolerance = std::numeric_limits<double>::infinity();
    rejected = false;
    try {
        gradient_options.validate();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une tolérance de gradient infinie a été acceptée");
}

PDE_TEST("Le contrôle composante par composante confirme un gradient analytique") {
    const pde::DifferentiableObjective objective = [](std::span<const double> variables) {
        return pde::ObjectiveEvaluation{
            std::sin(variables[0]) + variables[0] * variables[1] +
                0.5 * variables[1] * variables[1],
            {std::cos(variables[0]) + variables[1], variables[0] + variables[1]}};
    };
    const std::array<double, 2U> variables{0.3, -0.2};
    const std::array<pde::VariableBounds, 2U> bounds{{{-1.0, 1.0}, {-1.0, 1.0}}};
    const auto check = pde::check_objective_gradient(objective, variables, bounds);
    require(check.passed, "le gradient analytique échoue au contrôle par différences finies");
    require(check.maximum_relative_error < 1.0e-8,
            "l'erreur relative du gradient analytique est trop grande");
}

PDE_TEST("Le contrôle de gradient gère une borne voisine et une variable fixe") {
    const pde::DifferentiableObjective objective = [](std::span<const double> variables) {
        return pde::ObjectiveEvaluation{variables[0] * variables[0] + variables[1] * variables[1],
                                        {2.0 * variables[0], 2.0 * variables[1]}};
    };
    const std::array<double, 2U> variables{std::nextafter(0.0, 1.0), 0.25};
    const std::array<pde::VariableBounds, 2U> bounds{{{0.0, 1.0}, {0.25, 0.25}}};
    const auto check = pde::check_objective_gradient(objective, variables, bounds);
    require(check.passed, "le contrôle échoue au voisinage immédiat d'une borne");
    require(check.checked_count == 1U, "nombre de variables effectivement contrôlées incorrect");
    require(check.entries[0].checked, "la variable libre n'a pas été contrôlée");
    require(!check.entries[1].checked, "la variable fixe a été perturbée");
}

PDE_TEST("Le contrôle directionnel confirme le produit gradient-direction") {
    const pde::DifferentiableObjective objective = [](std::span<const double> variables) {
        return pde::ObjectiveEvaluation{
            std::sin(variables[0]) + variables[0] * variables[1] +
                0.5 * variables[1] * variables[1],
            {std::cos(variables[0]) + variables[1], variables[0] + variables[1]}};
    };
    const std::array<double, 2U> variables{0.3, -0.2};
    const std::array<double, 2U> direction{0.6, -0.8};
    const std::array<pde::VariableBounds, 2U> bounds{{{-1.0, 1.0}, {-1.0, 1.0}}};
    const auto check =
        pde::check_objective_gradient_direction(objective, variables, bounds, direction);
    require(check.passed, "le produit gradient-direction échoue aux différences finies");
    require(check.relative_error < 1.0e-8,
            "l'erreur relative du contrôle directionnel est trop grande");

    const std::array<double, 2U> scaled_direction{6.0e-13, -8.0e-13};
    const auto scaled_check =
        pde::check_objective_gradient_direction(objective, variables, bounds, scaled_direction);
    require(scaled_check.passed, "le contrôle dépend de l'échelle de la direction");
    require_near(scaled_check.analytic, check.analytic, 1.0e-14,
                 "le produit analytique change avec l'échelle de la direction");
    require_near(scaled_check.finite_difference, check.finite_difference, 1.0e-10,
                 "la différence finie change avec l'échelle de la direction");
}

PDE_TEST("La géométrie NACA fermée est symétrique et sans fente au bord de fuite") {
    const pde::Naca4Shape shape{};
    const auto upper = pde::naca4_surface_point(shape, 0.35, pde::NacaSurfaceSide::Upper);
    const auto lower = pde::naca4_surface_point(shape, 0.35, pde::NacaSurfaceSide::Lower);
    require_near(upper.x, lower.x, 1.0e-15, "NACA symétrique décalé en x");
    require_near(upper.y, -lower.y, 1.0e-15, "NACA symétrique incorrect en y");
    const auto trailing_upper = pde::naca4_surface_point(shape, 1.0, pde::NacaSurfaceSide::Upper);
    const auto trailing_lower = pde::naca4_surface_point(shape, 1.0, pde::NacaSurfaceSide::Lower);
    require_near(trailing_upper.x, trailing_lower.x, 1.0e-15, "bord de fuite NACA non fermé en x");
    require_near(trailing_upper.y, trailing_lower.y, 1.0e-15, "bord de fuite NACA non fermé en y");
    const auto contour = pde::sample_naca4_contour(shape, 41U);
    require(contour.size() == 80U, "nombre de points du contour NACA fermé incorrect");
}

PDE_TEST("La géométrie NACA accepte 00xx et conserve son pivot d'incidence") {
    pde::Naca4Shape shape;
    shape.maximum_camber = 0.0;
    shape.camber_position = 0.0;
    shape.angle_of_attack_radians = 0.31;
    shape.angle_pivot_chord_fraction = 0.25;
    const auto upper = pde::naca4_surface_point(shape, 0.25, pde::NacaSurfaceSide::Upper);
    const auto lower = pde::naca4_surface_point(shape, 0.25, pde::NacaSurfaceSide::Lower);
    require_near(0.5 * (upper.x + lower.x), 0.25, 1.0e-15,
                 "le quart de corde se déplace pendant la rotation");
    require_near(0.5 * (upper.y + lower.y), 0.0, 1.0e-15,
                 "le pivot d'incidence quitte la ligne de corde");

    bool rejected = false;
    try {
        static_cast<void>(
            pde::naca4_surface_point(shape, 0.5, static_cast<pde::NacaSurfaceSide>(255)));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une face NACA inconnue a été acceptée");
}

}  // namespace

int main() {
    std::size_t failure_count = 0U;
    for (const auto& test : test_cases()) {
        try {
            test.function();
            std::cout << "[OK] " << test.name << '\n';
        } catch (const std::exception& error) {
            ++failure_count;
            std::cerr << "[ECHEC] " << test.name << " : " << error.what() << '\n';
        }
    }
    std::cout << test_cases().size() - failure_count << '/' << test_cases().size()
              << " tests réussis\n";
    return failure_count == 0U ? 0 : 1;
}
