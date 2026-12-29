#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "adjoint_linearization.hpp"
#include "pde/core/parallel.hpp"
#include "stationary_flow_adjoint.hpp"
#include "volume_section.hpp"

namespace {
using namespace pde;
using namespace pde::app;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void near(double a, double b) {
    check(std::abs(a - b) <= 1.e-12 * std::max({1.0, std::abs(a), std::abs(b)}),
          "résidu ou force incompatible avec le solveur volumique");
}

constexpr Index count = 7;
constexpr PrimitiveState inlet{1., 2., 0., 1.};
constexpr std::array<std::int32_t, 1> floor_tag{3};
Mesh2d strip() {
    // Une bande de sept rectangles. Le pas est non unitaire pour détecter
    // toute confusion entre somme intégrée et résidu par unité de volume.
    const Index top = count + 1;
    std::vector<double> x, y;
    for (Index j = 0; j < 2; ++j) {
        for (Index i = 0; i < top; ++i) {
            x.push_back(0.7 * i);
            y.push_back(0.5 * j);
        }
    }
    std::vector<BoundaryEdge> edges{{0, top, 1}, {count, count + top, 2}};
    std::vector<std::vector<Index>> cells;
    for (Index i = 0; i < count; ++i) {
        cells.push_back({i, i + 1, i + top + 1, i + top});
        edges.push_back({i, i + 1, 3});
        edges.push_back({i + top, i + top + 1, 4});
    }
    return build_mesh_2d(std::move(x), std::move(y), cells, edges,
                         {{1, "Inlet"}, {2, "Outlet"}, {3, "Airfoil"}, {4, "Wall"}});
}

FlowField initial() {
    FlowField state(count);
    for (Index i = 0; i < count; ++i) {
        const double a = i + 1.;
        state.set_value(
            i, primitive_to_conservative({1. + 0.007 * a, 2.05 + 0.022 * a, 0.04 + 0.001 * a * a,
                                          1. + 0.02 * a - 0.00055 * a * a},
                                         {}));
    }
    return state;
}

void check_step_and_loads(VolumeSectionOperator& op, const FlowField& base) {
    std::vector<volume::State> states;
    for (Index i = 0; i < count; ++i)
        states.push_back({base(0, i), base(1, i), base(2, i), 0., base(3, i)});
    const auto& mesh = op.mesh();
    check(mesh.depth == 1. && mesh.layers == 1, "extrusion autre que monocouche unité");
    const auto& cfg = op.settings();
    const auto result = volume::solve_cpu(mesh, op.boundaries(), cfg, states, 1);
    FlowField r(count), stage(count);
    op.compute(base, r);
    for (Index i = 0; i < count; ++i) {
        for (std::size_t k = 0; k < compressible_component_count; ++k) {
            stage(k, i) = base(k, i) + result.time / mesh.cell_volume[i] * r(k, i);
        }
    }
    op.compute(stage, r);
    for (Index i = 0; i < count; ++i) {
        const auto v = result.cells[i];
        near(v.mz, 0.);
        const ConservativeState actual{v.rho, v.mx, v.my, v.energy};
        for (std::size_t k = 0; k < actual.size(); ++k) {
            near(actual[k],
                 0.5 * (base(k, i) + (stage(k, i) + result.time / mesh.cell_volume[i] * r(k, i))));
        }
    }
    const auto force = volume::wall_force(mesh, op.boundaries(), cfg, states);
    const auto loads = op.compute_aerodynamic_loads(base, {inlet, 1.});
    near(force.x, loads.total.force.x);
    near(force.y, loads.total.force.y);
    check(std::abs(force.x) > 1.e-8 && std::abs(loads.viscous.force.x) > 1.e-8,
          "cisaillement absent");
    const auto selected = op.compute_aerodynamic_loads(base, {inlet, 1.}, floor_tag);
    check(selected.wall_face_count == count && loads.wall_face_count == 2 * count,
          "sélection de faces invalide");
    const auto wall = op.compute_wall_face_loads(base, floor_tag);
    const auto stencils = op.aerodynamic_face_state_stencils(floor_tag);
    check(wall.size() == stencils.size(), "nombre de supports de paroi invalide");
    const auto rows = op.residual_state_stencil();
    for (Index i = 0; i < count; ++i) {
        const auto owner = mesh.face_owner.at(wall[i].face);
        std::vector<Index> row, support;
        for (Index j = 0; j < count; ++j) {
            if (i <= j + 2 && j <= i + 2) row.push_back(j);
            if (owner <= j + 1 && j <= owner + 1) support.push_back(j);
        }
        check(row == rows.at(i) && support == stencils[i], "dépendances de l'adjoint incomplètes");
    }
    try {
        const std::array<std::int32_t, 1> cap{z_max_tag};
        (void)op.compute_wall_face_loads(base, cap);
        check(false, "symétrie z considérée comme paroi solide");
    } catch (const std::invalid_argument&) {
    }
    auto broken = base;
    broken(0, 0) = -1;
    bool rejected = false;
    try {
        op.compute(broken, r);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "densité négative ignorée");
}

// Sur un état non uniforme hors équilibre, tester Aᵀλ = dF_y/dU
// par une direction indépendante de la coloration. Cet oracle local ne
// remplace pas un contrôle du gradient de forme après convergence.
void check_force_derivative(const Mesh2d& section, VolumeSectionOperator& op,
                            const FlowField& state) {
    const AerodynamicReference ref{inlet, 1.};
    const auto adj = solve_stationary_flow_adjoint(section, op, state, ref, {}, floor_tag, {0, 1});
    check(adj.linear.relative_residual <= 1.e-8 && adj.color_count == 5,
          "système adjoint de la section invalide");
    const auto scales = stationary_residual_scales(ref, {});
    auto plus = state, minus = state;
    for (Index i = 0; i < count; ++i) {
        const double h = 1.e-5 * (1. + i * 0.07);
        plus(3, i) += h;
        minus(3, i) -= h;
    }
    FlowField rp(count), rm(count);
    op.compute(plus, rp);
    op.compute(minus, rm);
    double product = 0;
    for (Index i = 0; i < count; ++i) {
        for (std::size_t k = 0; k < compressible_component_count; ++k) {
            product += adj.linear.lambda.at(i * compressible_component_count + k) *
                       (rp(k, i) - rm(k, i)) / scales[k];
        }
    }
    const double measured = op.compute_aerodynamic_loads(plus, ref, floor_tag).total.force.y -
                            op.compute_aerodynamic_loads(minus, ref, floor_tag).total.force.y;
    check(std::abs(measured) > 1.e-8 && std::abs(product - measured) < 1.e-5 * std::abs(measured),
          "la direction de force mesurée diffère du produit adjoint");
}
void check_linearization_steps() {
    // Une discontinuité proche du point de calcul perturbe les grandes
    // différences centrées, sans affecter la dérivée au point lui-même.
    const auto branch = [](double x) { return x + (x > 5.e-8 ? 1. : 0.); };
    const auto result = check_volume_linearization(
        [&](double h) { return std::abs((branch(h) - branch(-h)) / (2 * h) - 1.); });
    check(result.trials == 2 && result.step == 1.e-8 && result.error < 1.e-12,
          "pas initial incohérent retenu");
    bool failed = false;
    try {
        (void)check_volume_linearization([](double) { return 1.; });
    } catch (const std::runtime_error&) {
        failed = true;
    }
    check(failed, "gradient accepté malgré une jacobienne incohérente");
}
}  // namespace

int main() {
    try {
        pde::configure_parallel_execution(1);
        check_linearization_steps();
        const auto section = strip();
        pde::app::VolumeSectionOperator op(section, {}, {0.01, 0.72}, inlet);
        const auto state = initial();
        check_step_and_loads(op, state);
        check_force_derivative(section, op, state);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
