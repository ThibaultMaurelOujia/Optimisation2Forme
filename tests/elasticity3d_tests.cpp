#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "pde/fem/elasticity3d.hpp"
#include "pde/fem/linear_elasticity.hpp"

namespace {
using namespace pde;
using namespace pde::fem;

void near(double value, double expected, double tolerance = 1e-10) {
    if (!(std::abs(value - expected) <= tolerance))
        throw std::runtime_error("écart FEM 3D excessif");
}

template <class Call>
void rejects(Call action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("entrée FEM invalide acceptée");
}

void affine_patch(const Mesh3d& mesh) {
    // E=5, nu=1/4 -> lambda=mu=2. Exerce tous les termes de cisaillement.
    constexpr SolidMaterial material{5, 0.25};
    const auto n = static_cast<Index>(mesh.node_count());
    auto matrix = assemble_elasticity3d(mesh, material);
    const auto duplicate = assemble_elasticity3d(mesh, material);
    if (matrix.values != duplicate.values || matrix.column_indices != duplicate.column_indices ||
        matrix.row_offsets != duplicate.row_offsets)
        throw std::runtime_error("CSR non déterministe");
    std::vector<double> exact(3 * n), reaction(3 * n);
    std::vector<DirichletConstraint> bc;
    for (Index i = 0; i < n; ++i) {
        const double x = mesh.node_x[i], y = mesh.node_y[i], z = mesh.node_z[i];
        exact[i] = 0.1 * x + 0.2 * y - 0.1 * z;
        exact[n + i] = 0.3 * x - 0.2 * y + 0.4 * z;
        exact[2 * n + i] = 0.2 * x - 0.1 * y + 0.3 * z;
        if (z == 0 || z == mesh.depth || x == 0 || x == 1 || y == 0 || y == 1) {
            for (Index k = 0; k < 3; ++k) bc.push_back({k * n + i, exact[k * n + i]});
        }
    }
    matrix.multiply(exact, reaction);
    const auto volume = std::accumulate(mesh.cell_volume.begin(), mesh.cell_volume.end(), 0.0);
    // sigma = [0.8,-0.4,1.6,1.0,0.6,0.2], sigma:epsilon = 1.34.
    near(std::inner_product(exact.begin(), exact.end(), reaction.begin(), 0.0), 1.34 * volume);
    for (Index mode = 0; mode < 6; ++mode) {
        std::vector<double> u(3 * n);
        for (Index i = 0; i < n; ++i) {
            if (mode < 3) u[mode * n + i] = 1;
            if (mode == 3) {
                u[n + i] = -mesh.node_z[i];
                u[2 * n + i] = mesh.node_y[i];
            }
            if (mode == 4) {
                u[i] = mesh.node_z[i];
                u[2 * n + i] = -mesh.node_x[i];
            }
            if (mode == 5) {
                u[i] = -mesh.node_y[i];
                u[n + i] = mesh.node_x[i];
            }
        }
        matrix.multiply(u, reaction);
        for (double force : reaction) near(force, 0);
    }
    std::vector<double> rhs(3 * n);
    rejects([&] { apply_elasticity3d_constraints(mesh, matrix, rhs, {}); });
    apply_elasticity3d_constraints(mesh, matrix, rhs, bc);
    const auto result = solve_conjugate_gradient(matrix, rhs, {1000, 1e-13, 0});
    if (!result.converged()) throw std::runtime_error("échec patch 3D");
    for (Index i = 0; i < 3 * n; ++i) near(result.solution[i], exact[i]);
    for (const auto& s : stress_3d(mesh, material, result.solution)) {
        near(s.xx, 0.8);
        near(s.yy, -0.4);
        near(s.zz, 1.6);
        near(s.xy, 1.0);
        near(s.yz, 0.6);
        near(s.zx, 0.2);
    }
}

// Réduction par u(z=0)=u(z=h), v(z=0)=v(z=h), w=0. Comparaison
// de la résultante des deux plans à la référence indépendante P1/CST.
void plane_strain() {
    const auto section = make_unit_square_triangular_mesh(3, 4);
    constexpr double h = 0.13;
    const auto volume = extrude_mesh(section, 1, h);
    const auto k2 = assemble_linear_elasticity_stiffness(
        section, {5, 0.25, h, PlaneElasticityModel::PlaneStrain});
    const auto k3 = assemble_elasticity3d(volume, {5, 0.25});
    const auto n = section.node_count();
    std::vector<double> q(2 * n), u(6 * n), f2(2 * n), f3(6 * n);
    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i] = std::sin(static_cast<double>(i + 1));
        const auto j = i / n * 2 * n + i % n;
        u[j] = u[j + n] = q[i];
    }
    k2.multiply(q, f2);
    k3.multiply(u, f3);
    for (std::size_t i = 0; i < q.size(); ++i) {
        const auto j = i / n * 2 * n + i % n;
        near(f2[i], f3[j] + f3[j + n]);
        near(f3[j], f3[j + n]);
    }
}

// u=(0,0,z²), E=1, nu=0. Solution nodale exacte. L'erreur dans chaque
// cellule est celle de l'interpolant linéaire de z² (intégrale de degré 4).
double manufactured(Index layers) {
    const auto mesh = extrude_mesh(make_unit_square_triangular_mesh(2, 2), layers, 1);
    auto matrix = assemble_elasticity3d(mesh, {1, 0});
    auto rhs = assemble_body_force3d(mesh, {0, 0, -2});
    near(std::accumulate(rhs.begin(), rhs.end(), 0.0), -2);
    std::vector<DirichletConstraint> bc;
    const auto n = static_cast<Index>(mesh.node_count());
    for (Index i = 0; i < n; ++i) {
        if (mesh.node_z[i] == 0 || mesh.node_z[i] == 1) {
            bc.push_back({i, 0});
            bc.push_back({n + i, 0});
            bc.push_back({2 * n + i, mesh.node_z[i]});
        }
    }
    apply_elasticity3d_constraints(mesh, matrix, rhs, bc);
    const auto result = solve_conjugate_gradient(matrix, rhs, {1000, 1e-13, 0});
    if (!result.converged()) throw std::runtime_error("échec solution manufacturée");
    for (Index i = 0; i < n; ++i) {
        near(result.solution[i], 0);
        near(result.solution[n + i], 0);
        near(result.solution[2 * n + i], mesh.node_z[i] * mesh.node_z[i]);
    }
    constexpr double shift = 0.38729833462074168852;
    constexpr double points[] = {0.5 - shift, 0.5, 0.5 + shift};
    constexpr double weights[] = {5.0 / 18, 8.0 / 18, 5.0 / 18};
    double error = 0;
    for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        for (Index j = 0; j < 3; ++j) {
            const auto t = points[j];
            const double z = (1 - t) * mesh.node_z[nodes[0]] + t * mesh.node_z[nodes[3]];
            double u = 0;
            for (Index i = 0; i < 3; ++i) {
                u += ((1 - t) * result.solution[2 * n + nodes[i]] +
                      t * result.solution[2 * n + nodes[i + 3]]) /
                     3;
            }
            error += weights[j] * mesh.cell_volume[cell] * (u - z * z) * (u - z * z);
        }
    }
    return std::sqrt(error);
}

}  // namespace

int main() {
    try {
        rejects([] { SolidMaterial{1, 0.5}.validate(); });
        rejects([] { SolidMaterial{0, 0.3}.validate(); });
        near(Stress3d{2, 2, 2, 0, 0, 0}.von_mises(), 0);
        near(Stress3d{0, 0, 0, 1, 0, 0}.von_mises(), std::sqrt(3.0));
        affine_patch(extrude_mesh(make_unit_square_triangular_mesh(2, 2), 2, 1.0));
        const auto quads =
            build_mesh_2d({0, 0.5, 1, 0, 0.4, 1, 0, 0.5, 1}, {0, 0, 0, 0.5, 0.6, 0.5, 1, 1, 1},
                          {{0, 1, 4, 3}, {1, 2, 5, 4}, {3, 4, 7, 6}, {4, 5, 8, 7}});
        affine_patch(extrude_mesh(quads, 2, 1.0));
        plane_strain();
        const double e2 = manufactured(2), e4 = manufactured(4), e8 = manufactured(8);
        near(e2 / e4, 4, 1e-8);
        near(e4 / e8, 4, 1e-8);
        std::cout << "Erreurs L2 suivant z " << e2 << ' ' << e4 << ' ' << e8 << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
