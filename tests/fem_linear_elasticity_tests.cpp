#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "pde/fem/csr_matrix.hpp"
#include "pde/fem/linear_elasticity.hpp"
#include "pde/mesh/mesh.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(double actual, double expected, double tolerance, const std::string& message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + " : obtenu=" + std::to_string(actual) +
                                 ", attendu=" + std::to_string(expected));
    }
}

template <class Callable>
void require_throws(Callable&& callable, const std::string& message) {
    bool rejected = false;
    try {
        callable();
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected, message);
}

pde::fem::CsrMatrix analytic_spd_matrix() {
    return {
        2U,
        {0U, 2U, 4U},
        {0U, 1U, 0U, 1U},
        {4.0, 1.0, 1.0, 3.0},
    };
}

void test_constitutive_plane_models() {
    const pde::fem::LinearElasticMaterial plane_stress{120.0, 0.25, 1.0,
                                                       pde::fem::PlaneElasticityModel::PlaneStress};
    const auto stress_matrix = pde::fem::constitutive_matrix(plane_stress);
    require_near(stress_matrix[0U], 128.0, 1.0e-14, "D11 incorrect en contraintes planes");
    require_near(stress_matrix[1U], 32.0, 1.0e-14, "D12 incorrect en contraintes planes");
    require_near(stress_matrix[8U], 48.0, 1.0e-14, "D33 incorrect en contraintes planes");

    const pde::fem::LinearElasticMaterial plane_strain{120.0, 0.25, 1.0,
                                                       pde::fem::PlaneElasticityModel::PlaneStrain};
    const auto strain_matrix = pde::fem::constitutive_matrix(plane_strain);
    require_near(strain_matrix[0U], 144.0, 1.0e-14, "D11 incorrect en déformations planes");
    require_near(strain_matrix[1U], 48.0, 1.0e-14, "D12 incorrect en déformations planes");
    require_near(strain_matrix[8U], 48.0, 1.0e-14, "D33 incorrect en déformations planes");
    require(strain_matrix != stress_matrix,
            "les deux hypothèses planes produisent la même loi constitutive");
}

void test_exact_right_triangle_matrix() {
    const pde::fem::LinearElasticMaterial material{2.0, 0.0, 1.0,
                                                   pde::fem::PlaneElasticityModel::PlaneStress};
    const auto element = pde::fem::triangle_p1_element(
        {pde::Vec2{0.0, 0.0}, pde::Vec2{1.0, 0.0}, pde::Vec2{0.0, 1.0}}, material);
    constexpr std::array<double, 36U> expected{
        1.5,  0.5,  -1.0, -0.5, -0.5, 0.0, 0.5,  1.5,  0.0, -0.5, -0.5, -1.0,
        -1.0, 0.0,  1.0,  0.0,  0.0,  0.0, -0.5, -0.5, 0.0, 0.5,  0.5,  0.0,
        -0.5, -0.5, 0.0,  0.5,  0.5,  0.0, 0.0,  -1.0, 0.0, 0.0,  0.0,  1.0,
    };
    require_near(element.area, 0.5, 0.0, "aire du triangle unité incorrecte");
    for (std::size_t entry = 0U; entry < expected.size(); ++entry) {
        require_near(element.stiffness[entry], expected[entry], 2.0e-15,
                     "coefficient élémentaire analytique incorrect");
    }
    constexpr std::array<std::array<double, 6U>, 3U> rigid_modes{{
        {1.0, 0.0, 1.0, 0.0, 1.0, 0.0},
        {0.0, 1.0, 0.0, 1.0, 0.0, 1.0},
        {0.0, 0.0, 0.0, 1.0, -1.0, 0.0},
    }};
    for (const auto& mode : rigid_modes) {
        for (std::size_t row = 0U; row < 6U; ++row) {
            double residual = 0.0;
            for (std::size_t column = 0U; column < 6U; ++column) {
                residual += element.stiffness[row * 6U + column] * mode[column];
            }
            require_near(residual, 0.0, 2.0e-15,
                         "la matrice P1 ne conserve pas un mouvement rigide");
        }
    }

    const std::array<double, 6U> affine_displacement{0.3, -0.2, 0.4, -0.16, 0.24, -0.14};
    const auto strain = pde::fem::triangle_p1_strain(element, affine_displacement);
    require_near(strain.normal_x, 0.1, 2.0e-15, "epsilon_xx affine incorrect");
    require_near(strain.normal_y, 0.06, 2.0e-15, "epsilon_yy affine incorrect");
    require_near(strain.shear_xy, -0.02, 2.0e-15, "gamma_xy affine incorrect");
    const auto stress = pde::fem::elastic_stress(material, strain);
    require_near(stress.normal_x, 0.2, 4.0e-15, "sigma_xx analytique incorrect");
    require_near(stress.normal_y, 0.12, 4.0e-15, "sigma_yy analytique incorrect");
    require_near(stress.shear_xy, -0.02, 4.0e-15, "tau_xy analytique incorrect");

    const pde::fem::LinearElasticMaterial plane_strain{1.0, 0.25, 1.0,
                                                       pde::fem::PlaneElasticityModel::PlaneStrain};
    const auto strain_element = pde::fem::triangle_p1_element(
        {pde::Vec2{0.0, 0.0}, pde::Vec2{1.0, 0.0}, pde::Vec2{0.0, 1.0}}, plane_strain);
    constexpr std::array<double, 36U> expected_plane_strain_numerator{
        4.0,  2.0,  -3.0, -1.0, -1.0, -1.0, 2.0,  4.0,  -1.0, -1.0, -1.0, -3.0,
        -3.0, -1.0, 3.0,  0.0,  0.0,  1.0,  -1.0, -1.0, 0.0,  1.0,  1.0,  0.0,
        -1.0, -1.0, 0.0,  1.0,  1.0,  0.0,  -1.0, -3.0, 1.0,  0.0,  0.0,  3.0,
    };
    for (std::size_t entry = 0U; entry < expected_plane_strain_numerator.size(); ++entry) {
        require_near(strain_element.stiffness[entry], expected_plane_strain_numerator[entry] / 5.0,
                     2.0e-15, "coefficient élémentaire incorrect en déformations planes");
    }
}

void test_deterministic_sparse_assembly() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(2U, 2U);
    const auto node_count = static_cast<pde::Index>(mesh.node_count());
    require(pde::fem::displacement_x_dof(2U, node_count) == 2U &&
                pde::fem::displacement_y_dof(2U, node_count) == node_count + 2U,
            "la disposition globale des déplacements n'est pas SoA");
    const pde::fem::LinearElasticMaterial material{17.0, 0.21, 0.8,
                                                   pde::fem::PlaneElasticityModel::PlaneStrain};
    const auto first = pde::fem::assemble_linear_elasticity_stiffness(mesh, material);
    const auto second = pde::fem::assemble_linear_elasticity_stiffness(mesh, material);
    first.validate();
    require(first.dimension == 2U * mesh.node_count(), "dimension globale FEM incorrecte");
    require(first.row_offsets == second.row_offsets, "offsets CSR non déterministes");
    require(first.column_indices == second.column_indices, "motif CSR non déterministe");
    require(first.values == second.values, "valeurs assemblées non déterministes bit à bit");
    for (pde::Index row = 0U; row < first.dimension; ++row) {
        require(first.coefficient(row, row) > 0.0, "diagonale FEM non positive");
        for (pde::Index column = 0U; column < first.dimension; ++column) {
            require_near(first.coefficient(row, column), first.coefficient(column, row), 0.0,
                         "assemblage FEM non symétrique bit à bit");
        }
    }
}

void run_affine_patch(pde::fem::PlaneElasticityModel model) {
    const pde::Mesh2d mesh =
        pde::build_mesh_2d({0.0, 1.0, 1.0, 0.0, 0.37}, {0.0, 0.0, 1.0, 1.0, 0.42},
                           {{0U, 1U, 4U}, {1U, 2U, 4U}, {2U, 3U, 4U}, {3U, 0U, 4U}});
    const pde::fem::LinearElasticMaterial material{37.0, 0.23, 0.7, model};
    const auto original = pde::fem::assemble_linear_elasticity_stiffness(mesh, material);
    const auto node_count = static_cast<pde::Index>(mesh.node_count());
    auto constrained_matrix = original;
    std::vector<double> exact(original.dimension, 0.0);
    std::vector<pde::fem::DirichletConstraint> constraints;
    for (pde::Index node = 0U; node < mesh.node_count(); ++node) {
        const double x = mesh.node_x[node];
        const double y = mesh.node_y[node];
        const double displacement_x = 0.013 + 0.021 * x - 0.017 * y;
        const double displacement_y = -0.009 + 0.012 * x + 0.018 * y;
        exact[pde::fem::displacement_x_dof(node, node_count)] = displacement_x;
        exact[pde::fem::displacement_y_dof(node, node_count)] = displacement_y;
        const bool boundary = x == 0.0 || x == 1.0 || y == 0.0 || y == 1.0;
        if (boundary) {
            constraints.push_back({pde::fem::displacement_x_dof(node, node_count), displacement_x});
            constraints.push_back({pde::fem::displacement_y_dof(node, node_count), displacement_y});
        }
    }

    std::vector<double> equilibrium_residual(original.dimension, 0.0);
    original.multiply(exact, equilibrium_residual);
    double discrete_energy = 0.0;
    for (std::size_t degree_of_freedom = 0U; degree_of_freedom < exact.size();
         ++degree_of_freedom) {
        discrete_energy += exact[degree_of_freedom] * equilibrium_residual[degree_of_freedom];
    }
    const auto constitutive = pde::fem::constitutive_matrix(material);
    constexpr std::array<double, 3U> exact_strain{0.021, 0.018, -0.005};
    double strain_energy_density = 0.0;
    for (std::size_t row = 0U; row < 3U; ++row) {
        for (std::size_t column = 0U; column < 3U; ++column) {
            strain_energy_density +=
                exact_strain[row] * constitutive[row * 3U + column] * exact_strain[column];
        }
    }
    const double energy_error =
        std::abs(discrete_energy - material.thickness * strain_energy_density);
    require_near(discrete_energy, material.thickness * strain_energy_density, 2.0e-14,
                 "l'énergie du patch affine n'est pas exacte");
    double maximum_interior_residual = 0.0;
    std::size_t interior_node_count = 0U;
    for (pde::Index node = 0U; node < mesh.node_count(); ++node) {
        const double x = mesh.node_x[node];
        const double y = mesh.node_y[node];
        if (x != 0.0 && x != 1.0 && y != 0.0 && y != 1.0) {
            ++interior_node_count;
            maximum_interior_residual = std::max(
                {maximum_interior_residual,
                 std::abs(equilibrium_residual[pde::fem::displacement_x_dof(node, node_count)]),
                 std::abs(equilibrium_residual[pde::fem::displacement_y_dof(node, node_count)])});
        }
    }
    require(interior_node_count > 0U, "le patch test ne contient aucun nœud intérieur");
    require(maximum_interior_residual < 2.0e-15,
            "le champ affine n'est pas en équilibre sur le patch intérieur");

    std::vector<double> right_hand_side(original.dimension, 0.0);
    pde::fem::apply_linear_elasticity_dirichlet_constraints(mesh, constrained_matrix,
                                                            right_hand_side, constraints);
    const auto result = pde::fem::solve_conjugate_gradient(
        constrained_matrix, right_hand_side,
        {.maximum_iterations = 200U, .relative_tolerance = 1.0e-13, .absolute_tolerance = 1.0e-14});
    require(result.converged(), "le CG ne converge pas sur le patch affine");
    double maximum_displacement_error = 0.0;
    for (std::size_t degree_of_freedom = 0U; degree_of_freedom < exact.size();
         ++degree_of_freedom) {
        maximum_displacement_error =
            std::max(maximum_displacement_error,
                     std::abs(result.solution[degree_of_freedom] - exact[degree_of_freedom]));
    }
    require(maximum_displacement_error < 2.0e-14,
            "le patch affine P1 n'est pas reproduit aux nœuds");

    for (pde::Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        const auto element =
            pde::fem::triangle_p1_element({pde::Vec2{mesh.node_x[nodes[0]], mesh.node_y[nodes[0]]},
                                           pde::Vec2{mesh.node_x[nodes[1]], mesh.node_y[nodes[1]]},
                                           pde::Vec2{mesh.node_x[nodes[2]], mesh.node_y[nodes[2]]}},
                                          material);
        std::array<double, 6U> nodal_displacement{};
        for (std::size_t local_node = 0U; local_node < 3U; ++local_node) {
            nodal_displacement[2U * local_node] =
                result.solution[pde::fem::displacement_x_dof(nodes[local_node], node_count)];
            nodal_displacement[2U * local_node + 1U] =
                result.solution[pde::fem::displacement_y_dof(nodes[local_node], node_count)];
        }
        const auto strain = pde::fem::triangle_p1_strain(element, nodal_displacement);
        require_near(strain.normal_x, 0.021, 3.0e-13, "epsilon_xx non constant dans le patch");
        require_near(strain.normal_y, 0.018, 3.0e-13, "epsilon_yy non constant dans le patch");
        require_near(strain.shear_xy, -0.005, 3.0e-13, "gamma_xy non constant dans le patch");
    }
    const char* model_name = model == pde::fem::PlaneElasticityModel::PlaneStress
                                 ? "contraintes planes"
                                 : "déformations planes";
    std::cout << std::scientific << std::setprecision(3) << "Patch affine (" << model_name
              << ") : ||r_interieur||_inf=" << maximum_interior_residual
              << ", ||u-u_exact||_inf=" << maximum_displacement_error
              << ", |E_h-E_exact|=" << energy_error << ", CG=" << result.iteration_count
              << " itérations, ||r||_2=" << result.final_residual_norm << '\n';
}

void test_affine_patch_with_interior_nodes() {
    run_affine_patch(pde::fem::PlaneElasticityModel::PlaneStress);
    run_affine_patch(pde::fem::PlaneElasticityModel::PlaneStrain);
}

void test_quadratic_triangle_element_and_space() {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(1U, 1U);
    const pde::fem::TriangleP2Space space = pde::fem::make_triangle_p2_space(mesh);
    require(space.vertex_node_count == 4U && space.node_count() == 9U && space.cell_count() == 2U,
            "l'enrichissement P2 du carré unité a une taille incorrecte");
    space.validate(mesh);

    const pde::fem::LinearElasticMaterial material{7.0, 0.2, 0.8,
                                                   pde::fem::PlaneElasticityModel::PlaneStress};
    const std::array<pde::Vec2, 3U> corners{pde::Vec2{0.0, 0.0}, pde::Vec2{1.0, 0.0},
                                            pde::Vec2{0.0, 1.0}};
    const auto element = pde::fem::triangle_p2_element(corners, material);
    const std::array<pde::Vec2, 6U> nodes{corners[0U],         corners[1U],
                                          corners[2U],         pde::Vec2{0.5, 0.0},
                                          pde::Vec2{0.5, 0.5}, pde::Vec2{0.0, 0.5}};
    std::array<std::array<double, pde::fem::triangle_p2_dof_count>, 3U> rigid_modes{};
    for (std::size_t node = 0U; node < nodes.size(); ++node) {
        rigid_modes[0U][2U * node] = 1.0;
        rigid_modes[1U][2U * node + 1U] = 1.0;
        rigid_modes[2U][2U * node] = -nodes[node].y;
        rigid_modes[2U][2U * node + 1U] = nodes[node].x;
    }
    for (const auto& mode : rigid_modes) {
        for (std::size_t row = 0U; row < pde::fem::triangle_p2_dof_count; ++row) {
            double residual = 0.0;
            for (std::size_t column = 0U; column < pde::fem::triangle_p2_dof_count; ++column) {
                residual += element.stiffness[row * pde::fem::triangle_p2_dof_count + column] *
                            mode[column];
            }
            require_near(residual, 0.0, 2.0e-14,
                         "la matrice P2 ne conserve pas un mouvement rigide");
        }
    }

    std::array<double, pde::fem::triangle_p2_dof_count> quadratic_displacement{};
    for (std::size_t node = 0U; node < nodes.size(); ++node) {
        const double x = nodes[node].x;
        const double y = nodes[node].y;
        quadratic_displacement[2U * node] = x * x + 2.0 * x * y;
        quadratic_displacement[2U * node + 1U] = y * y - x * y;
    }
    constexpr std::array<double, 3U> point{0.2, 0.3, 0.5};
    const pde::Vec2 displacement =
        pde::fem::triangle_p2_displacement(quadratic_displacement, point);
    require_near(displacement.x, 0.39, 3.0e-15, "interpolation P2 quadratique de ux incorrecte");
    require_near(displacement.y, 0.10, 3.0e-15, "interpolation P2 quadratique de uy incorrecte");
    const auto strain = pde::fem::triangle_p2_strain(element, quadratic_displacement, point);
    require_near(strain.normal_x, 1.6, 5.0e-15, "epsilon_xx P2 quadratique incorrect");
    require_near(strain.normal_y, 0.7, 5.0e-15, "epsilon_yy P2 quadratique incorrect");
    require_near(strain.shear_xy, 0.1, 5.0e-15, "gamma_xy P2 quadratique incorrect");
}

struct P2ManufacturedErrors {
    double displacement_l2{0.0};
    double strain_l2{0.0};
};

P2ManufacturedErrors solve_p2_manufactured(pde::Index divisions) {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(divisions, divisions);
    const pde::fem::TriangleP2Space space = pde::fem::make_triangle_p2_space(mesh);
    const pde::fem::LinearElasticMaterial material{11.0, 0.23, 1.0,
                                                   pde::fem::PlaneElasticityModel::PlaneStress};
    auto matrix = pde::fem::assemble_linear_elasticity_stiffness(space, mesh, material);
    constexpr double amplitude_x = 1.0;
    constexpr double amplitude_y = 0.37;
    const double pi = std::acos(-1.0);
    const double pi_squared = pi * pi;
    const double constitutive_factor =
        material.young_modulus / (1.0 - material.poisson_ratio * material.poisson_ratio);
    const double shear_modulus = material.young_modulus / (2.0 * (1.0 + material.poisson_ratio));
    const auto exact_displacement = [pi](pde::Vec2 point) {
        const double shape = std::sin(pi * point.x) * std::sin(pi * point.y);
        return pde::Vec2{amplitude_x * shape, amplitude_y * shape};
    };
    const auto body_force = [=](pde::Vec2 point) {
        const double sine_x = std::sin(pi * point.x);
        const double sine_y = std::sin(pi * point.y);
        const double cosine_x = std::cos(pi * point.x);
        const double cosine_y = std::cos(pi * point.y);
        const double displacement_x = amplitude_x * sine_x * sine_y;
        const double displacement_y = amplitude_y * sine_x * sine_y;
        const double ux_xx = -pi_squared * displacement_x;
        const double ux_yy = -pi_squared * displacement_x;
        const double ux_xy = amplitude_x * pi_squared * cosine_x * cosine_y;
        const double uy_xx = -pi_squared * displacement_y;
        const double uy_yy = -pi_squared * displacement_y;
        const double uy_xy = amplitude_y * pi_squared * cosine_x * cosine_y;
        return pde::Vec2{-(constitutive_factor * ux_xx +
                           (constitutive_factor * material.poisson_ratio + shear_modulus) * uy_xy +
                           shear_modulus * ux_yy),
                         -(shear_modulus * uy_xx +
                           (shear_modulus + constitutive_factor * material.poisson_ratio) * ux_xy +
                           constitutive_factor * uy_yy)};
    };
    std::vector<double> right_hand_side =
        pde::fem::assemble_linear_elasticity_body_force(space, mesh, material, body_force);
    const pde::Index node_count = static_cast<pde::Index>(space.node_count());
    std::vector<pde::fem::DirichletConstraint> constraints;
    for (pde::Index node = 0U; node < node_count; ++node) {
        const pde::Vec2 point = space.node(node);
        const bool boundary = std::abs(point.x) < 1.0e-14 || std::abs(point.x - 1.0) < 1.0e-14 ||
                              std::abs(point.y) < 1.0e-14 || std::abs(point.y - 1.0) < 1.0e-14;
        if (!boundary) {
            continue;
        }
        const pde::Vec2 value = exact_displacement(point);
        constraints.push_back({pde::fem::displacement_x_dof(node, node_count), value.x});
        constraints.push_back({pde::fem::displacement_y_dof(node, node_count), value.y});
    }
    pde::fem::apply_linear_elasticity_dirichlet_constraints(mesh, space, matrix, right_hand_side,
                                                            constraints);
    const auto result = pde::fem::solve_conjugate_gradient(matrix, right_hand_side,
                                                           {.maximum_iterations = 20000U,
                                                            .relative_tolerance = 2.0e-12,
                                                            .absolute_tolerance = 1.0e-13});
    require(result.converged(), "le CG P2 ne converge pas sur la solution manufacturée");

    constexpr std::array<std::array<double, 3U>, 7U> quadrature_points{{
        {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0},
        {0.059715871789770, 0.470142064105115, 0.470142064105115},
        {0.470142064105115, 0.059715871789770, 0.470142064105115},
        {0.470142064105115, 0.470142064105115, 0.059715871789770},
        {0.797426985353087, 0.101286507323456, 0.101286507323456},
        {0.101286507323456, 0.797426985353087, 0.101286507323456},
        {0.101286507323456, 0.101286507323456, 0.797426985353087},
    }};
    constexpr std::array<double, 7U> quadrature_weights{
        0.225000000000000, 0.132394152788506, 0.132394152788506, 0.132394152788506,
        0.125939180544827, 0.125939180544827, 0.125939180544827};
    P2ManufacturedErrors errors;
    for (pde::Index cell = 0U; cell < space.cell_count(); ++cell) {
        const auto nodes = space.nodes_of_cell(cell);
        const std::array<pde::Vec2, 3U> corners{space.node(nodes[0U]), space.node(nodes[1U]),
                                                space.node(nodes[2U])};
        const auto element = pde::fem::triangle_p2_element(corners, material);
        std::array<double, pde::fem::triangle_p2_dof_count> local_solution{};
        for (std::size_t local_node = 0U; local_node < pde::fem::triangle_p2_node_count;
             ++local_node) {
            const pde::Index node = nodes[local_node];
            local_solution[2U * local_node] =
                result.solution[pde::fem::displacement_x_dof(node, node_count)];
            local_solution[2U * local_node + 1U] =
                result.solution[pde::fem::displacement_y_dof(node, node_count)];
        }
        for (std::size_t point_index = 0U; point_index < quadrature_points.size(); ++point_index) {
            const auto& barycentric = quadrature_points[point_index];
            const pde::Vec2 point{
                barycentric[0U] * corners[0U].x + barycentric[1U] * corners[1U].x +
                    barycentric[2U] * corners[2U].x,
                barycentric[0U] * corners[0U].y + barycentric[1U] * corners[1U].y +
                    barycentric[2U] * corners[2U].y};
            const pde::Vec2 numerical_displacement =
                pde::fem::triangle_p2_displacement(local_solution, barycentric);
            const pde::Vec2 exact = exact_displacement(point);
            const auto numerical_strain =
                pde::fem::triangle_p2_strain(element, local_solution, barycentric);
            const double sine_x = std::sin(pi * point.x);
            const double sine_y = std::sin(pi * point.y);
            const double cosine_x = std::cos(pi * point.x);
            const double cosine_y = std::cos(pi * point.y);
            const double exact_strain_x = amplitude_x * pi * cosine_x * sine_y;
            const double exact_strain_y = amplitude_y * pi * sine_x * cosine_y;
            const double exact_shear =
                amplitude_x * pi * sine_x * cosine_y + amplitude_y * pi * cosine_x * sine_y;
            const double weight = element.area * quadrature_weights[point_index];
            errors.displacement_l2 +=
                weight *
                ((numerical_displacement.x - exact.x) * (numerical_displacement.x - exact.x) +
                 (numerical_displacement.y - exact.y) * (numerical_displacement.y - exact.y));
            errors.strain_l2 += weight * ((numerical_strain.normal_x - exact_strain_x) *
                                              (numerical_strain.normal_x - exact_strain_x) +
                                          (numerical_strain.normal_y - exact_strain_y) *
                                              (numerical_strain.normal_y - exact_strain_y) +
                                          (numerical_strain.shear_xy - exact_shear) *
                                              (numerical_strain.shear_xy - exact_shear));
        }
    }
    errors.displacement_l2 = std::sqrt(errors.displacement_l2);
    errors.strain_l2 = std::sqrt(errors.strain_l2);
    return errors;
}

void test_p2_manufactured_convergence() {
    constexpr std::array<pde::Index, 3U> divisions{4U, 8U, 16U};
    std::array<P2ManufacturedErrors, divisions.size()> errors{};
    for (std::size_t level = 0U; level < divisions.size(); ++level) {
        errors[level] = solve_p2_manufactured(divisions[level]);
    }
    const double displacement_order_one =
        std::log(errors[0U].displacement_l2 / errors[1U].displacement_l2) / std::log(2.0);
    const double displacement_order_two =
        std::log(errors[1U].displacement_l2 / errors[2U].displacement_l2) / std::log(2.0);
    const double strain_order_one =
        std::log(errors[0U].strain_l2 / errors[1U].strain_l2) / std::log(2.0);
    const double strain_order_two =
        std::log(errors[1U].strain_l2 / errors[2U].strain_l2) / std::log(2.0);
    require(displacement_order_one > 2.7 && displacement_order_two > 2.7,
            "le déplacement FEM P2 n'atteint pas l'ordre trois attendu");
    require(strain_order_one > 1.8 && strain_order_two > 1.8,
            "la déformation FEM P2 n'atteint pas l'ordre deux attendu");
    std::cout << std::fixed << std::setprecision(3)
              << "Convergence P2 manufacturée : ordre L2(u)=" << displacement_order_one << "/"
              << displacement_order_two << ", ordre L2(epsilon)=" << strain_order_one << "/"
              << strain_order_two << '\n';
}

void test_conjugate_gradient_analytic_system() {
    const auto matrix = analytic_spd_matrix();
    const std::array<double, 2U> right_hand_side{1.0, 2.0};
    const auto result = pde::fem::solve_conjugate_gradient(
        matrix, right_hand_side,
        {.maximum_iterations = 10U, .relative_tolerance = 1.0e-14, .absolute_tolerance = 1.0e-15});
    require(result.converged(), "le CG ne converge pas sur le système SPD analytique");
    require(result.iteration_count <= 2U, "le CG 2x2 dépasse deux itérations");
    require_near(result.target_residual_norm, 1.0e-14 * std::sqrt(5.0), 1.0e-30,
                 "la cible de convergence CG publiée est incorrecte");
    require_near(result.solution[0U], 1.0 / 11.0, 2.0e-15, "première inconnue CG incorrecte");
    require_near(result.solution[1U], 7.0 / 11.0, 2.0e-15, "seconde inconnue CG incorrecte");

    const auto stopped = pde::fem::solve_conjugate_gradient(
        matrix, right_hand_side,
        {.maximum_iterations = 1U, .relative_tolerance = 1.0e-16, .absolute_tolerance = 0.0});
    require(!stopped.converged() &&
                stopped.status == pde::fem::ConjugateGradientStatus::MaximumIterations,
            "le CG masque l'atteinte de la limite d'itérations");
}

void test_nonzero_dirichlet_elimination() {
    auto matrix = analytic_spd_matrix();
    std::array<double, 2U> right_hand_side{0.0, 3.0};
    const std::array<pde::fem::DirichletConstraint, 1U> constraints{{{0U, 2.0}}};
    pde::fem::apply_dirichlet_constraints(matrix, right_hand_side, constraints);
    require_near(matrix.coefficient(0U, 0U), 4.0, 0.0, "l'échelle diagonale de Dirichlet a changé");
    require_near(matrix.coefficient(0U, 1U), 0.0, 0.0, "la ligne imposée n'est pas éliminée");
    require_near(matrix.coefficient(1U, 0U), 0.0, 0.0, "la colonne imposée n'est pas éliminée");
    require_near(right_hand_side[0U], 8.0, 0.0, "second membre imposé incorrect");
    require_near(right_hand_side[1U], 1.0, 0.0, "correction du second membre libre incorrecte");
    const auto result = pde::fem::solve_conjugate_gradient(matrix, right_hand_side);
    require(result.converged(), "le système avec Dirichlet non nul ne converge pas");
    require_near(result.solution[0U], 2.0, 2.0e-15, "valeur de Dirichlet non reproduite");
    require_near(result.solution[1U], 1.0 / 3.0, 2.0e-15,
                 "inconnue libre après Dirichlet incorrecte");
}

void test_invalid_inputs_are_rejected() {
    require_throws(
        [] {
            pde::fem::LinearElasticMaterial material;
            material.young_modulus = 0.0;
            material.validate();
        },
        "un module de Young nul est accepté");
    require_throws(
        [] {
            pde::fem::LinearElasticMaterial material;
            material.poisson_ratio = 0.5;
            material.validate();
        },
        "nu=0.5 est accepté");
    require_throws(
        [] {
            pde::fem::LinearElasticMaterial material;
            material.model = static_cast<pde::fem::PlaneElasticityModel>(255U);
            material.validate();
        },
        "un modèle plan inconnu est accepté");
    require_throws(
        [] {
            const pde::fem::LinearElasticMaterial material{};
            static_cast<void>(pde::fem::triangle_p1_element(
                {pde::Vec2{0.0, 0.0}, pde::Vec2{1.0, 0.0}, pde::Vec2{2.0, 0.0}}, material));
        },
        "un triangle dégénéré est accepté");
    require_throws(
        [] {
            const auto quadrilateral =
                pde::build_mesh_2d({0.0, 1.0, 1.0, 0.0}, {0.0, 0.0, 1.0, 1.0}, {{0U, 1U, 2U, 3U}});
            static_cast<void>(pde::fem::assemble_linear_elasticity_stiffness(
                quadrilateral, pde::fem::LinearElasticMaterial{}));
        },
        "un quadrilatère est accepté silencieusement par le noyau P1");

    pde::fem::CsrMatrix unsorted{2U, {0U, 2U, 4U}, {1U, 0U, 0U, 1U}, {1.0, 2.0, 2.0, 1.0}};
    require_throws([&] { unsorted.validate(); }, "des colonnes CSR non triées sont acceptées");

    pde::fem::CsrMatrix nonsymmetric{2U, {0U, 2U, 3U}, {0U, 1U, 1U}, {2.0, 1.0, 2.0}};
    const std::array<double, 2U> right_hand_side{1.0, 0.0};
    require_throws(
        [&] {
            static_cast<void>(pde::fem::solve_conjugate_gradient(nonsymmetric, right_hand_side));
        },
        "le CG accepte une matrice non symétrique");

    pde::fem::CsrMatrix indefinite{2U, {0U, 2U, 4U}, {0U, 1U, 0U, 1U}, {1.0, 2.0, 2.0, 1.0}};
    const std::array<double, 2U> negative_direction_load{1.0, -1.0};
    require_throws(
        [&] {
            static_cast<void>(
                pde::fem::solve_conjugate_gradient(indefinite, negative_direction_load));
        },
        "le CG accepte une courbure non positive");

    auto matrix = analytic_spd_matrix();
    std::array<double, 2U> load{0.0, 0.0};
    const std::array<pde::fem::DirichletConstraint, 2U> duplicates{{{0U, 0.0}, {0U, 1.0}}};
    require_throws([&] { pde::fem::apply_dirichlet_constraints(matrix, load, duplicates); },
                   "des contraintes de Dirichlet dupliquées sont acceptées");
    require(matrix.values == analytic_spd_matrix().values && load == std::array<double, 2U>{},
            "un rejet de Dirichlet modifie partiellement le système");

    const auto elasticity_mesh = pde::make_unit_square_triangular_mesh(1U, 1U);
    auto elasticity_matrix = pde::fem::assemble_linear_elasticity_stiffness(
        elasticity_mesh, pde::fem::LinearElasticMaterial{});
    const auto elasticity_matrix_before = elasticity_matrix;
    std::vector<double> elasticity_load(elasticity_matrix.dimension, 0.0);
    const auto elasticity_node_count = static_cast<pde::Index>(elasticity_mesh.node_count());
    const std::array<pde::fem::DirichletConstraint, 2U> insufficient_constraints{{
        {pde::fem::displacement_x_dof(0U, elasticity_node_count), 0.0},
        {pde::fem::displacement_y_dof(0U, elasticity_node_count), 0.0},
    }};
    require_throws(
        [&] {
            pde::fem::apply_linear_elasticity_dirichlet_constraints(
                elasticity_mesh, elasticity_matrix, elasticity_load, insufficient_constraints);
        },
        "des contraintes laissant une rotation rigide sont acceptées");
    require(elasticity_matrix.values == elasticity_matrix_before.values,
            "le rejet des modes rigides modifie la matrice");

    require_throws(
        [] {
            static_cast<void>(
                pde::fem::displacement_y_dof(0U, std::numeric_limits<pde::Index>::max()));
        },
        "un indice de ddl 32 bits déborde silencieusement");
}

}  // namespace

int main() {
    try {
        test_constitutive_plane_models();
        test_exact_right_triangle_matrix();
        test_deterministic_sparse_assembly();
        test_affine_patch_with_interior_nodes();
        test_quadratic_triangle_element_and_space();
        test_p2_manufactured_convergence();
        test_conjugate_gradient_analytic_system();
        test_nonzero_dirichlet_elimination();
        test_invalid_inputs_are_rejected();
        std::cout << "Noyau FEM d'élasticité P1/P2 : 9 tests réussis\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Échec FEM : " << error.what() << '\n';
        return 1;
    }
}
