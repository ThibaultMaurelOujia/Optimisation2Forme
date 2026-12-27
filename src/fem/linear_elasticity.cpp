#include "pde/fem/linear_elasticity.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace pde::fem {
namespace {

void validate_finite_point(Vec2 point) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
        throw std::invalid_argument("coordonnée non finie pour un triangle FEM");
    }
}

double squared_distance(Vec2 first, Vec2 second) {
    const double delta_x = first.x - second.x;
    const double delta_y = first.y - second.y;
    return delta_x * delta_x + delta_y * delta_y;
}

std::array<Index, triangle_p1_dof_count> element_dofs(std::span<const Index> nodes,
                                                      Index node_count) {
    if (nodes.size() != 3U) {
        throw std::invalid_argument("l'élasticité P1 accepte uniquement des triangles");
    }
    return {displacement_x_dof(nodes[0], node_count), displacement_y_dof(nodes[0], node_count),
            displacement_x_dof(nodes[1], node_count), displacement_y_dof(nodes[1], node_count),
            displacement_x_dof(nodes[2], node_count), displacement_y_dof(nodes[2], node_count)};
}

std::array<Index, triangle_p2_dof_count> p2_element_dofs(
    std::span<const Index, triangle_p2_node_count> nodes, Index node_count) {
    std::array<Index, triangle_p2_dof_count> dofs{};
    for (std::size_t node = 0U; node < triangle_p2_node_count; ++node) {
        dofs[2U * node] = displacement_x_dof(nodes[node], node_count);
        dofs[2U * node + 1U] = displacement_y_dof(nodes[node], node_count);
    }
    return dofs;
}

Index face_for_edge(const Mesh2d& mesh, Index cell, Index node_a, Index node_b) {
    const Index low = std::min(node_a, node_b);
    const Index high = std::max(node_a, node_b);
    for (const Index face : mesh.faces_of_cell(cell)) {
        if (std::min(mesh.face_node_a[face], mesh.face_node_b[face]) == low &&
            std::max(mesh.face_node_a[face], mesh.face_node_b[face]) == high) {
            return face;
        }
    }
    throw std::logic_error("face absente pour une arête du triangle FEM");
}

std::array<double, triangle_p2_node_count> p2_shape_values(
    const std::array<double, 3U>& barycentric) {
    const double first = barycentric[0U];
    const double second = barycentric[1U];
    const double third = barycentric[2U];
    return {first * (2.0 * first - 1.0), second * (2.0 * second - 1.0), third * (2.0 * third - 1.0),
            4.0 * first * second,        4.0 * second * third,          4.0 * third * first};
}

void validate_barycentric_coordinates(const std::array<double, 3U>& barycentric) {
    const double sum = barycentric[0U] + barycentric[1U] + barycentric[2U];
    for (const double coordinate : barycentric) {
        if (!std::isfinite(coordinate) || coordinate < -1.0e-12 || coordinate > 1.0 + 1.0e-12) {
            throw std::invalid_argument("coordonnée barycentrique P2 invalide");
        }
    }
    if (std::abs(sum - 1.0) > 1.0e-12) {
        throw std::invalid_argument("les coordonnées barycentriques P2 ne somment pas à un");
    }
}

void p2_shape_gradients(const TriangleP2Element& element, const std::array<double, 3U>& barycentric,
                        std::array<double, triangle_p2_node_count>& gradient_x,
                        std::array<double, triangle_p2_node_count>& gradient_y) {
    validate_barycentric_coordinates(barycentric);
    for (std::size_t vertex = 0U; vertex < 3U; ++vertex) {
        const double factor = 4.0 * barycentric[vertex] - 1.0;
        gradient_x[vertex] = factor * element.barycentric_gradient_x[vertex];
        gradient_y[vertex] = factor * element.barycentric_gradient_y[vertex];
    }
    constexpr std::array<std::array<std::size_t, 2U>, 3U> edge_vertices{{
        {0U, 1U},
        {1U, 2U},
        {2U, 0U},
    }};
    for (std::size_t edge = 0U; edge < edge_vertices.size(); ++edge) {
        const std::size_t first = edge_vertices[edge][0U];
        const std::size_t second = edge_vertices[edge][1U];
        gradient_x[3U + edge] = 4.0 * (barycentric[first] * element.barycentric_gradient_x[second] +
                                       barycentric[second] * element.barycentric_gradient_x[first]);
        gradient_y[3U + edge] = 4.0 * (barycentric[first] * element.barycentric_gradient_y[second] +
                                       barycentric[second] * element.barycentric_gradient_y[first]);
    }
}

std::array<double, 3U * triangle_p2_dof_count> p2_strain_displacement(
    const TriangleP2Element& element, const std::array<double, 3U>& barycentric) {
    std::array<double, triangle_p2_node_count> gradient_x{};
    std::array<double, triangle_p2_node_count> gradient_y{};
    p2_shape_gradients(element, barycentric, gradient_x, gradient_y);
    std::array<double, 3U * triangle_p2_dof_count> strain_displacement{};
    for (std::size_t node = 0U; node < triangle_p2_node_count; ++node) {
        const std::size_t displacement_x = 2U * node;
        const std::size_t displacement_y = displacement_x + 1U;
        strain_displacement[displacement_x] = gradient_x[node];
        strain_displacement[triangle_p2_dof_count + displacement_y] = gradient_y[node];
        strain_displacement[2U * triangle_p2_dof_count + displacement_x] = gradient_y[node];
        strain_displacement[2U * triangle_p2_dof_count + displacement_y] = gradient_x[node];
    }
    return strain_displacement;
}

Index find_root(std::vector<Index>& parents, Index node) {
    Index root = node;
    while (parents[root] != root) {
        root = parents[root];
    }
    while (parents[node] != node) {
        const Index next = parents[node];
        parents[node] = root;
        node = next;
    }
    return root;
}

void unite_nodes(std::vector<Index>& parents, Index first, Index second) {
    const Index first_root = find_root(parents, first);
    const Index second_root = find_root(parents, second);
    if (first_root == second_root) {
        return;
    }
    const Index lower = std::min(first_root, second_root);
    const Index upper = std::max(first_root, second_root);
    parents[upper] = lower;
}

std::size_t row_rank_3(std::span<const std::array<double, 3U>> rows) {
    std::array<std::array<double, 3U>, 3U> basis{};
    std::size_t rank = 0U;
    for (auto row : rows) {
        double row_norm = std::hypot(row[0U], std::hypot(row[1U], row[2U]));
        if (!(row_norm > 0.0) || !std::isfinite(row_norm)) {
            continue;
        }
        for (double& value : row) {
            value /= row_norm;
        }
        for (std::size_t basis_index = 0U; basis_index < rank; ++basis_index) {
            const double projection = row[0U] * basis[basis_index][0U] +
                                      row[1U] * basis[basis_index][1U] +
                                      row[2U] * basis[basis_index][2U];
            for (std::size_t component = 0U; component < 3U; ++component) {
                row[component] -= projection * basis[basis_index][component];
            }
        }
        row_norm = std::hypot(row[0U], std::hypot(row[1U], row[2U]));
        if (row_norm <= 1.0e-12) {
            continue;
        }
        for (std::size_t component = 0U; component < 3U; ++component) {
            basis[rank][component] = row[component] / row_norm;
        }
        ++rank;
        if (rank == 3U) {
            break;
        }
    }
    return rank;
}

}  // namespace

void LinearElasticMaterial::validate() const {
    if (!(young_modulus > 0.0) || !std::isfinite(young_modulus) ||
        !(poisson_ratio > -1.0 && poisson_ratio < 0.5) || !std::isfinite(poisson_ratio) ||
        !(thickness > 0.0) || !std::isfinite(thickness)) {
        throw std::invalid_argument("matériau élastique isotrope invalide");
    }
    switch (model) {
        case PlaneElasticityModel::PlaneStress:
        case PlaneElasticityModel::PlaneStrain:
            return;
    }
    throw std::invalid_argument("modèle d'élasticité plane inconnu");
}

std::span<const Index, triangle_p2_node_count> TriangleP2Space::nodes_of_cell(Index cell) const {
    if (cell >= cell_count()) {
        throw std::out_of_range("indice de cellule hors de l'espace P2");
    }
    return std::span<const Index, triangle_p2_node_count>(
        cell_nodes.data() + static_cast<std::size_t>(cell) * triangle_p2_node_count,
        triangle_p2_node_count);
}

Vec2 TriangleP2Space::node(Index node_index) const {
    if (node_index >= node_count()) {
        throw std::out_of_range("indice de nœud hors de l'espace P2");
    }
    return {node_x[node_index], node_y[node_index]};
}

void TriangleP2Space::validate(const Mesh2d& linear_mesh) const {
    linear_mesh.validate();
    if (vertex_node_count != linear_mesh.node_count() || node_x.size() != node_y.size() ||
        node_count() != linear_mesh.node_count() + linear_mesh.face_count() ||
        cell_count() != linear_mesh.cell_count() ||
        face_midpoint_node.size() != linear_mesh.face_count() ||
        node_count() > static_cast<std::size_t>(std::numeric_limits<Index>::max()) / 2U) {
        throw std::invalid_argument("espace triangulaire P2 incompatible avec le maillage");
    }
    for (Index node_index = 0U; node_index < linear_mesh.node_count(); ++node_index) {
        if (node_x[node_index] != linear_mesh.node_x[node_index] ||
            node_y[node_index] != linear_mesh.node_y[node_index]) {
            throw std::invalid_argument("sommet P2 différent du maillage linéaire");
        }
    }
    for (Index face = 0U; face < linear_mesh.face_count(); ++face) {
        const Index midpoint = face_midpoint_node[face];
        const Index expected = static_cast<Index>(linear_mesh.node_count()) + face;
        if (midpoint != expected || midpoint >= node_count()) {
            throw std::invalid_argument("numérotation des milieux d'arête P2 incohérente");
        }
        const double expected_x = 0.5 * (linear_mesh.node_x[linear_mesh.face_node_a[face]] +
                                         linear_mesh.node_x[linear_mesh.face_node_b[face]]);
        const double expected_y = 0.5 * (linear_mesh.node_y[linear_mesh.face_node_a[face]] +
                                         linear_mesh.node_y[linear_mesh.face_node_b[face]]);
        if (node_x[midpoint] != expected_x || node_y[midpoint] != expected_y) {
            throw std::invalid_argument("milieu d'arête P2 non conforme à l'interface droite");
        }
    }
    for (Index cell = 0U; cell < linear_mesh.cell_count(); ++cell) {
        const auto linear_nodes = linear_mesh.nodes_of_cell(cell);
        if (linear_nodes.size() != 3U) {
            throw std::invalid_argument("l'espace P2 accepte uniquement des triangles");
        }
        const auto quadratic_nodes = nodes_of_cell(cell);
        for (std::size_t vertex = 0U; vertex < 3U; ++vertex) {
            if (quadratic_nodes[vertex] != linear_nodes[vertex]) {
                throw std::invalid_argument("sommet local P2 incohérent");
            }
        }
        constexpr std::array<std::array<std::size_t, 2U>, 3U> edge_vertices{{
            {0U, 1U},
            {1U, 2U},
            {2U, 0U},
        }};
        for (std::size_t edge = 0U; edge < edge_vertices.size(); ++edge) {
            const Index face =
                face_for_edge(linear_mesh, cell, linear_nodes[edge_vertices[edge][0U]],
                              linear_nodes[edge_vertices[edge][1U]]);
            if (quadratic_nodes[3U + edge] != face_midpoint_node[face]) {
                throw std::invalid_argument("milieu local P2 incohérent");
            }
        }
    }
    for (std::size_t node_index = 0U; node_index < node_count(); ++node_index) {
        if (!std::isfinite(node_x[node_index]) || !std::isfinite(node_y[node_index])) {
            throw std::invalid_argument("coordonnée non finie dans l'espace P2");
        }
    }
}

TriangleP2Space make_triangle_p2_space(const Mesh2d& linear_mesh) {
    linear_mesh.validate();
    if (linear_mesh.node_count() + linear_mesh.face_count() >
        static_cast<std::size_t>(std::numeric_limits<Index>::max()) / 2U) {
        throw std::overflow_error("espace P2 trop grand pour les indices de ddl 32 bits");
    }
    TriangleP2Space space;
    space.vertex_node_count = linear_mesh.node_count();
    space.node_x = linear_mesh.node_x;
    space.node_y = linear_mesh.node_y;
    space.node_x.reserve(linear_mesh.node_count() + linear_mesh.face_count());
    space.node_y.reserve(linear_mesh.node_count() + linear_mesh.face_count());
    space.face_midpoint_node.resize(linear_mesh.face_count());
    for (Index face = 0U; face < linear_mesh.face_count(); ++face) {
        const Index midpoint = static_cast<Index>(linear_mesh.node_count()) + face;
        space.face_midpoint_node[face] = midpoint;
        space.node_x.push_back(0.5 * (linear_mesh.node_x[linear_mesh.face_node_a[face]] +
                                      linear_mesh.node_x[linear_mesh.face_node_b[face]]));
        space.node_y.push_back(0.5 * (linear_mesh.node_y[linear_mesh.face_node_a[face]] +
                                      linear_mesh.node_y[linear_mesh.face_node_b[face]]));
    }
    space.cell_nodes.reserve(linear_mesh.cell_count() * triangle_p2_node_count);
    for (Index cell = 0U; cell < linear_mesh.cell_count(); ++cell) {
        const auto nodes = linear_mesh.nodes_of_cell(cell);
        if (nodes.size() != 3U) {
            throw std::invalid_argument("l'élasticité P2 accepte uniquement des triangles");
        }
        space.cell_nodes.insert(space.cell_nodes.end(), nodes.begin(), nodes.end());
        space.cell_nodes.push_back(
            space.face_midpoint_node[face_for_edge(linear_mesh, cell, nodes[0U], nodes[1U])]);
        space.cell_nodes.push_back(
            space.face_midpoint_node[face_for_edge(linear_mesh, cell, nodes[1U], nodes[2U])]);
        space.cell_nodes.push_back(
            space.face_midpoint_node[face_for_edge(linear_mesh, cell, nodes[2U], nodes[0U])]);
    }
    space.validate(linear_mesh);
    return space;
}

Index displacement_x_dof(Index node, Index node_count) {
    if (node_count == 0U || node_count > std::numeric_limits<Index>::max() / 2U) {
        throw std::overflow_error("nombre de nœuds trop grand pour les ddl de déplacement");
    }
    if (node >= node_count) {
        throw std::out_of_range("indice de nœud hors des ddl de déplacement");
    }
    return node;
}

Index displacement_y_dof(Index node, Index node_count) {
    static_cast<void>(displacement_x_dof(node, node_count));
    if (node > std::numeric_limits<Index>::max() - node_count) {
        throw std::overflow_error("indice de nœud trop grand pour les ddl de déplacement");
    }
    return node_count + node;
}

ConstitutiveMatrix2d constitutive_matrix(const LinearElasticMaterial& material) {
    material.validate();
    ConstitutiveMatrix2d matrix{};
    switch (material.model) {
        case PlaneElasticityModel::PlaneStress: {
            const double factor =
                material.young_modulus / (1.0 - material.poisson_ratio * material.poisson_ratio);
            matrix = {factor,
                      factor * material.poisson_ratio,
                      0.0,
                      factor * material.poisson_ratio,
                      factor,
                      0.0,
                      0.0,
                      0.0,
                      0.5 * factor * (1.0 - material.poisson_ratio)};
            break;
        }
        case PlaneElasticityModel::PlaneStrain: {
            const double factor = material.young_modulus / ((1.0 + material.poisson_ratio) *
                                                            (1.0 - 2.0 * material.poisson_ratio));
            matrix = {factor * (1.0 - material.poisson_ratio),
                      factor * material.poisson_ratio,
                      0.0,
                      factor * material.poisson_ratio,
                      factor * (1.0 - material.poisson_ratio),
                      0.0,
                      0.0,
                      0.0,
                      0.5 * factor * (1.0 - 2.0 * material.poisson_ratio)};
            break;
        }
    }
    for (const double value : matrix) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("matrice constitutive non finie");
        }
    }
    return matrix;
}

TriangleP1Element triangle_p1_element(const std::array<Vec2, 3U>& nodes,
                                      const LinearElasticMaterial& material) {
    material.validate();
    for (const Vec2 node : nodes) {
        validate_finite_point(node);
    }
    const double twice_signed_area = (nodes[1].x - nodes[0].x) * (nodes[2].y - nodes[0].y) -
                                     (nodes[2].x - nodes[0].x) * (nodes[1].y - nodes[0].y);
    const double maximum_edge_squared =
        std::max({squared_distance(nodes[0], nodes[1]), squared_distance(nodes[1], nodes[2]),
                  squared_distance(nodes[2], nodes[0])});
    const double degeneracy_tolerance =
        64.0 * std::numeric_limits<double>::epsilon() * maximum_edge_squared;
    if (!(maximum_edge_squared > 0.0) || !std::isfinite(maximum_edge_squared) ||
        !std::isfinite(twice_signed_area) || std::abs(twice_signed_area) <= degeneracy_tolerance) {
        throw std::invalid_argument("triangle P1 numériquement dégénéré");
    }

    TriangleP1Element element;
    element.area = 0.5 * std::abs(twice_signed_area);
    const double inverse_twice_signed_area = 1.0 / twice_signed_area;
    element.shape_gradient_x = {
        (nodes[1].y - nodes[2].y) * inverse_twice_signed_area,
        (nodes[2].y - nodes[0].y) * inverse_twice_signed_area,
        (nodes[0].y - nodes[1].y) * inverse_twice_signed_area,
    };
    element.shape_gradient_y = {
        (nodes[2].x - nodes[1].x) * inverse_twice_signed_area,
        (nodes[0].x - nodes[2].x) * inverse_twice_signed_area,
        (nodes[1].x - nodes[0].x) * inverse_twice_signed_area,
    };

    std::array<double, 18U> strain_displacement{};
    for (std::size_t node = 0U; node < 3U; ++node) {
        const std::size_t displacement_x = 2U * node;
        const std::size_t displacement_y = displacement_x + 1U;
        strain_displacement[displacement_x] = element.shape_gradient_x[node];
        strain_displacement[6U + displacement_y] = element.shape_gradient_y[node];
        strain_displacement[12U + displacement_x] = element.shape_gradient_y[node];
        strain_displacement[12U + displacement_y] = element.shape_gradient_x[node];
    }

    const ConstitutiveMatrix2d constitutive = constitutive_matrix(material);
    std::array<double, 18U> constitutive_times_strain{};
    for (std::size_t row = 0U; row < 3U; ++row) {
        for (std::size_t column = 0U; column < triangle_p1_dof_count; ++column) {
            for (std::size_t inner = 0U; inner < 3U; ++inner) {
                constitutive_times_strain[row * triangle_p1_dof_count + column] +=
                    constitutive[row * 3U + inner] *
                    strain_displacement[inner * triangle_p1_dof_count + column];
            }
        }
    }

    const double integration_factor = material.thickness * element.area;
    for (std::size_t row = 0U; row < triangle_p1_dof_count; ++row) {
        for (std::size_t column = row; column < triangle_p1_dof_count; ++column) {
            double value = 0.0;
            for (std::size_t inner = 0U; inner < 3U; ++inner) {
                value += strain_displacement[inner * triangle_p1_dof_count + row] *
                         constitutive_times_strain[inner * triangle_p1_dof_count + column];
            }
            value *= integration_factor;
            if (!std::isfinite(value)) {
                throw std::runtime_error("matrice élémentaire P1 non finie");
            }
            element.stiffness[row * triangle_p1_dof_count + column] = value;
            element.stiffness[column * triangle_p1_dof_count + row] = value;
        }
    }
    return element;
}

EngineeringStrain2d triangle_p1_strain(
    const TriangleP1Element& element,
    const std::array<double, triangle_p1_dof_count>& nodal_displacement) {
    if (!(element.area > 0.0) || !std::isfinite(element.area)) {
        throw std::invalid_argument("élément P1 invalide pour calculer la déformation");
    }
    EngineeringStrain2d strain;
    for (std::size_t node = 0U; node < 3U; ++node) {
        const double displacement_x = nodal_displacement[2U * node];
        const double displacement_y = nodal_displacement[2U * node + 1U];
        if (!std::isfinite(displacement_x) || !std::isfinite(displacement_y) ||
            !std::isfinite(element.shape_gradient_x[node]) ||
            !std::isfinite(element.shape_gradient_y[node])) {
            throw std::invalid_argument("donnée non finie pour la déformation P1");
        }
        strain.normal_x += element.shape_gradient_x[node] * displacement_x;
        strain.normal_y += element.shape_gradient_y[node] * displacement_y;
        strain.shear_xy += element.shape_gradient_y[node] * displacement_x +
                           element.shape_gradient_x[node] * displacement_y;
    }
    if (!std::isfinite(strain.normal_x) || !std::isfinite(strain.normal_y) ||
        !std::isfinite(strain.shear_xy)) {
        throw std::runtime_error("déformation P1 non finie");
    }
    return strain;
}

TriangleP2Element triangle_p2_element(const std::array<Vec2, 3U>& corner_nodes,
                                      const LinearElasticMaterial& material) {
    material.validate();
    for (const Vec2 node : corner_nodes) {
        validate_finite_point(node);
    }
    const double twice_signed_area =
        (corner_nodes[1U].x - corner_nodes[0U].x) * (corner_nodes[2U].y - corner_nodes[0U].y) -
        (corner_nodes[2U].x - corner_nodes[0U].x) * (corner_nodes[1U].y - corner_nodes[0U].y);
    const double maximum_edge_squared =
        std::max({squared_distance(corner_nodes[0U], corner_nodes[1U]),
                  squared_distance(corner_nodes[1U], corner_nodes[2U]),
                  squared_distance(corner_nodes[2U], corner_nodes[0U])});
    const double degeneracy_tolerance =
        64.0 * std::numeric_limits<double>::epsilon() * maximum_edge_squared;
    if (!(maximum_edge_squared > 0.0) || !std::isfinite(maximum_edge_squared) ||
        !std::isfinite(twice_signed_area) || std::abs(twice_signed_area) <= degeneracy_tolerance) {
        throw std::invalid_argument("triangle P2 numériquement dégénéré");
    }

    TriangleP2Element element;
    element.area = 0.5 * std::abs(twice_signed_area);
    const double inverse_twice_signed_area = 1.0 / twice_signed_area;
    element.barycentric_gradient_x = {
        (corner_nodes[1U].y - corner_nodes[2U].y) * inverse_twice_signed_area,
        (corner_nodes[2U].y - corner_nodes[0U].y) * inverse_twice_signed_area,
        (corner_nodes[0U].y - corner_nodes[1U].y) * inverse_twice_signed_area,
    };
    element.barycentric_gradient_y = {
        (corner_nodes[2U].x - corner_nodes[1U].x) * inverse_twice_signed_area,
        (corner_nodes[0U].x - corner_nodes[2U].x) * inverse_twice_signed_area,
        (corner_nodes[1U].x - corner_nodes[0U].x) * inverse_twice_signed_area,
    };

    constexpr std::array<std::array<double, 3U>, 3U> quadrature_points{{
        {2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0},
        {1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0},
        {1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0},
    }};
    const ConstitutiveMatrix2d constitutive = constitutive_matrix(material);
    const double quadrature_factor = material.thickness * element.area / 3.0;
    for (const auto& point : quadrature_points) {
        const auto strain_displacement = p2_strain_displacement(element, point);
        std::array<double, 3U * triangle_p2_dof_count> constitutive_times_strain{};
        for (std::size_t row = 0U; row < 3U; ++row) {
            for (std::size_t column = 0U; column < triangle_p2_dof_count; ++column) {
                for (std::size_t inner = 0U; inner < 3U; ++inner) {
                    constitutive_times_strain[row * triangle_p2_dof_count + column] +=
                        constitutive[row * 3U + inner] *
                        strain_displacement[inner * triangle_p2_dof_count + column];
                }
            }
        }
        for (std::size_t row = 0U; row < triangle_p2_dof_count; ++row) {
            for (std::size_t column = row; column < triangle_p2_dof_count; ++column) {
                double value = 0.0;
                for (std::size_t inner = 0U; inner < 3U; ++inner) {
                    value += strain_displacement[inner * triangle_p2_dof_count + row] *
                             constitutive_times_strain[inner * triangle_p2_dof_count + column];
                }
                element.stiffness[row * triangle_p2_dof_count + column] +=
                    quadrature_factor * value;
                if (row != column) {
                    element.stiffness[column * triangle_p2_dof_count + row] +=
                        quadrature_factor * value;
                }
            }
        }
    }
    for (const double value : element.stiffness) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("matrice élémentaire P2 non finie");
        }
    }
    return element;
}

EngineeringStrain2d triangle_p2_strain(
    const TriangleP2Element& element,
    const std::array<double, triangle_p2_dof_count>& nodal_displacement,
    const std::array<double, 3U>& barycentric_coordinates) {
    if (!(element.area > 0.0) || !std::isfinite(element.area)) {
        throw std::invalid_argument("élément P2 invalide pour calculer la déformation");
    }
    const auto strain_displacement = p2_strain_displacement(element, barycentric_coordinates);
    EngineeringStrain2d strain;
    std::array<double, 3U> components{};
    for (std::size_t row = 0U; row < 3U; ++row) {
        for (std::size_t column = 0U; column < triangle_p2_dof_count; ++column) {
            if (!std::isfinite(nodal_displacement[column])) {
                throw std::invalid_argument("déplacement nodal P2 non fini");
            }
            components[row] += strain_displacement[row * triangle_p2_dof_count + column] *
                               nodal_displacement[column];
        }
    }
    strain = {components[0U], components[1U], components[2U]};
    if (!std::isfinite(strain.normal_x) || !std::isfinite(strain.normal_y) ||
        !std::isfinite(strain.shear_xy)) {
        throw std::runtime_error("déformation P2 non finie");
    }
    return strain;
}

Vec2 triangle_p2_displacement(const std::array<double, triangle_p2_dof_count>& nodal_displacement,
                              const std::array<double, 3U>& barycentric_coordinates) {
    validate_barycentric_coordinates(barycentric_coordinates);
    const auto shape = p2_shape_values(barycentric_coordinates);
    Vec2 displacement{};
    for (std::size_t node = 0U; node < triangle_p2_node_count; ++node) {
        const double displacement_x = nodal_displacement[2U * node];
        const double displacement_y = nodal_displacement[2U * node + 1U];
        if (!std::isfinite(displacement_x) || !std::isfinite(displacement_y)) {
            throw std::invalid_argument("déplacement nodal P2 non fini");
        }
        displacement.x += shape[node] * displacement_x;
        displacement.y += shape[node] * displacement_y;
    }
    if (!std::isfinite(displacement.x) || !std::isfinite(displacement.y)) {
        throw std::runtime_error("déplacement interpolé P2 non fini");
    }
    return displacement;
}

Stress2d elastic_stress(const LinearElasticMaterial& material, const EngineeringStrain2d& strain) {
    if (!std::isfinite(strain.normal_x) || !std::isfinite(strain.normal_y) ||
        !std::isfinite(strain.shear_xy)) {
        throw std::invalid_argument("déformation non finie pour la loi élastique");
    }
    const ConstitutiveMatrix2d matrix = constitutive_matrix(material);
    const Stress2d stress{
        matrix[0U] * strain.normal_x + matrix[1U] * strain.normal_y + matrix[2U] * strain.shear_xy,
        matrix[3U] * strain.normal_x + matrix[4U] * strain.normal_y + matrix[5U] * strain.shear_xy,
        matrix[6U] * strain.normal_x + matrix[7U] * strain.normal_y + matrix[8U] * strain.shear_xy,
    };
    if (!std::isfinite(stress.normal_x) || !std::isfinite(stress.normal_y) ||
        !std::isfinite(stress.shear_xy)) {
        throw std::runtime_error("contrainte élastique non finie");
    }
    return stress;
}

CsrMatrix assemble_linear_elasticity_stiffness(const Mesh2d& mesh,
                                               const LinearElasticMaterial& material) {
    mesh.validate();
    material.validate();
    const std::size_t maximum_node_count =
        static_cast<std::size_t>(std::numeric_limits<Index>::max()) / 2U;
    if (mesh.node_count() == 0U || mesh.node_count() > maximum_node_count) {
        throw std::invalid_argument("nombre de nœuds incompatible avec les ddl FEM 32 bits");
    }
    const Index dimension = static_cast<Index>(displacement_dof_count_per_node * mesh.node_count());
    const Index node_count = static_cast<Index>(mesh.node_count());
    std::vector<std::vector<Index>> row_columns(dimension);
    for (Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        const auto dofs = element_dofs(mesh.nodes_of_cell(cell), node_count);
        for (const Index row : dofs) {
            auto& columns = row_columns[row];
            columns.insert(columns.end(), dofs.begin(), dofs.end());
        }
    }

    CsrMatrix matrix;
    matrix.dimension = dimension;
    matrix.row_offsets.reserve(static_cast<std::size_t>(dimension) + 1U);
    matrix.row_offsets.push_back(0U);
    for (auto& columns : row_columns) {
        std::sort(columns.begin(), columns.end());
        columns.erase(std::unique(columns.begin(), columns.end()), columns.end());
        if (columns.empty()) {
            throw std::invalid_argument("nœud isolé dans le maillage FEM");
        }
        if (matrix.column_indices.size() + columns.size() > std::numeric_limits<Index>::max()) {
            throw std::overflow_error("nombre de coefficients CSR supérieur aux indices 32 bits");
        }
        matrix.column_indices.insert(matrix.column_indices.end(), columns.begin(), columns.end());
        matrix.row_offsets.push_back(static_cast<Index>(matrix.column_indices.size()));
    }
    matrix.values.assign(matrix.column_indices.size(), 0.0);

    for (Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        const std::array<Vec2, 3U> coordinates{
            Vec2{mesh.node_x[nodes[0]], mesh.node_y[nodes[0]]},
            Vec2{mesh.node_x[nodes[1]], mesh.node_y[nodes[1]]},
            Vec2{mesh.node_x[nodes[2]], mesh.node_y[nodes[2]]},
        };
        const TriangleP1Element element = triangle_p1_element(coordinates, material);
        const auto dofs = element_dofs(nodes, node_count);
        for (std::size_t local_row = 0U; local_row < triangle_p1_dof_count; ++local_row) {
            const Index row = dofs[local_row];
            const auto begin = matrix.column_indices.begin() + matrix.row_offsets[row];
            const auto end = matrix.column_indices.begin() + matrix.row_offsets[row + 1U];
            for (std::size_t local_column = 0U; local_column < triangle_p1_dof_count;
                 ++local_column) {
                const Index column = dofs[local_column];
                const auto iterator = std::lower_bound(begin, end, column);
                if (iterator == end || *iterator != column) {
                    throw std::logic_error("motif CSR incomplet pendant l'assemblage FEM");
                }
                const std::size_t entry =
                    static_cast<std::size_t>(iterator - matrix.column_indices.begin());
                matrix.values[entry] +=
                    element.stiffness[local_row * triangle_p1_dof_count + local_column];
            }
        }
    }
    matrix.validate();
    return matrix;
}

CsrMatrix assemble_linear_elasticity_stiffness(const TriangleP2Space& space,
                                               const Mesh2d& linear_mesh,
                                               const LinearElasticMaterial& material) {
    space.validate(linear_mesh);
    material.validate();
    const Index node_count = static_cast<Index>(space.node_count());
    const Index dimension = static_cast<Index>(displacement_dof_count_per_node * node_count);
    std::vector<std::vector<Index>> row_columns(dimension);
    for (Index cell = 0U; cell < space.cell_count(); ++cell) {
        const auto dofs = p2_element_dofs(space.nodes_of_cell(cell), node_count);
        for (const Index row : dofs) {
            auto& columns = row_columns[row];
            columns.insert(columns.end(), dofs.begin(), dofs.end());
        }
    }

    CsrMatrix matrix;
    matrix.dimension = dimension;
    matrix.row_offsets.reserve(static_cast<std::size_t>(dimension) + 1U);
    matrix.row_offsets.push_back(0U);
    for (auto& columns : row_columns) {
        std::sort(columns.begin(), columns.end());
        columns.erase(std::unique(columns.begin(), columns.end()), columns.end());
        if (columns.empty()) {
            throw std::invalid_argument("nœud isolé dans l'espace FEM P2");
        }
        if (matrix.column_indices.size() + columns.size() > std::numeric_limits<Index>::max()) {
            throw std::overflow_error("nombre de coefficients P2 supérieur aux indices 32 bits");
        }
        matrix.column_indices.insert(matrix.column_indices.end(), columns.begin(), columns.end());
        matrix.row_offsets.push_back(static_cast<Index>(matrix.column_indices.size()));
    }
    matrix.values.assign(matrix.column_indices.size(), 0.0);

    for (Index cell = 0U; cell < space.cell_count(); ++cell) {
        const auto nodes = space.nodes_of_cell(cell);
        const std::array<Vec2, 3U> corners{space.node(nodes[0U]), space.node(nodes[1U]),
                                           space.node(nodes[2U])};
        const TriangleP2Element element = triangle_p2_element(corners, material);
        const auto dofs = p2_element_dofs(nodes, node_count);
        for (std::size_t local_row = 0U; local_row < triangle_p2_dof_count; ++local_row) {
            const Index row = dofs[local_row];
            const auto begin = matrix.column_indices.begin() + matrix.row_offsets[row];
            const auto end = matrix.column_indices.begin() + matrix.row_offsets[row + 1U];
            for (std::size_t local_column = 0U; local_column < triangle_p2_dof_count;
                 ++local_column) {
                const Index column = dofs[local_column];
                const auto iterator = std::lower_bound(begin, end, column);
                if (iterator == end || *iterator != column) {
                    throw std::logic_error("motif CSR P2 incomplet pendant l'assemblage");
                }
                const std::size_t entry =
                    static_cast<std::size_t>(iterator - matrix.column_indices.begin());
                matrix.values[entry] +=
                    element.stiffness[local_row * triangle_p2_dof_count + local_column];
            }
        }
    }
    matrix.validate();
    return matrix;
}

std::vector<double> assemble_linear_elasticity_body_force(const TriangleP2Space& space,
                                                          const Mesh2d& linear_mesh,
                                                          const LinearElasticMaterial& material,
                                                          const BodyForce2d& body_force) {
    space.validate(linear_mesh);
    material.validate();
    if (!body_force) {
        throw std::invalid_argument("force volumique FEM vide");
    }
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

    const Index node_count = static_cast<Index>(space.node_count());
    std::vector<double> right_hand_side(2U * space.node_count(), 0.0);
    for (Index cell = 0U; cell < space.cell_count(); ++cell) {
        const auto nodes = space.nodes_of_cell(cell);
        const std::array<Vec2, 3U> corners{space.node(nodes[0U]), space.node(nodes[1U]),
                                           space.node(nodes[2U])};
        const TriangleP2Element element = triangle_p2_element(corners, material);
        for (std::size_t point_index = 0U; point_index < quadrature_points.size(); ++point_index) {
            const auto& barycentric = quadrature_points[point_index];
            const Vec2 point{barycentric[0U] * corners[0U].x + barycentric[1U] * corners[1U].x +
                                 barycentric[2U] * corners[2U].x,
                             barycentric[0U] * corners[0U].y + barycentric[1U] * corners[1U].y +
                                 barycentric[2U] * corners[2U].y};
            const Vec2 force = body_force(point);
            if (!std::isfinite(force.x) || !std::isfinite(force.y)) {
                throw std::invalid_argument("force volumique FEM non finie");
            }
            const auto shape = p2_shape_values(barycentric);
            const double factor =
                material.thickness * element.area * quadrature_weights[point_index];
            for (std::size_t local_node = 0U; local_node < triangle_p2_node_count; ++local_node) {
                const Index node = nodes[local_node];
                right_hand_side[displacement_x_dof(node, node_count)] +=
                    factor * shape[local_node] * force.x;
                right_hand_side[displacement_y_dof(node, node_count)] +=
                    factor * shape[local_node] * force.y;
            }
        }
    }
    for (const double value : right_hand_side) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("second membre volumique P2 non fini");
        }
    }
    return right_hand_side;
}

void apply_linear_elasticity_dirichlet_constraints(
    const Mesh2d& mesh, CsrMatrix& matrix, std::span<double> right_hand_side,
    std::span<const DirichletConstraint> constraints) {
    mesh.validate();
    if (mesh.node_count() == 0U ||
        mesh.node_count() > static_cast<std::size_t>(std::numeric_limits<Index>::max()) / 2U) {
        throw std::invalid_argument("maillage incompatible avec les ddl FEM 32 bits");
    }
    const Index node_count = static_cast<Index>(mesh.node_count());
    if (matrix.dimension != 2U * node_count) {
        throw std::invalid_argument("matrice incompatible avec le maillage FEM");
    }

    std::vector<Index> parents(mesh.node_count());
    std::iota(parents.begin(), parents.end(), 0U);
    for (Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        if (nodes.size() != 3U) {
            throw std::invalid_argument("l'élasticité P1 accepte uniquement des triangles");
        }
        unite_nodes(parents, nodes[0U], nodes[1U]);
        unite_nodes(parents, nodes[1U], nodes[2U]);
    }
    for (Index node = 0U; node < node_count; ++node) {
        parents[node] = find_root(parents, node);
    }

    struct ComponentGeometry {
        bool active{false};
        double minimum_x{std::numeric_limits<double>::infinity()};
        double maximum_x{-std::numeric_limits<double>::infinity()};
        double minimum_y{std::numeric_limits<double>::infinity()};
        double maximum_y{-std::numeric_limits<double>::infinity()};
        double sum_x{0.0};
        double sum_y{0.0};
        std::size_t node_count{0U};
        std::vector<std::array<double, 3U>> constraint_rows;
    };
    std::vector<ComponentGeometry> components(mesh.node_count());
    for (Index node = 0U; node < node_count; ++node) {
        auto& component = components[parents[node]];
        component.active = true;
        component.minimum_x = std::min(component.minimum_x, mesh.node_x[node]);
        component.maximum_x = std::max(component.maximum_x, mesh.node_x[node]);
        component.minimum_y = std::min(component.minimum_y, mesh.node_y[node]);
        component.maximum_y = std::max(component.maximum_y, mesh.node_y[node]);
        component.sum_x += mesh.node_x[node];
        component.sum_y += mesh.node_y[node];
        ++component.node_count;
    }

    std::vector<bool> constrained(matrix.dimension, false);
    for (const auto& constraint : constraints) {
        if (constraint.degree_of_freedom >= matrix.dimension) {
            throw std::out_of_range("ddl de Dirichlet hors du maillage FEM");
        }
        if (!std::isfinite(constraint.value)) {
            throw std::invalid_argument("valeur de Dirichlet non finie");
        }
        if (constrained[constraint.degree_of_freedom]) {
            throw std::invalid_argument("ddl de Dirichlet dupliqué");
        }
        constrained[constraint.degree_of_freedom] = true;
    }
    for (const auto& constraint : constraints) {
        const bool displacement_x = constraint.degree_of_freedom < node_count;
        const Index node = displacement_x ? constraint.degree_of_freedom
                                          : constraint.degree_of_freedom - node_count;
        auto& component = components[parents[node]];
        const double center_x = component.sum_x / static_cast<double>(component.node_count);
        const double center_y = component.sum_y / static_cast<double>(component.node_count);
        const double length_scale = std::max(component.maximum_x - component.minimum_x,
                                             component.maximum_y - component.minimum_y);
        if (!(length_scale > 0.0) || !std::isfinite(length_scale)) {
            throw std::invalid_argument("composante FEM géométriquement dégénérée");
        }
        if (displacement_x) {
            component.constraint_rows.push_back(
                {1.0, 0.0, -(mesh.node_y[node] - center_y) / length_scale});
        } else {
            component.constraint_rows.push_back(
                {0.0, 1.0, (mesh.node_x[node] - center_x) / length_scale});
        }
    }
    for (const auto& component : components) {
        if (component.active && row_rank_3(component.constraint_rows) < 3U) {
            throw std::invalid_argument(
                "contraintes de Dirichlet insuffisantes : mouvement rigide FEM restant");
        }
    }
    apply_dirichlet_constraints(matrix, right_hand_side, constraints);
}

void apply_linear_elasticity_dirichlet_constraints(
    const Mesh2d& linear_mesh, const TriangleP2Space& space, CsrMatrix& matrix,
    std::span<double> right_hand_side, std::span<const DirichletConstraint> constraints) {
    space.validate(linear_mesh);
    const Index vertex_node_count = static_cast<Index>(linear_mesh.node_count());
    const Index node_count = static_cast<Index>(space.node_count());
    if (matrix.dimension != 2U * node_count) {
        throw std::invalid_argument("matrice incompatible avec l'espace FEM P2");
    }

    std::vector<Index> parents(linear_mesh.node_count());
    std::iota(parents.begin(), parents.end(), 0U);
    for (Index cell = 0U; cell < linear_mesh.cell_count(); ++cell) {
        const auto nodes = linear_mesh.nodes_of_cell(cell);
        if (nodes.size() != 3U) {
            throw std::invalid_argument("l'élasticité P2 accepte uniquement des triangles");
        }
        unite_nodes(parents, nodes[0U], nodes[1U]);
        unite_nodes(parents, nodes[1U], nodes[2U]);
    }
    for (Index node = 0U; node < vertex_node_count; ++node) {
        parents[node] = find_root(parents, node);
    }

    struct ComponentGeometry {
        bool active{false};
        double minimum_x{std::numeric_limits<double>::infinity()};
        double maximum_x{-std::numeric_limits<double>::infinity()};
        double minimum_y{std::numeric_limits<double>::infinity()};
        double maximum_y{-std::numeric_limits<double>::infinity()};
        double sum_x{0.0};
        double sum_y{0.0};
        std::size_t node_count{0U};
        std::vector<std::array<double, 3U>> constraint_rows;
    };
    std::vector<ComponentGeometry> components(linear_mesh.node_count());
    for (Index node = 0U; node < vertex_node_count; ++node) {
        auto& component = components[parents[node]];
        component.active = true;
        component.minimum_x = std::min(component.minimum_x, linear_mesh.node_x[node]);
        component.maximum_x = std::max(component.maximum_x, linear_mesh.node_x[node]);
        component.minimum_y = std::min(component.minimum_y, linear_mesh.node_y[node]);
        component.maximum_y = std::max(component.maximum_y, linear_mesh.node_y[node]);
        component.sum_x += linear_mesh.node_x[node];
        component.sum_y += linear_mesh.node_y[node];
        ++component.node_count;
    }

    std::vector<bool> constrained(matrix.dimension, false);
    for (const auto& constraint : constraints) {
        if (constraint.degree_of_freedom >= matrix.dimension) {
            throw std::out_of_range("ddl de Dirichlet P2 hors du maillage FEM");
        }
        if (!std::isfinite(constraint.value)) {
            throw std::invalid_argument("valeur de Dirichlet P2 non finie");
        }
        if (constrained[constraint.degree_of_freedom]) {
            throw std::invalid_argument("ddl de Dirichlet P2 dupliqué");
        }
        constrained[constraint.degree_of_freedom] = true;
    }
    for (const auto& constraint : constraints) {
        const bool displacement_x = constraint.degree_of_freedom < node_count;
        const Index node = displacement_x ? constraint.degree_of_freedom
                                          : constraint.degree_of_freedom - node_count;
        Index root = invalid_index;
        if (node < vertex_node_count) {
            root = parents[node];
        } else {
            const Index face = node - vertex_node_count;
            if (face >= linear_mesh.face_count() || space.face_midpoint_node[face] != node) {
                throw std::invalid_argument("nœud de milieu P2 incompatible avec une face");
            }
            root = parents[linear_mesh.face_node_a[face]];
        }
        auto& component = components[root];
        const double center_x = component.sum_x / static_cast<double>(component.node_count);
        const double center_y = component.sum_y / static_cast<double>(component.node_count);
        const double length_scale = std::max(component.maximum_x - component.minimum_x,
                                             component.maximum_y - component.minimum_y);
        if (!(length_scale > 0.0) || !std::isfinite(length_scale)) {
            throw std::invalid_argument("composante FEM P2 géométriquement dégénérée");
        }
        const Vec2 coordinate = space.node(node);
        if (displacement_x) {
            component.constraint_rows.push_back(
                {1.0, 0.0, -(coordinate.y - center_y) / length_scale});
        } else {
            component.constraint_rows.push_back(
                {0.0, 1.0, (coordinate.x - center_x) / length_scale});
        }
    }
    for (const auto& component : components) {
        if (component.active && row_rank_3(component.constraint_rows) < 3U) {
            throw std::invalid_argument(
                "contraintes de Dirichlet P2 insuffisantes : mouvement rigide restant");
        }
    }
    apply_dirichlet_constraints(matrix, right_hand_side, constraints);
}

}  // namespace pde::fem
