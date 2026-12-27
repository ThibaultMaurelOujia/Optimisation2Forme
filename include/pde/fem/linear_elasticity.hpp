#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "pde/core/types.hpp"
#include "pde/fem/csr_matrix.hpp"
#include "pde/mesh/mesh.hpp"

namespace pde::fem {

inline constexpr std::size_t displacement_dof_count_per_node = 2U;
inline constexpr std::size_t triangle_p1_dof_count = 6U;
inline constexpr std::size_t triangle_p2_node_count = 6U;
inline constexpr std::size_t triangle_p2_dof_count = 12U;

enum class PlaneElasticityModel : std::uint8_t {
    PlaneStress,
    PlaneStrain,
};

struct LinearElasticMaterial {
    double young_modulus{1.0};
    double poisson_ratio{0.3};
    double thickness{1.0};
    PlaneElasticityModel model{PlaneElasticityModel::PlaneStress};

    void validate() const;
};

struct EngineeringStrain2d {
    double normal_x{0.0};
    double normal_y{0.0};
    double shear_xy{0.0};
};

struct Stress2d {
    double normal_x{0.0};
    double normal_y{0.0};
    double shear_xy{0.0};
};

// Matrices de Voigt en convention [epsilon_xx, epsilon_yy, gamma_xy].
using ConstitutiveMatrix2d = std::array<double, 9U>;
using TriangleP1StiffnessMatrix = std::array<double, 36U>;
using TriangleP2StiffnessMatrix = std::array<double, 144U>;

struct TriangleP1Element {
    double area{0.0};
    std::array<double, 3U> shape_gradient_x{};
    std::array<double, 3U> shape_gradient_y{};
    // Ordre local entrelacé [ux1, uy1, ux2, uy2, ux3, uy3].
    TriangleP1StiffnessMatrix stiffness{};
};

// Espace quadratique continu construit sur un maillage triangulaire linéaire.
// Les sommets du maillage conservent leurs indices ; chaque face reçoit ensuite
// un unique nœud de milieu partagé. La géométrie reste volontairement droite
// afin de coïncider exactement avec l'interface FV segmentée.
struct TriangleP2Space {
    std::size_t vertex_node_count{0U};
    std::vector<double> node_x;
    std::vector<double> node_y;
    // Ordre local : sommets 1,2,3, puis milieux 12,23,31.
    std::vector<Index> cell_nodes;
    std::vector<Index> face_midpoint_node;

    [[nodiscard]] std::size_t node_count() const noexcept { return node_x.size(); }
    [[nodiscard]] std::size_t cell_count() const noexcept {
        return cell_nodes.size() / triangle_p2_node_count;
    }
    [[nodiscard]] std::span<const Index, triangle_p2_node_count> nodes_of_cell(Index cell) const;
    [[nodiscard]] Vec2 node(Index node_index) const;
    void validate(const Mesh2d& linear_mesh) const;
};

struct TriangleP2Element {
    double area{0.0};
    std::array<double, 3U> barycentric_gradient_x{};
    std::array<double, 3U> barycentric_gradient_y{};
    TriangleP2StiffnessMatrix stiffness{};
};

// Disposition SoA : tous les déplacements x précèdent tous les déplacements y.
[[nodiscard]] Index displacement_x_dof(Index node, Index node_count);
[[nodiscard]] Index displacement_y_dof(Index node, Index node_count);

[[nodiscard]] ConstitutiveMatrix2d constitutive_matrix(const LinearElasticMaterial& material);

// Élément CST/P1 à déformation constante. L'ordre horaire est accepté ; une
// aire numériquement dégénérée est refusée explicitement.
[[nodiscard]] TriangleP1Element triangle_p1_element(const std::array<Vec2, 3U>& nodes,
                                                    const LinearElasticMaterial& material);

[[nodiscard]] EngineeringStrain2d triangle_p1_strain(
    const TriangleP1Element& element,
    const std::array<double, triangle_p1_dof_count>& nodal_displacement);
[[nodiscard]] Stress2d elastic_stress(const LinearElasticMaterial& material,
                                      const EngineeringStrain2d& strain);

[[nodiscard]] TriangleP2Space make_triangle_p2_space(const Mesh2d& linear_mesh);
[[nodiscard]] TriangleP2Element triangle_p2_element(const std::array<Vec2, 3U>& corner_nodes,
                                                    const LinearElasticMaterial& material);
[[nodiscard]] EngineeringStrain2d triangle_p2_strain(
    const TriangleP2Element& element,
    const std::array<double, triangle_p2_dof_count>& nodal_displacement,
    const std::array<double, 3U>& barycentric_coordinates);
[[nodiscard]] Vec2 triangle_p2_displacement(
    const std::array<double, triangle_p2_dof_count>& nodal_displacement,
    const std::array<double, 3U>& barycentric_coordinates);

// Assemble la matrice globale complète, symétrique, à deux ddl par nœud. Le
// périmètre initial accepte uniquement des triangles linéaires.
[[nodiscard]] CsrMatrix assemble_linear_elasticity_stiffness(const Mesh2d& mesh,
                                                             const LinearElasticMaterial& material);

// Assemblage actif P2. La quadrature triangulaire de degré deux intègre
// exactement B^T D B pour la géométrie affine du maillage conforme.
[[nodiscard]] CsrMatrix assemble_linear_elasticity_stiffness(const TriangleP2Space& space,
                                                             const Mesh2d& linear_mesh,
                                                             const LinearElasticMaterial& material);

using BodyForce2d = std::function<Vec2(Vec2)>;

// Second membre cohérent int(N_i f dOmega), intégré par Dunavant degré cinq.
[[nodiscard]] std::vector<double> assemble_linear_elasticity_body_force(
    const TriangleP2Space& space, const Mesh2d& linear_mesh, const LinearElasticMaterial& material,
    const BodyForce2d& body_force);

// Vérifie que chaque composante connexe perd ses trois mouvements rigides,
// puis applique l'élimination symétrique générique.
void apply_linear_elasticity_dirichlet_constraints(
    const Mesh2d& mesh, CsrMatrix& matrix, std::span<double> right_hand_side,
    std::span<const DirichletConstraint> constraints);

void apply_linear_elasticity_dirichlet_constraints(
    const Mesh2d& linear_mesh, const TriangleP2Space& space, CsrMatrix& matrix,
    std::span<double> right_hand_side, std::span<const DirichletConstraint> constraints);

}  // namespace pde::fem
