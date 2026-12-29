#include "static_fsi.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pde::app {
namespace {

void require_triangle_mesh(const Mesh2d& mesh) {
    for (Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        const std::size_t node_count = mesh.nodes_of_cell(cell).size();
        if (node_count == 4U) {
            throw std::invalid_argument(
                "le maillage structure contient un quadrilatère dans la cellule " +
                std::to_string(cell) + " ; l'élasticité P2 actuelle exige des triangles");
        }
        if (node_count != 3U) {
            throw std::invalid_argument("la cellule structure " + std::to_string(cell) +
                                        " n'est pas un triangle");
        }
    }
}

std::vector<fem::DirichletConstraint> clamp_constraints(const Mesh2d& mesh,
                                                        const fem::TriangleP2Space& space) {
    std::vector<std::int32_t> clamp_tags;
    for (const auto& [tag, name] : mesh.boundary_names) {
        if (name == "Clamp") {
            clamp_tags.push_back(tag);
        }
    }
    if (clamp_tags.empty()) {
        throw std::invalid_argument(
            "le maillage structure ne contient aucun groupe physique nommé Clamp");
    }
    std::sort(clamp_tags.begin(), clamp_tags.end());

    std::vector<bool> constrained_node(space.node_count(), false);
    for (Index face = 0U; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] != invalid_index ||
            !std::binary_search(clamp_tags.begin(), clamp_tags.end(),
                                mesh.face_boundary_tag[face])) {
            continue;
        }
        constrained_node[mesh.face_node_a[face]] = true;
        constrained_node[mesh.face_node_b[face]] = true;
        constrained_node[space.face_midpoint_node[face]] = true;
    }

    const auto node_count = static_cast<Index>(space.node_count());
    std::vector<fem::DirichletConstraint> constraints;
    for (Index node = 0U; node < node_count; ++node) {
        if (!constrained_node[node]) {
            continue;
        }
        constraints.push_back({fem::displacement_x_dof(node, node_count), 0.0});
        constraints.push_back({fem::displacement_y_dof(node, node_count), 0.0});
    }
    if (constraints.empty()) {
        throw std::invalid_argument(
            "le groupe physique Clamp ne contient aucune arête de frontière");
    }
    return constraints;
}

double von_mises_stress(const fem::Stress2d& stress, const fem::LinearElasticMaterial& material) {
    const double stress_z = material.model == fem::PlaneElasticityModel::PlaneStrain
                                ? material.poisson_ratio * (stress.normal_x + stress.normal_y)
                                : 0.0;
    const double difference_xy = stress.normal_x - stress.normal_y;
    const double difference_yz = stress.normal_y - stress_z;
    const double difference_zx = stress_z - stress.normal_x;
    const double squared = 0.5 * (difference_xy * difference_xy + difference_yz * difference_yz +
                                  difference_zx * difference_zx) +
                           3.0 * stress.shear_xy * stress.shear_xy;
    if (!(squared >= 0.0) || !std::isfinite(squared)) {
        throw std::runtime_error("contrainte de von Mises non finie");
    }
    return std::sqrt(squared);
}

StructuralCellFields compute_structural_cell_fields(const Mesh2d& mesh,
                                                    const fem::TriangleP2Space& space,
                                                    const fem::LinearElasticMaterial& material,
                                                    const Field<2U>& displacement) {
    StructuralCellFields fields;
    fields.strain_xx.resize(mesh.cell_count());
    fields.strain_yy.resize(mesh.cell_count());
    fields.engineering_shear_xy.resize(mesh.cell_count());
    fields.stress_xx.resize(mesh.cell_count());
    fields.stress_yy.resize(mesh.cell_count());
    fields.stress_xy.resize(mesh.cell_count());
    fields.von_mises.resize(mesh.cell_count());
    fields.displacement_magnitude.resize(mesh.cell_count());

    for (Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        const auto nodes = space.nodes_of_cell(cell);
        const std::array<Vec2, 3U> coordinates{
            space.node(nodes[0U]),
            space.node(nodes[1U]),
            space.node(nodes[2U]),
        };
        const fem::TriangleP2Element element = fem::triangle_p2_element(coordinates, material);
        std::array<double, fem::triangle_p2_dof_count> nodal_displacement{};
        for (std::size_t local_node = 0U; local_node < fem::triangle_p2_node_count; ++local_node) {
            nodal_displacement[2U * local_node] = displacement(0U, nodes[local_node]);
            nodal_displacement[2U * local_node + 1U] = displacement(1U, nodes[local_node]);
        }
        constexpr std::array<double, 3U> centroid{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
        const fem::EngineeringStrain2d strain =
            fem::triangle_p2_strain(element, nodal_displacement, centroid);
        const fem::Stress2d stress = fem::elastic_stress(material, strain);
        fields.strain_xx[cell] = strain.normal_x;
        fields.strain_yy[cell] = strain.normal_y;
        fields.engineering_shear_xy[cell] = strain.shear_xy;
        fields.stress_xx[cell] = stress.normal_x;
        fields.stress_yy[cell] = stress.normal_y;
        fields.stress_xy[cell] = stress.shear_xy;
        fields.von_mises[cell] = von_mises_stress(stress, material);
        const Vec2 centroid_displacement =
            fem::triangle_p2_displacement(nodal_displacement, centroid);
        fields.displacement_magnitude[cell] =
            std::hypot(centroid_displacement.x, centroid_displacement.y);
    }
    return fields;
}

Field<2U> displacement_field(const fem::TriangleP2Space& space, std::span<const double> solution) {
    const auto node_count = static_cast<Index>(space.node_count());
    if (solution.size() != 2U * space.node_count()) {
        throw std::logic_error("taille de solution CG incompatible avec les déplacements FEM");
    }
    Field<2U> displacement(space.node_count(), 0.0);
    for (Index node = 0U; node < node_count; ++node) {
        displacement(0U, node) = solution[fem::displacement_x_dof(node, node_count)];
        displacement(1U, node) = solution[fem::displacement_y_dof(node, node_count)];
    }
    return displacement;
}

std::vector<double> structural_right_hand_side(const fem::TriangleP2Space& space,
                                               const Field<2U>& nodal_force) {
    const auto node_count = static_cast<Index>(space.node_count());
    if (nodal_force.size() != space.node_count()) {
        throw std::logic_error("taille de charge nodale incompatible avec le maillage structure");
    }
    std::vector<double> right_hand_side(2U * space.node_count(), 0.0);
    for (Index node = 0U; node < node_count; ++node) {
        right_hand_side[fem::displacement_x_dof(node, node_count)] = nodal_force(0U, node);
        right_hand_side[fem::displacement_y_dof(node, node_count)] = nodal_force(1U, node);
    }
    return right_hand_side;
}

Field<2U> structural_slice_force(const Field<2U>& force_per_unit_span,
                                 double out_of_plane_thickness) {
    if (!(out_of_plane_thickness > 0.0) || !std::isfinite(out_of_plane_thickness)) {
        throw std::invalid_argument("épaisseur invalide pour convertir les charges CFD");
    }
    Field<2U> force(force_per_unit_span.size(), 0.0);
    for (std::size_t node = 0U; node < force_per_unit_span.size(); ++node) {
        force(0U, node) = force_per_unit_span(0U, node) * out_of_plane_thickness;
        force(1U, node) = force_per_unit_span(1U, node) * out_of_plane_thickness;
    }
    return force;
}

}  // namespace

StaticFsiProblem::StaticFsiProblem(const Mesh2d& fluid_mesh, const Mesh2d& structural_mesh,
                                   fem::LinearElasticMaterial material,
                                   std::span<const WallFaceLoad> reference_fluid_loads,
                                   double interface_tolerance,
                                   fem::ConjugateGradientOptions conjugate_gradient)
    : fluid_mesh_(fluid_mesh),
      structural_mesh_(structural_mesh),
      structural_space_(fem::make_triangle_p2_space(structural_mesh)),
      material_(material),
      conjugate_gradient_(conjugate_gradient) {
    material_.validate();
    conjugate_gradient_.validate();
    require_triangle_mesh(structural_mesh_);
    constraints_ = clamp_constraints(structural_mesh_, structural_space_);
    interface_map_ = build_conformal_interface_map(fluid_mesh_, reference_fluid_loads,
                                                   structural_mesh_, {}, interface_tolerance);
    constrained_stiffness_ =
        fem::assemble_linear_elasticity_stiffness(structural_space_, structural_mesh_, material_);
    std::vector<double> zero_right_hand_side(2U * structural_space_.node_count(), 0.0);
    fem::apply_linear_elasticity_dirichlet_constraints(structural_mesh_, structural_space_,
                                                       constrained_stiffness_, zero_right_hand_side,
                                                       constraints_);
}

StaticFsiSolution StaticFsiProblem::solve(std::span<const WallFaceLoad> fluid_loads) {
    StaticFsiSolution result;
    result.transfer = transfer_conformal_wall_loads_p2(
        fluid_mesh_, fluid_loads, structural_mesh_, interface_map_,
        {structural_space_.face_midpoint_node, structural_space_.node_x, structural_space_.node_y});
    result.structural_force =
        structural_slice_force(result.transfer.nodal_force, material_.thickness);
    std::vector<double> right_hand_side =
        structural_right_hand_side(structural_space_, result.structural_force);
    for (const fem::DirichletConstraint& constraint : constraints_) {
        right_hand_side[constraint.degree_of_freedom] = 0.0;
    }

    const fem::ConjugateGradientResult conjugate_gradient = fem::solve_conjugate_gradient(
        constrained_stiffness_, right_hand_side, conjugate_gradient_, previous_solution_);
    if (!conjugate_gradient.converged()) {
        std::ostringstream message;
        message << "le gradient conjugué n'a pas convergé après "
                << conjugate_gradient.iteration_count
                << " itérations (résidu initial=" << std::scientific << std::setprecision(8)
                << conjugate_gradient.initial_residual_norm
                << ", résidu final=" << conjugate_gradient.final_residual_norm
                << ", cible=" << conjugate_gradient.target_residual_norm << ')';
        throw std::runtime_error(message.str());
    }
    previous_solution_ = conjugate_gradient.solution;
    result.displacement = displacement_field(structural_space_, previous_solution_);
    result.cell_fields = compute_structural_cell_fields(structural_mesh_, structural_space_,
                                                        material_, result.displacement);
    result.conjugate_gradient_iteration_count = conjugate_gradient.iteration_count;
    result.conjugate_gradient_final_residual_norm = conjugate_gradient.final_residual_norm;
    return result;
}

std::size_t StaticFsiProblem::constrained_node_count() const noexcept {
    return constraints_.size() / fem::displacement_dof_count_per_node;
}

const ConformalInterfaceMap& StaticFsiProblem::interface_map() const noexcept {
    return interface_map_;
}

const fem::TriangleP2Space& StaticFsiProblem::structural_space() const noexcept {
    return structural_space_;
}

double maximum_displacement(const Field<2U>& displacement) {
    double maximum = 0.0;
    for (std::size_t node = 0U; node < displacement.size(); ++node) {
        maximum = std::max(maximum, std::hypot(displacement(0U, node), displacement(1U, node)));
    }
    return maximum;
}

}  // namespace pde::app
