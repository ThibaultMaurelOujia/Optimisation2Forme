#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "pde/core/field.hpp"
#include "pde/coupling/fluid_structure.hpp"
#include "pde/fem/csr_matrix.hpp"
#include "pde/fem/linear_elasticity.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/aerodynamic_loads.hpp"

namespace pde::app {

struct StructuralCellFields {
    std::vector<double> strain_xx;
    std::vector<double> strain_yy;
    std::vector<double> engineering_shear_xy;
    std::vector<double> stress_xx;
    std::vector<double> stress_yy;
    std::vector<double> stress_xy;
    std::vector<double> von_mises;
    std::vector<double> displacement_magnitude;
};

struct StaticFsiSolution {
    Field<2U> displacement;
    Field<2U> structural_force;
    StructuralCellFields cell_fields;
    ConformalLoadTransferResult transfer;
    std::size_t conjugate_gradient_iteration_count{0U};
    double conjugate_gradient_final_residual_norm{0.0};
};

// Problème structurel linéaire préparé une seule fois pour une interface
// fluide–solide fixe. La matrice contrainte et la bijection d'interface sont
// réutilisées ; seules les charges, le CG et les contraintes élémentaires sont
// recalculés à chaque instantané.
class StaticFsiProblem {
   public:
    StaticFsiProblem(const Mesh2d& fluid_mesh, const Mesh2d& structural_mesh,
                     fem::LinearElasticMaterial material,
                     std::span<const WallFaceLoad> reference_fluid_loads,
                     double interface_tolerance = 1.0e-10,
                     fem::ConjugateGradientOptions conjugate_gradient = {});

    [[nodiscard]] StaticFsiSolution solve(std::span<const WallFaceLoad> fluid_loads);
    [[nodiscard]] std::size_t constrained_node_count() const noexcept;
    [[nodiscard]] const ConformalInterfaceMap& interface_map() const noexcept;
    [[nodiscard]] const fem::TriangleP2Space& structural_space() const noexcept;

   private:
    const Mesh2d& fluid_mesh_;
    const Mesh2d& structural_mesh_;
    fem::TriangleP2Space structural_space_;
    fem::LinearElasticMaterial material_;
    fem::ConjugateGradientOptions conjugate_gradient_;
    std::vector<fem::DirichletConstraint> constraints_;
    ConformalInterfaceMap interface_map_;
    fem::CsrMatrix constrained_stiffness_;
    std::vector<double> previous_solution_;
};

[[nodiscard]] double maximum_displacement(const Field<2U>& displacement);

}  // namespace pde::app
