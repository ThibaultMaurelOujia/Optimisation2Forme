#pragma once

#include <array>
#include <span>
#include <vector>

#include "pde/fem/csr_matrix.hpp"
#include "pde/mesh/extrusion.hpp"

namespace pde::fem {

// Solide 3D homogène, isotrope et élastique en petites déformations.
// L'épaisseur provient exclusivement des coordonnées du maillage.
struct SolidMaterial {
    double young_modulus{1.0};
    double poisson_ratio{0.3};
    void validate() const;
};

struct Stress3d {
    double xx{}, yy{}, zz{}, xy{}, yz{}, zx{};
    [[nodiscard]] double von_mises() const;
};

// Prisme linéaire à six nœuds ou hexaèdre trilinéaire à huit nœuds.
// Vecteurs SoA : blocs ux, uy, uz de mesh.node_count() entrées chacun.
[[nodiscard]] CsrMatrix assemble_elasticity3d(const Mesh3d& mesh, SolidMaterial material);

// Charge volumique uniforme en N/m³ intégrée contre les fonctions de forme.
[[nodiscard]] std::vector<double> assemble_body_force3d(const Mesh3d& mesh,
                                                        std::array<double, 3> force_density);

// Contrôle des six modes rigides par composante, élimination symétrique.
void apply_elasticity3d_constraints(const Mesh3d& mesh, CsrMatrix& matrix, std::span<double> rhs,
                                    std::span<const DirichletConstraint> constraints);

// Contrainte moyenne par cellule, calculée par la quadrature de la rigidité.
[[nodiscard]] std::vector<Stress3d> stress_3d(const Mesh3d& mesh, SolidMaterial material,
                                              std::span<const double> displacement);

}  // namespace pde::fem
