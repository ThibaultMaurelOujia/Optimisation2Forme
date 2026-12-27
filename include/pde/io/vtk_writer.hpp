#pragma once

#include <filesystem>
#include <optional>
#include <span>

#include "pde/core/field.hpp"
#include "pde/fem/linear_elasticity.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace pde {

struct VtkFlowDiagnostics {
    // Grandeur physique brute |grad(rho)|. La normalisation du Schlieren est
    // laissée au visualiseur afin de conserver une sortie quantitative.
    std::span<const double> density_gradient_magnitude{};
    // Convention omega_z = dv/dx - du/dy.
    std::span<const double> vorticity{};
};

struct VtkStructuralCellFields {
    std::span<const double> strain_xx{};
    std::span<const double> strain_yy{};
    std::span<const double> engineering_shear_xy{};
    std::span<const double> stress_xx{};
    std::span<const double> stress_yy{};
    std::span<const double> stress_xy{};
    std::span<const double> von_mises{};
};

// Valide entièrement maillage, état et diagnostics avant de créer un fichier,
// puis installe atomiquement un temporaire unique situé dans le même dossier.
// Une erreur conserve donc toute sortie cible préexistante.
void write_legacy_vtk(const std::filesystem::path& path, const Mesh2d& mesh,
                      const Field<compressible_component_count>& solution, const IdealGas& gas,
                      std::optional<PrimitiveState> reference_state = std::nullopt,
                      VtkFlowDiagnostics diagnostics = {});

// Sortie FEM P1 oracle. Le déplacement et la force restent attachés aux
// nœuds ; déformations et contraintes constantes restent par cellule.
void write_legacy_structural_vtk(const std::filesystem::path& path, const Mesh2d& mesh,
                                 const Field<2U>& displacement, const Field<2U>& nodal_force,
                                 VtkStructuralCellFields cell_fields);

// Sortie native des triangles quadratiques VTK (type 22), avec les six nœuds
// et les champs nodaux P2 complets.
void write_legacy_structural_vtk(const std::filesystem::path& path, const Mesh2d& linear_mesh,
                                 const fem::TriangleP2Space& space, const Field<2U>& displacement,
                                 const Field<2U>& nodal_force, VtkStructuralCellFields cell_fields);

}  // namespace pde
