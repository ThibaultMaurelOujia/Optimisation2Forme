#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "pde/core/field.hpp"
#include "pde/core/types.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/aerodynamic_loads.hpp"

namespace pde {

struct ConformalInterfaceFacePair {
    Index fluid_face{invalid_index};
    Index structural_face{invalid_index};
    double endpoint_gap{0.0};
};

// Appariement géométrique immuable, construit une seule fois puis réutilisable
// pour une suite de chargements portée par les mêmes faces fluides.
struct ConformalInterfaceMap {
    std::vector<ConformalInterfaceFacePair> face_pairs;
    std::size_t fluid_face_count{0U};
    std::size_t structural_face_count{0U};
    std::size_t structural_node_count{0U};
    double coordinate_tolerance{0.0};
    double maximum_endpoint_gap{0.0};
};

struct ConformalLoadTransferResult {
    // Forces nodales cohérentes avec l'interpolation d'interface choisie, par
    // unité d'envergure.
    Field<2U> nodal_force;
    Vec2 fluid_force{};
    Vec2 structural_force{};
    double fluid_moment_z{0.0};
    double structural_moment_z{0.0};
    double maximum_endpoint_gap{0.0};
    std::size_t matched_face_count{0U};
};

struct QuadraticInterfaceDofs {
    // Une entrée par face du maillage structurel. Les faces non utilisées par
    // l'interface peuvent aussi être renseignées : le transfert ne consulte
    // que celles appariées.
    std::span<const Index> face_midpoint_node;
    std::span<const double> node_x;
    std::span<const double> node_y;
};

// Construit et vérifie la bijection arête par arête. L'ordre des paires suit
// celui de fluid_loads afin que les images suivantes puissent être contrôlées
// et transférées sans nouvelle recherche géométrique.
[[nodiscard]] ConformalInterfaceMap build_conformal_interface_map(
    const Mesh2d& fluid_mesh, std::span<const WallFaceLoad> fluid_loads,
    const Mesh2d& structural_mesh, std::span<const std::int32_t> structural_boundary_tags = {},
    double coordinate_tolerance = 1.0e-10);

// Applique un appariement déjà vérifié. Les charges doivent porter les mêmes
// faces, dans le même ordre déterministe, que lors de sa construction.
[[nodiscard]] ConformalLoadTransferResult transfer_conformal_wall_loads(
    const Mesh2d& fluid_mesh, std::span<const WallFaceLoad> fluid_loads,
    const Mesh2d& structural_mesh, const ConformalInterfaceMap& interface_map);

// Version quadratique continue. Pour une traction constante sur une arête,
// les poids nodaux exacts sont [1/6, 2/3, 1/6] ; ils conservent force et moment
// tout en chargeant réellement le degré de liberté de milieu d'arête.
[[nodiscard]] ConformalLoadTransferResult transfer_conformal_wall_loads_p2(
    const Mesh2d& fluid_mesh, std::span<const WallFaceLoad> fluid_loads,
    const Mesh2d& structural_mesh, const ConformalInterfaceMap& interface_map,
    QuadraticInterfaceDofs quadratic_dofs);

// Transfère des forces intégrées de faces FV vers une interface FEM conforme.
// Chaque arête doit exister une et une seule fois dans les deux maillages, à la
// tolérance donnée. La répartition P1 moitié-moitié conserve force et moment.
[[nodiscard]] ConformalLoadTransferResult transfer_conformal_wall_loads(
    const Mesh2d& fluid_mesh, std::span<const WallFaceLoad> fluid_loads,
    const Mesh2d& structural_mesh, std::span<const std::int32_t> structural_boundary_tags = {},
    double coordinate_tolerance = 1.0e-10);

}  // namespace pde
