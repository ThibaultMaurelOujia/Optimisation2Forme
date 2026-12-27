#pragma once

#include <string>
#include <string_view>

#include "pde/mesh/mesh.hpp"
#include "pde/numerics/subgrid_scale.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace pde::app {

// Configuration autonome nécessaire pour prolonger exactement un calcul
// compressible et interpréter ses coefficients aérodynamiques.
struct CompressibleRunConfiguration {
    IdealGas gas;
    PrimitiveState target_reference;
    double dynamic_viscosity{0.0};
    double prandtl_number{0.72};
    SubgridScaleProperties subgrid_scale;
    double startup_time{0.0};
    double cfl{0.45};
    double reference_length{1.0};

    void validate() const;
};

// Produit la représentation canonique incluse dans l'empreinte du checkpoint.
[[nodiscard]] std::string serialize_compressible_run_configuration(
    const CompressibleRunConfiguration& configuration);

// Lit uniquement la version courante. Le manifest v1 est volontairement
// refusé : il ne contenait pas la longueur de référence de CL/CD.
[[nodiscard]] CompressibleRunConfiguration parse_compressible_run_configuration(
    std::string_view manifest, const IdealGas& checkpoint_gas);

// Convention provisoire partagée par les orchestrateurs compressibles. Les
// recherches de noms restent hors des boucles de faces du noyau numérique.
[[nodiscard]] BoundaryConditionMap make_name_based_boundary_conditions(const Mesh2d& mesh,
                                                                       bool viscous);

}  // namespace pde::app
