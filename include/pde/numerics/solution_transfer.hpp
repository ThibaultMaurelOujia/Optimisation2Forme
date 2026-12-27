#pragma once

#include <array>
#include <cstddef>

#include "pde/core/field.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace pde {

struct ConservativeSolutionTransferStatistics {
    std::size_t containing_donor_count{0U};
    std::size_t nearest_donor_fallback_count{0U};
    std::size_t nonphysical_reconstruction_fallback_count{0U};
    double source_area{0.0};
    double target_area{0.0};
    double positivity_rescaling_factor{1.0};
    std::array<double, compressible_component_count> source_mean{};
    std::array<double, compressible_component_count> target_mean_before_correction{};
    std::array<double, compressible_component_count> target_mean_after_correction{};
    double maximum_relative_mean_error{0.0};
};

struct ConservativeSolutionTransferResult {
    Field<compressible_component_count> solution;
    ConservativeSolutionTransferStatistics statistics;
};

// Prolonge des moyennes FV d'un maillage grossier vers un maillage fin.
// La reconstruction conservative linéaire emploie les gradients P2 k-exacts
// et une recherche géométrique. Une
// correction des fluctuations conserve la moyenne globale de chaque variable
// conservative, donc aussi tout état uniforme lorsque les deux domaines
// polygonaux ont des aires légèrement différentes. La positivité est vérifiée
// après correction ; les fluctuations sont réduites globalement si nécessaire.
[[nodiscard]] ConservativeSolutionTransferResult transfer_conservative_solution(
    const Mesh2d& source_mesh, const Field<compressible_component_count>& source_solution,
    const Mesh2d& target_mesh, const IdealGas& gas);

}  // namespace pde
