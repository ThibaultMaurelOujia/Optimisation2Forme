#pragma once

#include "naca_optimization.hpp"
#include "pde/numerics/compressible_solver.hpp"
#include "stationary_flow_adjoint.hpp"

namespace pde::app {

// Le même champ final sert à la mesure des efforts et à la linéarisation.
[[nodiscard]] StationaryRunResult solve_volume_stationary(
    const Mesh2d& section, const NacaFlowOptimizationOptions& options,
    const AerodynamicReference& reference, std::span<const std::int32_t> wall_tags,
    const StationarySampleObserver& observe, FlowField& final_state);

}  // namespace pde::app
