#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "naca_optimization.hpp"
#include "pde/numerics/compressible_fv.hpp"
#include "pde/optimization/discrete_adjoint.hpp"

namespace pde::app {

using FlowField = Field<compressible_component_count>;
using FlowScales = std::array<double, compressible_component_count>;

// A dérive le résidu intégré adimensionné par rapport aux moyennes
// conservatives adimensionnées. Les indices du système sont cellule puis
// composante, indépendamment du stockage SoA des champs.
struct StationaryFlowAdjoint {
    AdjointLinearSolution linear;
    std::size_t color_count{0U};
    std::size_t state_residual_calls{0U};
    double state_direction_error{0.0};
    double linear_seconds{0.0};
    double state_step{0.0};
};

[[nodiscard]] FlowScales stationary_residual_scales(const AerodynamicReference& reference,
                                                    const IdealGas& gas);

[[nodiscard]] StationaryFlowAdjoint solve_stationary_flow_adjoint(
    const Mesh2d& mesh, CompressibleFiniteVolumeOperator& spatial_operator, const FlowField& state,
    const AerodynamicReference& reference, const IdealGas& gas,
    std::span<const std::int32_t> wall_tags, Vec2 objective_force_derivative,
    AdjointBackend backend = AdjointBackend::Cpu);

class VolumeSectionOperator;

[[nodiscard]] StationaryFlowAdjoint solve_stationary_flow_adjoint(
    const Mesh2d& mesh, VolumeSectionOperator& spatial_operator, const FlowField& state,
    const AerodynamicReference& reference, const IdealGas& gas,
    std::span<const std::int32_t> wall_tags, Vec2 objective_force_derivative,
    AdjointBackend backend = AdjointBackend::Cpu);

}  // namespace pde::app
