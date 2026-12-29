#pragma once

#include <string_view>

#include "pde/optimization/shape_optimization.hpp"

namespace pde::app {

inline constexpr std::string_view optimization_status_name(OptimizationStatus status) noexcept {
    switch (status) {
        case OptimizationStatus::ConvergedProjectedGradient:
            return "converged_projected_gradient";
        case OptimizationStatus::StagnatedStep:
            return "stagnated_step";
        case OptimizationStatus::MaximumIterations:
            return "maximum_iterations";
        case OptimizationStatus::LineSearchFailed:
            return "line_search_failed";
    }
    return "unknown";
}

inline constexpr bool optimization_status_is_converged(OptimizationStatus status) noexcept {
    return status == OptimizationStatus::ConvergedProjectedGradient;
}

inline constexpr int optimization_exit_code(OptimizationStatus status) noexcept {
    return optimization_status_is_converged(status) ? 0 : 3;
}

}  // namespace pde::app
