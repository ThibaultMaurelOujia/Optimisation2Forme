#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

#include "pde/core/types.hpp"
#include "pde/optimization/objective.hpp"

namespace pde {

struct BoundedLbfgsOptions {
    std::size_t maximum_iterations{100U};
    std::size_t history_size{8U};
    std::size_t maximum_line_search_steps{48U};
    double projected_gradient_tolerance{1.0e-8};
    double relative_step_tolerance{1.0e-12};
    double armijo_coefficient{1.0e-4};
    double backtracking_factor{0.5};
    double minimum_step{1.0e-12};

    void validate() const;
};

enum class OptimizationStatus {
    ConvergedProjectedGradient,
    StagnatedStep,
    MaximumIterations,
    LineSearchFailed,
};

struct OptimizationRecord {
    std::size_t iteration{0U};
    double objective{0.0};
    double projected_gradient_infinity_norm{0.0};
    double accepted_step{0.0};
};

struct OptimizationResult {
    OptimizationStatus status{OptimizationStatus::MaximumIterations};
    std::vector<double> variables;
    ObjectiveEvaluation evaluation;
    std::size_t iteration_count{0U};
    // evaluation_count est la somme des deux compteurs détaillés.
    std::size_t evaluation_count{0U};
    std::size_t value_evaluation_count{0U};
    std::size_t value_and_gradient_evaluation_count{0U};
    std::size_t infeasible_evaluation_count{0U};
    std::vector<OptimizationRecord> history;
};

// Appelé au point initial faisable puis après chaque acceptation Armijo.
using AcceptedDesignObserver = std::function<void(std::size_t, std::span<const double>, double)>;

[[nodiscard]] OptimizationResult minimize_bounded_lbfgs(
    const OptimizationObjective& objective, std::span<const double> initial_variables,
    std::span<const VariableBounds> bounds, const BoundedLbfgsOptions& options = {},
    const AcceptedDesignObserver& on_accept = {});

[[nodiscard]] OptimizationResult minimize_bounded_lbfgs(const DifferentiableObjective& objective,
                                                        std::span<const double> initial_variables,
                                                        std::span<const VariableBounds> bounds,
                                                        const BoundedLbfgsOptions& options = {});

struct GradientCheckOptions {
    double relative_step{1.0e-6};
    double absolute_tolerance{1.0e-7};
    double relative_tolerance{2.0e-5};

    void validate() const;
};

struct GradientCheckEntry {
    bool checked{false};
    double analytic{0.0};
    double finite_difference{0.0};
    double absolute_error{0.0};
    double relative_error{0.0};
};

struct GradientCheckResult {
    bool passed{false};
    std::size_t checked_count{0U};
    std::vector<GradientCheckEntry> entries;
    double maximum_absolute_error{0.0};
    double maximum_relative_error{0.0};
};

[[nodiscard]] GradientCheckResult check_objective_gradient(
    const OptimizationObjective& objective, std::span<const double> variables,
    std::span<const VariableBounds> bounds, const GradientCheckOptions& options = {});

[[nodiscard]] GradientCheckResult check_objective_gradient(
    const DifferentiableObjective& objective, std::span<const double> variables,
    std::span<const VariableBounds> bounds, const GradientCheckOptions& options = {});

struct DirectionalGradientCheckResult {
    bool passed{false};
    double analytic{0.0};
    double finite_difference{0.0};
    double absolute_error{0.0};
    double relative_error{0.0};
};

[[nodiscard]] DirectionalGradientCheckResult check_objective_gradient_direction(
    const OptimizationObjective& objective, std::span<const double> variables,
    std::span<const VariableBounds> bounds, std::span<const double> direction,
    const GradientCheckOptions& options = {});

[[nodiscard]] DirectionalGradientCheckResult check_objective_gradient_direction(
    const DifferentiableObjective& objective, std::span<const double> variables,
    std::span<const VariableBounds> bounds, std::span<const double> direction,
    const GradientCheckOptions& options = {});

enum class NacaSurfaceSide { Upper, Lower };
enum class NacaTrailingEdge { Open, Closed };

struct Naca4Shape {
    double origin_x{0.0};
    double origin_y{0.0};
    double chord{1.0};
    double maximum_camber{0.0};
    double camber_position{0.4};
    double thickness{0.12};
    double angle_of_attack_radians{0.0};
    double angle_pivot_chord_fraction{0.25};
    NacaTrailingEdge trailing_edge{NacaTrailingEdge::Closed};

    void validate() const;
};

[[nodiscard]] Vec2 naca4_surface_point(const Naca4Shape& shape, double chord_fraction,
                                       NacaSurfaceSide side);

// Contour déterministe à espacement cosinus : bord de fuite extrados vers le
// bord d'attaque, puis intrados vers le bord de fuite.
[[nodiscard]] std::vector<Vec2> sample_naca4_contour(const Naca4Shape& shape,
                                                     std::size_t points_per_side);

}  // namespace pde
