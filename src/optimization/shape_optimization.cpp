#include "pde/optimization/shape_optimization.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

#include "pde/optimization/finite_difference_objective.hpp"

namespace pde {
namespace {

double dot_product(std::span<const double> first, std::span<const double> second) {
    double result = 0.0;
    for (std::size_t index = 0; index < first.size(); ++index) {
        result += first[index] * second[index];
    }
    return result;
}

double infinity_norm(std::span<const double> values) {
    double result = 0.0;
    for (const double value : values) {
        result = std::max(result, std::abs(value));
    }
    return result;
}

double bound_scaled_step_norm(std::span<const double> displacement,
                              std::span<const VariableBounds> bounds) {
    double result = 0.0;
    for (std::size_t index = 0; index < displacement.size(); ++index) {
        const double width = bounds[index].upper - bounds[index].lower;
        const double scale =
            width > 0.0 && std::isfinite(width)
                ? width
                : std::max({1.0, std::abs(bounds[index].lower), std::abs(bounds[index].upper)});
        result = std::max(result, std::abs(displacement[index]) / scale);
    }
    return result;
}

bool valid_status(ObjectiveEvaluationStatus status) noexcept {
    return status == ObjectiveEvaluationStatus::Feasible ||
           status == ObjectiveEvaluationStatus::Infeasible;
}

void validate_value(const ObjectiveValue& result) {
    if (!valid_status(result.status)) {
        throw std::runtime_error("statut d'objectif invalide");
    }
    if (result.is_feasible() && !std::isfinite(result.value)) {
        throw std::runtime_error("valeur d'objectif faisable non finie");
    }
}

void validate_evaluation(const ObjectiveEvaluation& evaluation, std::size_t variable_count) {
    if (!valid_status(evaluation.status)) {
        throw std::runtime_error("statut d'évaluation d'objectif invalide");
    }
    if (!evaluation.is_feasible()) {
        return;
    }
    if (!std::isfinite(evaluation.value) || evaluation.gradient.size() != variable_count) {
        throw std::runtime_error("évaluation d'objectif d'optimisation invalide");
    }
    for (const double component : evaluation.gradient) {
        if (!std::isfinite(component)) {
            throw std::runtime_error("gradient d'objectif non fini");
        }
    }
}

std::vector<double> project_variables(std::span<const double> variables,
                                      std::span<const VariableBounds> bounds) {
    std::vector<double> projected(variables.begin(), variables.end());
    for (std::size_t index = 0; index < projected.size(); ++index) {
        projected[index] = std::clamp(projected[index], bounds[index].lower, bounds[index].upper);
    }
    return projected;
}

double bound_tolerance(double variable, const VariableBounds& bounds) {
    const double upward = std::nextafter(variable, std::numeric_limits<double>::infinity());
    const double downward = std::nextafter(variable, -std::numeric_limits<double>::infinity());
    const double upward_spacing = std::isfinite(upward) ? upward - variable : 0.0;
    const double downward_spacing = std::isfinite(downward) ? variable - downward : 0.0;
    double tolerance = 2.0 * std::max(upward_spacing, downward_spacing);
    const double width = bounds.upper - bounds.lower;
    if (width > 0.0 && std::isfinite(width)) {
        tolerance = std::min(tolerance, 0.125 * width);
    }
    return tolerance;
}

using FreeVariableMask = std::vector<bool>;

FreeVariableMask free_variable_mask(std::span<const double> variables,
                                    std::span<const double> gradient,
                                    std::span<const VariableBounds> bounds) {
    FreeVariableMask free_variables(variables.size(), true);
    for (std::size_t index = 0; index < variables.size(); ++index) {
        const double tolerance = bound_tolerance(variables[index], bounds[index]);
        const bool fixed = bounds[index].lower == bounds[index].upper;
        const bool blocked_at_lower =
            variables[index] <= bounds[index].lower + tolerance && gradient[index] > 0.0;
        const bool blocked_at_upper =
            variables[index] >= bounds[index].upper - tolerance && gradient[index] < 0.0;
        free_variables[index] = !(fixed || blocked_at_lower || blocked_at_upper);
    }
    return free_variables;
}

std::vector<double> projected_gradient(std::span<const double> variables,
                                       std::span<const double> gradient,
                                       std::span<const VariableBounds> bounds) {
    std::vector<double> result(gradient.begin(), gradient.end());
    const auto free_variables = free_variable_mask(variables, gradient, bounds);
    for (std::size_t index = 0; index < result.size(); ++index) {
        if (!free_variables[index]) {
            result[index] = 0.0;
        }
    }
    return result;
}

struct LbfgsPair {
    std::vector<double> step;
    std::vector<double> gradient_difference;
    double inverse_curvature{0.0};
};

std::vector<double> lbfgs_direction(std::span<const double> gradient,
                                    const std::vector<LbfgsPair>& history) {
    std::vector<double> result(gradient.begin(), gradient.end());
    std::vector<double> alpha(history.size(), 0.0);
    for (std::size_t reverse = history.size(); reverse > 0U; --reverse) {
        const std::size_t index = reverse - 1U;
        alpha[index] = history[index].inverse_curvature * dot_product(history[index].step, result);
        for (std::size_t component = 0; component < result.size(); ++component) {
            result[component] -= alpha[index] * history[index].gradient_difference[component];
        }
    }
    if (!history.empty()) {
        const auto& last = history.back();
        const double numerator = dot_product(last.step, last.gradient_difference);
        const double denominator = dot_product(last.gradient_difference, last.gradient_difference);
        const double scaling = denominator > 0.0 ? numerator / denominator : 1.0;
        for (double& component : result) {
            component *= scaling;
        }
    }
    for (std::size_t index = 0; index < history.size(); ++index) {
        const double beta = history[index].inverse_curvature *
                            dot_product(history[index].gradient_difference, result);
        for (std::size_t component = 0; component < result.size(); ++component) {
            result[component] += history[index].step[component] * (alpha[index] - beta);
        }
    }
    for (double& component : result) {
        component = -component;
    }
    return result;
}

void validate_problem(std::span<const double> variables, std::span<const VariableBounds> bounds) {
    if (variables.empty() || variables.size() != bounds.size()) {
        throw std::invalid_argument("dimensions invalides pour l'optimisation bornée");
    }
    for (std::size_t index = 0; index < variables.size(); ++index) {
        bounds[index].validate();
        if (!std::isfinite(variables[index])) {
            throw std::invalid_argument("variable initiale non finie");
        }
    }
}

bool variables_are_feasible(std::span<const double> variables,
                            std::span<const VariableBounds> bounds) {
    for (std::size_t index = 0; index < variables.size(); ++index) {
        if (variables[index] < bounds[index].lower || variables[index] > bounds[index].upper) {
            return false;
        }
    }
    return true;
}

struct LineSearchAttempt {
    bool accepted{false};
    double step{0.0};
    std::vector<double> variables;
    std::vector<double> displacement;
    ObjectiveEvaluation evaluation;
};

LineSearchAttempt armijo_projected_line_search(const OptimizationObjective& objective,
                                               std::span<const double> variables,
                                               const ObjectiveEvaluation& evaluation,
                                               std::span<const VariableBounds> bounds,
                                               std::span<const double> direction,
                                               const BoundedLbfgsOptions& options,
                                               OptimizationResult& result) {
    double line_step = 1.0;
    for (std::size_t line_iteration = 0;
         line_iteration < options.maximum_line_search_steps && line_step >= options.minimum_step;
         ++line_iteration) {
        std::vector<double> trial(variables.size());
        for (std::size_t index = 0; index < trial.size(); ++index) {
            trial[index] = variables[index] + line_step * direction[index];
        }
        trial = project_variables(trial, bounds);
        std::vector<double> displacement(trial.size());
        for (std::size_t index = 0; index < trial.size(); ++index) {
            displacement[index] = trial[index] - variables[index];
        }
        const double directional_change = dot_product(evaluation.gradient, displacement);
        if (infinity_norm(displacement) == 0.0 || !(directional_change < 0.0)) {
            line_step *= options.backtracking_factor;
            continue;
        }

        const ObjectiveValue trial_value = objective.value(trial);
        ++result.evaluation_count;
        ++result.value_evaluation_count;
        validate_value(trial_value);
        if (!trial_value.is_feasible()) {
            ++result.infeasible_evaluation_count;
            line_step *= options.backtracking_factor;
            continue;
        }
        const double armijo_bound =
            evaluation.value + options.armijo_coefficient * directional_change;
        if (trial_value.value <= armijo_bound) {
            ObjectiveEvaluation trial_evaluation = objective.value_and_gradient(trial);
            ++result.evaluation_count;
            ++result.value_and_gradient_evaluation_count;
            validate_evaluation(trial_evaluation, trial.size());
            if (!trial_evaluation.is_feasible()) {
                ++result.infeasible_evaluation_count;
                line_step *= options.backtracking_factor;
                continue;
            }
            // Les deux callbacks décrivent exactement le même objectif au
            // même point. Toute différence, même inférieure à la marge
            // d'Armijo, révèle un fournisseur non déterministe ou deux
            // formulations distinctes : ce n'est pas une infaisabilité.
            if (std::bit_cast<std::uint64_t>(trial_evaluation.value) !=
                std::bit_cast<std::uint64_t>(trial_value.value)) {
                throw std::runtime_error(
                    "contrat d'objectif rompu : value() et value_and_gradient() "
                    "retournent des valeurs différentes au même point");
            }
            return {true, line_step, std::move(trial), std::move(displacement),
                    std::move(trial_evaluation)};
        }
        line_step *= options.backtracking_factor;
    }
    return {};
}

struct FiniteDifferenceEstimate {
    bool checked{false};
    double derivative{0.0};
};

FiniteDifferenceEstimate finite_difference_direction(const OptimizationObjective& objective,
                                                     std::span<const double> variables,
                                                     std::span<const VariableBounds> bounds,
                                                     std::span<const double> direction,
                                                     double relative_step, double reference_scale) {
    const double direction_norm = infinity_norm(direction);
    if (!(direction_norm > 0.0)) {
        return {};
    }

    double forward_room = std::numeric_limits<double>::infinity();
    double backward_room = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < variables.size(); ++index) {
        if (direction[index] > 0.0) {
            forward_room =
                std::min(forward_room, (bounds[index].upper - variables[index]) / direction[index]);
            backward_room = std::min(backward_room,
                                     (variables[index] - bounds[index].lower) / direction[index]);
        } else if (direction[index] < 0.0) {
            forward_room = std::min(forward_room,
                                    (variables[index] - bounds[index].lower) / -direction[index]);
            backward_room = std::min(backward_room,
                                     (bounds[index].upper - variables[index]) / -direction[index]);
        }
    }
    forward_room = std::max(0.0, forward_room);
    backward_room = std::max(0.0, backward_room);
    if (!(forward_room > 0.0) && !(backward_room > 0.0)) {
        return {};
    }

    const ScalarObjective line_objective =
        [&](std::span<const double> line_variable) -> ObjectiveValue {
        std::vector<double> trial(variables.size());
        for (std::size_t index = 0; index < trial.size(); ++index) {
            trial[index] = std::clamp(variables[index] + line_variable[0] * direction[index],
                                      bounds[index].lower, bounds[index].upper);
        }
        return objective.value(trial);
    };
    const std::array<VariableBounds, 1U> line_bounds{{{-backward_room, forward_room}}};
    FiniteDifferenceObjectiveOptions difference_options;
    difference_options.variables = {{relative_step, reference_scale / direction_norm}};
    const FiniteDifferenceObjective line_difference(line_objective, line_bounds,
                                                    difference_options);
    constexpr std::array<double, 1U> origin{0.0};
    const ObjectiveEvaluation estimate = line_difference.value_and_gradient(origin);
    if (!estimate.is_feasible()) {
        return {};
    }
    return {true, estimate.gradient[0]};
}

std::pair<double, double> naca_camber_and_slope(const Naca4Shape& shape, double fraction) {
    if (shape.maximum_camber == 0.0) {
        return {0.0, 0.0};
    }
    const double position = shape.camber_position;
    if (fraction <= position) {
        const double denominator = position * position;
        return {
            shape.maximum_camber * (2.0 * position * fraction - fraction * fraction) / denominator,
            2.0 * shape.maximum_camber * (position - fraction) / denominator};
    }
    const double complement = 1.0 - position;
    const double denominator = complement * complement;
    return {shape.maximum_camber *
                ((1.0 - 2.0 * position) + 2.0 * position * fraction - fraction * fraction) /
                denominator,
            2.0 * shape.maximum_camber * (position - fraction) / denominator};
}

}  // namespace

void BoundedLbfgsOptions::validate() const {
    if (maximum_iterations == 0U || history_size == 0U || maximum_line_search_steps == 0U ||
        !(projected_gradient_tolerance > 0.0) || !(relative_step_tolerance > 0.0) ||
        !(armijo_coefficient > 0.0 && armijo_coefficient < 1.0) ||
        !(backtracking_factor > 0.0 && backtracking_factor < 1.0) ||
        !(minimum_step > 0.0 && minimum_step <= 1.0) ||
        !std::isfinite(projected_gradient_tolerance) || !std::isfinite(relative_step_tolerance) ||
        !std::isfinite(armijo_coefficient) || !std::isfinite(backtracking_factor) ||
        !std::isfinite(minimum_step)) {
        throw std::invalid_argument("options L-BFGS bornées invalides");
    }
}

OptimizationResult minimize_bounded_lbfgs(const OptimizationObjective& objective,
                                          std::span<const double> initial_variables,
                                          std::span<const VariableBounds> bounds,
                                          const BoundedLbfgsOptions& options,
                                          const AcceptedDesignObserver& on_accept) {
    if (!objective) {
        throw std::invalid_argument("objectif d'optimisation vide");
    }
    validate_problem(initial_variables, bounds);
    options.validate();

    OptimizationResult result;
    result.variables = project_variables(initial_variables, bounds);
    result.evaluation = objective.value_and_gradient(result.variables);
    ++result.evaluation_count;
    ++result.value_and_gradient_evaluation_count;
    validate_evaluation(result.evaluation, result.variables.size());
    if (!result.evaluation.is_feasible()) {
        ++result.infeasible_evaluation_count;
        throw std::runtime_error("point initial infaisable pour l'objectif d'optimisation");
    }
    if (on_accept) {
        on_accept(0U, result.variables, result.evaluation.value);
    }
    std::vector<LbfgsPair> lbfgs_history;
    FreeVariableMask previous_free_variables;
    bool has_previous_free_variables = false;

    for (std::size_t iteration = 0; iteration < options.maximum_iterations; ++iteration) {
        const FreeVariableMask free_variables =
            free_variable_mask(result.variables, result.evaluation.gradient, bounds);
        if (has_previous_free_variables && free_variables != previous_free_variables) {
            lbfgs_history.clear();
        }
        const std::vector<double> active_gradient =
            projected_gradient(result.variables, result.evaluation.gradient, bounds);
        const double gradient_norm = infinity_norm(active_gradient);
        result.history.push_back({iteration, result.evaluation.value, gradient_norm, 0.0});
        if (gradient_norm <= options.projected_gradient_tolerance) {
            result.status = OptimizationStatus::ConvergedProjectedGradient;
            result.iteration_count = iteration;
            return result;
        }

        bool uses_quasi_newton_history = !lbfgs_history.empty();
        std::vector<double> direction = lbfgs_direction(active_gradient, lbfgs_history);
        for (std::size_t index = 0; index < direction.size(); ++index) {
            const double tolerance = bound_tolerance(result.variables[index], bounds[index]);
            const bool points_outside_lower =
                result.variables[index] <= bounds[index].lower + tolerance &&
                direction[index] < 0.0;
            const bool points_outside_upper =
                result.variables[index] >= bounds[index].upper - tolerance &&
                direction[index] > 0.0;
            if (!free_variables[index] || points_outside_lower || points_outside_upper) {
                direction[index] = 0.0;
            }
        }
        if (!(dot_product(result.evaluation.gradient, direction) < 0.0)) {
            lbfgs_history.clear();
            uses_quasi_newton_history = false;
            for (std::size_t index = 0; index < direction.size(); ++index) {
                direction[index] = -active_gradient[index];
            }
        }

        LineSearchAttempt accepted = armijo_projected_line_search(
            objective, result.variables, result.evaluation, bounds, direction, options, result);
        if (!accepted.accepted && uses_quasi_newton_history) {
            lbfgs_history.clear();
            for (std::size_t index = 0; index < direction.size(); ++index) {
                direction[index] = -active_gradient[index];
            }
            accepted = armijo_projected_line_search(objective, result.variables, result.evaluation,
                                                    bounds, direction, options, result);
        }
        if (!accepted.accepted) {
            result.status = OptimizationStatus::LineSearchFailed;
            result.iteration_count = iteration;
            return result;
        }

        std::vector<double> gradient_difference(result.variables.size());
        for (std::size_t index = 0; index < gradient_difference.size(); ++index) {
            gradient_difference[index] =
                accepted.evaluation.gradient[index] - result.evaluation.gradient[index];
        }
        const FreeVariableMask accepted_free_variables =
            free_variable_mask(accepted.variables, accepted.evaluation.gradient, bounds);
        if (accepted_free_variables != free_variables) {
            lbfgs_history.clear();
        } else {
            for (std::size_t index = 0; index < gradient_difference.size(); ++index) {
                if (!free_variables[index]) {
                    accepted.displacement[index] = 0.0;
                    gradient_difference[index] = 0.0;
                }
            }
            const double curvature = dot_product(accepted.displacement, gradient_difference);
            const double curvature_scale =
                infinity_norm(accepted.displacement) * infinity_norm(gradient_difference);
            if (curvature > 0.0 && curvature > 1.0e-12 * curvature_scale) {
                if (lbfgs_history.size() == options.history_size) {
                    lbfgs_history.erase(lbfgs_history.begin());
                }
                lbfgs_history.push_back(
                    {accepted.displacement, gradient_difference, 1.0 / curvature});
            }
        }
        const double relative_step = bound_scaled_step_norm(accepted.displacement, bounds);
        result.variables = std::move(accepted.variables);
        result.evaluation = std::move(accepted.evaluation);
        result.history.back().accepted_step = accepted.step;
        result.iteration_count = iteration + 1U;
        if (on_accept) {
            on_accept(result.iteration_count, result.variables, result.evaluation.value);
        }
        previous_free_variables = accepted_free_variables;
        has_previous_free_variables = true;

        const std::vector<double> accepted_projected_gradient =
            projected_gradient(result.variables, result.evaluation.gradient, bounds);
        const double accepted_gradient_norm = infinity_norm(accepted_projected_gradient);
        if (accepted_gradient_norm <= options.projected_gradient_tolerance) {
            result.history.push_back(
                {iteration + 1U, result.evaluation.value, accepted_gradient_norm, 0.0});
            result.status = OptimizationStatus::ConvergedProjectedGradient;
            return result;
        }
        if (relative_step <= options.relative_step_tolerance) {
            result.history.push_back(
                {iteration + 1U, result.evaluation.value, accepted_gradient_norm, 0.0});
            result.status = OptimizationStatus::StagnatedStep;
            return result;
        }
    }
    const auto final_gradient =
        projected_gradient(result.variables, result.evaluation.gradient, bounds);
    result.history.push_back(
        {options.maximum_iterations, result.evaluation.value, infinity_norm(final_gradient), 0.0});
    result.status = OptimizationStatus::MaximumIterations;
    return result;
}

OptimizationResult minimize_bounded_lbfgs(const DifferentiableObjective& objective,
                                          std::span<const double> initial_variables,
                                          std::span<const VariableBounds> bounds,
                                          const BoundedLbfgsOptions& options) {
    if (!objective) {
        throw std::invalid_argument("objectif d'optimisation vide");
    }
    return minimize_bounded_lbfgs(adapt_differentiable_objective(objective), initial_variables,
                                  bounds, options);
}

void GradientCheckOptions::validate() const {
    if (!(relative_step > 0.0) || !(absolute_tolerance >= 0.0) || !(relative_tolerance >= 0.0) ||
        !std::isfinite(relative_step) || !std::isfinite(absolute_tolerance) ||
        !std::isfinite(relative_tolerance)) {
        throw std::invalid_argument("options de vérification de gradient invalides");
    }
}

GradientCheckResult check_objective_gradient(const OptimizationObjective& objective,
                                             std::span<const double> variables,
                                             std::span<const VariableBounds> bounds,
                                             const GradientCheckOptions& options) {
    if (!objective) {
        throw std::invalid_argument("objectif de vérification vide");
    }
    validate_problem(variables, bounds);
    options.validate();
    if (!variables_are_feasible(variables, bounds)) {
        throw std::invalid_argument("point de vérification du gradient hors des bornes");
    }
    const std::vector<double> base_variables(variables.begin(), variables.end());
    const ObjectiveEvaluation base = objective.value_and_gradient(base_variables);
    validate_evaluation(base, base_variables.size());
    if (!base.is_feasible()) {
        throw std::runtime_error("point de vérification infaisable pour l'objectif");
    }

    GradientCheckResult result;
    result.passed = true;
    result.entries.resize(base_variables.size());
    for (std::size_t index = 0; index < base_variables.size(); ++index) {
        const double analytic = base.gradient[index];
        if (bounds[index].lower == bounds[index].upper) {
            result.entries[index].analytic = analytic;
            continue;
        }
        std::vector<double> direction(base_variables.size(), 0.0);
        direction[index] = 1.0;
        const double reference_scale = std::max(1.0, std::abs(base_variables[index]));
        const auto estimate = finite_difference_direction(
            objective, base_variables, bounds, direction, options.relative_step, reference_scale);
        if (!estimate.checked) {
            throw std::runtime_error("variable libre impossible à différencier numériquement");
        }
        const double finite_difference = estimate.derivative;
        const double absolute_error = std::abs(analytic - finite_difference);
        const double relative_error =
            absolute_error / std::max({1.0, std::abs(analytic), std::abs(finite_difference)});
        result.entries[index] = {true, analytic, finite_difference, absolute_error, relative_error};
        ++result.checked_count;
        result.maximum_absolute_error = std::max(result.maximum_absolute_error, absolute_error);
        result.maximum_relative_error = std::max(result.maximum_relative_error, relative_error);
        result.passed = result.passed && (absolute_error <= options.absolute_tolerance ||
                                          relative_error <= options.relative_tolerance);
    }
    return result;
}

GradientCheckResult check_objective_gradient(const DifferentiableObjective& objective,
                                             std::span<const double> variables,
                                             std::span<const VariableBounds> bounds,
                                             const GradientCheckOptions& options) {
    if (!objective) {
        throw std::invalid_argument("objectif de vérification vide");
    }
    return check_objective_gradient(adapt_differentiable_objective(objective), variables, bounds,
                                    options);
}

DirectionalGradientCheckResult check_objective_gradient_direction(
    const OptimizationObjective& objective, std::span<const double> variables,
    std::span<const VariableBounds> bounds, std::span<const double> direction,
    const GradientCheckOptions& options) {
    if (!objective) {
        throw std::invalid_argument("objectif de vérification vide");
    }
    validate_problem(variables, bounds);
    options.validate();
    if (direction.size() != variables.size()) {
        throw std::invalid_argument("direction de vérification de taille invalide");
    }
    for (const double component : direction) {
        if (!std::isfinite(component)) {
            throw std::invalid_argument("direction de vérification non finie");
        }
    }
    if (!variables_are_feasible(variables, bounds)) {
        throw std::invalid_argument("point de vérification du gradient hors des bornes");
    }
    const std::vector<double> base_variables(variables.begin(), variables.end());
    const ObjectiveEvaluation base = objective.value_and_gradient(base_variables);
    validate_evaluation(base, base_variables.size());
    if (!base.is_feasible()) {
        throw std::runtime_error("point de vérification infaisable pour l'objectif");
    }
    const double direction_norm = infinity_norm(direction);
    if (!(direction_norm > 0.0)) {
        throw std::invalid_argument("direction nulle ou bloquée par les bornes");
    }
    std::vector<double> normalized_direction(direction.begin(), direction.end());
    for (double& component : normalized_direction) {
        component /= direction_norm;
    }
    double directional_reference_scale = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < normalized_direction.size(); ++index) {
        const double magnitude = std::abs(normalized_direction[index]);
        if (magnitude > 0.0) {
            directional_reference_scale =
                std::min(directional_reference_scale,
                         std::max(1.0, std::abs(base_variables[index])) / magnitude);
        }
    }
    const auto estimate =
        finite_difference_direction(objective, base_variables, bounds, normalized_direction,
                                    options.relative_step, directional_reference_scale);
    if (!estimate.checked) {
        throw std::invalid_argument("direction nulle ou bloquée par les bornes");
    }
    const double analytic = dot_product(base.gradient, normalized_direction);
    const double absolute_error = std::abs(analytic - estimate.derivative);
    const double relative_error =
        absolute_error / std::max({1.0, std::abs(analytic), std::abs(estimate.derivative)});
    const bool passed = absolute_error <= options.absolute_tolerance ||
                        relative_error <= options.relative_tolerance;
    return {passed, analytic, estimate.derivative, absolute_error, relative_error};
}

DirectionalGradientCheckResult check_objective_gradient_direction(
    const DifferentiableObjective& objective, std::span<const double> variables,
    std::span<const VariableBounds> bounds, std::span<const double> direction,
    const GradientCheckOptions& options) {
    if (!objective) {
        throw std::invalid_argument("objectif de vérification vide");
    }
    return check_objective_gradient_direction(adapt_differentiable_objective(objective), variables,
                                              bounds, direction, options);
}

void Naca4Shape::validate() const {
    const bool camber_position_valid = maximum_camber == 0.0
                                           ? camber_position >= 0.0 && camber_position <= 1.0
                                           : camber_position > 0.0 && camber_position < 1.0;
    const bool trailing_edge_valid =
        trailing_edge == NacaTrailingEdge::Open || trailing_edge == NacaTrailingEdge::Closed;
    if (!std::isfinite(origin_x) || !std::isfinite(origin_y) || !(chord > 0.0) ||
        !std::isfinite(chord) || !(maximum_camber >= 0.0 && maximum_camber < 0.2) ||
        !std::isfinite(camber_position) || !camber_position_valid ||
        !(thickness > 0.0 && thickness < 0.5) || !std::isfinite(angle_of_attack_radians) ||
        !std::isfinite(angle_pivot_chord_fraction) ||
        !(angle_pivot_chord_fraction >= 0.0 && angle_pivot_chord_fraction <= 1.0) ||
        !trailing_edge_valid) {
        throw std::invalid_argument("paramètres NACA 4 chiffres invalides");
    }
}

Vec2 naca4_surface_point(const Naca4Shape& shape, double chord_fraction, NacaSurfaceSide side) {
    shape.validate();
    if (!(chord_fraction >= 0.0 && chord_fraction <= 1.0) || !std::isfinite(chord_fraction)) {
        throw std::invalid_argument("abscisse NACA hors de [0,1]");
    }
    if (side != NacaSurfaceSide::Upper && side != NacaSurfaceSide::Lower) {
        throw std::invalid_argument("face NACA inconnue");
    }
    const auto [camber, slope] = naca_camber_and_slope(shape, chord_fraction);
    const double trailing_coefficient =
        shape.trailing_edge == NacaTrailingEdge::Closed ? -0.1036 : -0.1015;
    const double x = chord_fraction;
    const double thickness = 5.0 * shape.thickness *
                             (0.2969 * std::sqrt(x) - 0.1260 * x - 0.3516 * x * x +
                              0.2843 * x * x * x + trailing_coefficient * x * x * x * x);
    const double theta = std::atan(slope);
    const double sign = side == NacaSurfaceSide::Upper ? 1.0 : -1.0;
    const double local_x = x - sign * thickness * std::sin(theta);
    const double local_y = camber + sign * thickness * std::cos(theta);
    const double cosine = std::cos(shape.angle_of_attack_radians);
    const double sine = std::sin(shape.angle_of_attack_radians);
    const double pivot = shape.angle_pivot_chord_fraction;
    return {shape.origin_x + shape.chord * (pivot + cosine * (local_x - pivot) - sine * local_y),
            shape.origin_y + shape.chord * (sine * (local_x - pivot) + cosine * local_y)};
}

std::vector<Vec2> sample_naca4_contour(const Naca4Shape& shape, std::size_t points_per_side) {
    shape.validate();
    if (points_per_side < 3U) {
        throw std::invalid_argument("au moins trois points NACA par face sont requis");
    }
    std::vector<Vec2> contour;
    contour.reserve(2U * points_per_side - 1U);
    const double denominator = static_cast<double>(points_per_side - 1U);
    for (std::size_t index = 0; index < points_per_side; ++index) {
        const double angle = std::numbers::pi * static_cast<double>(index) / denominator;
        const double fraction = 0.5 * (1.0 + std::cos(angle));
        contour.push_back(naca4_surface_point(shape, fraction, NacaSurfaceSide::Upper));
    }
    const std::size_t lower_end =
        shape.trailing_edge == NacaTrailingEdge::Closed ? points_per_side - 1U : points_per_side;
    for (std::size_t index = 1U; index < lower_end; ++index) {
        const double angle = std::numbers::pi * static_cast<double>(index) / denominator;
        const double fraction = 0.5 * (1.0 - std::cos(angle));
        contour.push_back(naca4_surface_point(shape, fraction, NacaSurfaceSide::Lower));
    }
    return contour;
}

}  // namespace pde
