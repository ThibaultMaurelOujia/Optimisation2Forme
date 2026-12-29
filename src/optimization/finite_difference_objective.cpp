#include "pde/optimization/finite_difference_objective.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace pde {
namespace {

bool valid_status(ObjectiveEvaluationStatus status) noexcept {
    return status == ObjectiveEvaluationStatus::Feasible ||
           status == ObjectiveEvaluationStatus::Infeasible;
}

void validate_scalar_result(const ObjectiveValue& result) {
    if (!valid_status(result.status)) {
        throw std::runtime_error("statut d'objectif scalaire invalide");
    }
    if (result.is_feasible() && !std::isfinite(result.value)) {
        throw std::runtime_error("valeur d'objectif faisable non finie");
    }
}

enum class DifferenceStencil { Centered, Forward, Backward };

// MSVC 19.35 ne compile pas le type local utilisé dans le retour de la lambda.
struct ScalarSample {
    double offset{0.0};
    double value{0.0};
};

std::vector<std::uint64_t> cache_key(std::span<const double> variables) {
    std::vector<std::uint64_t> key;
    key.reserve(variables.size());
    for (const double variable : variables) {
        key.push_back(std::bit_cast<std::uint64_t>(variable));
    }
    return key;
}

}  // namespace

struct FiniteDifferenceObjective::Implementation {
    Implementation(ScalarObjective objective_in, std::span<const VariableBounds> bounds_in,
                   FiniteDifferenceObjectiveOptions options_in)
        : objective(std::move(objective_in)),
          bounds(bounds_in.begin(), bounds_in.end()),
          options(std::move(options_in)) {}

    void validate_variables(std::span<const double> variables) const {
        if (variables.size() != bounds.size()) {
            throw std::invalid_argument(
                "dimension invalide pour l'objectif par différences finies");
        }
        for (const double variable : variables) {
            if (!std::isfinite(variable)) {
                throw std::invalid_argument("variable non finie pour les différences finies");
            }
        }
    }

    [[nodiscard]] bool variables_are_bounded(std::span<const double> variables) const noexcept {
        for (std::size_t index = 0; index < variables.size(); ++index) {
            if (variables[index] < bounds[index].lower || variables[index] > bounds[index].upper) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] ObjectiveValue cached_value(std::span<const double> variables) {
        ++statistics.scalar_request_count;
        const auto key = cache_key(variables);
        const auto found = cache.find(key);
        if (found != cache.end()) {
            ++statistics.cache_hit_count;
            return found->second;
        }
        ObjectiveValue result = objective(variables);
        ++statistics.underlying_evaluation_count;
        validate_scalar_result(result);
        if (!result.is_feasible()) {
            result = ObjectiveValue::infeasible();
        }
        if (cache.size() == options.maximum_cache_entries) {
            cache.erase(cache_insertion_order.front());
            cache_insertion_order.pop_front();
            ++statistics.cache_eviction_count;
        }
        cache.emplace(key, result);
        cache_insertion_order.push_back(key);
        return result;
    }

    [[nodiscard]] std::optional<double> stencil_derivative(std::span<const double> variables,
                                                           const ObjectiveValue& base,
                                                           std::size_t variable_index, double step,
                                                           DifferenceStencil stencil) {
        const double variable = variables[variable_index];
        const auto sample_at = [&](double requested_offset) -> std::optional<ScalarSample> {
            std::vector<double> point(variables.begin(), variables.end());
            point[variable_index] = variable + requested_offset;
            if (point[variable_index] == variable ||
                point[variable_index] < bounds[variable_index].lower ||
                point[variable_index] > bounds[variable_index].upper) {
                return std::nullopt;
            }
            const ObjectiveValue result = cached_value(point);
            if (!result.is_feasible()) {
                return std::nullopt;
            }
            return ScalarSample{point[variable_index] - variable, result.value};
        };
        const auto derivative_from = [&](const ScalarSample& first,
                                         const ScalarSample& second) -> std::optional<double> {
            const long double first_offset = static_cast<long double>(first.offset);
            const long double second_offset = static_cast<long double>(second.offset);
            if (first.offset == second.offset || first.offset == 0.0 || second.offset == 0.0) {
                return std::nullopt;
            }
            const long double first_weight =
                -second_offset / (first_offset * (first_offset - second_offset));
            const long double second_weight =
                -first_offset / (second_offset * (second_offset - first_offset));
            // La somme des trois poids de Lagrange est nulle. Soustraire la
            // valeur centrale avant la combinaison évite une annulation de
            // nombres O(f) lorsque les incréments sont proches de l'ULP.
            const long double derivative =
                first_weight *
                    (static_cast<long double>(first.value) - static_cast<long double>(base.value)) +
                second_weight *
                    (static_cast<long double>(second.value) - static_cast<long double>(base.value));
            if (!std::isfinite(derivative)) {
                throw std::runtime_error("dérivée par différences finies non finie");
            }
            return static_cast<double>(derivative);
        };

        if (stencil == DifferenceStencil::Centered) {
            const auto plus = sample_at(step);
            const auto minus = sample_at(-step);
            if (!plus.has_value() || !minus.has_value()) {
                return std::nullopt;
            }
            return derivative_from(*plus, *minus);
        } else if (stencil == DifferenceStencil::Forward) {
            const auto first = sample_at(step);
            const auto second = sample_at(2.0 * step);
            if (!first.has_value() || !second.has_value()) {
                return std::nullopt;
            }
            return derivative_from(*first, *second);
        }
        const auto first = sample_at(-step);
        const auto second = sample_at(-2.0 * step);
        if (!first.has_value() || !second.has_value()) {
            return std::nullopt;
        }
        return derivative_from(*first, *second);
    }

    [[nodiscard]] std::optional<double> component_derivative(std::span<const double> variables,
                                                             const ObjectiveValue& base,
                                                             std::size_t variable_index) {
        const double variable = variables[variable_index];
        const auto& variable_options = options.variables[variable_index];
        const double nominal_step = variable_options.relative_step *
                                    std::max(std::abs(variable), variable_options.reference_scale);
        double step = nominal_step;
        const double forward_room = bounds[variable_index].upper - variable;
        const double backward_room = variable - bounds[variable_index].lower;
        const bool nominal_stencil_fits = (step <= forward_room && step <= backward_room) ||
                                          2.0 * step <= forward_room || 2.0 * step <= backward_room;
        if (!nominal_stencil_fits) {
            step = std::min(step, 0.5 * std::max(forward_room, backward_room));
        }
        for (std::size_t reduction = 0U; reduction <= options.maximum_step_reductions;
             ++reduction) {
            if (!(step > 0.0) || !std::isfinite(step)) {
                break;
            }
            const bool centered_fits = step <= forward_room && step <= backward_room;
            const bool forward_fits = 2.0 * step <= forward_room;
            const bool backward_fits = 2.0 * step <= backward_room;

            if (centered_fits) {
                const auto derivative = stencil_derivative(variables, base, variable_index, step,
                                                           DifferenceStencil::Centered);
                if (derivative.has_value()) {
                    return derivative;
                }
            }

            const bool forward_first = forward_room >= backward_room;
            const auto try_one_sided = [&](DifferenceStencil stencil,
                                           bool fits) -> std::optional<double> {
                if (!fits) {
                    return std::nullopt;
                }
                return stencil_derivative(variables, base, variable_index, step, stencil);
            };
            const auto first = forward_first
                                   ? try_one_sided(DifferenceStencil::Forward, forward_fits)
                                   : try_one_sided(DifferenceStencil::Backward, backward_fits);
            if (first.has_value()) {
                return first;
            }
            const auto second = forward_first
                                    ? try_one_sided(DifferenceStencil::Backward, backward_fits)
                                    : try_one_sided(DifferenceStencil::Forward, forward_fits);
            if (second.has_value()) {
                return second;
            }

            step *= options.step_reduction_factor;
        }
        return std::nullopt;
    }

    ScalarObjective objective;
    std::vector<VariableBounds> bounds;
    FiniteDifferenceObjectiveOptions options;
    std::map<std::vector<std::uint64_t>, ObjectiveValue> cache;
    std::deque<std::vector<std::uint64_t>> cache_insertion_order;
    FiniteDifferenceCacheStatistics statistics;
};

void FiniteDifferenceVariableOptions::validate() const {
    if (!(relative_step > 0.0) || !std::isfinite(relative_step) || !(reference_scale > 0.0) ||
        !std::isfinite(reference_scale)) {
        throw std::invalid_argument("échelle ou pas relatif de différence finie invalide");
    }
}

void FiniteDifferenceObjectiveOptions::validate(std::size_t variable_count) const {
    if (variables.size() != variable_count || maximum_cache_entries == 0U ||
        !(step_reduction_factor > 0.0 && step_reduction_factor < 1.0) ||
        !std::isfinite(step_reduction_factor)) {
        throw std::invalid_argument("options d'objectif par différences finies invalides");
    }
    for (const auto& variable : variables) {
        variable.validate();
    }
}

FiniteDifferenceObjective::FiniteDifferenceObjective(ScalarObjective objective,
                                                     std::span<const VariableBounds> bounds,
                                                     FiniteDifferenceObjectiveOptions options) {
    if (!objective) {
        throw std::invalid_argument("objectif scalaire vide");
    }
    if (bounds.empty()) {
        throw std::invalid_argument("aucune variable pour les différences finies");
    }
    for (const auto& variable_bounds : bounds) {
        variable_bounds.validate();
    }
    options.validate(bounds.size());
    implementation_ =
        std::make_shared<Implementation>(std::move(objective), bounds, std::move(options));
}

ObjectiveValue FiniteDifferenceObjective::value(std::span<const double> variables) const {
    implementation_->validate_variables(variables);
    if (!implementation_->variables_are_bounded(variables)) {
        return ObjectiveValue::infeasible();
    }
    return implementation_->cached_value(variables);
}

ObjectiveEvaluation FiniteDifferenceObjective::value_and_gradient(
    std::span<const double> variables) const {
    implementation_->validate_variables(variables);
    if (!implementation_->variables_are_bounded(variables)) {
        return ObjectiveEvaluation::infeasible();
    }
    const ObjectiveValue base = implementation_->cached_value(variables);
    if (!base.is_feasible()) {
        return ObjectiveEvaluation::infeasible();
    }

    std::vector<double> gradient(variables.size(), 0.0);
    for (std::size_t index = 0; index < variables.size(); ++index) {
        if (implementation_->bounds[index].lower == implementation_->bounds[index].upper) {
            continue;
        }
        const auto derivative = implementation_->component_derivative(variables, base, index);
        if (!derivative.has_value()) {
            return ObjectiveEvaluation::infeasible();
        }
        gradient[index] = *derivative;
    }
    return {base.value, std::move(gradient), ObjectiveEvaluationStatus::Feasible};
}

OptimizationObjective FiniteDifferenceObjective::as_objective() const {
    const FiniteDifferenceObjective shared = *this;
    return OptimizationObjective{
        [shared](std::span<const double> variables) { return shared.value(variables); },
        [shared](std::span<const double> variables) {
            return shared.value_and_gradient(variables);
        }};
}

FiniteDifferenceCacheStatistics FiniteDifferenceObjective::statistics() const noexcept {
    return implementation_->statistics;
}

void FiniteDifferenceObjective::reset_cache() {
    implementation_->cache.clear();
    implementation_->cache_insertion_order.clear();
    implementation_->statistics = {};
}

}  // namespace pde
