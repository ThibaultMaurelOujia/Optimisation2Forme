#include "pde/optimization/objective.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace pde {
namespace {

bool valid_status(ObjectiveEvaluationStatus status) noexcept {
    return status == ObjectiveEvaluationStatus::Feasible ||
           status == ObjectiveEvaluationStatus::Infeasible;
}

void validate_variables(std::span<const double> variables) {
    for (const double variable : variables) {
        if (!std::isfinite(variable)) {
            throw std::invalid_argument("variable non finie pour l'objectif d'optimisation");
        }
    }
}

void validate_value(const ObjectiveValue& result) {
    if (!valid_status(result.status) || (result.is_feasible() && !std::isfinite(result.value))) {
        throw std::runtime_error("valeur ou statut d'objectif invalide");
    }
}

void validate_evaluation(const ObjectiveEvaluation& result, std::size_t variable_count) {
    if (!valid_status(result.status)) {
        throw std::runtime_error("statut d'objectif différentiable invalide");
    }
    if (!result.is_feasible()) {
        return;
    }
    if (!std::isfinite(result.value) || result.gradient.size() != variable_count) {
        throw std::runtime_error("évaluation d'objectif différentiable invalide");
    }
    for (const double derivative : result.gradient) {
        if (!std::isfinite(derivative)) {
            throw std::runtime_error("gradient d'objectif non fini");
        }
    }
}

std::vector<std::uint64_t> cache_key(std::span<const double> variables) {
    std::vector<std::uint64_t> key;
    key.reserve(variables.size());
    for (const double variable : variables) {
        key.push_back(std::bit_cast<std::uint64_t>(variable));
    }
    return key;
}

struct LegacyObjectiveCache {
    explicit LegacyObjectiveCache(DifferentiableObjective objective_in)
        : objective(std::move(objective_in)) {}

    [[nodiscard]] ObjectiveEvaluation evaluate(std::span<const double> variables) {
        const auto key = cache_key(variables);
        if (last_key.has_value() && *last_key == key) {
            return last_evaluation;
        }
        ObjectiveEvaluation evaluation = objective(variables);
        last_key = key;
        last_evaluation = evaluation;
        return evaluation;
    }

    DifferentiableObjective objective;
    std::optional<std::vector<std::uint64_t>> last_key;
    ObjectiveEvaluation last_evaluation;
};

}  // namespace

void VariableBounds::validate() const {
    if (!std::isfinite(lower) || !std::isfinite(upper) || lower > upper) {
        throw std::invalid_argument("bornes de variable invalides");
    }
}

OptimizationObjective::OptimizationObjective(ScalarObjective value_function,
                                             DifferentiableObjective value_and_gradient_function)
    : value_function_(std::move(value_function)),
      value_and_gradient_function_(std::move(value_and_gradient_function)) {
    if (!value_function_ || !value_and_gradient_function_) {
        throw std::invalid_argument("fonctions d'objectif d'optimisation incomplètes");
    }
}

ObjectiveValue OptimizationObjective::value(std::span<const double> variables) const {
    if (!value_function_) {
        throw std::invalid_argument("objectif d'optimisation vide");
    }
    validate_variables(variables);
    const ObjectiveValue result = value_function_(variables);
    validate_value(result);
    return result;
}

ObjectiveEvaluation OptimizationObjective::value_and_gradient(
    std::span<const double> variables) const {
    if (!value_and_gradient_function_) {
        throw std::invalid_argument("objectif d'optimisation vide");
    }
    validate_variables(variables);
    const ObjectiveEvaluation result = value_and_gradient_function_(variables);
    validate_evaluation(result, variables.size());
    return result;
}

OptimizationObjective::operator bool() const noexcept {
    return static_cast<bool>(value_function_) && static_cast<bool>(value_and_gradient_function_);
}

OptimizationObjective adapt_differentiable_objective(DifferentiableObjective objective) {
    if (!objective) {
        throw std::invalid_argument("objectif différentiable vide");
    }
    auto cache = std::make_shared<LegacyObjectiveCache>(std::move(objective));
    return OptimizationObjective{
        [cache](std::span<const double> variables) {
            const ObjectiveEvaluation evaluation = cache->evaluate(variables);
            return ObjectiveValue{evaluation.value, evaluation.status};
        },
        [cache](std::span<const double> variables) { return cache->evaluate(variables); }};
}

}  // namespace pde
