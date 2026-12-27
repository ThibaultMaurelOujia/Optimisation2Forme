#include <array>
#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pde/optimization/finite_difference_objective.hpp"
#include "pde/optimization/shape_optimization.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(double actual, double expected, double tolerance, const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + " (attendu=" + std::to_string(expected) +
                                 ", obtenu=" + std::to_string(actual) + ")");
    }
}

pde::FiniteDifferenceObjective make_exponential_objective(double relative_step,
                                                          pde::VariableBounds bounds) {
    pde::FiniteDifferenceObjectiveOptions options;
    options.variables = {{relative_step, 1.0}};
    const std::array<pde::VariableBounds, 1U> all_bounds{bounds};
    return pde::FiniteDifferenceObjective{[](std::span<const double> variables) {
                                              return pde::ObjectiveValue{std::exp(variables[0])};
                                          },
                                          all_bounds, options};
}

double exponential_derivative_error(double relative_step, double variable,
                                    pde::VariableBounds bounds) {
    const auto objective = make_exponential_objective(relative_step, bounds);
    const std::array<double, 1U> variables{variable};
    const auto evaluation = objective.value_and_gradient(variables);
    require(evaluation.is_feasible(), "le stencil exponentiel est déclaré infaisable");
    return std::abs(evaluation.gradient[0] - std::exp(variable));
}

double observed_order(double coarse_error, double fine_error) {
    require(coarse_error > 0.0 && fine_error > 0.0, "erreur nulle pendant la mesure d'ordre");
    return std::log(coarse_error / fine_error) / std::log(2.0);
}

void require_second_order(double error_epsilon, double error_half, double error_quarter,
                          const std::string& stencil) {
    const double first_order = observed_order(error_epsilon, error_half);
    const double second_order = observed_order(error_half, error_quarter);
    require(first_order > 1.8 && first_order < 2.2 && second_order > 1.8 && second_order < 2.2,
            "le stencil " + stencil + " n'atteint pas l'ordre deux sur epsilon/2/4");
    std::cout << "  ordre " << stencil << " : " << first_order << " puis " << second_order << '\n';
}

void test_armijo_uses_scalar_values_for_rejected_trials() {
    std::size_t value_calls = 0U;
    std::size_t value_and_gradient_calls = 0U;
    std::vector<double> differentiated_points;
    const pde::OptimizationObjective objective{
        [&](std::span<const double> variables) {
            ++value_calls;
            return pde::ObjectiveValue{50.0 * variables[0] * variables[0]};
        },
        [&](std::span<const double> variables) {
            ++value_and_gradient_calls;
            differentiated_points.push_back(variables[0]);
            return pde::ObjectiveEvaluation{50.0 * variables[0] * variables[0],
                                            {100.0 * variables[0]}};
        }};
    const std::array<double, 1U> initial{1.0};
    const std::array<pde::VariableBounds, 1U> bounds{{{-2.0, 2.0}}};
    pde::BoundedLbfgsOptions options;
    options.maximum_iterations = 1U;
    const auto result = pde::minimize_bounded_lbfgs(objective, initial, bounds, options);

    require(result.status == pde::OptimizationStatus::MaximumIterations,
            "le test d'un pas Armijo s'est terminé avec un statut inattendu");
    require(value_calls == 7U && value_and_gradient_calls == 2U,
            "le coût valeur/gradient attendu de la recherche Armijo a changé");
    require(value_and_gradient_calls == 2U && differentiated_points.size() == 2U,
            "Armijo n'a pas différentié uniquement le départ et le point accepté");
    require(differentiated_points[0] == 1.0 && differentiated_points[1] != -2.0,
            "un point rejeté par Armijo a été différentié");
    require(result.value_evaluation_count == value_calls &&
                result.value_and_gradient_evaluation_count == value_and_gradient_calls &&
                result.evaluation_count == value_calls + value_and_gradient_calls,
            "les compteurs d'évaluation séparés sont incohérents");
    std::cout << "  coût Armijo : " << value_calls << " valeurs, " << value_and_gradient_calls
              << " gradients\n";
}

void test_armijo_rejects_inconsistent_objective_contract() {
    const pde::OptimizationObjective objective{
        [](std::span<const double> variables) {
            return pde::ObjectiveValue{variables[0] * variables[0]};
        },
        [](std::span<const double> variables) {
            double value = variables[0] * variables[0];
            if (variables[0] == 0.0) {
                value = std::nextafter(value, 1.0);
            }
            return pde::ObjectiveEvaluation{value, {2.0 * variables[0]}};
        }};
    const std::array<double, 1U> initial{1.0};
    const std::array<pde::VariableBounds, 1U> bounds{{{-2.0, 2.0}}};
    pde::BoundedLbfgsOptions options;
    options.maximum_iterations = 1U;

    bool rejected = false;
    try {
        static_cast<void>(pde::minimize_bounded_lbfgs(objective, initial, bounds, options));
    } catch (const std::runtime_error& error) {
        rejected = std::string{error.what()}.find("contrat d'objectif rompu") != std::string::npos;
    }
    require(rejected,
            "Armijo accepte ou backtracke deux valeurs différentes au même point candidat");
}

void test_legacy_adapter_is_cached_and_compatible() {
    std::size_t legacy_calls = 0U;
    const pde::DifferentiableObjective legacy = [&](std::span<const double> variables) {
        ++legacy_calls;
        const double error = variables[0] - 0.25;
        return pde::ObjectiveEvaluation{error * error, {2.0 * error}};
    };
    const pde::OptimizationObjective objective = pde::adapt_differentiable_objective(legacy);
    const std::array<double, 1U> point{0.75};
    const auto value = objective.value(point);
    const auto evaluation = objective.value_and_gradient(point);
    const auto repeated = objective.value(point);
    require(value.is_feasible() && evaluation.is_feasible() && repeated.is_feasible(),
            "l'adaptateur historique a changé la faisabilité");
    require_near(value.value, evaluation.value, 0.0,
                 "l'adaptateur historique retourne deux valeurs différentes");
    require(legacy_calls == 1U,
            "l'adaptateur historique n'a pas réutilisé son évaluation complète");

    const std::array<double, 1U> initial{0.9};
    const std::array<pde::VariableBounds, 1U> bounds{{{-1.0, 1.0}}};
    const auto result = pde::minimize_bounded_lbfgs(legacy, initial, bounds);
    require(result.status == pde::OptimizationStatus::ConvergedProjectedGradient,
            "l'ancienne API DifferentiableObjective n'est plus compatible");
    require_near(result.variables[0], 0.25, 1.0e-10, "l'adaptateur historique change l'optimum");

    std::size_t signed_zero_calls = 0U;
    const auto signed_zero =
        pde::adapt_differentiable_objective([&](std::span<const double> variables) {
            ++signed_zero_calls;
            const double objective_value = std::signbit(variables[0]) ? -1.0 : 1.0;
            return pde::ObjectiveEvaluation{objective_value, {0.0}};
        });
    const std::array<double, 1U> negative_zero{-0.0};
    const std::array<double, 1U> positive_zero{0.0};
    require_near(signed_zero.value(negative_zero).value, -1.0, 0.0,
                 "le cache perd le signe binaire de zéro");
    require_near(signed_zero.value(positive_zero).value, 1.0, 0.0,
                 "les deux représentations binaires de zéro collisionnent");
    require(signed_zero_calls == 2U, "le cache binaire confond -0 et +0");
}

void test_infeasible_armijo_trials_trigger_backtracking() {
    std::size_t infeasible_values = 0U;
    std::size_t value_and_gradient_calls = 0U;
    const auto feasible = [](double variable) { return variable <= 0.5; };
    const pde::OptimizationObjective objective{
        [&](std::span<const double> variables) {
            if (!feasible(variables[0])) {
                ++infeasible_values;
                return pde::ObjectiveValue::infeasible();
            }
            const double error = variables[0] - 0.8;
            return pde::ObjectiveValue{error * error};
        },
        [&](std::span<const double> variables) {
            ++value_and_gradient_calls;
            if (!feasible(variables[0])) {
                return pde::ObjectiveEvaluation::infeasible();
            }
            const double error = variables[0] - 0.8;
            return pde::ObjectiveEvaluation{error * error, {2.0 * error}};
        }};
    const std::array<double, 1U> initial{0.0};
    const std::array<pde::VariableBounds, 1U> bounds{{{-1.0, 1.0}}};
    pde::BoundedLbfgsOptions options;
    options.maximum_iterations = 1U;
    const auto result = pde::minimize_bounded_lbfgs(objective, initial, bounds, options);

    require(result.status == pde::OptimizationStatus::MaximumIterations,
            "le backtracking infaisable n'a pas trouvé de pas admissible");
    require_near(result.variables[0], 0.4, 1.0e-15,
                 "le premier point faisable du backtracking n'a pas été accepté");
    require(infeasible_values == 2U && result.infeasible_evaluation_count == 2U,
            "les essais infaisables d'Armijo ne sont pas comptés explicitement");
    require(value_and_gradient_calls == 2U, "un essai infaisable a déclenché un gradient coûteux");
}

void test_infeasible_gradient_candidate_also_triggers_backtracking() {
    std::size_t infeasible_gradients = 0U;
    const pde::OptimizationObjective objective{
        [](std::span<const double> variables) {
            const double error = variables[0] - 0.8;
            return pde::ObjectiveValue{error * error};
        },
        [&](std::span<const double> variables) {
            if (variables[0] > 0.5) {
                ++infeasible_gradients;
                return pde::ObjectiveEvaluation::infeasible();
            }
            const double error = variables[0] - 0.8;
            return pde::ObjectiveEvaluation{error * error, {2.0 * error}};
        }};
    const std::array<double, 1U> initial{0.0};
    const std::array<pde::VariableBounds, 1U> bounds{{{-1.0, 1.0}}};
    pde::BoundedLbfgsOptions options;
    options.maximum_iterations = 1U;
    const auto result = pde::minimize_bounded_lbfgs(objective, initial, bounds, options);

    require(result.status == pde::OptimizationStatus::MaximumIterations,
            "une infaisabilité du gradient a interrompu la recherche linéaire");
    require_near(result.variables[0], 0.4, 1.0e-15,
                 "Armijo n'a pas reculé après un gradient candidat infaisable");
    require(infeasible_gradients == 2U && result.infeasible_evaluation_count == 2U,
            "les gradients candidats infaisables ne sont pas comptés");
}

void test_centered_and_bound_stencils_are_second_order() {
    constexpr double epsilon = 4.0e-2;
    const pde::VariableBounds bounds{-1.0, 1.0};
    require_second_order(exponential_derivative_error(epsilon, 0.2, bounds),
                         exponential_derivative_error(0.5 * epsilon, 0.2, bounds),
                         exponential_derivative_error(0.25 * epsilon, 0.2, bounds), "centré");
    require_second_order(exponential_derivative_error(epsilon, bounds.lower, bounds),
                         exponential_derivative_error(0.5 * epsilon, bounds.lower, bounds),
                         exponential_derivative_error(0.25 * epsilon, bounds.lower, bounds),
                         "avant à la borne inférieure");
    require_second_order(exponential_derivative_error(epsilon, bounds.upper, bounds),
                         exponential_derivative_error(0.5 * epsilon, bounds.upper, bounds),
                         exponential_derivative_error(0.25 * epsilon, bounds.upper, bounds),
                         "arrière à la borne supérieure");
}

void test_gradient_checks_use_relevant_scale_and_implicit_feasibility() {
    const pde::OptimizationObjective separated_scales{
        [](std::span<const double> variables) {
            return pde::ObjectiveValue{variables[1] * variables[1] * variables[1]};
        },
        [](std::span<const double> variables) {
            return pde::ObjectiveEvaluation{variables[1] * variables[1] * variables[1],
                                            {0.0, 3.0 * variables[1] * variables[1]}};
        }};
    const std::array<double, 2U> variables{1.0e12, 0.0};
    const std::array<pde::VariableBounds, 2U> bounds{{{1.0e12, 1.0e12}, {-1.0, 1.0}}};
    const auto scale_check = pde::check_objective_gradient(separated_scales, variables, bounds);
    require(scale_check.passed && scale_check.checked_count == 1U,
            "une grande variable fixe contamine le pas d'une petite variable");
    require(std::abs(scale_check.entries[1].finite_difference) < 1.0e-10,
            "le pas du gradient-check n'est pas relatif à la variable contrôlée");

    const pde::OptimizationObjective implicit_domain{
        [](std::span<const double> point) {
            return point[0] < 0.0 ? pde::ObjectiveValue::infeasible()
                                  : pde::ObjectiveValue{std::pow(1.0 + point[0], 3.0)};
        },
        [](std::span<const double> point) {
            if (point[0] < 0.0) {
                return pde::ObjectiveEvaluation::infeasible();
            }
            return pde::ObjectiveEvaluation{std::pow(1.0 + point[0], 3.0),
                                            {3.0 * std::pow(1.0 + point[0], 2.0)}};
        }};
    const std::array<double, 1U> boundary_point{0.0};
    const std::array<pde::VariableBounds, 1U> implicit_bounds{{{-1.0, 1.0}}};
    const auto feasibility_check =
        pde::check_objective_gradient(implicit_domain, boundary_point, implicit_bounds);
    require(feasibility_check.passed,
            "le gradient-check ne replie pas un stencil implicitement infaisable");
}

void test_per_variable_steps_normalization_and_cache() {
    std::vector<std::vector<double>> evaluated_points;
    pde::FiniteDifferenceObjectiveOptions options;
    options.variables = {{1.0e-2, 1.0}, {2.0e-2, 1.0}};
    const std::array<pde::VariableBounds, 2U> bounds{{{-1.0, 1.0}, {-1.0, 1.0}}};
    const pde::FiniteDifferenceObjective finite_difference{
        [&](std::span<const double> normalized) {
            evaluated_points.emplace_back(normalized.begin(), normalized.end());
            const double physical_first = 2.0 + 3.0 * normalized[0];
            const double physical_second = -1.0 + 0.5 * normalized[1];
            return pde::ObjectiveValue{std::sin(physical_first) +
                                       physical_second * physical_second};
        },
        bounds, options};
    const std::array<double, 2U> normalized{0.2, -0.3};

    const auto first_value = finite_difference.value(normalized);
    const auto repeated_value = finite_difference.value(normalized);
    const auto first_evaluation = finite_difference.value_and_gradient(normalized);
    const auto repeated_evaluation = finite_difference.value_and_gradient(normalized);
    require(first_value.is_feasible() && repeated_value.is_feasible() &&
                first_evaluation.is_feasible() && repeated_evaluation.is_feasible(),
            "l'objectif normalisé est déclaré infaisable");
    const double physical_first = 2.0 + 3.0 * normalized[0];
    const double physical_second = -1.0 + 0.5 * normalized[1];
    require_near(first_evaluation.gradient[0], 3.0 * std::cos(physical_first), 5.0e-4,
                 "la règle de chaîne d'une variable normalisée est incorrecte");
    require_near(first_evaluation.gradient[1], physical_second, 1.0e-12,
                 "le gradient de la seconde variable normalisée est incorrect");
    require(first_evaluation.gradient == repeated_evaluation.gradient,
            "le cache change le gradient répété");

    const auto statistics = finite_difference.statistics();
    require(statistics.underlying_evaluation_count == 5U && evaluated_points.size() == 5U,
            "le cache n'a pas limité deux gradients 2D aux cinq points uniques");
    require(statistics.scalar_request_count == 12U && statistics.cache_hit_count == 7U,
            "les statistiques du cache déterministe sont incohérentes");
    require_near(evaluated_points[1][0] - normalized[0], 1.0e-2, 1.0e-15,
                 "le pas relatif de la première variable n'est pas appliqué");
    require_near(evaluated_points[3][1] - normalized[1], 2.0e-2, 1.0e-15,
                 "le pas relatif de la seconde variable n'est pas appliqué");

    pde::FiniteDifferenceObjectiveOptions bounded_cache_options;
    bounded_cache_options.variables = {{1.0e-2, 1.0}};
    bounded_cache_options.maximum_cache_entries = 2U;
    const std::array<pde::VariableBounds, 1U> cache_bounds{{{-2.0, 2.0}}};
    const pde::FiniteDifferenceObjective bounded_cache{
        [](std::span<const double> point) { return pde::ObjectiveValue{point[0]}; }, cache_bounds,
        bounded_cache_options};
    for (const double point : std::array<double, 5U>{0.0, 1.0, 2.0, 0.0, 0.0}) {
        const std::array<double, 1U> variable{point};
        static_cast<void>(bounded_cache.value(variable));
    }
    const auto bounded_statistics = bounded_cache.statistics();
    require(bounded_statistics.underlying_evaluation_count == 4U &&
                bounded_statistics.cache_hit_count == 1U &&
                bounded_statistics.cache_eviction_count == 2U,
            "l'éviction FIFO du cache borné n'est pas déterministe");
}

void test_representable_offsets_and_narrow_shifted_bounds() {
    pde::FiniteDifferenceObjectiveOptions difference_options;
    difference_options.variables = {{3.0e-16, 1.0}};
    const std::array<pde::VariableBounds, 1U> large_bounds{{{1.0e16 - 100.0, 1.0e16 + 100.0}}};
    const pde::FiniteDifferenceObjective finite_difference{
        [](std::span<const double> variables) { return pde::ObjectiveValue{variables[0]}; },
        large_bounds, difference_options};
    const std::array<double, 1U> large_point{1.0e16};
    const auto large_evaluation = finite_difference.value_and_gradient(large_point);
    require(large_evaluation.is_feasible(), "un pas arrondi à l'ULP est déclaré infaisable");
    require_near(large_evaluation.gradient[0], 1.0, 1.0e-14,
                 "le dénominateur ignore le déplacement flottant effectivement représenté");
    const auto bound_gradient = [&](pde::VariableBounds bounds, double point) {
        const std::array<pde::VariableBounds, 1U> all_bounds{bounds};
        const pde::FiniteDifferenceObjective objective{
            [](std::span<const double> variables) { return pde::ObjectiveValue{variables[0]}; },
            all_bounds, difference_options};
        const std::array<double, 1U> variables{point};
        const auto evaluation = objective.value_and_gradient(variables);
        require(evaluation.is_feasible(), "le stencil unilatéral proche de l'ULP est infaisable");
        return evaluation.gradient[0];
    };
    require_near(bound_gradient({1.0e16, 1.0e16 + 100.0}, 1.0e16), 1.0, 1.0e-14,
                 "le stencil avant proche de l'ULP est instable");
    require_near(bound_gradient({1.0e16 - 100.0, 1.0e16}, 1.0e16), 1.0, 1.0e-14,
                 "le stencil arrière proche de l'ULP est instable");

    constexpr double lower = 1.0e12;
    const double upper = lower + 1.0e-2;
    const std::array<pde::VariableBounds, 1U> shifted_bounds{{{lower, upper}}};
    const std::array<double, 1U> initial{{lower + 5.0e-3}};
    const pde::OptimizationObjective shifted_objective{
        [](std::span<const double> variables) { return pde::ObjectiveValue{variables[0] - lower}; },
        [](std::span<const double> variables) {
            return pde::ObjectiveEvaluation{variables[0] - lower, {1.0}};
        }};
    const auto result = pde::minimize_bounded_lbfgs(shifted_objective, initial, shifted_bounds);
    require(result.status == pde::OptimizationStatus::ConvergedProjectedGradient,
            "la boîte étroite décalée ne converge pas vers sa borne active");
    require_near(result.variables[0], lower, 0.0,
                 "la tolérance d'ensemble actif bloque un point intérieur");

    const double translated_upper = lower + 1.0;
    const double translated_target = lower + 0.2;
    const std::array<pde::VariableBounds, 1U> translated_bounds{{{lower, translated_upper}}};
    const std::array<double, 1U> translated_initial{{lower + 0.5}};
    const pde::OptimizationObjective translated_quadratic{
        [=](std::span<const double> variables) {
            const double error = variables[0] - translated_target;
            return pde::ObjectiveValue{error * error};
        },
        [=](std::span<const double> variables) {
            const double error = variables[0] - translated_target;
            return pde::ObjectiveEvaluation{error * error, {2.0 * error}};
        }};
    const auto translated_result =
        pde::minimize_bounded_lbfgs(translated_quadratic, translated_initial, translated_bounds);
    require(translated_result.status == pde::OptimizationStatus::ConvergedProjectedGradient,
            "le critère de pas dépend encore de la translation des variables");
    require_near(translated_result.variables[0], translated_target, 5.0e-4,
                 "l'optimiseur translaté stagne avant son optimum intérieur");
}

void test_finite_difference_handles_implicit_feasibility_and_fixed_bounds() {
    pde::FiniteDifferenceObjectiveOptions options;
    options.variables = {{1.0e-2, 1.0}, {1.0e-2, 1.0}};
    const std::array<pde::VariableBounds, 2U> bounds{{{-1.0, 1.0}, {0.4, 0.4}}};
    const pde::FiniteDifferenceObjective one_sided{
        [](std::span<const double> variables) {
            if (variables[0] < 0.0) {
                return pde::ObjectiveValue::infeasible();
            }
            return pde::ObjectiveValue{std::pow(1.0 + variables[0], 3.0) + variables[1]};
        },
        bounds, options};
    const std::array<double, 2U> variables{0.0, 0.4};
    const auto evaluation = one_sided.value_and_gradient(variables);
    require(evaluation.is_feasible(),
            "le stencil n'a pas contourné le côté implicitement infaisable");
    require_near(evaluation.gradient[0], 3.0 - 2.0e-4, 2.0e-12,
                 "le stencil avant à trois points implicite est incorrect");
    require_near(evaluation.gradient[1], 0.0, 0.0,
                 "une variable fixée par ses bornes possède un gradient projeté non nul");

    const std::array<pde::VariableBounds, 1U> isolated_bounds{{{-1.0, 1.0}}};
    pde::FiniteDifferenceObjectiveOptions isolated_options;
    isolated_options.variables = {{1.0e-2, 1.0}};
    const pde::FiniteDifferenceObjective isolated{
        [](std::span<const double> point) {
            return point[0] == 0.0 ? pde::ObjectiveValue{1.0} : pde::ObjectiveValue::infeasible();
        },
        isolated_bounds, isolated_options};
    const std::array<double, 1U> isolated_point{0.0};
    require(!isolated.value_and_gradient(isolated_point).is_feasible(),
            "un point sans stencil faisable a produit un faux gradient");
}

void test_invalid_finite_difference_options_are_rejected() {
    pde::FiniteDifferenceObjectiveOptions options;
    options.variables = {{0.0, 1.0}};
    const std::array<pde::VariableBounds, 1U> bounds{{{-1.0, 1.0}}};
    bool rejected = false;
    try {
        static_cast<void>(pde::FiniteDifferenceObjective{
            [](std::span<const double>) { return pde::ObjectiveValue{0.0}; }, bounds, options});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "un pas relatif nul a été accepté");

    options.variables = {{1.0e-3, 0.0}};
    rejected = false;
    try {
        static_cast<void>(pde::FiniteDifferenceObjective{
            [](std::span<const double>) { return pde::ObjectiveValue{0.0}; }, bounds, options});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "une échelle de variable nulle a été acceptée");
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, void (*)()>> tests{
        {"Armijo sépare valeur et gradient", test_armijo_uses_scalar_values_for_rejected_trials},
        {"Armijo refuse un objectif incohérent",
         test_armijo_rejects_inconsistent_objective_contract},
        {"adaptateur historique mémorisé", test_legacy_adapter_is_cached_and_compatible},
        {"backtracking des points infaisables", test_infeasible_armijo_trials_trigger_backtracking},
        {"backtracking des gradients infaisables",
         test_infeasible_gradient_candidate_also_triggers_backtracking},
        {"ordre deux centré et aux bornes", test_centered_and_bound_stencils_are_second_order},
        {"échelles et faisabilité du gradient-check",
         test_gradient_checks_use_relevant_scale_and_implicit_feasibility},
        {"pas relatifs, normalisation et cache", test_per_variable_steps_normalization_and_cache},
        {"ULP et boîte étroite décalée", test_representable_offsets_and_narrow_shifted_bounds},
        {"faisabilité implicite et borne fixe",
         test_finite_difference_handles_implicit_feasibility_and_fixed_bounds},
        {"options de différences finies invalides",
         test_invalid_finite_difference_options_are_rejected}};
    std::size_t failures = 0U;
    for (const auto& [name, test] : tests) {
        try {
            test();
            std::cout << "[OK] " << name << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "[ECHEC] " << name << " : " << error.what() << '\n';
        }
    }
    std::cout << tests.size() - failures << '/' << tests.size() << " tests réussis\n";
    return failures == 0U ? 0 : 1;
}
