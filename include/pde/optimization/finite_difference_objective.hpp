#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "pde/optimization/objective.hpp"

namespace pde {

struct FiniteDifferenceVariableOptions {
    double relative_step{1.0e-4};
    double reference_scale{1.0};

    void validate() const;
};

struct FiniteDifferenceObjectiveOptions {
    // Une configuration par variable. Le pas vaut
    // relative_step * max(abs(variable), reference_scale). Pour une variable
    // déjà normalisée, reference_scale=1 conserve le calcul dans cet espace.
    std::vector<FiniteDifferenceVariableOptions> variables;
    std::size_t maximum_step_reductions{8U};
    std::size_t maximum_cache_entries{4096U};
    double step_reduction_factor{0.5};

    void validate(std::size_t variable_count) const;
};

struct FiniteDifferenceCacheStatistics {
    std::size_t scalar_request_count{0U};
    std::size_t underlying_evaluation_count{0U};
    std::size_t cache_hit_count{0U};
    std::size_t cache_eviction_count{0U};
};

// Objectif différentié totalement depuis des valeurs scalaires. Le cache est
// partagé par value(), value_and_gradient() et l'adaptateur retourné par
// as_objective(); son parcours ordonné rend les répétitions déterministes.
class FiniteDifferenceObjective {
   public:
    FiniteDifferenceObjective(ScalarObjective objective, std::span<const VariableBounds> bounds,
                              FiniteDifferenceObjectiveOptions options);

    [[nodiscard]] ObjectiveValue value(std::span<const double> variables) const;
    [[nodiscard]] ObjectiveEvaluation value_and_gradient(std::span<const double> variables) const;
    [[nodiscard]] OptimizationObjective as_objective() const;
    [[nodiscard]] FiniteDifferenceCacheStatistics statistics() const noexcept;
    void reset_cache();

   private:
    struct Implementation;
    std::shared_ptr<Implementation> implementation_;
};

}  // namespace pde
