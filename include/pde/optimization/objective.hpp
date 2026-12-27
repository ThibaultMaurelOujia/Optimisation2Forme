#pragma once

#include <functional>
#include <span>
#include <vector>

namespace pde {

struct VariableBounds {
    double lower{0.0};
    double upper{0.0};

    void validate() const;
};

enum class ObjectiveEvaluationStatus { Feasible, Infeasible };

struct ObjectiveValue {
    double value{0.0};
    ObjectiveEvaluationStatus status{ObjectiveEvaluationStatus::Feasible};

    [[nodiscard]] bool is_feasible() const noexcept {
        return status == ObjectiveEvaluationStatus::Feasible;
    }

    [[nodiscard]] static ObjectiveValue infeasible() noexcept {
        return {0.0, ObjectiveEvaluationStatus::Infeasible};
    }
};

struct ObjectiveEvaluation {
    double value{0.0};
    std::vector<double> gradient;
    ObjectiveEvaluationStatus status{ObjectiveEvaluationStatus::Feasible};

    [[nodiscard]] bool is_feasible() const noexcept {
        return status == ObjectiveEvaluationStatus::Feasible;
    }

    [[nodiscard]] static ObjectiveEvaluation infeasible() {
        return {0.0, {}, ObjectiveEvaluationStatus::Infeasible};
    }
};

using ScalarObjective = std::function<ObjectiveValue(std::span<const double> variables)>;
using DifferentiableObjective =
    std::function<ObjectiveEvaluation(std::span<const double> variables)>;

// Contrat hors boucle chaude. Une recherche linéaire appelle value() pour les
// essais, puis value_and_gradient() uniquement au point qu'elle souhaite
// accepter. Lorsqu'ils sont faisables au même point, les deux chemins doivent
// retourner une valeur scalaire identique bit à bit. Une infaisabilité attendue
// doit être retournée explicitement ; les exceptions restent réservées aux
// erreurs de contrat ou d'implémentation.
class OptimizationObjective {
   public:
    OptimizationObjective() = default;
    OptimizationObjective(ScalarObjective value_function,
                          DifferentiableObjective value_and_gradient_function);

    [[nodiscard]] ObjectiveValue value(std::span<const double> variables) const;
    [[nodiscard]] ObjectiveEvaluation value_and_gradient(std::span<const double> variables) const;
    [[nodiscard]] explicit operator bool() const noexcept;

   private:
    ScalarObjective value_function_;
    DifferentiableObjective value_and_gradient_function_;
};

// Compatibilité avec l'ancien callback monolithique. L'adaptateur mémorise
// la représentation binaire de chaque vecteur afin que value_and_gradient()
// qui suit un value() accepté ne réévalue pas le callback historique.
[[nodiscard]] OptimizationObjective adapt_differentiable_objective(
    DifferentiableObjective objective);

}  // namespace pde
