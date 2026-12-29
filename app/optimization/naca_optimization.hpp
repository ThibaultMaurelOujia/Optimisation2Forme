#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "pde/numerics/stationary_convergence.hpp"
#include "pde/optimization/finite_difference_objective.hpp"
#include "pde/optimization/objective.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace pde::app {

inline constexpr std::size_t naca_design_variable_count = 3U;
using NormalizedNacaDesign = std::array<double, naca_design_variable_count>;

// Le suffixe `_norm` fait partie du contrat : les dérivées sont exprimées
// dans les trois coordonnées optimisées de [0,1]^3.
inline constexpr std::string_view naca_optimization_result_csv_header =
    "status,iterations,objective,m_norm,p_norm,t_norm,maximum_camber,camber_position,"
    "thickness_ratio,gradient_m_norm,gradient_p_norm,gradient_t_norm,optimizer_value_calls,"
    "optimizer_value_gradient_calls";

struct NacaPhysicalDesign {
    double maximum_camber{0.02};
    double camber_position{0.4};
    double thickness_ratio{0.12};

    void validate() const;
};

[[nodiscard]] std::array<VariableBounds, naca_design_variable_count>
normalized_naca_design_bounds();
[[nodiscard]] NormalizedNacaDesign normalize_naca_design(const NacaPhysicalDesign& design);
[[nodiscard]] NacaPhysicalDesign denormalize_naca_design(std::span<const double> normalized_design);

[[nodiscard]] double naca_aerodynamic_objective(double drag_coefficient, double lift_coefficient,
                                                double target_lift_coefficient,
                                                double lift_penalty_weight);

[[nodiscard]] std::filesystem::path naca_optimization_temporary_root();

struct FreeFormOptions {
    NacaPhysicalDesign reference{};
    std::size_t controls_per_side{10U};
    double max_displacement{0.03};

    void validate() const;
};

// Cpu conserve le schéma historique. Les deux autres chemins utilisent
// le même opérateur volumique sur une couche de profondeur unité.
enum class NacaBackend { Cpu, VolumeCpu, Cuda };
enum class AdjointBackend { Cpu, Cuda };

struct NacaFlowOptimizationOptions {
    NacaBackend backend{NacaBackend::Cpu};
    AdjointBackend adjoint_backend{AdjointBackend::Cpu};
    std::filesystem::path gmsh_executable{"gmsh"};
    std::filesystem::path geometry_path;
    // Un dossier neuf sous le répertoire temporaire du système est obligatoire.
    // Sur macOS, les anciens chemins sous /private/tmp restent acceptés.
    std::filesystem::path work_directory;
    double resolution_factor{1.0};
    double wall_resolution_factor{0.0};
    double geometry_angle_degrees{0.0};

    IdealGas gas{};
    double freestream_density{1.225};
    double freestream_pressure{101325.0};
    double mach_number{0.2};
    double angle_of_attack_degrees{2.5};
    double dynamic_viscosity{1.8e-5};
    double prandtl_number{0.72};
    double reference_length{1.0};

    double target_lift_coefficient{0.2};
    double lift_penalty_weight{10.0};
    // Barrières conservatrices, évaluées avant la construction du solveur.
    double minimum_quadrilateral_quality{0.2};
    double maximum_internal_nonorthogonality_degrees{75.0};
    double maximum_internal_skewness{2.0};
    double maximum_internal_expansion_ratio{3.0};
    StationaryConvergenceOptions stationary{};
    std::size_t maximum_evaluations{200U};
    bool retain_primal_for_adjoint{false};
    std::optional<FreeFormOptions> free_form;

    [[nodiscard]] std::vector<VariableBounds> design_bounds() const;
    [[nodiscard]] std::vector<double> initial_variables(const NacaPhysicalDesign& initial) const;

    void validate() const;
    [[nodiscard]] PrimitiveState freestream() const;
};

struct NacaFlowObjectiveStatistics {
    std::size_t attempted_evaluation_count{0U};
    std::size_t feasible_evaluation_count{0U};
    std::size_t infeasible_evaluation_count{0U};
};

class EvaluationBudgetExceeded : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

// Objectif scalaire CFD séquentiel. Chaque point construit un maillage et un
// solveur neufs, initialisés par l'état amont uniforme. Aucun warm-start n'est
// appliqué implicitement entre deux formes.
class NacaFlowObjective {
   public:
    explicit NacaFlowObjective(NacaFlowOptimizationOptions options);
    ~NacaFlowObjective();

    NacaFlowObjective(const NacaFlowObjective&) = delete;
    NacaFlowObjective& operator=(const NacaFlowObjective&) = delete;
    NacaFlowObjective(NacaFlowObjective&&) noexcept;
    NacaFlowObjective& operator=(NacaFlowObjective&&) noexcept;

    [[nodiscard]] ObjectiveValue evaluate(std::span<const double> normalized_design);
    [[nodiscard]] ObjectiveEvaluation evaluate_adjoint(
        std::span<const double> normalized_design,
        const FiniteDifferenceObjectiveOptions& shape_difference_options);
    // Journal des seuls points réellement retenus, y compris si le gradient
    // a nécessité d'autres évaluations par différences finies.
    void record_accepted(std::size_t iteration, std::span<const double> design, double objective);
    [[nodiscard]] ScalarObjective as_scalar_objective();
    [[nodiscard]] NacaFlowObjectiveStatistics statistics() const noexcept;
    [[nodiscard]] const std::filesystem::path& work_directory() const noexcept;

   private:
    struct Implementation;
    std::unique_ptr<Implementation> implementation_;
};

}  // namespace pde::app
