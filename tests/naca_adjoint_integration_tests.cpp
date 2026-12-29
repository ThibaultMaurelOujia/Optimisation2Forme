#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include "naca_optimization.hpp"
#include "pde/optimization/finite_difference_objective.hpp"
#include "pde/optimization/shape_optimization.hpp"

#ifndef PDE_TEST_GMSH_EXECUTABLE
#error "PDE_TEST_GMSH_EXECUTABLE doit désigner le Gmsh trouvé par CMake"
#endif

#ifndef PDE_TEST_NACA_ADJOINT_GEO
#error "PDE_TEST_NACA_ADJOINT_GEO doit désigner le petit canal paramétré"
#endif

namespace {

class TemporaryDirectory {
   public:
    TemporaryDirectory() {
        const auto temporary_root = pde::app::naca_optimization_temporary_root();
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        for (std::size_t attempt = 0U; attempt < 100U; ++attempt) {
            const auto candidate =
                temporary_root /
                ("pde-naca-adjoint-test-" + std::to_string(tick) + "-" + std::to_string(attempt));
            std::error_code error;
            if (std::filesystem::create_directory(candidate, error)) {
                path_ = candidate;
                return;
            }
            if (error && error != std::errc::file_exists) {
                throw std::system_error(error, "création du dossier temporaire impossible");
            }
        }
        throw std::runtime_error("aucun dossier temporaire unique disponible");
    }

    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;

    ~TemporaryDirectory() {
        std::error_code error;
        static_cast<void>(std::filesystem::remove_all(path_, error));
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

   private:
    std::filesystem::path path_;
};

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_adjoint_matches_independent_cold_solves(pde::app::NacaBackend backend,
                                                  pde::app::AdjointBackend adjoint_backend) {
    const TemporaryDirectory temporary;
    pde::app::NacaFlowOptimizationOptions options;
    options.backend = backend;
    options.adjoint_backend = adjoint_backend;
    options.gmsh_executable = PDE_TEST_GMSH_EXECUTABLE;
    options.geometry_path = PDE_TEST_NACA_ADJOINT_GEO;
    options.work_directory = temporary.path() / "adjoint";
    options.resolution_factor = 0.5;
    options.mach_number = 0.25;
    options.angle_of_attack_degrees = 0.7;
    options.dynamic_viscosity = 0.7;
    options.target_lift_coefficient = 0.4;
    options.lift_penalty_weight = 5.0e-3;
    options.stationary.maximum_steps = 16'000U;
    options.stationary.sampling_interval_steps = 20U;
    options.stationary.stability_window_size = 3U;
    options.stationary.residual_tolerance = 1.0e-10;
    options.stationary.lift_stability_tolerance = 1.0e-9;
    options.stationary.drag_stability_tolerance = 1.0e-9;
    options.maximum_evaluations = 2U;
    options.retain_primal_for_adjoint = true;

    pde::app::NacaFlowObjective adjoint(options);
    const auto initial = pde::app::normalize_naca_design({0.02, 0.4, 0.12});
    const pde::ObjectiveValue baseline = adjoint.evaluate(initial);
    require(baseline.is_feasible(), "le champ direct du canal n'a pas convergé");

    pde::FiniteDifferenceObjectiveOptions partial_options;
    partial_options.variables.assign(initial.size(), {1.0e-3, 1.0});
    const pde::ObjectiveEvaluation gradient = adjoint.evaluate_adjoint(initial, partial_options);
    require(gradient.is_feasible() && gradient.gradient.size() == initial.size(),
            "gradient adjoint du canal invalide");
    require(gradient.value == baseline.value,
            "le gradient adjoint ne restitue pas la valeur directe mise en cache");
    require(adjoint.statistics().attempted_evaluation_count == 1U,
            "le gradient adjoint a relancé une résolution stationnaire");

    pde::BoundedLbfgsOptions optimizer_options;
    optimizer_options.maximum_iterations = 1U;
    optimizer_options.projected_gradient_tolerance = 1.0e-8;
    const pde::OptimizationObjective objective(
        adjoint.as_scalar_objective(), [&](std::span<const double> design) {
            if (std::equal(design.begin(), design.end(), initial.begin(), initial.end())) {
                return gradient;
            }
            return adjoint.evaluate_adjoint(design, partial_options);
        });
    const auto bounds = pde::app::normalized_naca_design_bounds();
    const auto optimization =
        pde::minimize_bounded_lbfgs(objective, initial, bounds, optimizer_options);
    require(optimization.iteration_count == 1U && !optimization.history.empty() &&
                optimization.history.front().accepted_step > 0.0 &&
                optimization.evaluation.value < gradient.value,
            "aucun pas Armijo adjoint n'a diminué l'objectif CFD");
    require(adjoint.statistics().attempted_evaluation_count == 2U,
            "le pas adjoint accepté doit réutiliser son champ direct");
    std::ifstream diagnostics(options.work_directory / "adjoint.csv");
    std::string line;
    require(static_cast<bool>(std::getline(diagnostics, line)) &&
                line.find("linear_relative_residual") != std::string::npos &&
                line.find("shape_meshes") != std::string::npos,
            "en-tête des diagnostics adjoints incomplet");
    require(static_cast<bool>(std::getline(diagnostics, line)) &&
                line.starts_with("1,1,feasible,") &&
                static_cast<bool>(std::getline(diagnostics, line)) &&
                line.starts_with("2,2,feasible,") && !std::getline(diagnostics, line),
            "les deux résolutions adjointes doivent être journalisées");
    std::cout << std::setprecision(10) << "Armijo adjoint : J=" << gradient.value << " -> "
              << optimization.evaluation.value << ", solves CFD=2\n";

    options.work_directory = temporary.path() / "reference";
    // Le contrôle directionnel évalue également le centre de son stencil.
    options.maximum_evaluations = 2U * initial.size() + 3U;
    // Sur CUDA, comparer le gradient à des marches indépendantes du même
    // schéma sur CPU, y compris les perturbations de forme.
    if (backend == pde::app::NacaBackend::Cuda) options.backend = pde::app::NacaBackend::VolumeCpu;
    options.adjoint_backend = pde::app::AdjointBackend::Cpu;
    options.retain_primal_for_adjoint = false;
    pde::app::NacaFlowObjective reference(options);

    // Oracle indépendant : chaque perturbation converge depuis le champ amont.
    constexpr double oracle_step = 2.0e-3;
    constexpr double relative_tolerance = 5.0e-3;
    for (std::size_t variable = 0U; variable < initial.size(); ++variable) {
        auto lower = initial;
        auto upper = initial;
        lower[variable] -= oracle_step;
        upper[variable] += oracle_step;
        const pde::ObjectiveValue lower_value = reference.evaluate(lower);
        const pde::ObjectiveValue upper_value = reference.evaluate(upper);
        require(lower_value.is_feasible() && upper_value.is_feasible(),
                "un calcul perturbé de référence n'a pas convergé");
        const double expected =
            (upper_value.value - lower_value.value) / (upper[variable] - lower[variable]);
        require(std::isfinite(expected) && std::abs(expected) > 1.0e-3,
                "la sensibilité de référence doit être non triviale");
        const double actual = gradient.gradient[variable];
        const double relative_error = std::abs(actual - expected) / std::abs(expected);
        std::cout << std::setprecision(10) << "variable " << variable << " - adjoint " << actual
                  << ", oracle " << expected << ", écart relatif " << relative_error << '\n';
        require(std::isfinite(actual) && relative_error <= relative_tolerance,
                "le gradient adjoint du canal diverge de l'oracle stationnaire");
    }
    const pde::OptimizationObjective oracle(
        [&](std::span<const double> x) {
            const auto v = reference.evaluate(x);
            if (std::equal(x.begin(), x.end(), initial.begin(), initial.end()))
                require(v.is_feasible() && std::abs(v.value - baseline.value) < 1e-8,
                        "valeurs directes différentes au point de base");
            return v;
        },
        [&](std::span<const double> x) {
            require(std::equal(x.begin(), x.end(), initial.begin(), initial.end()),
                    "point de référence modifié");
            return gradient;
        });
    const auto directional = pde::check_objective_gradient_direction(
        oracle, initial, bounds, std::array<double, 3>{1., -0.5, 0.25},
        {oracle_step, 1e-7, relative_tolerance});
    std::cout << "Contrôle directionnel : adjoint " << directional.analytic << ", oracle "
              << directional.finite_difference << ", écart relatif " << directional.relative_error
              << '\n';
    require(directional.passed && directional.absolute_error <=
                                      relative_tolerance * std::abs(directional.finite_difference),
            "gradient directionnel incohérent sur le canal");
    require(reference.statistics().feasible_evaluation_count == options.maximum_evaluations,
            "l'oracle ne compte pas les résolutions stationnaires attendues");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        using pde::app::AdjointBackend;
        using pde::app::NacaBackend;
        const std::string_view mode = argc == 1 ? "cpu" : argv[1];
        const bool cuda = mode == "cuda" || mode == "cuda-adjoint";
        require(argc <= 2 && (mode == "cpu" || mode == "volume-cpu" || cuda), "moteur inconnu");
        test_adjoint_matches_independent_cold_solves(
            cuda            ? NacaBackend::Cuda
            : mode == "cpu" ? NacaBackend::Cpu
                            : NacaBackend::VolumeCpu,
            mode == "cuda-adjoint" ? AdjointBackend::Cuda : AdjointBackend::Cpu);
        std::cout << "[OK] adjoint stationnaire et différences finies sur le canal laminaire\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ÉCHEC] " << error.what() << '\n';
        return 1;
    }
}
