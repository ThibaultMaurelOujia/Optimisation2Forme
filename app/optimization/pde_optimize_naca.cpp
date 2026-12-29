#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "naca_optimization.hpp"
#include "optimization_cli_status.hpp"
#include "pde/core/parallel.hpp"
#include "pde/optimization/finite_difference_objective.hpp"
#include "pde/optimization/shape_optimization.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

#ifndef PDE_DEFAULT_NACA_GEO
#define PDE_DEFAULT_NACA_GEO "meshes/naca2412_multiblock.geo"
#endif

namespace {

enum class GradientMethod { FiniteDifference, Adjoint };

using pde::app::AdjointBackend;
using pde::app::NacaBackend;

constexpr std::array<std::pair<std::string_view, NacaBackend>, 3> backends{{
    {"cpu", NacaBackend::Cpu},
    {"volume-cpu", NacaBackend::VolumeCpu},
    {"cuda", NacaBackend::Cuda},
}};

NacaBackend parse_backend(std::string_view text) {
    for (const auto& [name, backend] : backends) {
        if (text == name) return backend;
    }
    throw std::invalid_argument("--backend attend cpu, volume-cpu ou cuda");
}

std::string_view backend_name(NacaBackend backend) {
    for (const auto& [name, value] : backends) {
        if (value == backend) return name;
    }
    throw std::invalid_argument("mode de calcul CFD inconnu");
}

struct CommandLine {
    pde::app::NacaFlowOptimizationOptions flow;
    pde::app::NacaPhysicalDesign initial_design{};
    GradientMethod gradient_method{GradientMethod::FiniteDifference};
    double finite_difference_step{1.0e-2};
    pde::BoundedLbfgsOptions optimizer;
    std::size_t threads{0U};
    bool help{false};
};

std::filesystem::path default_work_directory() {
    std::string suffix;
#if defined(__unix__) || defined(__APPLE__)
    suffix = std::to_string(static_cast<unsigned long long>(getpid()));
#else
    suffix = "run";
#endif
    const std::filesystem::path base =
        pde::app::naca_optimization_temporary_root() / ("pde-optimize-naca-" + suffix);
    if (!std::filesystem::exists(base)) {
        return base;
    }
    for (std::size_t attempt = 1U; attempt < 10000U; ++attempt) {
        const std::filesystem::path candidate = base.string() + "-" + std::to_string(attempt);
        if (!std::filesystem::exists(candidate)) {
            return candidate;
        }
    }
    throw std::runtime_error("aucun dossier de travail NACA temporaire disponible");
}

void print_help() {
    std::cout
        << "Usage: pde_optimize_naca [options]\n"
        << "  --gmsh <exécutable>       Gmsh explicite ou trouvé dans PATH\n"
        << "  --geometry <fichier.geo>  famille NACA multibloc paramétrée\n"
        << "  --work-directory <dir>   dossier neuf sous le répertoire temporaire du système\n"
        << "  --backend <mode>          CFD 2D cpu (défaut), monocouche volume-cpu ou cuda\n"
        << "  --adjoint-backend <mode>  système adjoint sur cpu (défaut) ou cuda\n"
        << "                            cuda exige --backend cuda et --gradient-method adjoint\n"
        << "                            L-BFGS reste sur CPU\n"
        << "  --threads <n>             threads OpenMP (0 automatique)\n"
        << "  --free-form <n>           3 à 100 contrôles par côté sur le NACA initial, défaut "
           "NACA "
           "m/p/t\n"
        << "  --max-displacement <r>    amplitude des contrôles en cordes dans ]0, 0.1] (défaut "
           "0.03)\n"
        << "  --resolution <facteur>    0.5 à 4 par demi-pas (défaut 1)\n"
        << "  --wall-resolution <r>     résolution tangentielle minimale en forme libre (auto)\n"
        << "  --mach <valeur>            Mach amont strictement positif (défaut 0.2)\n"
        << "  --angle-of-attack <deg>   incidence par orientation du flux (défaut 2.5)\n"
        << "  --viscosity <Pa.s>        viscosité dynamique constante NS (défaut 1.8e-5)\n"
        << "  --target-lift <CL>        portance cible (défaut 0.2)\n"
        << "  --lift-weight <poids>     poids de (CL-CLcible)^2 (défaut 10)\n"
        << "  --initial-m <valeur>      cambrure initiale [0,0.06] (défaut 0.02)\n"
        << "  --initial-p <valeur>      position initiale [0.2,0.7] (défaut 0.4)\n"
        << "  --initial-t <valeur>      épaisseur initiale [0.08,0.18] (défaut 0.12)\n"
        << "  --cfl <valeur>            CFL stationnaire explicite (défaut 0.4)\n"
        << "  --max-steps <n>           pas CFD par évaluation (défaut 100000)\n"
        << "  --sample-every <n>        intervalle du suivi stationnaire (défaut 20)\n"
        << "  --window <n>              fenêtre stable, au moins 2 (défaut 8)\n"
        << "  --residual-tolerance <r>  seuil du résidu adimensionné (défaut 1e-6)\n"
        << "  --load-tolerance <r>      étendue maximale de CL et CD (défaut 1e-4)\n"
        << "  --gradient-method <mode> finite-difference (défaut NACA) ou adjoint (défaut libre)\n"
        << "  --fd-step <r>             pas normalisé de forme, deux modes (défaut 1e-2)\n"
        << "  --max-evaluations <n>     budget dur de solves CFD (défaut 200)\n"
        << "  --max-iterations <n>      itérations L-BFGS (défaut 20)\n"
        << "  --max-line-search <n>     essais Armijo par direction (défaut 12)\n"
        << "  --gradient-tolerance <r>  seuil du gradient projeté (défaut 1e-4)\n"
        << "\nChaque évaluation repart à froid. Aucun warm-start inter-formes n'est appliqué.\n"
        << "Codes de sortie : 0 convergé, 3 arrêté sans convergence, 2 budget, 1 erreur.\n";
}

double parse_double(const std::string& text, std::string_view option) {
    std::size_t parsed = 0U;
    const double value = std::stod(text, &parsed);
    if (parsed != text.size() || !std::isfinite(value)) {
        throw std::invalid_argument("valeur numérique invalide après " + std::string{option});
    }
    return value;
}

std::size_t parse_size(const std::string& text, std::string_view option) {
    if (text.empty() || text.front() == '-') {
        throw std::invalid_argument("entier invalide après " + std::string{option});
    }
    std::size_t parsed = 0U;
    const unsigned long long value = std::stoull(text, &parsed);
    if (parsed != text.size() || value > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("entier invalide après " + std::string{option});
    }
    return static_cast<std::size_t>(value);
}

GradientMethod parse_gradient_method(std::string_view text) {
    if (text == "finite-difference") {
        return GradientMethod::FiniteDifference;
    }
    if (text == "adjoint") {
        return GradientMethod::Adjoint;
    }
    throw std::invalid_argument("--gradient-method attend finite-difference ou adjoint");
}

CommandLine parse_command_line(int argc, char** argv) {
    CommandLine command_line;
    std::optional<std::size_t> controls;
    std::optional<double> amplitude;
    bool explicit_method = false;
    command_line.flow.geometry_path = PDE_DEFAULT_NACA_GEO;
#ifdef PDE_DEFAULT_GMSH_EXE
    command_line.flow.gmsh_executable = PDE_DEFAULT_GMSH_EXE;
#endif
    command_line.optimizer.maximum_iterations = 20U;
    command_line.optimizer.maximum_line_search_steps = 12U;
    command_line.optimizer.projected_gradient_tolerance = 1.0e-4;

    const auto require_value = [&](int& index, std::string_view option) -> std::string {
        if (index + 1 >= argc) {
            throw std::invalid_argument("valeur manquante après " + std::string{option});
        }
        return argv[++index];
    };
    for (int index = 1; index < argc; ++index) {
        const std::string_view option = argv[index];
        if (option == "--help" || option == "-h") {
            command_line.help = true;
        } else if (option == "--gmsh") {
            command_line.flow.gmsh_executable = require_value(index, option);
        } else if (option == "--geometry") {
            command_line.flow.geometry_path = require_value(index, option);
        } else if (option == "--work-directory") {
            command_line.flow.work_directory = require_value(index, option);
            if (command_line.flow.work_directory.empty()) {
                throw std::invalid_argument("--work-directory ne peut pas être vide");
            }
        } else if (option == "--backend") {
            command_line.flow.backend = parse_backend(require_value(index, option));
        } else if (option == "--adjoint-backend") {
            const auto mode = require_value(index, option);
            if (mode == "cpu") {
                command_line.flow.adjoint_backend = AdjointBackend::Cpu;
            } else if (mode == "cuda") {
                command_line.flow.adjoint_backend = AdjointBackend::Cuda;
            } else {
                throw std::invalid_argument("--adjoint-backend attend cpu ou cuda");
            }
        } else if (option == "--threads") {
            command_line.threads = parse_size(require_value(index, option), option);
        } else if (option == "--free-form") {
            controls = parse_size(require_value(index, option), option);
        } else if (option == "--max-displacement") {
            amplitude = parse_double(require_value(index, option), option);
        } else if (option == "--resolution") {
            command_line.flow.resolution_factor =
                parse_double(require_value(index, option), option);
        } else if (option == "--wall-resolution") {
            command_line.flow.wall_resolution_factor =
                parse_double(require_value(index, option), option);
            if (command_line.flow.wall_resolution_factor <= 0.)
                throw std::invalid_argument("--wall-resolution doit être positif");
        } else if (option == "--mach") {
            command_line.flow.mach_number = parse_double(require_value(index, option), option);
        } else if (option == "--angle-of-attack") {
            command_line.flow.angle_of_attack_degrees =
                parse_double(require_value(index, option), option);
        } else if (option == "--viscosity") {
            command_line.flow.dynamic_viscosity =
                parse_double(require_value(index, option), option);
        } else if (option == "--target-lift") {
            command_line.flow.target_lift_coefficient =
                parse_double(require_value(index, option), option);
        } else if (option == "--lift-weight") {
            command_line.flow.lift_penalty_weight =
                parse_double(require_value(index, option), option);
        } else if (option == "--initial-m") {
            command_line.initial_design.maximum_camber =
                parse_double(require_value(index, option), option);
        } else if (option == "--initial-p") {
            command_line.initial_design.camber_position =
                parse_double(require_value(index, option), option);
        } else if (option == "--initial-t") {
            command_line.initial_design.thickness_ratio =
                parse_double(require_value(index, option), option);
        } else if (option == "--cfl") {
            command_line.flow.stationary.cfl = parse_double(require_value(index, option), option);
        } else if (option == "--max-steps") {
            command_line.flow.stationary.maximum_steps =
                parse_size(require_value(index, option), option);
        } else if (option == "--sample-every") {
            command_line.flow.stationary.sampling_interval_steps =
                parse_size(require_value(index, option), option);
        } else if (option == "--window") {
            command_line.flow.stationary.stability_window_size =
                parse_size(require_value(index, option), option);
        } else if (option == "--residual-tolerance") {
            command_line.flow.stationary.residual_tolerance =
                parse_double(require_value(index, option), option);
        } else if (option == "--load-tolerance") {
            const double tolerance = parse_double(require_value(index, option), option);
            command_line.flow.stationary.lift_stability_tolerance = tolerance;
            command_line.flow.stationary.drag_stability_tolerance = tolerance;
        } else if (option == "--gradient-method") {
            explicit_method = true;
            command_line.gradient_method = parse_gradient_method(require_value(index, option));
        } else if (option == "--fd-step") {
            command_line.finite_difference_step =
                parse_double(require_value(index, option), option);
        } else if (option == "--max-evaluations") {
            command_line.flow.maximum_evaluations =
                parse_size(require_value(index, option), option);
        } else if (option == "--max-iterations") {
            command_line.optimizer.maximum_iterations =
                parse_size(require_value(index, option), option);
        } else if (option == "--max-line-search") {
            command_line.optimizer.maximum_line_search_steps =
                parse_size(require_value(index, option), option);
        } else if (option == "--gradient-tolerance") {
            command_line.optimizer.projected_gradient_tolerance =
                parse_double(require_value(index, option), option);
        } else {
            throw std::invalid_argument("option inconnue : " + std::string{option});
        }
    }
    if (controls) {
        command_line.flow.free_form = pde::app::FreeFormOptions{
            command_line.initial_design, *controls, amplitude.value_or(0.03)};
        if (!explicit_method) {
            command_line.gradient_method = GradientMethod::Adjoint;
        }
    } else if (amplitude) {
        throw std::invalid_argument("--max-displacement exige --free-form");
    }
    command_line.flow.retain_primal_for_adjoint =
        command_line.gradient_method == GradientMethod::Adjoint;
    if (command_line.flow.adjoint_backend == AdjointBackend::Cuda &&
        (command_line.flow.backend != NacaBackend::Cuda ||
         command_line.gradient_method != GradientMethod::Adjoint)) {
        throw std::invalid_argument(
            "--adjoint-backend cuda exige --backend cuda et --gradient-method adjoint");
    }
    if (!command_line.help && command_line.flow.work_directory.empty()) {
        command_line.flow.work_directory = default_work_directory();
    }
    return command_line;
}

pde::OptimizationObjective make_optimization_objective(pde::app::NacaFlowObjective& flow_objective,
                                                       std::span<const pde::VariableBounds> bounds,
                                                       const CommandLine& command_line) {
    pde::FiniteDifferenceObjectiveOptions difference_options;
    difference_options.variables.assign(bounds.size(), {command_line.finite_difference_step, 1.0});
    if (command_line.gradient_method == GradientMethod::Adjoint) {
        return {flow_objective.as_scalar_objective(),
                [&flow_objective, difference_options](std::span<const double> variables) {
                    return flow_objective.evaluate_adjoint(variables, difference_options);
                }};
    }
    return pde::FiniteDifferenceObjective(flow_objective.as_scalar_objective(), bounds,
                                          difference_options)
        .as_objective();
}

void write_optimization_result(const std::filesystem::path& work_directory,
                               const pde::OptimizationResult& result,
                               const std::optional<pde::app::FreeFormOptions>& free_form) {
    const std::filesystem::path history_path = work_directory / "optimization_history.csv";
    std::ofstream history(history_path);
    if (!history) {
        throw std::runtime_error("création de optimization_history.csv impossible");
    }
    history << "iteration,objective,projected_gradient_infinity_norm,accepted_step\n";
    history << std::setprecision(17);
    for (const auto& record : result.history) {
        history << record.iteration << ',' << record.objective << ','
                << record.projected_gradient_infinity_norm << ',' << record.accepted_step << '\n';
    }
    history.flush();
    if (!history) {
        throw std::runtime_error("écriture de optimization_history.csv impossible");
    }

    if (free_form) {
        std::ofstream output(work_directory / "result.csv");
        output << "status,iterations,objective,controls_per_side,max_displacement,reference_m,"
                  "reference_p,reference_t";
        for (std::size_t i = 0U; i < result.variables.size(); ++i) {
            output << ",control_" << i << "_norm,gradient_" << i << "_norm";
        }
        const auto& base = free_form->reference;
        output << '\n'
               << std::setprecision(17) << pde::app::optimization_status_name(result.status) << ','
               << result.iteration_count << ',' << result.evaluation.value << ','
               << free_form->controls_per_side << ',' << free_form->max_displacement << ','
               << base.maximum_camber << ',' << base.camber_position << ',' << base.thickness_ratio;
        for (std::size_t i = 0U; i < result.variables.size(); ++i) {
            output << ',' << result.variables[i] << ',' << result.evaluation.gradient[i];
        }
        output << '\n' << std::flush;
        if (!output) {
            throw std::runtime_error("écriture de result.csv impossible");
        }
        return;
    }
    const pde::app::NacaPhysicalDesign physical =
        pde::app::denormalize_naca_design(result.variables);
    const std::filesystem::path result_path = work_directory / "result.csv";
    std::ofstream output(result_path);
    if (!output) {
        throw std::runtime_error("création de result.csv impossible");
    }
    output << pde::app::naca_optimization_result_csv_header << '\n';
    output << std::setprecision(17) << pde::app::optimization_status_name(result.status) << ','
           << result.iteration_count << ',' << result.evaluation.value << ',' << result.variables[0]
           << ',' << result.variables[1] << ',' << result.variables[2] << ','
           << physical.maximum_camber << ',' << physical.camber_position << ','
           << physical.thickness_ratio << ',' << result.evaluation.gradient[0] << ','
           << result.evaluation.gradient[1] << ',' << result.evaluation.gradient[2] << ','
           << result.value_evaluation_count << ',' << result.value_and_gradient_evaluation_count
           << '\n';
    output.flush();
    if (!output) {
        throw std::runtime_error("écriture de result.csv impossible");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const CommandLine command_line = parse_command_line(argc, argv);
        if (command_line.help) {
            print_help();
            return 0;
        }
        command_line.flow.validate();
        command_line.initial_design.validate();
        command_line.optimizer.validate();
        if (!(command_line.finite_difference_step > 0.0) ||
            !std::isfinite(command_line.finite_difference_step)) {
            throw std::invalid_argument("--fd-step doit être fini et strictement positif");
        }

        pde::configure_parallel_execution(command_line.threads);
        const auto bounds = command_line.flow.design_bounds();
        const auto initial = command_line.flow.initial_variables(command_line.initial_design);
        pde::app::NacaFlowObjective flow_objective(command_line.flow);
        const auto objective = make_optimization_objective(flow_objective, bounds, command_line);
        const auto backend = backend_name(command_line.flow.backend);
        const bool uses_adjoint = command_line.gradient_method == GradientMethod::Adjoint;
        const auto adjoint_backend =
            command_line.flow.adjoint_backend == AdjointBackend::Cuda ? "cuda" : "cpu";
        // Publier le moteur CFD en dernier pour que le suivi voie les deux choix ensemble.
        if (uses_adjoint) {
            std::ofstream adjoint_marker(flow_objective.work_directory() / "adjoint_backend.txt");
            adjoint_marker << adjoint_backend << '\n';
            adjoint_marker.close();
            if (!adjoint_marker)
                throw std::runtime_error("écriture de adjoint_backend.txt impossible");
        }
        std::ofstream marker(flow_objective.work_directory() / "backend.txt");
        marker << backend << '\n';
        marker.close();
        if (!marker) throw std::runtime_error("écriture de backend.txt impossible");

        std::cout << (command_line.flow.free_form ? "Forme libre" : "NACA") << " — "
                  << bounds.size() << " variables, " << pde::parallel_thread_count()
                  << " threads. Calcul à froid dans " << flow_objective.work_directory() << '\n'
                  << "CFD " << backend << " · L-BFGS sur CPU\n";
        if (uses_adjoint) {
            std::cout << "Résolution du système adjoint sur " << adjoint_backend << std::endl;
        } else {
            std::cout << "Gradient par différences finies" << std::endl;
        }
        const pde::OptimizationResult result = pde::minimize_bounded_lbfgs(
            objective, initial, bounds, command_line.optimizer,
            [&](std::size_t iteration, std::span<const double> design, double value) {
                flow_objective.record_accepted(iteration, design, value);
            });
        write_optimization_result(flow_objective.work_directory(), result,
                                  command_line.flow.free_form);
        const auto evaluations = flow_objective.statistics();
        const bool converged = pde::app::optimization_status_is_converged(result.status);
        std::cout << (converged ? "Convergence obtenue : statut="
                                : "Arrêt sans convergence : statut=")
                  << pde::app::optimization_status_name(result.status)
                  << ", J=" << result.evaluation.value;
        if (!command_line.flow.free_form) {
            const auto physical = pde::app::denormalize_naca_design(result.variables);
            std::cout << ", m=" << physical.maximum_camber << ", p=" << physical.camber_position
                      << ", t=" << physical.thickness_ratio;
        }
        std::cout << ", solves CFD=" << evaluations.attempted_evaluation_count
                  << ", résultats=" << flow_objective.work_directory() << '\n';
        return pde::app::optimization_exit_code(result.status);
    } catch (const pde::app::EvaluationBudgetExceeded& error) {
        std::cerr << "Limite de coût atteinte : " << error.what() << '\n';
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "Erreur : " << error.what() << '\n';
        return 1;
    }
}
