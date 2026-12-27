#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include "gmsh_naca_runner.hpp"
#include "naca_optimization.hpp"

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

class TemporaryOptimizationRoot {
   public:
    TemporaryOptimizationRoot() {
        namespace fs = std::filesystem;
        const auto temporary_root = pde::app::naca_optimization_temporary_root();
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        for (std::uint32_t attempt = 0U; attempt < 100U; ++attempt) {
            const fs::path candidate =
                temporary_root / ("pde-naca-optimization-unit-" + std::to_string(tick) + "-" +
                                  std::to_string(attempt));
            std::error_code error;
            if (fs::create_directory(candidate, error)) {
                path_ = candidate;
                std::ofstream geometry(geometry_path());
                geometry << "// Géométrie factice : le faux exécutable ne la lit pas.\n";
                if (!geometry) {
                    throw std::runtime_error("création de la géométrie factice impossible");
                }
                return;
            }
            if (error && error != std::errc::file_exists) {
                throw std::system_error(error,
                                        "création du dossier temporaire d'optimisation impossible");
            }
        }
        throw std::runtime_error("aucun dossier temporaire d'optimisation disponible");
    }

    TemporaryOptimizationRoot(const TemporaryOptimizationRoot&) = delete;
    TemporaryOptimizationRoot& operator=(const TemporaryOptimizationRoot&) = delete;

    ~TemporaryOptimizationRoot() {
        std::error_code error;
        static_cast<void>(std::filesystem::remove_all(path_, error));
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
    [[nodiscard]] std::filesystem::path geometry_path() const { return path_ / "fixture.geo"; }

    [[nodiscard]] std::filesystem::path make_invalid_mesh_generator() const {
        const std::filesystem::path executable = path_ / "gmsh-invalid-output";
        std::ofstream script(executable);
        script << "#!/bin/sh\n"
                  "output=\n"
                  "while [ \"$#\" -gt 0 ]; do\n"
                  "  if [ \"$1\" = \"-o\" ]; then\n"
                  "    shift\n"
                  "    output=\"$1\"\n"
                  "  fi\n"
                  "  shift\n"
                  "done\n"
                  "printf 'sortie volontairement invalide\\n' > \"$output\"\n";
        script.close();
        if (!script) {
            throw std::runtime_error("création du faux exécutable Gmsh impossible");
        }
        std::filesystem::permissions(executable,
                                     std::filesystem::perms::owner_exec |
                                         std::filesystem::perms::group_exec |
                                         std::filesystem::perms::others_exec,
                                     std::filesystem::perm_options::add);
        return executable;
    }

   private:
    std::filesystem::path path_;
};

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("lecture du journal impossible : " + path.string());
    }
    return {std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
}

template <typename Callable>
void require_invalid(Callable&& callable, const std::string& message) {
    bool rejected = false;
    try {
        callable();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, message);
}

void test_normalized_design_round_trip_and_bounds() {
    const auto bounds = pde::app::normalized_naca_design_bounds();
    for (const auto& bound : bounds) {
        require(bound.lower == 0.0 && bound.upper == 1.0,
                "une variable NACA n'est pas bornée dans [0,1]");
    }

    const pde::app::NacaPhysicalDesign lower{0.0, 0.2, 0.08};
    const pde::app::NacaPhysicalDesign upper{0.06, 0.7, 0.18};
    require(pde::app::normalize_naca_design(lower) == pde::app::NormalizedNacaDesign{0.0, 0.0, 0.0},
            "la borne physique basse ne devient pas zéro");
    require(pde::app::normalize_naca_design(upper) == pde::app::NormalizedNacaDesign{1.0, 1.0, 1.0},
            "la borne physique haute ne devient pas un");

    const pde::app::NacaPhysicalDesign design{0.023, 0.47, 0.137};
    const auto recovered =
        pde::app::denormalize_naca_design(pde::app::normalize_naca_design(design));
    require_near(recovered.maximum_camber, design.maximum_camber, 2.0e-17,
                 "aller-retour de la cambrure incorrect");
    require_near(recovered.camber_position, design.camber_position, 2.0e-16,
                 "aller-retour de la position incorrect");
    require_near(recovered.thickness_ratio, design.thickness_ratio, 2.0e-16,
                 "aller-retour de l'épaisseur incorrect");

    const std::array<double, 2U> wrong_dimension{0.2, 0.4};
    require_invalid(
        [&wrong_dimension] {
            static_cast<void>(pde::app::denormalize_naca_design(wrong_dimension));
        },
        "un vecteur à deux variables a été accepté");
    const std::array<double, 3U> outside{0.2, 1.01, 0.4};
    require_invalid([&outside] { static_cast<void>(pde::app::denormalize_naca_design(outside)); },
                    "une variable normalisée hors borne a été acceptée");
}

void test_aerodynamic_objective_formula() {
    require_near(pde::app::naca_aerodynamic_objective(0.03, 0.4, 0.5, 8.0), 0.11, 5.0e-17,
                 "J=CD+w(CL-CLcible)^2 est incorrect");
    require_invalid(
        [] { static_cast<void>(pde::app::naca_aerodynamic_objective(0.03, 0.4, 0.5, -1.0)); },
        "un poids de portance négatif a été accepté");
}

void test_result_csv_names_normalized_gradients() {
    const std::string_view header = pde::app::naca_optimization_result_csv_header;
    require(
        header.find("gradient_m_norm,gradient_p_norm,gradient_t_norm") != std::string_view::npos,
        "result.csv ne nomme pas explicitement les gradients normalisés");
    require(header.find("gradient_m,gradient_p,gradient_t") == std::string_view::npos,
            "result.csv conserve des noms de gradient ambigus");
}

void test_flow_options_and_incidence_convention() {
    pde::app::NacaFlowOptimizationOptions options;
    const auto temporary_root = pde::app::naca_optimization_temporary_root();
    options.geometry_path = temporary_root / "profile.geo";
    options.work_directory = temporary_root / "pde-naca-test-options";
    options.validate();
    const auto freestream = options.freestream();
    require(freestream.velocity_x > 0.0 && freestream.velocity_y < 0.0,
            "une incidence aérodynamique positive n'oriente pas le flux vers -y");

    options.work_directory = temporary_root.root_path();
    require_invalid([&options] { options.validate(); },
                    "un dossier hors du répertoire temporaire a été accepté");
    options.work_directory = temporary_root / "";
    require_invalid([&options] { options.validate(); },
                    "la racine temporaire elle-même a été acceptée");
#if defined(__APPLE__)
    options.work_directory = "/private/tmp/pde-naca-test-options";
    options.validate();
#endif
    options.work_directory = temporary_root / "pde-naca-test-options";
    options.dynamic_viscosity = 0.0;
    require_invalid([&options] { options.validate(); },
                    "un objectif Euler a été accepté alors que NS est requis");
    options.dynamic_viscosity = 1.8e-5;
    options.minimum_quadrilateral_quality = 0.0;
    require_invalid([&options] { options.validate(); },
                    "une qualité quadrangulaire minimale nulle a été acceptée");
}

void test_symlink_cannot_escape_temporary_root() {
#if defined(__unix__) || defined(__APPLE__)
    namespace fs = std::filesystem;
    const TemporaryOptimizationRoot temporary;
    const fs::path outside = temporary.path() / "outside";
    fs::create_directory_symlink(temporary.path().root_path(), outside);

    pde::app::NacaFlowOptimizationOptions options;
    options.geometry_path = temporary.geometry_path();
    options.work_directory = outside / temporary.path().filename();
    require_invalid([&options] { pde::app::NacaFlowObjective objective(options); },
                    "un parent symbolique hors du répertoire temporaire a été accepté");
#endif
}

void test_gmsh_process_failure_is_fatal_and_logged() {
    const std::filesystem::path false_executable = "/usr/bin/false";
    if (!std::filesystem::is_regular_file(false_executable)) {
        return;
    }

    const TemporaryOptimizationRoot temporary;
    pde::app::NacaFlowOptimizationOptions options;
    options.gmsh_executable = false_executable;
    options.geometry_path = temporary.geometry_path();
    options.work_directory = temporary.path() / "fatal-run";
    options.maximum_evaluations = 1U;

    bool rejected_as_execution = false;
    pde::app::NacaFlowObjectiveStatistics statistics;
    {
        pde::app::NacaFlowObjective objective(options);
        const auto design = pde::app::normalize_naca_design(pde::app::NacaPhysicalDesign{});
        try {
            static_cast<void>(objective.evaluate(design));
        } catch (const pde::app::GmshExecutionError& error) {
            rejected_as_execution = std::string{error.what()}.find("code 1") != std::string::npos;
        }
        statistics = objective.statistics();
    }

    require(rejected_as_execution,
            "/usr/bin/false n'a pas conservé le statut d'erreur d'exécution Gmsh");
    require(statistics.attempted_evaluation_count == 1U &&
                statistics.feasible_evaluation_count == 0U &&
                statistics.infeasible_evaluation_count == 0U,
            "un échec du processus Gmsh a été compté comme candidat infaisable");
    const std::string journal = read_text(options.work_directory / "evaluations.csv");
    require(journal.find("\n1,fatal_error,") != std::string::npos,
            "l'échec du processus Gmsh n'est pas journalisé fatal_error");
    require(journal.find("\n1,infeasible,") == std::string::npos,
            "l'échec du processus Gmsh a été journalisé infaisable");
}

void test_imported_invalid_mesh_is_infeasible_and_logged() {
#if defined(__unix__) || defined(__APPLE__)
    const TemporaryOptimizationRoot temporary;
    pde::app::NacaFlowOptimizationOptions options;
    options.gmsh_executable = temporary.make_invalid_mesh_generator();
    options.geometry_path = temporary.geometry_path();
    options.work_directory = temporary.path() / "invalid-mesh-run";
    options.maximum_evaluations = 1U;

    pde::ObjectiveValue value;
    pde::app::NacaFlowObjectiveStatistics statistics;
    {
        pde::app::NacaFlowObjective objective(options);
        const auto design = pde::app::normalize_naca_design(pde::app::NacaPhysicalDesign{});
        value = objective.evaluate(design);
        statistics = objective.statistics();
    }

    require(!value.is_feasible(), "un fichier Gmsh importé invalide a été déclaré faisable");
    require(statistics.attempted_evaluation_count == 1U &&
                statistics.feasible_evaluation_count == 0U &&
                statistics.infeasible_evaluation_count == 1U,
            "un maillage importé invalide n'a pas été compté comme candidat infaisable");
    const std::string journal = read_text(options.work_directory / "evaluations.csv");
    require(journal.find("\n1,infeasible,") != std::string::npos,
            "le maillage importé invalide n'est pas journalisé infaisable");
    require(journal.find("\n1,fatal_error,") == std::string::npos,
            "le maillage importé invalide a été journalisé fatal_error");
#endif
}

}  // namespace

int main() {
    try {
        test_normalized_design_round_trip_and_bounds();
        std::cout << "[OK] normalisation affine m/p/t\n";
        test_aerodynamic_objective_formula();
        std::cout << "[OK] objectif aérodynamique pénalisé\n";
        test_result_csv_names_normalized_gradients();
        std::cout << "[OK] noms explicites des gradients normalisés dans result.csv\n";
        test_flow_options_and_incidence_convention();
        test_symlink_cannot_escape_temporary_root();
        std::cout << "[OK] options NS, incidence et dossier de travail\n";
        test_gmsh_process_failure_is_fatal_and_logged();
        std::cout << "[OK] échec du processus Gmsh fatal et journalisé\n";
        test_imported_invalid_mesh_is_infeasible_and_logged();
        std::cout << "[OK] maillage importé invalide et infaisabilité récupérable\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ECHEC] " << error.what() << '\n';
        return 1;
    }
}
