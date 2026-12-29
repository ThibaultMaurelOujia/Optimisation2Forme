#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "gmsh_naca_runner.hpp"
#include "naca_optimization.hpp"
#include "pde/io/gmsh_reader.hpp"
#include "pde/mesh/mesh_quality.hpp"
#include "pde/optimization/finite_difference_objective.hpp"
#include "pde/optimization/shape_optimization.hpp"

#ifndef PDE_TEST_GMSH_EXECUTABLE
#error "PDE_TEST_GMSH_EXECUTABLE doit désigner le Gmsh trouvé par CMake"
#endif

#ifndef PDE_TEST_NACA_GEO
#error "PDE_TEST_NACA_GEO doit désigner la géométrie NACA paramétrée"
#endif

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

class TemporaryDirectory {
   public:
    TemporaryDirectory() {
        namespace fs = std::filesystem;
        const auto temporary_root = pde::app::naca_optimization_temporary_root();
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        for (std::uint32_t attempt = 0U; attempt < 100U; ++attempt) {
            const fs::path candidate =
                temporary_root / ("pde-naca-optimization-test-" + std::to_string(tick) + "-" +
                                  std::to_string(attempt));
            std::error_code error;
            if (fs::create_directory(candidate, error)) {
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

std::size_t line_count(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("CSV absent : " + path.string());
    }
    std::size_t count = 0U;
    std::string line;
    while (std::getline(input, line)) {
        ++count;
    }
    return count;
}

void audit_bound_corners_and_axes(const TemporaryDirectory& temporary) {
    struct AuditCase {
        std::string name;
        pde::app::NacaPhysicalDesign design;
        bool expected_accepted{false};
    };
    std::vector<AuditCase> cases{{"reference", {0.02, 0.4, 0.12}, true}};
    std::size_t corner_id = 0U;
    for (const double maximum_camber : {0.0, 0.06}) {
        for (const double camber_position : {0.2, 0.7}) {
            for (const double thickness_ratio : {0.08, 0.18}) {
                cases.push_back({"corner_" + std::to_string(corner_id++),
                                 {maximum_camber, camber_position, thickness_ratio},
                                 false});
            }
        }
    }
    cases.push_back({"axis_m_lower", {0.0, 0.4, 0.12}, true});
    cases.push_back({"axis_m_upper", {0.06, 0.4, 0.12}, true});
    cases.push_back({"axis_p_lower", {0.02, 0.2, 0.12}, false});
    cases.push_back({"axis_p_upper", {0.02, 0.7, 0.12}, false});
    cases.push_back({"axis_t_lower", {0.02, 0.4, 0.08}, false});
    cases.push_back({"axis_t_upper", {0.02, 0.4, 0.18}, true});

    const std::filesystem::path audit_directory = temporary.path() / "quality_audit";
    require(std::filesystem::create_directory(audit_directory),
            "création du dossier d'audit impossible");
    pde::app::NacaFlowOptimizationOptions limits;
    limits.geometry_path = PDE_TEST_NACA_GEO;
    limits.work_directory = temporary.path() / "unused";
    for (const auto& audit_case : cases) {
        pde::app::GmshNacaMeshRequest request;
        request.gmsh_executable = PDE_TEST_GMSH_EXECUTABLE;
        request.geometry_path = PDE_TEST_NACA_GEO;
        request.output_path = audit_directory / (audit_case.name + ".msh");
        request.parameters = {audit_case.design.maximum_camber, audit_case.design.camber_position,
                              audit_case.design.thickness_ratio, 0.0, 0.5};
        pde::Mesh2d mesh;
        try {
            mesh = pde::app::generate_naca_multiblock_mesh(request);
        } catch (const pde::app::GmshExecutionError&) {
            throw;
        } catch (const pde::app::NacaMeshValidationError& error) {
            require(!audit_case.expected_accepted,
                    audit_case.name + " devait produire un maillage admissible");
            std::cout << "  " << audit_case.name << " -> infaisable Gmsh : " << error.what()
                      << '\n';
            continue;
        }
        const pde::MeshQualityReport quality = pde::analyze_mesh_quality(mesh);
        const double quad_quality = quality.quadrilateral_native_quality.minimum;
        const double nonorthogonality = quality.internal_nonorthogonality_degrees.maximum;
        const double skewness = quality.internal_skewness.maximum;
        const double expansion = quality.internal_normal_expansion_ratio.maximum;
        require(std::isfinite(quad_quality) && std::isfinite(nonorthogonality) &&
                    std::isfinite(skewness) && std::isfinite(expansion),
                "l'audit de qualité contient une métrique non finie");
        const bool accepted =
            quad_quality >= limits.minimum_quadrilateral_quality &&
            nonorthogonality <= limits.maximum_internal_nonorthogonality_degrees &&
            skewness <= limits.maximum_internal_skewness &&
            expansion <= limits.maximum_internal_expansion_ratio;
        require(accepted == audit_case.expected_accepted,
                audit_case.name + " a changé de classification de qualité");
        std::cout << "  " << audit_case.name << ": qmin=" << quad_quality
                  << ", nonorth=" << nonorthogonality << ", skew=" << skewness
                  << ", expansion=" << expansion << " -> "
                  << (accepted ? "admissible" : "infaisable") << '\n';
    }
}

void test_cold_cfd_finite_difference_and_optimizer_path() {
    const TemporaryDirectory temporary;
    audit_bound_corners_and_axes(temporary);
    pde::app::NacaFlowOptimizationOptions options;
    options.gmsh_executable = PDE_TEST_GMSH_EXECUTABLE;
    options.geometry_path = PDE_TEST_NACA_GEO;
    options.work_directory = temporary.path() / "run";
    options.resolution_factor = 0.5;
    options.mach_number = 0.05;
    options.angle_of_attack_degrees = 0.0;
    options.target_lift_coefficient = 0.0;
    options.lift_penalty_weight = 1.0;
    // Sept évaluations suffisent au gradient initial. La marge restante est
    // réservée aux essais Armijo et au gradient du premier point accepté.
    options.maximum_evaluations = 32U;
    options.stationary.cfl = 0.05;
    options.stationary.maximum_steps = 1U;
    options.stationary.sampling_interval_steps = 1U;
    options.stationary.stability_window_size = 2U;
    options.stationary.residual_tolerance = 1.0e100;
    options.stationary.lift_stability_tolerance = 1.0e100;
    options.stationary.drag_stability_tolerance = 1.0e100;

    pde::app::NacaFlowObjective flow_objective(options);
    const auto bounds = pde::app::normalized_naca_design_bounds();
    const auto initial = pde::app::normalize_naca_design({0.02, 0.4, 0.12});
    pde::FiniteDifferenceObjectiveOptions finite_difference_options;
    finite_difference_options.variables.assign(3U, {2.0e-3, 1.0});
    const pde::FiniteDifferenceObjective finite_difference(flow_objective.as_scalar_objective(),
                                                           bounds, finite_difference_options);

    const pde::ObjectiveEvaluation gradient = finite_difference.value_and_gradient(initial);
    require(gradient.is_feasible(), "le gradient CFD total du smoke est infaisable");
    require(gradient.gradient.size() == 3U &&
                std::all_of(gradient.gradient.begin(), gradient.gradient.end(),
                            [](double value) { return std::isfinite(value); }),
            "le gradient CFD total n'est pas fini sur les trois variables");
    const auto finite_difference_statistics = finite_difference.statistics();
    require(finite_difference_statistics.underlying_evaluation_count == 7U,
            "un gradient centré 3D n'a pas utilisé exactement sept solves froids");

    pde::BoundedLbfgsOptions optimizer_options;
    optimizer_options.maximum_iterations = 1U;
    optimizer_options.projected_gradient_tolerance = 1.0e-14;
    const pde::OptimizationResult result = pde::minimize_bounded_lbfgs(
        finite_difference.as_objective(), initial, bounds, optimizer_options);
    require(result.status == pde::OptimizationStatus::MaximumIterations ||
                result.status == pde::OptimizationStatus::ConvergedProjectedGradient ||
                result.status == pde::OptimizationStatus::StagnatedStep,
            "la première recherche Armijo/L-BFGS n'a pas accepté de pas");
    require(result.iteration_count == 1U && result.history.size() >= 2U &&
                result.history.front().accepted_step > 0.0,
            "le chemin L-BFGS n'a pas enregistré un vrai pas Armijo accepté");
    require(result.evaluation.value < gradient.value,
            "le premier pas Armijo n'a pas strictement diminué l'objectif CFD");
    require(!std::equal(result.variables.begin(), result.variables.end(), initial.begin()),
            "le pas Armijo accepté n'a pas déplacé la forme normalisée");

    const auto flow_statistics = flow_objective.statistics();
    const auto final_finite_difference_statistics = finite_difference.statistics();
    require(flow_statistics.attempted_evaluation_count > 7U &&
                flow_statistics.attempted_evaluation_count ==
                    final_finite_difference_statistics.underlying_evaluation_count &&
                flow_statistics.feasible_evaluation_count +
                        flow_statistics.infeasible_evaluation_count ==
                    flow_statistics.attempted_evaluation_count,
            "les évaluations froides de la recherche Armijo sont incohérentes");
    require(line_count(options.work_directory / "evaluations.csv") ==
                flow_statistics.attempted_evaluation_count + 1U,
            "le CSV global ne contient pas une ligne par évaluation");

    std::size_t mesh_count = 0U;
    std::size_t stationary_csv_count = 0U;
    for (const auto& entry : std::filesystem::directory_iterator(options.work_directory)) {
        const std::string name = entry.path().filename().string();
        if (entry.path().extension() == ".msh") {
            ++mesh_count;
        } else if (name.ends_with("_stationary.csv")) {
            ++stationary_csv_count;
        }
    }
    require(mesh_count == flow_statistics.attempted_evaluation_count &&
                stationary_csv_count == flow_statistics.feasible_evaluation_count,
            "les artefacts par évaluation sont incomplets");
    std::cout << "  Armijo CFD : J=" << gradient.value << " -> " << result.evaluation.value
              << ", pas=" << result.history.front().accepted_step
              << ", solves froids=" << flow_statistics.attempted_evaluation_count << '\n';
}

// Vérifie le contrat des dimensions, du cache et des journaux. Le seul
// pas CFD de ce test n'est jamais utilisé pour qualifier une force.
void test_free_form_optimization() {
    const TemporaryDirectory temporary;
    pde::app::NacaFlowOptimizationOptions options;
    options.gmsh_executable = PDE_TEST_GMSH_EXECUTABLE;
    options.geometry_path = PDE_TEST_NACA_GEO;
    options.work_directory = temporary.path() / "free";
    options.resolution_factor = 0.5;
    options.mach_number = 0.3;
    options.angle_of_attack_degrees = 0.0;
    options.free_form = pde::app::FreeFormOptions{{0.0, 0.4, 0.12}, 5U, 0.03};
    options.stationary.cfl = 0.05;
    options.stationary.maximum_steps = 1U;
    options.stationary.sampling_interval_steps = 1U;
    options.stationary.stability_window_size = 2U;
    options.stationary.residual_tolerance = 1.0e100;
    options.stationary.lift_stability_tolerance = 1.0e100;
    options.stationary.drag_stability_tolerance = 1.0e100;
    options.validate();
    const auto bounds = options.design_bounds();
    const auto initial = options.initial_variables(options.free_form->reference);
    require(initial.size() == 10U && initial.size() == bounds.size() &&
                std::all_of(initial.begin(), initial.end(), [](double x) { return x == 0.5; }),
            "point neutre libre incorrect");
    pde::app::NacaFlowObjective flow(options);
    bool rejected = false;
    try {
        static_cast<void>(flow.evaluate(std::array<double, 3>{0.5, 0.5, 0.5}));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && flow.statistics().attempted_evaluation_count == 0U,
            "dimension incorrecte débitée");
    pde::FiniteDifferenceObjectiveOptions fd;
    fd.variables.assign(bounds.size(), {1.0e-3, 1.0});
    pde::FiniteDifferenceObjective derivative(flow.as_scalar_objective(), bounds, fd);
    auto base = derivative.value_and_gradient(initial);
    require(base.is_feasible() && base.gradient.size() == 10U &&
                flow.statistics().attempted_evaluation_count == 21U,
            "gradient libre centré incomplet");
    const auto ref = pde::GmshReader::read(options.work_directory / "reference.msh");
    const auto neutral = pde::GmshReader::read(options.work_directory / "evaluation_000001.msh");
    require(ref.node_x == neutral.node_x && ref.node_y == neutral.node_y &&
                ref.cell_nodes == neutral.cell_nodes &&
                ref.face_boundary_tag == neutral.face_boundary_tag,
            "origine du mode libre différente du NACA");
    pde::BoundedLbfgsOptions lbfgs;
    lbfgs.maximum_iterations = 1U;
    lbfgs.projected_gradient_tolerance = 1.0e-14;
    std::size_t next = 0U;
    const auto result = pde::minimize_bounded_lbfgs(
        derivative.as_objective(), initial, bounds, lbfgs,
        [&](std::size_t i, std::span<const double> position, double value) {
            require(i == next++, "ordre incorrect des points acceptés");
            flow.record_accepted(i, position, value);
        });
    require(next == 2U && result.iteration_count == 1U && result.evaluation.value < base.value,
            "le pas libre n'a pas diminué l'objectif");
    require(line_count(options.work_directory / "accepted.csv") == 3U &&
                line_count(options.work_directory / "evaluation_000001_contour.csv") ==
                    static_cast<std::size_t>(
                        std::count(ref.face_boundary_tag.begin(), ref.face_boundary_tag.end(), 3)) +
                        2U,
            "journaux du contour ou des points acceptés incorrects");
    require(line_count(options.work_directory / "progress.csv") ==
                1U + 2U * flow.statistics().feasible_evaluation_count,
            "progression CFD incomplète");
}

}  // namespace

int main() {
    try {
        test_cold_cfd_finite_difference_and_optimizer_path();
        test_free_form_optimization();
        std::cout << "[OK] remaillage, NS, convergence, charges, FD total et L-BFGS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ECHEC] " << error.what() << '\n';
        return 1;
    }
}
