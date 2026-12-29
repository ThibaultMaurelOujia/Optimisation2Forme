#include "naca_optimization.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "free_form_output.hpp"
#include "free_form_profile.hpp"
#include "gmsh_naca_runner.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/mesh/mesh_quality.hpp"
#include "pde/numerics/compressible_fv.hpp"
#include "pde/numerics/compressible_solver.hpp"
#include "pde/numerics/stationary_convergence.hpp"
#include "stationary_flow_adjoint.hpp"
#include "volume_section.hpp"
#include "volume_stationary.hpp"

namespace pde::app {
namespace {

constexpr std::array<VariableBounds, naca_design_variable_count> physical_design_bounds{{
    {0.0, 0.06},
    {0.2, 0.7},
    {0.08, 0.18},
}};

bool finite_in_closed_interval(double value, double lower, double upper) noexcept {
    return std::isfinite(value) && value >= lower && value <= upper;
}

bool path_has_prefix(const std::filesystem::path& path, const std::filesystem::path& prefix) {
    auto path_iterator = path.begin();
    for (auto prefix_iterator = prefix.begin(); prefix_iterator != prefix.end();
         ++prefix_iterator, ++path_iterator) {
        if (path_iterator == path.end() || *path_iterator != *prefix_iterator) {
            return false;
        }
    }
    return true;
}

std::filesystem::path normalize_directory(const std::filesystem::path& path) {
    std::filesystem::path normalized = path.lexically_normal();
    if (!normalized.has_filename() && normalized.has_relative_path()) {
        normalized = normalized.parent_path();
    }
    return normalized;
}

std::filesystem::path matching_temporary_root(const std::filesystem::path& path) {
    const std::filesystem::path normalized = normalize_directory(path);
    const std::filesystem::path root = naca_optimization_temporary_root();
    if (normalized.is_absolute() && normalized != root) {
        if (path_has_prefix(normalized, root)) {
            return root;
        }
#if defined(__APPLE__)
        const std::filesystem::path legacy_root{"/private/tmp"};
        if (normalized != legacy_root && path_has_prefix(normalized, legacy_root)) {
            return legacy_root;
        }
#endif
    }
    throw std::invalid_argument(
        "le dossier d'optimisation doit être strictement sous le répertoire temporaire");
}

std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

std::string evaluation_stem(std::size_t evaluation_id) {
    std::ostringstream name;
    name << "evaluation_" << std::setfill('0') << std::setw(6) << evaluation_id;
    return name.str();
}

std::string csv_text(std::string value) {
    std::string result{"\""};
    for (char character : value) {
        if (character == '\n' || character == '\r') {
            result.push_back(' ');
        } else {
            if (character == '\"') {
                result.push_back('\"');
            }
            result.push_back(character);
        }
    }
    result.push_back('\"');
    return result;
}

void write_optional_double(std::ostream& output, double value) {
    if (std::isfinite(value)) {
        output << std::setprecision(17) << value;
    }
}

struct MeshTopology {
    explicit MeshTopology(const Mesh2d& mesh)
        : cell_node_offsets(mesh.cell_node_offsets),
          cell_nodes(mesh.cell_nodes),
          face_node_a(mesh.face_node_a),
          face_node_b(mesh.face_node_b),
          face_owner(mesh.face_owner),
          face_neighbour(mesh.face_neighbour),
          face_boundary_tag(mesh.face_boundary_tag),
          cell_face_offsets(mesh.cell_face_offsets),
          cell_faces(mesh.cell_faces),
          boundary_names(mesh.boundary_names) {}

    [[nodiscard]] bool matches(const Mesh2d& mesh) const {
        return cell_node_offsets == mesh.cell_node_offsets && cell_nodes == mesh.cell_nodes &&
               face_node_a == mesh.face_node_a && face_node_b == mesh.face_node_b &&
               face_owner == mesh.face_owner && face_neighbour == mesh.face_neighbour &&
               face_boundary_tag == mesh.face_boundary_tag &&
               cell_face_offsets == mesh.cell_face_offsets && cell_faces == mesh.cell_faces &&
               boundary_names == mesh.boundary_names;
    }

    std::vector<Index> cell_node_offsets;
    std::vector<Index> cell_nodes;
    std::vector<Index> face_node_a;
    std::vector<Index> face_node_b;
    std::vector<Index> face_owner;
    std::vector<Index> face_neighbour;
    std::vector<std::int32_t> face_boundary_tag;
    std::vector<Index> cell_face_offsets;
    std::vector<Index> cell_faces;
    std::unordered_map<std::int32_t, std::string> boundary_names;
};

struct BoundarySetup {
    BoundaryConditionMap conditions;
    std::vector<std::int32_t> airfoil_tags;
};

BoundarySetup make_boundary_setup(const Mesh2d& mesh) {
    BoundarySetup result;
    for (const auto& [tag, original_name] : mesh.boundary_names) {
        const std::string name = lowercase(original_name);
        if (name == "airfoil") {
            result.conditions.set(tag, BoundaryCondition::AdiabaticNoSlipWall);
            result.airfoil_tags.push_back(tag);
        } else if (name == "farfield") {
            result.conditions.set(tag, BoundaryCondition::Farfield);
        } else if (name == "outlet") {
            result.conditions.set(tag, BoundaryCondition::Extrapolation);
        } else {
            throw std::runtime_error("groupe de frontière inconnu : " + original_name);
        }
    }
    if (result.airfoil_tags.empty()) {
        throw std::runtime_error("le maillage ne contient aucun groupe Airfoil");
    }
    std::sort(result.airfoil_tags.begin(), result.airfoil_tags.end());
    for (Index face = 0U; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] == invalid_index &&
            mesh.boundary_names.find(mesh.face_boundary_tag[face]) == mesh.boundary_names.end()) {
            throw std::runtime_error("une face de bord ne possède aucun nom physique");
        }
    }
    return result;
}

class CandidateInfeasible : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

struct EvaluationRecord {
    std::size_t id{0U};
    std::vector<double> normalized;
    NacaPhysicalDesign physical{};
    std::string status;
    std::string message;
    std::size_t node_count{0U};
    std::size_t cell_count{0U};
    std::size_t step_count{0U};
    double time{std::numeric_limits<double>::quiet_NaN()};
    double maximum_residual{std::numeric_limits<double>::quiet_NaN()};
    double minimum_quadrilateral_quality{std::numeric_limits<double>::quiet_NaN()};
    double maximum_internal_nonorthogonality_degrees{std::numeric_limits<double>::quiet_NaN()};
    double maximum_internal_skewness{std::numeric_limits<double>::quiet_NaN()};
    double maximum_internal_expansion_ratio{std::numeric_limits<double>::quiet_NaN()};
    double lift_coefficient{std::numeric_limits<double>::quiet_NaN()};
    double drag_coefficient{std::numeric_limits<double>::quiet_NaN()};
    double objective{std::numeric_limits<double>::quiet_NaN()};
};

struct PrimalState {
    EvaluationRecord record;
    Mesh2d mesh;
    FlowField state;
};

bool same_design(std::span<const double> point, std::span<const double> cached) {
    return std::equal(
        point.begin(), point.end(), cached.begin(), cached.end(), [](double lhs, double rhs) {
            return std::bit_cast<std::uint64_t>(lhs) == std::bit_cast<std::uint64_t>(rhs);
        });
}

void write_stationary_history(const std::filesystem::path& path,
                              const std::vector<StationaryHistorySample>& history) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("création du CSV stationnaire impossible : " + path.string());
    }
    output << "accepted_step,time,residual_density,residual_momentum_x,residual_momentum_y,"
              "residual_energy,residual_maximum,cl,cd\n";
    output << std::setprecision(17);
    for (const auto& sample : history) {
        output << sample.accepted_step_count << ',' << sample.time;
        for (const double component : sample.residuals.component_l2) {
            output << ',' << component;
        }
        output << ',' << sample.residuals.maximum() << ',' << sample.loads.total.lift_coefficient
               << ',' << sample.loads.total.drag_coefficient << '\n';
    }
    output.flush();
    if (!output) {
        throw std::runtime_error("écriture du CSV stationnaire impossible : " + path.string());
    }
}

}  // namespace

void NacaPhysicalDesign::validate() const {
    if (!finite_in_closed_interval(maximum_camber, physical_design_bounds[0].lower,
                                   physical_design_bounds[0].upper) ||
        !finite_in_closed_interval(camber_position, physical_design_bounds[1].lower,
                                   physical_design_bounds[1].upper) ||
        !finite_in_closed_interval(thickness_ratio, physical_design_bounds[2].lower,
                                   physical_design_bounds[2].upper)) {
        throw std::invalid_argument("paramètres physiques NACA hors bornes");
    }
}

std::array<VariableBounds, naca_design_variable_count> normalized_naca_design_bounds() {
    return {{{0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}}};
}

NormalizedNacaDesign normalize_naca_design(const NacaPhysicalDesign& design) {
    design.validate();
    const std::array<double, naca_design_variable_count> physical{
        design.maximum_camber, design.camber_position, design.thickness_ratio};
    NormalizedNacaDesign normalized{};
    for (std::size_t index = 0U; index < normalized.size(); ++index) {
        normalized[index] =
            (physical[index] - physical_design_bounds[index].lower) /
            (physical_design_bounds[index].upper - physical_design_bounds[index].lower);
    }
    return normalized;
}

NacaPhysicalDesign denormalize_naca_design(std::span<const double> normalized_design) {
    if (normalized_design.size() != naca_design_variable_count) {
        throw std::invalid_argument("un profil NACA exige trois variables normalisées");
    }
    std::array<double, naca_design_variable_count> physical{};
    for (std::size_t index = 0U; index < normalized_design.size(); ++index) {
        if (!finite_in_closed_interval(normalized_design[index], 0.0, 1.0)) {
            throw std::invalid_argument("variable NACA normalisée hors de [0,1]");
        }
        physical[index] = physical_design_bounds[index].lower +
                          normalized_design[index] * (physical_design_bounds[index].upper -
                                                      physical_design_bounds[index].lower);
    }
    NacaPhysicalDesign design{physical[0], physical[1], physical[2]};
    design.validate();
    return design;
}

double naca_aerodynamic_objective(double drag_coefficient, double lift_coefficient,
                                  double target_lift_coefficient, double lift_penalty_weight) {
    if (!std::isfinite(drag_coefficient) || !std::isfinite(lift_coefficient) ||
        !std::isfinite(target_lift_coefficient) || !(lift_penalty_weight >= 0.0) ||
        !std::isfinite(lift_penalty_weight)) {
        throw std::invalid_argument("données de l'objectif aérodynamique invalides");
    }
    const double lift_error = lift_coefficient - target_lift_coefficient;
    const double result = drag_coefficient + lift_penalty_weight * lift_error * lift_error;
    if (!std::isfinite(result)) {
        throw std::runtime_error("objectif aérodynamique non fini");
    }
    return result;
}

std::filesystem::path naca_optimization_temporary_root() {
    return normalize_directory(std::filesystem::absolute(std::filesystem::temp_directory_path()));
}

void FreeFormOptions::validate() const {
    reference.validate();
    if (controls_per_side < 3U || controls_per_side > 100U ||
        !(max_displacement > 0.0 && max_displacement <= 0.1)) {
        throw std::invalid_argument(
            "forme libre : 3 à 100 contrôles par côté et amplitude dans ]0, 0.1]");
    }
}

std::vector<VariableBounds> NacaFlowOptimizationOptions::design_bounds() const {
    if (free_form) {
        free_form->validate();
        return std::vector<VariableBounds>(2U * free_form->controls_per_side, {0.0, 1.0});
    }
    const auto bounds = normalized_naca_design_bounds();
    return {bounds.begin(), bounds.end()};
}

std::vector<double> NacaFlowOptimizationOptions::initial_variables(
    const NacaPhysicalDesign& initial) const {
    if (free_form) {
        free_form->validate();
        return std::vector<double>(2U * free_form->controls_per_side, 0.5);
    }
    const auto point = normalize_naca_design(initial);
    return {point.begin(), point.end()};
}

void NacaFlowOptimizationOptions::validate() const {
    if (adjoint_backend != AdjointBackend::Cpu && adjoint_backend != AdjointBackend::Cuda)
        throw std::invalid_argument("moteur adjoint inconnu");
    if (adjoint_backend == AdjointBackend::Cuda && backend != NacaBackend::Cuda)
        throw std::invalid_argument("l'adjoint CUDA exige le moteur CFD CUDA");
    if (backend != NacaBackend::Cpu && backend != NacaBackend::VolumeCpu &&
        backend != NacaBackend::Cuda)
        throw std::invalid_argument("moteur CFD inconnu");
#if !PDE_HAS_CUDA
    if (backend == NacaBackend::Cuda)
        throw std::invalid_argument(
            "CUDA absent de cette compilation, utiliser le préréglage cuda");
#endif
    if (backend != NacaBackend::Cpu &&
        (stationary.cfl > 1.0 || stationary.maximum_steps >= invalid_index ||
         stationary.sampling_interval_steps >= invalid_index))
        throw std::invalid_argument("profil volumique : CFL maximal de 1 et compteurs sur 32 bits");
    if (wall_resolution_factor != 0.0 && !free_form)
        throw std::invalid_argument("--wall-resolution exige --free-form");
    if (free_form) {
        free_form->validate();
        if (geometry_angle_degrees != 0.0) {
            throw std::invalid_argument(
                "le profil libre utilise une corde horizontale, orienter le flux pour l'incidence");
        }
    }
    if (gmsh_executable.empty() || geometry_path.empty() || work_directory.empty()) {
        throw std::invalid_argument("chemins incomplets pour l'optimisation NACA");
    }
    static_cast<void>(matching_temporary_root(work_directory));
    NacaMultiblockParameters{
        0.02, 0.4, 0.12, geometry_angle_degrees, resolution_factor, 0.0, wall_resolution_factor}
        .validate();
    gas.validate();
    static_cast<void>(freestream());
    TransportProperties{dynamic_viscosity, prandtl_number}.validate();
    if (!(dynamic_viscosity > 0.0) || !(reference_length > 0.0) ||
        !std::isfinite(reference_length) || !std::isfinite(target_lift_coefficient) ||
        !(lift_penalty_weight >= 0.0) || !std::isfinite(lift_penalty_weight) ||
        !(minimum_quadrilateral_quality > 0.0 && minimum_quadrilateral_quality <= 1.0) ||
        !std::isfinite(minimum_quadrilateral_quality) ||
        !(maximum_internal_nonorthogonality_degrees > 0.0 &&
          maximum_internal_nonorthogonality_degrees < 90.0) ||
        !std::isfinite(maximum_internal_nonorthogonality_degrees) ||
        !(maximum_internal_skewness > 0.0) || !std::isfinite(maximum_internal_skewness) ||
        !(maximum_internal_expansion_ratio >= 1.0) ||
        !std::isfinite(maximum_internal_expansion_ratio) || maximum_evaluations == 0U) {
        throw std::invalid_argument("options physiques ou de coût NACA invalides");
    }
    stationary.validate();
}

PrimitiveState NacaFlowOptimizationOptions::freestream() const {
    if (!(freestream_density > 0.0) || !(freestream_pressure > 0.0) || !(mach_number > 0.0) ||
        !std::isfinite(freestream_density) || !std::isfinite(freestream_pressure) ||
        !std::isfinite(mach_number) || !std::isfinite(angle_of_attack_degrees) ||
        std::abs(angle_of_attack_degrees) >= 90.0) {
        throw std::invalid_argument("état amont NACA invalide");
    }
    const PrimitiveState resting{freestream_density, 0.0, 0.0, freestream_pressure};
    const double speed = mach_number * sound_speed(resting, gas);
    const double flow_angle = -angle_of_attack_degrees * std::numbers::pi / 180.0;
    return {freestream_density, speed * std::cos(flow_angle), speed * std::sin(flow_angle),
            freestream_pressure};
}

struct NacaFlowObjective::Implementation {
    explicit Implementation(NacaFlowOptimizationOptions input_options)
        : options(std::move(input_options)) {
        options.validate();
        namespace fs = std::filesystem;
        if (!fs::is_regular_file(options.geometry_path)) {
            throw std::invalid_argument("géométrie Gmsh NACA absente ou non régulière");
        }
        if (options.gmsh_executable.has_parent_path() &&
            !fs::is_regular_file(options.gmsh_executable)) {
            throw std::invalid_argument("exécutable Gmsh explicite absent ou non régulier");
        }

        const fs::path parent = options.work_directory.parent_path();
        if (!fs::is_directory(parent)) {
            throw std::invalid_argument("parent du dossier d'optimisation absent");
        }
        const fs::path canonical_root =
            fs::canonical(matching_temporary_root(options.work_directory));
        const fs::path canonical_parent = fs::weakly_canonical(parent);
        if (!path_has_prefix(canonical_parent, canonical_root)) {
            throw std::invalid_argument(
                "le parent canonique du dossier d'optimisation sort du répertoire temporaire");
        }
        std::error_code creation_error;
        if (!fs::create_directory(options.work_directory, creation_error)) {
            if (creation_error) {
                throw std::system_error(creation_error,
                                        "création du dossier d'optimisation impossible");
            }
            throw std::invalid_argument(
                "le dossier d'optimisation existe déjà et ne sera pas réutilisé");
        }

        evaluations_csv.open(options.work_directory / "evaluations.csv");
        if (!evaluations_csv) {
            throw std::runtime_error("création du journal evaluations.csv impossible");
        }
        evaluations_csv << "evaluation,status,";
        if (options.free_form) {
            const auto& config = *options.free_form;
            for (const auto* side : {"upper", "lower"}) {
                for (std::size_t i = 0; i < config.controls_per_side; ++i) {
                    evaluations_csv << side << '_' << i << "_norm,";
                }
            }
            evaluations_csv << "reference_m,reference_p,reference_t,";
            const auto& base = config.reference;
            GmshNacaMeshRequest request;
            request.gmsh_executable = options.gmsh_executable;
            request.geometry_path = options.geometry_path;
            request.output_path = options.work_directory / "reference.msh";
            request.parameters = {base.maximum_camber, base.camber_position, base.thickness_ratio,
                                  0.0, options.resolution_factor};
            // Le contour de référence comporte 60 r intervalles par côté.
            // Le nez et le bord de fuite sont fixes, soit 60 r - 1 degrés libres.
            const double required =
                0.5 * std::ceil(static_cast<double>(config.controls_per_side + 1U) / 30.);
            const double tangential = std::max(required, options.wall_resolution_factor);
            if (tangential > options.resolution_factor)
                request.parameters.wall_resolution_factor = tangential;
            auto mesh = generate_naca_multiblock_mesh(request);
            topology.emplace(mesh);
            profile.emplace(std::move(mesh), config.controls_per_side, config.max_displacement);
            progress.open(options.work_directory / "progress.csv");
            progress << "evaluation,step,residual_maximum,cl,cd\n"
                     << std::setprecision(17) << std::flush;
            if (!progress) {
                throw std::runtime_error("création de progress.csv impossible");
            }
        } else {
            evaluations_csv
                << "m_norm,p_norm,t_norm,maximum_camber,camber_position,thickness_ratio,";
        }
        evaluations_csv
            << "nodes,cells,quad_quality_min,nonorthogonality_max_deg,"
               "skewness_max,expansion_max,steps,time,residual_maximum,cl,cd,objective,message\n";
        evaluations_csv.flush();
    }

    void append_record(const EvaluationRecord& record) {
        evaluations_csv << record.id << ',' << record.status << ',' << std::setprecision(17);
        for (const double value : record.normalized) {
            evaluations_csv << value << ',';
        }
        evaluations_csv << record.physical.maximum_camber << ',' << record.physical.camber_position
                        << ',' << record.physical.thickness_ratio << ',' << record.node_count << ','
                        << record.cell_count << ',';
        write_optional_double(evaluations_csv, record.minimum_quadrilateral_quality);
        evaluations_csv << ',';
        write_optional_double(evaluations_csv, record.maximum_internal_nonorthogonality_degrees);
        evaluations_csv << ',';
        write_optional_double(evaluations_csv, record.maximum_internal_skewness);
        evaluations_csv << ',';
        write_optional_double(evaluations_csv, record.maximum_internal_expansion_ratio);
        evaluations_csv << ',' << record.step_count << ',';
        write_optional_double(evaluations_csv, record.time);
        evaluations_csv << ',';
        write_optional_double(evaluations_csv, record.maximum_residual);
        evaluations_csv << ',';
        write_optional_double(evaluations_csv, record.lift_coefficient);
        evaluations_csv << ',';
        write_optional_double(evaluations_csv, record.drag_coefficient);
        evaluations_csv << ',';
        write_optional_double(evaluations_csv, record.objective);
        evaluations_csv << ',' << csv_text(record.message) << '\n';
        evaluations_csv.flush();
        if (!evaluations_csv) {
            throw std::runtime_error("écriture du journal evaluations.csv impossible");
        }
    }

    NacaPhysicalDesign reference_design(std::span<const double> point) const {
        if (!options.free_form) {
            return denormalize_naca_design(point);
        }
        if (point.size() != 2U * options.free_form->controls_per_side ||
            !std::all_of(point.begin(), point.end(),
                         [](double x) { return finite_in_closed_interval(x, 0.0, 1.0); })) {
            throw std::invalid_argument("coordonnées normalisées de forme libre invalides");
        }
        return options.free_form->reference;
    }

    [[nodiscard]] Mesh2d make_mesh(EvaluationRecord& record, const std::string& stem) {
        const auto& physical = record.physical;
        GmshNacaMeshRequest request;
        request.gmsh_executable = options.gmsh_executable;
        request.geometry_path = options.geometry_path;
        request.output_path = options.work_directory / (stem + ".msh");
        request.parameters = {physical.maximum_camber, physical.camber_position,
                              physical.thickness_ratio, options.geometry_angle_degrees,
                              options.resolution_factor};

        Mesh2d mesh;
        try {
            if (profile) {
                mesh = profile->deform(record.normalized);
                // Les stencils adjoints utilisent les maillages en mémoire.
                if (record.id != 0U) {
                    write_free_form_mesh(mesh, request.output_path);
                    write_free_form_controls(profile->control_points(mesh),
                                             options.work_directory / (stem + "_controls.csv"));
                    write_free_form_contour(mesh, options.work_directory / (stem + "_contour.csv"));
                }
            } else {
                mesh = generate_naca_multiblock_mesh(request);
            }
        } catch (const FreeFormInfeasible& error) {
            throw CandidateInfeasible(error.what());
        } catch (const GmshExecutionError&) {
            throw;
        } catch (const NacaMeshValidationError& error) {
            throw CandidateInfeasible("maillage refusé : " + std::string{error.what()});
        }
        record.node_count = mesh.node_count();
        record.cell_count = mesh.cell_count();
        if (!topology.has_value()) {
            topology.emplace(mesh);
        } else if (!topology->matches(mesh)) {
            throw CandidateInfeasible(
                "maillage refusé : la topologie ou les tags dépendent de la forme");
        }

        try {
            const PrimitiveState quality_reference = options.freestream();
            const MeshQualityReport quality = analyze_mesh_quality(
                mesh, {{quality_reference.velocity_x, quality_reference.velocity_y},
                       options.reference_length});
            record.minimum_quadrilateral_quality = quality.quadrilateral_native_quality.minimum;
            record.maximum_internal_nonorthogonality_degrees =
                quality.internal_nonorthogonality_degrees.maximum;
            record.maximum_internal_skewness = quality.internal_skewness.maximum;
            record.maximum_internal_expansion_ratio =
                quality.internal_normal_expansion_ratio.maximum;
            const bool complete_quad_report =
                quality.quadrilateral_count == mesh.cell_count() &&
                quality.quadrilateral_native_quality.count == mesh.cell_count() &&
                quality.internal_nonorthogonality_degrees.count > 0U &&
                quality.internal_skewness.count > 0U &&
                quality.internal_normal_expansion_ratio.count > 0U;
            const bool thresholds_satisfied =
                record.minimum_quadrilateral_quality >= options.minimum_quadrilateral_quality &&
                record.maximum_internal_nonorthogonality_degrees <=
                    options.maximum_internal_nonorthogonality_degrees &&
                record.maximum_internal_skewness <= options.maximum_internal_skewness &&
                record.maximum_internal_expansion_ratio <= options.maximum_internal_expansion_ratio;
            if (!complete_quad_report || !thresholds_satisfied) {
                std::ostringstream message;
                message << std::setprecision(8) << "maillage refusé par la qualité : q_quad_min="
                        << record.minimum_quadrilateral_quality
                        << " (seuil >= " << options.minimum_quadrilateral_quality
                        << "), nonorth_max=" << record.maximum_internal_nonorthogonality_degrees
                        << " (seuil <= " << options.maximum_internal_nonorthogonality_degrees
                        << "), skewness_max=" << record.maximum_internal_skewness
                        << " (seuil <= " << options.maximum_internal_skewness
                        << "), expansion_max=" << record.maximum_internal_expansion_ratio
                        << " (seuil <= " << options.maximum_internal_expansion_ratio << ')';
                throw CandidateInfeasible(message.str());
            }
        } catch (const CandidateInfeasible&) {
            throw;
        } catch (const std::invalid_argument& error) {
            throw CandidateInfeasible("analyse de qualité refusée : " + std::string{error.what()});
        } catch (const std::runtime_error& error) {
            throw CandidateInfeasible("analyse de qualité refusée : " + std::string{error.what()});
        }
        return mesh;
    }

    [[nodiscard]] ObjectiveValue evaluate(std::span<const double> normalized_design,
                                          bool force_retain = false) {
        const NacaPhysicalDesign physical = reference_design(normalized_design);
        if (statistics.attempted_evaluation_count >= options.maximum_evaluations) {
            throw EvaluationBudgetExceeded("budget maximal d'évaluations CFD atteint");
        }

        primal.reset();
        ++statistics.attempted_evaluation_count;
        EvaluationRecord record;
        record.id = statistics.attempted_evaluation_count;
        record.normalized.assign(normalized_design.begin(), normalized_design.end());
        record.physical = physical;
        const std::string stem = evaluation_stem(record.id);

        try {
            Mesh2d mesh = make_mesh(record, stem);
            // Les groupes physiques appartiennent au contrat de la géométrie,
            // pas aux variables m/p/t. Une frontière inconnue est donc une
            // erreur fatale de configuration, jamais un candidat à contourner.
            BoundarySetup boundaries = make_boundary_setup(mesh);
            const PrimitiveState reference_state = options.freestream();
            const AerodynamicReference aerodynamic_reference{reference_state,
                                                             options.reference_length};
            FlowField final_state;
            StationarySampleObserver observe;
            if (options.free_form) {
                observe = [&](const StationaryHistorySample& sample) {
                    progress << record.id << ',' << sample.accepted_step_count << ','
                             << sample.residuals.maximum() << ','
                             << sample.loads.total.lift_coefficient << ','
                             << sample.loads.total.drag_coefficient << '\n'
                             << std::flush;
                    if (!progress) {
                        throw std::runtime_error("écriture de progress.csv impossible");
                    }
                };
            }
            StationaryRunResult stationary_result;
            if (options.backend == NacaBackend::Cpu) {
                CompressibleFiniteVolumeOperator spatial_operator(
                    mesh, options.gas, {options.dynamic_viscosity, options.prandtl_number},
                    std::move(boundaries.conditions), reference_state);
                CompressibleSolver solver(mesh, std::move(spatial_operator), options.gas);
                solver.initialize([reference_state](Vec2) { return reference_state; });
                stationary_result =
                    solver.run_until_stationary(options.stationary, aerodynamic_reference,
                                                boundaries.airfoil_tags, {}, observe);
                if (options.retain_primal_for_adjoint || force_retain)
                    final_state = solver.solution();
            } else {
                stationary_result =
                    solve_volume_stationary(mesh, options, aerodynamic_reference,
                                            boundaries.airfoil_tags, observe, final_state);
            }

            record.step_count = stationary_result.statistics.step_count;
            record.time = stationary_result.statistics.final_time;
            if (!stationary_result.history.empty()) {
                const StationaryHistorySample& latest = stationary_result.history.back();
                record.maximum_residual = latest.residuals.maximum();
                record.lift_coefficient = latest.loads.total.lift_coefficient;
                record.drag_coefficient = latest.loads.total.drag_coefficient;
            }
            write_stationary_history(options.work_directory / (stem + "_stationary.csv"),
                                     stationary_result.history);

            if (stationary_result.status != StationaryRunStatus::Converged) {
                record.status = "non_converged";
                record.message = "nombre maximal de pas stationnaires atteint";
                ++statistics.infeasible_evaluation_count;
                append_record(record);
                return ObjectiveValue::infeasible();
            }
            record.objective = naca_aerodynamic_objective(
                record.drag_coefficient, record.lift_coefficient, options.target_lift_coefficient,
                options.lift_penalty_weight);
            record.status = "feasible";
            record.message = "convergence stationnaire obtenue";
            if (options.retain_primal_for_adjoint || force_retain) {
                primal.emplace(PrimalState{record, std::move(mesh), std::move(final_state)});
            }
        } catch (const GmshExecutionError& error) {
            record.status = "fatal_error";
            record.message = error.what();
            append_record(record);
            throw;
        } catch (const std::system_error& error) {
            record.status = "fatal_error";
            record.message = error.what();
            append_record(record);
            throw;
        } catch (const CandidateInfeasible& error) {
            record.status = "infeasible";
            record.message = error.what();
            ++statistics.infeasible_evaluation_count;
            append_record(record);
            return ObjectiveValue::infeasible();
        } catch (const std::exception& error) {
            record.status = "fatal_error";
            record.message = std::string{"erreur interne ou de configuration : "} + error.what();
            append_record(record);
            throw;
        }

        if (options.free_form) {
            feasible.push_back(record);
        }
        ++statistics.feasible_evaluation_count;
        append_record(record);
        return {record.objective};
    }

    [[nodiscard]] ObjectiveEvaluation evaluate_adjoint(
        std::span<const double> design, const FiniteDifferenceObjectiveOptions& shape_options) {
        static_cast<void>(reference_design(design));
        shape_options.validate(design.size());
        if ((!primal.has_value() || !same_design(design, primal->record.normalized)) &&
            !evaluate(design, true).is_feasible()) {
            return ObjectiveEvaluation::infeasible();
        }
        const PrimalState& base = *primal;
        if (!(base.record.maximum_residual <= 1.0e-6)) {
            throw std::runtime_error(
                "adjoint stationnaire : le résidu direct doit être inférieur ou égal à 1e-6");
        }

        const PrimitiveState freestream = options.freestream();
        const AerodynamicReference reference{freestream, options.reference_length};
        const double speed = std::hypot(freestream.velocity_x, freestream.velocity_y);
        const Vec2 drag_axis{freestream.velocity_x / speed, freestream.velocity_y / speed};
        const Vec2 lift_axis{-drag_axis.y, drag_axis.x};
        const double lift_weight = 2.0 * options.lift_penalty_weight *
                                   (base.record.lift_coefficient - options.target_lift_coefficient);
        const double force_scale =
            0.5 * freestream.density * speed * speed * options.reference_length;
        const Vec2 force_derivative = (1.0 / force_scale) * (drag_axis + lift_weight * lift_axis);
        const TransportProperties transport{options.dynamic_viscosity, options.prandtl_number};
        const auto boundary = make_boundary_setup(base.mesh);
        // L'adjoint doit dériver les flux du solveur qui a convergé, y compris
        // sur chaque maillage perturbé utilisé dans le lagrangien.
        if (options.backend == NacaBackend::Cpu) {
            return gradient_from_operator(
                design, shape_options, base, reference, boundary.airfoil_tags, force_derivative,
                [&](const Mesh2d& mesh) {
                    return CompressibleFiniteVolumeOperator(mesh, options.gas, transport,
                                                            boundary.conditions, freestream);
                });
        }
        return gradient_from_operator(design, shape_options, base, reference, boundary.airfoil_tags,
                                      force_derivative, [&](const Mesh2d& mesh) {
                                          return VolumeSectionOperator(mesh, options.gas, transport,
                                                                       freestream,
                                                                       options.reference_length);
                                      });
    }

    template <class Factory>
    ObjectiveEvaluation gradient_from_operator(
        std::span<const double> design, const FiniteDifferenceObjectiveOptions& shape_options,
        const PrimalState& base, const AerodynamicReference& reference,
        std::span<const std::int32_t> wall_tags, Vec2 force_derivative,
        const Factory& make_operator) {
        auto spatial_operator = make_operator(base.mesh);
        FlowField base_residual(base.state.size());
        spatial_operator.compute(base.state, base_residual);
        const auto adjoint = solve_stationary_flow_adjoint(
            base.mesh, spatial_operator, base.state, reference, options.gas, wall_tags,
            force_derivative, options.adjoint_backend);

        const auto scales = stationary_residual_scales(reference, options.gas);
        FlowField residual(base.state.size());
        const std::size_t gradient_id = ++adjoint_count;
        std::size_t shape_mesh_count = 0U;
        const auto frozen_lagrangian = [&](std::span<const double> point) -> ObjectiveValue {
            if (same_design(point, base.record.normalized)) {
                return {base.record.objective};
            }
            EvaluationRecord record;
            record.physical = reference_design(point);
            record.normalized.assign(point.begin(), point.end());
            ++shape_mesh_count;
            const std::string stem = evaluation_stem(base.record.id) + "_adjoint_" +
                                     std::to_string(gradient_id) + "_shape_" +
                                     std::to_string(shape_mesh_count);
            Mesh2d mesh;
            try {
                mesh = make_mesh(record, stem);
            } catch (const CandidateInfeasible&) {
                return ObjectiveValue::infeasible();
            }
            // La topologie fixe garantit la correspondance des inconnues. On
            // réévalue le résidu sur le nouveau maillage à moyennes fixées.
            auto perturbed = make_operator(mesh);
            perturbed.compute(base.state, residual);
            const auto loads =
                perturbed.compute_aerodynamic_loads(base.state, reference, wall_tags);
            const double objective = naca_aerodynamic_objective(
                loads.total.drag_coefficient, loads.total.lift_coefficient,
                options.target_lift_coefficient, options.lift_penalty_weight);
            long double correction = 0.0L;
            for (std::size_t cell = 0; cell < base.state.size(); ++cell) {
                for (std::size_t k = 0; k < compressible_component_count; ++k) {
                    correction +=
                        static_cast<long double>(
                            adjoint.linear.lambda[cell * compressible_component_count + k]) *
                        (residual(k, cell) - base_residual(k, cell)) / scales[k];
                }
            }
            return {objective - static_cast<double>(correction)};
        };
        const auto bounds = options.design_bounds();
        const FiniteDifferenceObjective shape_derivative(frozen_lagrangian, bounds, shape_options);
        auto result = shape_derivative.value_and_gradient(design);
        append_adjoint_record(base.record.id, gradient_id, adjoint, shape_mesh_count,
                              result.is_feasible());
        return result;
    }

    void append_adjoint_record(std::size_t evaluation_id, std::size_t gradient_id,
                               const StationaryFlowAdjoint& adjoint, std::size_t shape_mesh_count,
                               bool feasible) {
        if (!adjoint_csv.is_open()) {
            adjoint_csv.open(options.work_directory / "adjoint.csv");
            adjoint_csv << "evaluation,gradient,status,colors,state_residual_calls,shape_meshes,"
                           "linear_iterations,linear_relative_residual,state_direction_error,"
                           "linear_backend,linear_seconds,state_step\n";
        }
        adjoint_csv << evaluation_id << ',' << gradient_id << ','
                    << (feasible ? "feasible" : "infeasible_shape_stencil") << ','
                    << adjoint.color_count << ',' << adjoint.state_residual_calls << ','
                    << shape_mesh_count << ',' << adjoint.linear.iterations << ','
                    << std::setprecision(17) << adjoint.linear.relative_residual << ','
                    << adjoint.state_direction_error << ','
                    << (options.adjoint_backend == AdjointBackend::Cuda ? "cuda" : "cpu") << ','
                    << adjoint.linear_seconds << ',' << adjoint.state_step << '\n';
        adjoint_csv.flush();
        if (!adjoint_csv) {
            throw std::runtime_error("écriture du journal adjoint.csv impossible");
        }
    }

    void record_accepted(std::size_t iteration, std::span<const double> design, double objective) {
        if (!options.free_form) {
            return;
        }
        const auto found =
            std::find_if(feasible.rbegin(), feasible.rend(), [&](const EvaluationRecord& record) {
                return same_design(design, record.normalized) && record.objective == objective;
            });
        if (found == feasible.rend()) {
            throw std::logic_error("point accepté sans évaluation CFD correspondante");
        }
        if (!accepted.is_open()) {
            accepted.open(options.work_directory / "accepted.csv");
            accepted << "iteration,evaluation,objective,cl,cd\n" << std::setprecision(17);
        }
        accepted << iteration << ',' << found->id << ',' << objective << ','
                 << found->lift_coefficient << ',' << found->drag_coefficient << '\n'
                 << std::flush;
        if (!accepted) {
            throw std::runtime_error("écriture de accepted.csv impossible");
        }
    }

    std::optional<FreeFormProfile> profile;
    std::ofstream progress;
    std::ofstream accepted;
    std::vector<EvaluationRecord> feasible;
    NacaFlowOptimizationOptions options;
    NacaFlowObjectiveStatistics statistics;
    std::optional<MeshTopology> topology;
    std::optional<PrimalState> primal;
    std::ofstream evaluations_csv;
    std::ofstream adjoint_csv;
    std::size_t adjoint_count{0U};
};

NacaFlowObjective::NacaFlowObjective(NacaFlowOptimizationOptions options)
    : implementation_(std::make_unique<Implementation>(std::move(options))) {}

NacaFlowObjective::~NacaFlowObjective() = default;
NacaFlowObjective::NacaFlowObjective(NacaFlowObjective&&) noexcept = default;
NacaFlowObjective& NacaFlowObjective::operator=(NacaFlowObjective&&) noexcept = default;

ObjectiveValue NacaFlowObjective::evaluate(std::span<const double> normalized_design) {
    return implementation_->evaluate(normalized_design);
}

ObjectiveEvaluation NacaFlowObjective::evaluate_adjoint(
    std::span<const double> normalized_design,
    const FiniteDifferenceObjectiveOptions& shape_difference_options) {
    return implementation_->evaluate_adjoint(normalized_design, shape_difference_options);
}

void NacaFlowObjective::record_accepted(std::size_t iteration, std::span<const double> design,
                                        double objective) {
    implementation_->record_accepted(iteration, design, objective);
}

ScalarObjective NacaFlowObjective::as_scalar_objective() {
    return
        [this](std::span<const double> normalized_design) { return evaluate(normalized_design); };
}

NacaFlowObjectiveStatistics NacaFlowObjective::statistics() const noexcept {
    return implementation_->statistics;
}

const std::filesystem::path& NacaFlowObjective::work_directory() const noexcept {
    return implementation_->options.work_directory;
}

}  // namespace pde::app
