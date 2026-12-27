#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pde/io/gmsh_reader.hpp"
#include "pde/mesh/mesh_quality.hpp"

namespace {

struct CommandLine {
    std::vector<std::filesystem::path> mesh_paths;
    double flow_angle_degrees{0.0};
    pde::MeshQualityOptions quality;
};

void print_help() {
    std::cout << "Usage: pde_mesh_quality --mesh <fichier.msh> [--mesh <autre.msh>] [options]\n"
              << "  --flow-angle <degrés>       direction du courant (défaut 0)\n"
              << "  --chord <longueur>          corde de référence (défaut 1)\n"
              << "  --wake-length <cordes>      longueur analysée en aval (défaut 2)\n"
              << "  --wake-half-height <cordes> demi-hauteur analysée (défaut 0.15)\n"
              << "  --anisotropy-threshold <r>  rapport d'aspect pour mesurer l'alignement "
                 "(défaut 1.5)\n";
}

CommandLine parse_command_line(int argc, char** argv) {
    CommandLine result;
    const auto require_value = [&](int& index, std::string_view option) -> std::string {
        if (index + 1 >= argc) {
            throw std::invalid_argument("valeur manquante après " + std::string(option));
        }
        return argv[++index];
    };
    for (int index = 1; index < argc; ++index) {
        const std::string_view option = argv[index];
        if (option == "--help" || option == "-h") {
            print_help();
            std::exit(0);
        }
        if (option == "--mesh") {
            result.mesh_paths.emplace_back(require_value(index, option));
        } else if (option == "--flow-angle") {
            result.flow_angle_degrees = std::stod(require_value(index, option));
        } else if (option == "--chord") {
            result.quality.chord_length = std::stod(require_value(index, option));
        } else if (option == "--wake-length") {
            result.quality.wake_length_in_chords = std::stod(require_value(index, option));
        } else if (option == "--wake-half-height") {
            result.quality.wake_half_height_in_chords = std::stod(require_value(index, option));
        } else if (option == "--anisotropy-threshold") {
            result.quality.anisotropy_threshold = std::stod(require_value(index, option));
        } else {
            throw std::invalid_argument("option inconnue : " + std::string(option));
        }
    }
    if (result.mesh_paths.empty()) {
        throw std::invalid_argument("au moins une option --mesh est requise");
    }
    if (!std::isfinite(result.flow_angle_degrees)) {
        throw std::invalid_argument("angle d'écoulement non fini");
    }
    constexpr double degrees_to_radians = 3.141592653589793238462643383279502884 / 180.0;
    const double angle = result.flow_angle_degrees * degrees_to_radians;
    result.quality.flow_direction = {std::cos(angle), std::sin(angle)};
    result.quality.validate();
    return result;
}

void print_distribution(std::string_view name, const pde::MetricDistribution& values) {
    std::cout << "  " << std::left << std::setw(31) << name << std::right;
    if (values.count == 0U) {
        std::cout << " n/a\n";
        return;
    }
    std::cout << " n=" << std::setw(7) << values.count << " min=" << std::setw(10) << values.minimum
              << " p01=" << std::setw(10) << values.percentile_01 << " p50=" << std::setw(10)
              << values.median << " p95=" << std::setw(10) << values.percentile_95
              << " p99=" << std::setw(10) << values.percentile_99 << " max=" << std::setw(10)
              << values.maximum << '\n';
}

void print_cell_location(std::string_view name, const pde::CellMetricLocation& location) {
    std::cout << "  " << std::left << std::setw(31) << name << std::right;
    if (!location.valid) {
        std::cout << " n/a\n";
        return;
    }
    std::cout << " cellule=" << location.cell << " centre=(" << location.position.x << ", "
              << location.position.y << ") valeur=" << location.value << '\n';
}

void print_face_location(std::string_view name, const pde::FaceMetricLocation& location) {
    std::cout << "  " << std::left << std::setw(31) << name << std::right;
    if (!location.valid) {
        std::cout << " n/a\n";
        return;
    }
    std::cout << " face=" << location.face << " nœuds=" << location.node_a << '/' << location.node_b
              << " cellules=" << location.owner << '/';
    if (location.neighbour == pde::invalid_index) {
        std::cout << "bord";
    } else {
        std::cout << location.neighbour;
    }
    std::cout << " centre=(" << location.position.x << ", " << location.position.y
              << ") valeur=" << location.value << '\n';
}

double percentage(std::size_t numerator, std::size_t denominator) {
    return denominator == 0U
               ? 0.0
               : 100.0 * static_cast<double>(numerator) / static_cast<double>(denominator);
}

void print_report(const std::filesystem::path& path, const pde::MeshQualityReport& report) {
    std::cout << "\n=== " << path << " ===\n" << std::setprecision(9);
    std::cout << "Topologie\n"
              << "  nœuds/cellules/faces            " << report.node_count << '/'
              << report.cell_count << '/' << report.face_count << '\n'
              << "  triangles/quadrilatères/autres " << report.triangle_count << '/'
              << report.quadrilateral_count << '/' << report.other_cell_count << '\n'
              << "  fraction de quadrilatères      "
              << percentage(report.quadrilateral_count, report.cell_count) << " %\n";
    std::cout << "Cellules\n";
    print_distribution("qualité native triangles", report.triangle_native_quality);
    print_distribution("qualité native quadrilatères", report.quadrilateral_native_quality);
    print_distribution("angle minimal [deg]", report.minimum_cell_angle_degrees);
    print_distribution("angle maximal [deg]", report.maximum_cell_angle_degrees);
    print_distribution("rapport d'aspect par moments", report.cell_aspect_ratio);
    print_cell_location("minimum qualité triangle",
                        report.minimum_triangle_native_quality_location);
    print_cell_location("minimum qualité quadrilatère",
                        report.minimum_quadrilateral_native_quality_location);
    std::cout << "Faces intérieures\n";
    print_distribution("non-orthogonalité [deg]", report.internal_nonorthogonality_degrees);
    print_distribution("skewness / longueur face", report.internal_skewness);
    print_distribution("expansion normale", report.internal_normal_expansion_ratio);
    print_face_location("maximum non-orthogonalité",
                        report.maximum_internal_nonorthogonality_location);
    print_face_location("maximum skewness", report.maximum_internal_skewness_location);
    print_face_location("maximum expansion", report.maximum_internal_normal_expansion_location);
    std::cout << "Paroi\n"
              << "  faces reconnues                 " << report.wall_face_count << '\n';
    print_distribution("non-orthogonalité [deg]", report.wall_nonorthogonality_degrees);
    print_distribution("alignement axe/tangente [deg]",
                       report.wall_principal_axis_alignment_degrees);
    print_distribution("pas tangentiel", report.wall_tangential_spacing);
    print_distribution("hauteur normale", report.wall_normal_height);
    print_face_location("maximum non-orthogonalité", report.maximum_wall_nonorthogonality_location);
    print_face_location("maximum désalignement",
                        report.maximum_wall_principal_axis_alignment_location);
    if (report.has_trailing_edge) {
        std::cout << "Bord de fuite\n"
                  << "  position                         " << report.trailing_edge.x << ", "
                  << report.trailing_edge.y << '\n'
                  << "  cellules incidentes              "
                  << report.trailing_edge_incident_cell_count << '\n'
                  << "  support aval/transverse          "
                  << report.trailing_edge_downstream_support << " / "
                  << report.trailing_edge_crossflow_support << '\n';
        print_distribution("pas de paroi incident", report.trailing_edge_wall_spacing);
        print_distribution("hauteur normale incidente", report.trailing_edge_normal_height);
    }
    std::cout << "Sillage\n"
              << "  cellules/quadrilatères/aniso    " << report.wake_cell_count << '/'
              << report.wake_quadrilateral_count << '/' << report.wake_anisotropic_cell_count
              << '\n'
              << "  fraction quadrilatères/aniso    "
              << percentage(report.wake_quadrilateral_count, report.wake_cell_count) << " % / "
              << percentage(report.wake_anisotropic_cell_count, report.wake_cell_count) << " %\n";
    print_distribution("rapport d'aspect", report.wake_aspect_ratio);
    print_distribution("alignement axe/courant [deg]",
                       report.wake_principal_axis_alignment_degrees);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const CommandLine command_line = parse_command_line(argc, argv);
        for (const auto& path : command_line.mesh_paths) {
            const pde::Mesh2d mesh = pde::GmshReader::read(path);
            print_report(path, pde::analyze_mesh_quality(mesh, command_line.quality));
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Erreur : " << error.what() << '\n';
        return 1;
    }
}
