#include "pde/mesh/mesh_quality.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pde {
namespace {

constexpr double radians_to_degrees = 180.0 / 3.141592653589793238462643383279502884;

double percentile(const std::vector<double>& sorted_values, double fraction) {
    const double position = fraction * static_cast<double>(sorted_values.size() - 1U);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = static_cast<std::size_t>(std::ceil(position));
    if (lower == upper) {
        return sorted_values[lower];
    }
    return sorted_values[lower] +
           (position - static_cast<double>(lower)) * (sorted_values[upper] - sorted_values[lower]);
}

MetricDistribution summarize(std::vector<double> values) {
    if (values.empty()) {
        return {};
    }
    std::sort(values.begin(), values.end());
    return {values.size(),
            values.front(),
            percentile(values, 0.01),
            percentile(values, 0.50),
            percentile(values, 0.95),
            percentile(values, 0.99),
            values.back()};
}

void update_minimum(CellMetricLocation& location, double value, Index cell, Vec2 position) {
    if (!location.valid || value < location.value) {
        location = {true, value, cell, position};
    }
}

void update_maximum(FaceMetricLocation& location, double value, const Mesh2d& mesh, Index face) {
    if (!location.valid || value > location.value) {
        location = {true,
                    value,
                    face,
                    mesh.face_node_a[face],
                    mesh.face_node_b[face],
                    mesh.face_owner[face],
                    mesh.face_neighbour[face],
                    mesh.face_center(face)};
    }
}

std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

bool is_wall_face(const Mesh2d& mesh, Index face) {
    const auto iterator = mesh.boundary_names.find(mesh.face_boundary_tag[face]);
    if (iterator == mesh.boundary_names.end()) {
        return false;
    }
    const std::string name = lowercase(iterator->second);
    return name.find("wall") != std::string::npos || name.find("airfoil") != std::string::npos ||
           name.find("paroi") != std::string::npos;
}

double cross(Vec2 first, Vec2 second) noexcept { return first.x * second.y - first.y * second.x; }

double acute_angle_degrees(Vec2 first, Vec2 second) noexcept {
    const double denominator = norm(first) * norm(second);
    if (!(denominator > 0.0)) {
        return 90.0;
    }
    const double cosine = std::clamp(std::abs(dot(first, second)) / denominator, 0.0, 1.0);
    return std::acos(cosine) * radians_to_degrees;
}

double directed_angle_degrees(Vec2 first, Vec2 second) noexcept {
    const double denominator = norm(first) * norm(second);
    if (!(denominator > 0.0)) {
        return 180.0;
    }
    const double cosine = std::clamp(dot(first, second) / denominator, -1.0, 1.0);
    return std::acos(cosine) * radians_to_degrees;
}

double moment_aspect_ratio(const Mesh2d& mesh, Index cell) noexcept {
    const double xx = mesh.cell_moment_xx[cell];
    const double xy = mesh.cell_moment_xy[cell];
    const double yy = mesh.cell_moment_yy[cell];
    const double trace = xx + yy;
    const double discriminant = std::hypot(xx - yy, 2.0 * xy);
    const double maximum_eigenvalue = 0.5 * (trace + discriminant);
    const double minimum_eigenvalue = 0.5 * (trace - discriminant);
    if (!(minimum_eigenvalue > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    return std::sqrt(maximum_eigenvalue / minimum_eigenvalue);
}

Vec2 principal_axis(const Mesh2d& mesh, Index cell) noexcept {
    const double angle = 0.5 * std::atan2(2.0 * mesh.cell_moment_xy[cell],
                                          mesh.cell_moment_xx[cell] - mesh.cell_moment_yy[cell]);
    return {std::cos(angle), std::sin(angle)};
}

struct CellMetricBuffers {
    std::vector<double> triangle_quality;
    std::vector<double> quadrilateral_quality;
    std::vector<double> minimum_angle;
    std::vector<double> maximum_angle;
    std::vector<double> aspect_ratio;
};

void append_cell_metrics(const Mesh2d& mesh, Index cell, CellMetricBuffers& values,
                         MeshQualityReport& report) {
    const auto nodes = mesh.nodes_of_cell(cell);
    if (nodes.size() == 3U) {
        ++report.triangle_count;
    } else if (nodes.size() == 4U) {
        ++report.quadrilateral_count;
    } else {
        ++report.other_cell_count;
    }

    double minimum_angle = 180.0;
    double maximum_angle = 0.0;
    double squared_edge_length_sum = 0.0;
    double minimum_scaled_jacobian = 1.0;
    for (std::size_t local = 0; local < nodes.size(); ++local) {
        const Index previous = nodes[(local + nodes.size() - 1U) % nodes.size()];
        const Index current = nodes[local];
        const Index next = nodes[(local + 1U) % nodes.size()];
        const Vec2 incoming{mesh.node_x[current] - mesh.node_x[previous],
                            mesh.node_y[current] - mesh.node_y[previous]};
        const Vec2 outgoing{mesh.node_x[next] - mesh.node_x[current],
                            mesh.node_y[next] - mesh.node_y[current]};
        const double incoming_length = norm(incoming);
        const double outgoing_length = norm(outgoing);
        const Vec2 toward_previous{-incoming.x, -incoming.y};
        const double angle = directed_angle_degrees(toward_previous, outgoing);
        minimum_angle = std::min(minimum_angle, angle);
        maximum_angle = std::max(maximum_angle, angle);
        squared_edge_length_sum += outgoing_length * outgoing_length;
        minimum_scaled_jacobian =
            std::min(minimum_scaled_jacobian,
                     cross(incoming, outgoing) / (incoming_length * outgoing_length));
    }
    values.minimum_angle.push_back(minimum_angle);
    values.maximum_angle.push_back(maximum_angle);
    values.aspect_ratio.push_back(moment_aspect_ratio(mesh, cell));
    if (nodes.size() == 3U) {
        const double quality =
            4.0 * std::sqrt(3.0) * mesh.cell_area[cell] / squared_edge_length_sum;
        values.triangle_quality.push_back(quality);
        update_minimum(report.minimum_triangle_native_quality_location, quality, cell,
                       mesh.cell_center(cell));
    } else if (nodes.size() == 4U) {
        values.quadrilateral_quality.push_back(minimum_scaled_jacobian);
        update_minimum(report.minimum_quadrilateral_native_quality_location,
                       minimum_scaled_jacobian, cell, mesh.cell_center(cell));
    }
}

}  // namespace

void MeshQualityOptions::validate() const {
    const double flow_norm = norm(flow_direction);
    if (!(std::isfinite(flow_direction.x) && std::isfinite(flow_direction.y) &&
          std::isfinite(flow_norm)) ||
        !(flow_norm > 0.0)) {
        throw std::invalid_argument("direction d'écoulement invalide pour la qualité du maillage");
    }
    if (!(chord_length > 0.0) || !std::isfinite(chord_length) || !(wake_length_in_chords > 0.0) ||
        !std::isfinite(wake_length_in_chords) || !(wake_half_height_in_chords > 0.0) ||
        !std::isfinite(wake_half_height_in_chords) || !(anisotropy_threshold > 1.0) ||
        !std::isfinite(anisotropy_threshold)) {
        throw std::invalid_argument("échelles invalides pour la qualité du maillage");
    }
}

MeshQualityReport analyze_mesh_quality(const Mesh2d& mesh, const MeshQualityOptions& options) {
    options.validate();
    mesh.validate();

    MeshQualityReport report;
    report.node_count = mesh.node_count();
    report.cell_count = mesh.cell_count();
    report.face_count = mesh.face_count();

    const double inverse_flow_norm = 1.0 / norm(options.flow_direction);
    const Vec2 flow{inverse_flow_norm * options.flow_direction.x,
                    inverse_flow_norm * options.flow_direction.y};
    const Vec2 crossflow{-flow.y, flow.x};

    CellMetricBuffers cell_values;
    cell_values.triangle_quality.reserve(mesh.cell_count());
    cell_values.quadrilateral_quality.reserve(mesh.cell_count());
    cell_values.minimum_angle.reserve(mesh.cell_count());
    cell_values.maximum_angle.reserve(mesh.cell_count());
    cell_values.aspect_ratio.reserve(mesh.cell_count());
    for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
        append_cell_metrics(mesh, cell, cell_values, report);
    }

    std::vector<double> internal_nonorthogonality;
    std::vector<double> internal_skewness;
    std::vector<double> internal_expansion;
    std::vector<double> wall_nonorthogonality;
    std::vector<double> wall_alignment;
    std::vector<double> wall_tangential_spacing;
    std::vector<double> wall_normal_height;
    std::vector<bool> wall_node_mask(mesh.node_count(), false);
    std::size_t wall_node_count = 0U;
    for (Index face = 0; face < mesh.face_count(); ++face) {
        const Index owner = mesh.face_owner[face];
        const Index neighbour = mesh.face_neighbour[face];
        const Vec2 normal = mesh.face_normal(face);
        if (neighbour != invalid_index) {
            const Vec2 center_vector = mesh.cell_center(neighbour) - mesh.cell_center(owner);
            const double nonorthogonality = directed_angle_degrees(normal, center_vector);
            internal_nonorthogonality.push_back(nonorthogonality);
            update_maximum(report.maximum_internal_nonorthogonality_location, nonorthogonality,
                           mesh, face);
            const double normal_distance = dot(normal, center_vector);
            double skewness = 0.0;
            if (std::abs(normal_distance) <=
                64.0 * std::numeric_limits<double>::epsilon() * norm(center_vector)) {
                skewness = std::numeric_limits<double>::infinity();
            } else {
                const Vec2 owner_to_face = mesh.face_center(face) - mesh.cell_center(owner);
                const double interpolation = dot(normal, owner_to_face) / normal_distance;
                const Vec2 intersection = mesh.cell_center(owner) + interpolation * center_vector;
                skewness = norm(intersection - mesh.face_center(face)) / mesh.face_length[face];
            }
            internal_skewness.push_back(skewness);
            update_maximum(report.maximum_internal_skewness_location, skewness, mesh, face);
            const double expansion = std::max(mesh.cell_area[owner], mesh.cell_area[neighbour]) /
                                     std::min(mesh.cell_area[owner], mesh.cell_area[neighbour]);
            internal_expansion.push_back(expansion);
            update_maximum(report.maximum_internal_normal_expansion_location, expansion, mesh,
                           face);
            continue;
        }
        if (!is_wall_face(mesh, face)) {
            continue;
        }
        ++report.wall_face_count;
        for (const Index node : {mesh.face_node_a[face], mesh.face_node_b[face]}) {
            if (!wall_node_mask[node]) {
                wall_node_mask[node] = true;
                ++wall_node_count;
            }
        }
        const Vec2 owner_to_face = mesh.face_center(face) - mesh.cell_center(owner);
        const double wall_nonorthogonality_value = directed_angle_degrees(normal, owner_to_face);
        wall_nonorthogonality.push_back(wall_nonorthogonality_value);
        update_maximum(report.maximum_wall_nonorthogonality_location, wall_nonorthogonality_value,
                       mesh, face);
        wall_tangential_spacing.push_back(mesh.face_length[face]);
        wall_normal_height.push_back(2.0 * std::abs(dot(normal, owner_to_face)));
        if (cell_values.aspect_ratio[owner] >= options.anisotropy_threshold) {
            const Vec2 tangent{-normal.y, normal.x};
            const double alignment = acute_angle_degrees(principal_axis(mesh, owner), tangent);
            wall_alignment.push_back(alignment);
            update_maximum(report.maximum_wall_principal_axis_alignment_location, alignment, mesh,
                           face);
        }
    }

    std::vector<Index> trailing_edge_nodes;
    if (wall_node_count > 0U) {
        double maximum_streamwise_coordinate = -std::numeric_limits<double>::infinity();
        for (std::size_t node_position = 0; node_position < mesh.node_count(); ++node_position) {
            if (!wall_node_mask[node_position]) {
                continue;
            }
            const Index node = static_cast<Index>(node_position);
            maximum_streamwise_coordinate = std::max(
                maximum_streamwise_coordinate, dot({mesh.node_x[node], mesh.node_y[node]}, flow));
        }
        const double tolerance = 1024.0 * std::numeric_limits<double>::epsilon() *
                                 (std::abs(maximum_streamwise_coordinate) + options.chord_length);
        Vec2 trailing_edge_sum{};
        for (std::size_t node_position = 0; node_position < mesh.node_count(); ++node_position) {
            if (!wall_node_mask[node_position]) {
                continue;
            }
            const Index node = static_cast<Index>(node_position);
            const Vec2 point{mesh.node_x[node], mesh.node_y[node]};
            if (maximum_streamwise_coordinate - dot(point, flow) <= tolerance) {
                trailing_edge_nodes.push_back(node);
                trailing_edge_sum = trailing_edge_sum + point;
            }
        }
        const double inverse_count = 1.0 / static_cast<double>(trailing_edge_nodes.size());
        report.trailing_edge = inverse_count * trailing_edge_sum;
        report.has_trailing_edge = true;
    }

    std::vector<double> trailing_edge_spacing;
    std::vector<double> trailing_edge_normal_height;
    if (report.has_trailing_edge) {
        std::vector<bool> trailing_edge_node_mask(mesh.node_count(), false);
        for (const Index node : trailing_edge_nodes) {
            trailing_edge_node_mask[node] = true;
        }
        std::vector<bool> incident_cells(mesh.cell_count(), false);
        for (Index face = 0; face < mesh.face_count(); ++face) {
            if (!is_wall_face(mesh, face)) {
                continue;
            }
            if (!trailing_edge_node_mask[mesh.face_node_a[face]] &&
                !trailing_edge_node_mask[mesh.face_node_b[face]]) {
                continue;
            }
            trailing_edge_spacing.push_back(mesh.face_length[face]);
            const Index owner = mesh.face_owner[face];
            const Vec2 owner_to_face = mesh.face_center(face) - mesh.cell_center(owner);
            trailing_edge_normal_height.push_back(
                2.0 * std::abs(dot(mesh.face_normal(face), owner_to_face)));
        }
        for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
            for (const Index node : mesh.nodes_of_cell(cell)) {
                if (trailing_edge_node_mask[node]) {
                    incident_cells[cell] = true;
                    ++report.trailing_edge_incident_cell_count;
                    break;
                }
            }
            if (!incident_cells[cell]) {
                continue;
            }
            for (const Index node : mesh.nodes_of_cell(cell)) {
                const Vec2 displacement{mesh.node_x[node] - report.trailing_edge.x,
                                        mesh.node_y[node] - report.trailing_edge.y};
                report.trailing_edge_downstream_support =
                    std::max(report.trailing_edge_downstream_support, dot(displacement, flow));
                report.trailing_edge_crossflow_support = std::max(
                    report.trailing_edge_crossflow_support, std::abs(dot(displacement, crossflow)));
            }
        }
    }

    std::vector<double> wake_aspect_ratio;
    std::vector<double> wake_alignment;
    if (report.has_trailing_edge) {
        for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
            const Vec2 displacement = mesh.cell_center(cell) - report.trailing_edge;
            const double downstream_distance = dot(displacement, flow);
            const double crossflow_distance = std::abs(dot(displacement, crossflow));
            if (downstream_distance < 0.0 ||
                downstream_distance > options.wake_length_in_chords * options.chord_length ||
                crossflow_distance > options.wake_half_height_in_chords * options.chord_length) {
                continue;
            }
            ++report.wake_cell_count;
            if (mesh.nodes_of_cell(cell).size() == 4U) {
                ++report.wake_quadrilateral_count;
            }
            const double aspect_ratio = cell_values.aspect_ratio[cell];
            wake_aspect_ratio.push_back(aspect_ratio);
            if (aspect_ratio >= options.anisotropy_threshold) {
                ++report.wake_anisotropic_cell_count;
                wake_alignment.push_back(acute_angle_degrees(principal_axis(mesh, cell), flow));
            }
        }
    }

    report.triangle_native_quality = summarize(std::move(cell_values.triangle_quality));
    report.quadrilateral_native_quality = summarize(std::move(cell_values.quadrilateral_quality));
    report.minimum_cell_angle_degrees = summarize(std::move(cell_values.minimum_angle));
    report.maximum_cell_angle_degrees = summarize(std::move(cell_values.maximum_angle));
    report.cell_aspect_ratio = summarize(std::move(cell_values.aspect_ratio));
    report.internal_nonorthogonality_degrees = summarize(std::move(internal_nonorthogonality));
    report.internal_skewness = summarize(std::move(internal_skewness));
    report.internal_normal_expansion_ratio = summarize(std::move(internal_expansion));
    report.wall_nonorthogonality_degrees = summarize(std::move(wall_nonorthogonality));
    report.wall_principal_axis_alignment_degrees = summarize(std::move(wall_alignment));
    report.wall_tangential_spacing = summarize(std::move(wall_tangential_spacing));
    report.wall_normal_height = summarize(std::move(wall_normal_height));
    report.trailing_edge_wall_spacing = summarize(std::move(trailing_edge_spacing));
    report.trailing_edge_normal_height = summarize(std::move(trailing_edge_normal_height));
    report.wake_aspect_ratio = summarize(std::move(wake_aspect_ratio));
    report.wake_principal_axis_alignment_degrees = summarize(std::move(wake_alignment));
    return report;
}

}  // namespace pde
