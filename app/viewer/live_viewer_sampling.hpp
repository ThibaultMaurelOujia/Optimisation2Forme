#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace pde::app::detail {

struct ScreenPoint {
    double x{0.0};
    double y{0.0};

    [[nodiscard]] bool operator==(const ScreenPoint&) const noexcept = default;
};

[[nodiscard]] inline bool point_in_polygon(ScreenPoint point,
                                           std::span<const ScreenPoint> polygon) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || polygon.size() < 3U) {
        throw std::invalid_argument("point ou polygone invalide pour le visualiseur");
    }
    bool inside = false;
    for (std::size_t index = 0U, previous = polygon.size() - 1U; index < polygon.size();
         previous = index++) {
        const ScreenPoint first = polygon[previous];
        const ScreenPoint second = polygon[index];
        if (!std::isfinite(first.x) || !std::isfinite(first.y) || !std::isfinite(second.x) ||
            !std::isfinite(second.y)) {
            throw std::invalid_argument("sommet non fini dans le polygone du visualiseur");
        }
        const double segment_x = second.x - first.x;
        const double segment_y = second.y - first.y;
        const double point_x = point.x - first.x;
        const double point_y = point.y - first.y;
        const double coordinate_scale =
            std::max({1.0, std::abs(first.x), std::abs(first.y), std::abs(second.x),
                      std::abs(second.y), std::abs(point.x), std::abs(point.y)});
        const double tolerance =
            64.0 * std::numeric_limits<double>::epsilon() * coordinate_scale * coordinate_scale;
        const double cross_product = segment_x * point_y - segment_y * point_x;
        const double segment_projection = point_x * segment_x + point_y * segment_y;
        const double segment_length_squared = segment_x * segment_x + segment_y * segment_y;
        if (std::abs(cross_product) <= tolerance && segment_projection >= -tolerance &&
            segment_projection <= segment_length_squared + tolerance) {
            return true;
        }

        const bool crosses_scanline = (first.y > point.y) != (second.y > point.y);
        if (crosses_scanline) {
            const double intersection_x = first.x + (point.y - first.y) * segment_x / segment_y;
            if (point.x < intersection_x) {
                inside = !inside;
            }
        }
    }
    return inside;
}

struct VelocitySample {
    std::size_t source_index{0U};
    ScreenPoint anchor{};

    [[nodiscard]] bool operator==(const VelocitySample&) const noexcept = default;
};

struct VelocitySamplingLayout {
    std::vector<VelocitySample> samples;
    std::size_t column_count{0U};
    std::size_t row_count{0U};
    double step_x{0.0};
    double step_y{0.0};
    double maximum_assignment_distance{0.0};
};

struct ArrowDimensions {
    double length{0.0};
    double shaft_half_width{0.0};
    double head_length{0.0};
    double head_half_width{0.0};
};

struct VelocityArrowGeometry {
    ScreenPoint tail_left{};
    ScreenPoint tail_right{};
    ScreenPoint shaft_left{};
    ScreenPoint shaft_right{};
    ScreenPoint tip{};
    ScreenPoint head_left{};
    ScreenPoint head_right{};
};

// Une flèche pour environ huit cellules évite de répéter artificiellement la
// même information sur les maillages grossiers. La limite pixel prend ensuite
// le relais sur les maillages fins.
inline constexpr std::size_t cells_per_velocity_sample = 8U;
inline constexpr std::size_t maximum_velocity_sample_count = 500U;
inline constexpr double minimum_velocity_spacing_pixels = 48.0;
inline constexpr double maximum_velocity_spacing_pixels = 72.0;
inline constexpr double minimum_visible_speed_fraction = 0.015;

[[nodiscard]] inline VelocitySamplingLayout build_velocity_sampling_layout(
    std::span<const ScreenPoint> cell_centers, unsigned int width, unsigned int height) {
    if (width == 0U || height == 0U) {
        throw std::invalid_argument("dimensions écran nulles pour l'échantillonnage des vitesses");
    }

    VelocitySamplingLayout layout;
    if (cell_centers.empty()) {
        return layout;
    }

    const double screen_width = static_cast<double>(width);
    const double screen_height = static_cast<double>(height);
    std::size_t visible_cell_count = 0U;
    for (const ScreenPoint point : cell_centers) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
            throw std::invalid_argument("centroïde non fini pour l'échantillonnage des vitesses");
        }
        if (point.x >= 0.0 && point.x <= screen_width && point.y >= 0.0 &&
            point.y <= screen_height) {
            ++visible_cell_count;
        }
    }
    if (visible_cell_count == 0U) {
        return layout;
    }

    const double minimum_dimension = static_cast<double>(std::min(width, height));
    const double preferred_spacing =
        std::clamp(0.075 * minimum_dimension, minimum_velocity_spacing_pixels,
                   maximum_velocity_spacing_pixels);
    const auto pixel_columns = std::max<std::size_t>(
        1U, static_cast<std::size_t>(std::floor(screen_width / preferred_spacing)));
    const auto pixel_rows = std::max<std::size_t>(
        1U, static_cast<std::size_t>(std::floor(screen_height / preferred_spacing)));
    const std::size_t pixel_capacity = pixel_columns * pixel_rows;
    const std::size_t mesh_capacity = std::max<std::size_t>(
        1U, (visible_cell_count + cells_per_velocity_sample - 1U) / cells_per_velocity_sample);
    const std::size_t target_count =
        std::min({pixel_capacity, mesh_capacity, maximum_velocity_sample_count});

    const double aspect_ratio = screen_width / screen_height;
    auto columns = std::max<std::size_t>(
        1U, static_cast<std::size_t>(
                std::lround(std::sqrt(static_cast<double>(target_count) * aspect_ratio))));
    columns = std::min({columns, pixel_columns, target_count});
    auto rows = std::max<std::size_t>(1U, target_count / columns);
    rows = std::min(rows, pixel_rows);
    while ((columns + 1U) * rows <= target_count && columns < pixel_columns) {
        if (static_cast<double>(columns) / static_cast<double>(rows) >= aspect_ratio) {
            break;
        }
        ++columns;
    }
    while (columns * (rows + 1U) <= target_count && rows < pixel_rows) {
        if (static_cast<double>(columns) / static_cast<double>(rows) <= aspect_ratio) {
            break;
        }
        ++rows;
    }

    layout.column_count = columns;
    layout.row_count = rows;
    layout.step_x = screen_width / static_cast<double>(columns);
    layout.step_y = screen_height / static_cast<double>(rows);
    layout.maximum_assignment_distance = 0.72 * std::hypot(layout.step_x, layout.step_y);
    const double maximum_distance_squared =
        layout.maximum_assignment_distance * layout.maximum_assignment_distance;

    std::vector<bool> source_used(cell_centers.size(), false);
    layout.samples.reserve(columns * rows);
    for (std::size_t row = 0U; row < rows; ++row) {
        for (std::size_t column = 0U; column < columns; ++column) {
            const ScreenPoint anchor{
                (static_cast<double>(column) + 0.5) * layout.step_x,
                (static_cast<double>(row) + 0.5) * layout.step_y,
            };
            std::size_t best_source = cell_centers.size();
            double best_distance_squared = std::numeric_limits<double>::infinity();
            for (std::size_t source = 0U; source < cell_centers.size(); ++source) {
                if (source_used[source]) {
                    continue;
                }
                const ScreenPoint point = cell_centers[source];
                if (point.x < 0.0 || point.x > screen_width || point.y < 0.0 ||
                    point.y > screen_height) {
                    continue;
                }
                const double delta_x = point.x - anchor.x;
                const double delta_y = point.y - anchor.y;
                const double distance_squared = delta_x * delta_x + delta_y * delta_y;
                if (distance_squared < best_distance_squared) {
                    best_distance_squared = distance_squared;
                    best_source = source;
                }
            }
            if (best_source != cell_centers.size() &&
                best_distance_squared <= maximum_distance_squared) {
                source_used[best_source] = true;
                layout.samples.push_back(VelocitySample{best_source, anchor});
            }
        }
    }
    return layout;
}

[[nodiscard]] inline ArrowDimensions velocity_arrow_dimensions(double relative_speed,
                                                               double anchor_spacing) {
    if (!std::isfinite(relative_speed) || !std::isfinite(anchor_spacing) || anchor_spacing <= 0.0) {
        throw std::invalid_argument("échelle invalide pour une flèche de vitesse");
    }
    if (relative_speed < minimum_visible_speed_fraction) {
        return {};
    }

    const double normalized_speed = std::clamp(relative_speed, 0.0, 1.0);
    const double maximum_length = 0.42 * anchor_spacing;
    const double minimum_length = std::min(5.0, maximum_length);
    const double length = std::min(
        maximum_length, std::max(minimum_length, maximum_length * std::sqrt(normalized_speed)));
    const double shaft_half_width = std::clamp(0.055 * length, 1.0, 2.0);
    const double head_length = std::min(0.42 * length, std::clamp(0.30 * length, 3.5, 8.0));
    const double head_half_width = std::max(2.0 * shaft_half_width, 0.17 * length);
    return {length, shaft_half_width, head_length, head_half_width};
}

[[nodiscard]] inline VelocityArrowGeometry build_velocity_arrow_geometry(ScreenPoint anchor,
                                                                         double velocity_x,
                                                                         double velocity_y,
                                                                         ArrowDimensions dimensions,
                                                                         double outline = 0.0) {
    const double speed = std::hypot(velocity_x, velocity_y);
    if (!(speed > 0.0) || !std::isfinite(speed) || !std::isfinite(outline) || outline < 0.0 ||
        !(dimensions.length > 0.0)) {
        throw std::invalid_argument("géométrie invalide pour une flèche de vitesse");
    }

    const double direction_x = velocity_x / speed;
    const double direction_y = -velocity_y / speed;
    const double perpendicular_x = -direction_y;
    const double perpendicular_y = direction_x;
    const double length = dimensions.length + 2.0 * outline;
    const double shaft_half_width = dimensions.shaft_half_width + outline;
    const double head_length = dimensions.head_length + outline;
    const double head_half_width = dimensions.head_half_width + outline;

    const ScreenPoint tail{anchor.x - 0.5 * length * direction_x,
                           anchor.y - 0.5 * length * direction_y};
    const ScreenPoint tip{anchor.x + 0.5 * length * direction_x,
                          anchor.y + 0.5 * length * direction_y};
    const ScreenPoint head_base{tip.x - head_length * direction_x,
                                tip.y - head_length * direction_y};
    return {
        {tail.x + shaft_half_width * perpendicular_x, tail.y + shaft_half_width * perpendicular_y},
        {tail.x - shaft_half_width * perpendicular_x, tail.y - shaft_half_width * perpendicular_y},
        {head_base.x + shaft_half_width * perpendicular_x,
         head_base.y + shaft_half_width * perpendicular_y},
        {head_base.x - shaft_half_width * perpendicular_x,
         head_base.y - shaft_half_width * perpendicular_y},
        tip,
        {head_base.x + head_half_width * perpendicular_x,
         head_base.y + head_half_width * perpendicular_y},
        {head_base.x - head_half_width * perpendicular_x,
         head_base.y - head_half_width * perpendicular_y},
    };
}

}  // namespace pde::app::detail
