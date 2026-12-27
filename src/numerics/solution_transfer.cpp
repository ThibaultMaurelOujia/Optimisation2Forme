#include "pde/numerics/solution_transfer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "pde/numerics/reconstruction.hpp"

namespace pde {
namespace {

struct Bounds2d {
    double minimum_x{std::numeric_limits<double>::infinity()};
    double maximum_x{-std::numeric_limits<double>::infinity()};
    double minimum_y{std::numeric_limits<double>::infinity()};
    double maximum_y{-std::numeric_limits<double>::infinity()};
};

Bounds2d mesh_bounds(const Mesh2d& mesh) {
    Bounds2d bounds;
    for (std::size_t node = 0U; node < mesh.node_count(); ++node) {
        bounds.minimum_x = std::min(bounds.minimum_x, mesh.node_x[node]);
        bounds.maximum_x = std::max(bounds.maximum_x, mesh.node_x[node]);
        bounds.minimum_y = std::min(bounds.minimum_y, mesh.node_y[node]);
        bounds.maximum_y = std::max(bounds.maximum_y, mesh.node_y[node]);
    }
    if (!(bounds.maximum_x > bounds.minimum_x) || !(bounds.maximum_y > bounds.minimum_y) ||
        !std::isfinite(bounds.minimum_x) || !std::isfinite(bounds.maximum_x) ||
        !std::isfinite(bounds.minimum_y) || !std::isfinite(bounds.maximum_y)) {
        throw std::invalid_argument("boîte englobante invalide pour le transfert de solution");
    }
    return bounds;
}

bool point_on_segment(Vec2 point, Vec2 first, Vec2 second, double tolerance) {
    const Vec2 edge = second - first;
    const Vec2 offset = point - first;
    const double edge_length = norm(edge);
    if (!(edge_length > 0.0)) {
        return false;
    }
    const double cross_product = edge.x * offset.y - edge.y * offset.x;
    const double projection = offset.x * edge.x + offset.y * edge.y;
    return std::abs(cross_product) <= tolerance * edge_length &&
           projection >= -tolerance * edge_length &&
           projection <= edge_length * edge_length + tolerance * edge_length;
}

bool point_in_cell(const Mesh2d& mesh, Index cell, Vec2 point, double tolerance) {
    const auto nodes = mesh.nodes_of_cell(cell);
    bool inside = false;
    for (std::size_t edge = 0U; edge < nodes.size(); ++edge) {
        const Index first_node = nodes[edge];
        const Index second_node = nodes[(edge + 1U) % nodes.size()];
        const Vec2 first{mesh.node_x[first_node], mesh.node_y[first_node]};
        const Vec2 second{mesh.node_x[second_node], mesh.node_y[second_node]};
        if (point_on_segment(point, first, second, tolerance)) {
            return true;
        }
        const bool crosses = (first.y > point.y) != (second.y > point.y);
        if (crosses) {
            const double intersection_x =
                first.x + (point.y - first.y) * (second.x - first.x) / (second.y - first.y);
            if (intersection_x >= point.x - tolerance) {
                inside = !inside;
            }
        }
    }
    return inside;
}

class CellLocator {
   public:
    explicit CellLocator(const Mesh2d& mesh) : mesh_(mesh), bounds_(mesh_bounds(mesh)) {
        const double width = bounds_.maximum_x - bounds_.minimum_x;
        const double height = bounds_.maximum_y - bounds_.minimum_y;
        const double aspect_ratio = width / height;
        const double cell_count = static_cast<double>(mesh_.cell_count());
        columns_ =
            std::clamp(static_cast<std::size_t>(std::ceil(std::sqrt(cell_count * aspect_ratio))),
                       std::size_t{1U}, std::size_t{4096U});
        rows_ =
            std::clamp(static_cast<std::size_t>(std::ceil(std::sqrt(cell_count / aspect_ratio))),
                       std::size_t{1U}, std::size_t{4096U});
        bins_.resize(columns_ * rows_);
        const double length_scale = std::max(width, height);
        tolerance_ = 256.0 * std::numeric_limits<double>::epsilon() * length_scale;

        for (Index cell = 0U; cell < mesh_.cell_count(); ++cell) {
            Bounds2d cell_bounds;
            for (const Index node : mesh_.nodes_of_cell(cell)) {
                cell_bounds.minimum_x = std::min(cell_bounds.minimum_x, mesh_.node_x[node]);
                cell_bounds.maximum_x = std::max(cell_bounds.maximum_x, mesh_.node_x[node]);
                cell_bounds.minimum_y = std::min(cell_bounds.minimum_y, mesh_.node_y[node]);
                cell_bounds.maximum_y = std::max(cell_bounds.maximum_y, mesh_.node_y[node]);
            }
            const std::size_t first_column = column(cell_bounds.minimum_x);
            const std::size_t last_column = column(cell_bounds.maximum_x);
            const std::size_t first_row = row(cell_bounds.minimum_y);
            const std::size_t last_row = row(cell_bounds.maximum_y);
            for (std::size_t row_index = first_row; row_index <= last_row; ++row_index) {
                for (std::size_t column_index = first_column; column_index <= last_column;
                     ++column_index) {
                    bins_[bin_index(column_index, row_index)].push_back(cell);
                }
            }
        }
    }

    [[nodiscard]] std::pair<Index, bool> locate(Vec2 point) const {
        const std::size_t center_column = column(point.x);
        const std::size_t center_row = row(point.y);
        Index containing = invalid_index;
        for (const Index cell : bins_[bin_index(center_column, center_row)]) {
            if (point_in_cell(mesh_, cell, point, tolerance_) &&
                (containing == invalid_index || cell < containing)) {
                containing = cell;
            }
        }
        if (containing != invalid_index) {
            return {containing, true};
        }

        Index nearest = invalid_index;
        double nearest_distance_squared = std::numeric_limits<double>::infinity();
        const std::size_t maximum_radius = std::max(columns_, rows_);
        for (std::size_t radius = 0U; radius < maximum_radius && nearest == invalid_index;
             ++radius) {
            const std::size_t minimum_column = center_column > radius ? center_column - radius : 0U;
            const std::size_t maximum_column = std::min(columns_ - 1U, center_column + radius);
            const std::size_t minimum_row = center_row > radius ? center_row - radius : 0U;
            const std::size_t maximum_row = std::min(rows_ - 1U, center_row + radius);
            for (std::size_t row_index = minimum_row; row_index <= maximum_row; ++row_index) {
                for (std::size_t column_index = minimum_column; column_index <= maximum_column;
                     ++column_index) {
                    if (radius > 0U && column_index > minimum_column &&
                        column_index < maximum_column && row_index > minimum_row &&
                        row_index < maximum_row) {
                        continue;
                    }
                    for (const Index cell : bins_[bin_index(column_index, row_index)]) {
                        const double delta_x = mesh_.cell_x[cell] - point.x;
                        const double delta_y = mesh_.cell_y[cell] - point.y;
                        const double distance_squared = delta_x * delta_x + delta_y * delta_y;
                        if (distance_squared < nearest_distance_squared ||
                            (distance_squared == nearest_distance_squared && cell < nearest)) {
                            nearest = cell;
                            nearest_distance_squared = distance_squared;
                        }
                    }
                }
            }
        }
        if (nearest == invalid_index) {
            throw std::runtime_error("aucune cellule donneuse trouvée pour le transfert");
        }
        return {nearest, false};
    }

   private:
    [[nodiscard]] std::size_t column(double x) const {
        const double normalized = (x - bounds_.minimum_x) / (bounds_.maximum_x - bounds_.minimum_x);
        if (!std::isfinite(normalized) || normalized <= 0.0) {
            return 0U;
        }
        if (normalized >= 1.0) {
            return columns_ - 1U;
        }
        return std::min(columns_ - 1U,
                        static_cast<std::size_t>(normalized * static_cast<double>(columns_)));
    }

    [[nodiscard]] std::size_t row(double y) const {
        const double normalized = (y - bounds_.minimum_y) / (bounds_.maximum_y - bounds_.minimum_y);
        if (!std::isfinite(normalized) || normalized <= 0.0) {
            return 0U;
        }
        if (normalized >= 1.0) {
            return rows_ - 1U;
        }
        return std::min(rows_ - 1U,
                        static_cast<std::size_t>(normalized * static_cast<double>(rows_)));
    }

    [[nodiscard]] std::size_t bin_index(std::size_t column_index,
                                        std::size_t row_index) const noexcept {
        return row_index * columns_ + column_index;
    }

    const Mesh2d& mesh_;
    Bounds2d bounds_;
    std::size_t columns_{1U};
    std::size_t rows_{1U};
    double tolerance_{0.0};
    std::vector<std::vector<Index>> bins_;
};

double mesh_area(const Mesh2d& mesh) {
    double area = 0.0;
    for (const double cell_area : mesh.cell_area) {
        area += cell_area;
    }
    if (!(area > 0.0) || !std::isfinite(area)) {
        throw std::invalid_argument("aire totale invalide pour le transfert");
    }
    return area;
}

std::array<double, compressible_component_count> area_weighted_mean(
    const Mesh2d& mesh, const Field<compressible_component_count>& solution, double total_area) {
    std::array<double, compressible_component_count> mean{};
    for (Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        for (std::size_t component = 0U; component < compressible_component_count; ++component) {
            mean[component] += mesh.cell_area[cell] * solution(component, cell);
        }
    }
    for (double& component : mean) {
        component /= total_area;
    }
    return mean;
}

bool is_physical(const ConservativeState& state, const IdealGas& gas) {
    try {
        static_cast<void>(conservative_to_primitive(state, gas));
        return true;
    } catch (const std::runtime_error&) {
        return false;
    }
}

bool all_states_physical(const Field<compressible_component_count>& solution, const IdealGas& gas) {
    for (std::size_t cell = 0U; cell < solution.size(); ++cell) {
        if (!is_physical(solution.value(cell), gas)) {
            return false;
        }
    }
    return true;
}

}  // namespace

ConservativeSolutionTransferResult transfer_conservative_solution(
    const Mesh2d& source_mesh, const Field<compressible_component_count>& source_solution,
    const Mesh2d& target_mesh, const IdealGas& gas) {
    source_mesh.validate();
    target_mesh.validate();
    gas.validate();
    if (source_solution.size() != source_mesh.cell_count()) {
        throw std::invalid_argument("champ source incompatible avec le maillage grossier");
    }
    for (Index cell = 0U; cell < source_mesh.cell_count(); ++cell) {
        if (!is_physical(source_solution.value(cell), gas)) {
            throw std::invalid_argument("état source non physique dans la cellule " +
                                        std::to_string(cell));
        }
    }

    ConservativeSolutionTransferResult result;
    result.solution = Field<compressible_component_count>(target_mesh.cell_count());
    result.statistics.source_area = mesh_area(source_mesh);
    result.statistics.target_area = mesh_area(target_mesh);
    result.statistics.source_mean =
        area_weighted_mean(source_mesh, source_solution, result.statistics.source_area);

    bool uniform = true;
    for (Index cell = 1U; cell < source_mesh.cell_count() && uniform; ++cell) {
        uniform = source_solution.value(cell) == source_solution.value(0U);
    }
    if (uniform) {
        const ConservativeState state = source_solution.value(0U);
        result.solution.fill(0.0);
        for (Index cell = 0U; cell < target_mesh.cell_count(); ++cell) {
            result.solution.set_value(cell, state);
        }
        result.statistics.source_mean = state;
        result.statistics.target_mean_before_correction = state;
        result.statistics.target_mean_after_correction = state;
        result.statistics.containing_donor_count = target_mesh.cell_count();
        return result;
    }

    QuadraticCellAverageGradient gradient_operator(source_mesh);
    Field<compressible_component_count> center(source_mesh.cell_count());
    Field<compressible_component_count> gradient_x(source_mesh.cell_count());
    Field<compressible_component_count> gradient_y(source_mesh.cell_count());
    for (std::size_t component = 0U; component < compressible_component_count; ++component) {
        gradient_operator.compute(source_solution.component(component), center.component(component),
                                  gradient_x.component(component), gradient_y.component(component));
    }

    const CellLocator locator(source_mesh);
    for (Index target_cell = 0U; target_cell < target_mesh.cell_count(); ++target_cell) {
        const Vec2 point = target_mesh.cell_center(target_cell);
        const auto [source_cell, contained] = locator.locate(point);
        if (contained) {
            ++result.statistics.containing_donor_count;
        } else {
            ++result.statistics.nearest_donor_fallback_count;
        }
        ConservativeState reconstructed{};
        const double delta_x = point.x - source_mesh.cell_x[source_cell];
        const double delta_y = point.y - source_mesh.cell_y[source_cell];
        for (std::size_t component = 0U; component < compressible_component_count; ++component) {
            reconstructed[component] = source_solution(component, source_cell) +
                                       gradient_x(component, source_cell) * delta_x +
                                       gradient_y(component, source_cell) * delta_y;
        }
        if (!is_physical(reconstructed, gas)) {
            reconstructed = source_solution.value(source_cell);
            ++result.statistics.nonphysical_reconstruction_fallback_count;
        }
        result.solution.set_value(target_cell, reconstructed);
    }

    result.statistics.target_mean_before_correction =
        area_weighted_mean(target_mesh, result.solution, result.statistics.target_area);
    std::array<double, compressible_component_count> correction{};
    for (std::size_t component = 0U; component < compressible_component_count; ++component) {
        correction[component] = result.statistics.source_mean[component] -
                                result.statistics.target_mean_before_correction[component];
    }
    Field<compressible_component_count> corrected = result.solution;
    for (Index cell = 0U; cell < target_mesh.cell_count(); ++cell) {
        for (std::size_t component = 0U; component < compressible_component_count; ++component) {
            corrected(component, cell) += correction[component];
        }
    }

    ConservativeState source_mean_state = result.statistics.source_mean;
    if (!is_physical(source_mean_state, gas)) {
        throw std::runtime_error("la moyenne conservative source n'est pas physique");
    }
    double positivity_factor = 1.0;
    if (!all_states_physical(corrected, gas)) {
        double lower = 0.0;
        double upper = 1.0;
        Field<compressible_component_count> candidate(target_mesh.cell_count());
        for (std::size_t iteration = 0U; iteration < 64U; ++iteration) {
            const double trial = 0.5 * (lower + upper);
            for (Index cell = 0U; cell < target_mesh.cell_count(); ++cell) {
                for (std::size_t component = 0U; component < compressible_component_count;
                     ++component) {
                    candidate(component, cell) = result.statistics.source_mean[component] +
                                                 trial * (corrected(component, cell) -
                                                          result.statistics.source_mean[component]);
                }
            }
            if (all_states_physical(candidate, gas)) {
                lower = trial;
            } else {
                upper = trial;
            }
        }
        positivity_factor = lower;
    }
    for (Index cell = 0U; cell < target_mesh.cell_count(); ++cell) {
        for (std::size_t component = 0U; component < compressible_component_count; ++component) {
            result.solution(component, cell) =
                result.statistics.source_mean[component] +
                positivity_factor *
                    (corrected(component, cell) - result.statistics.source_mean[component]);
        }
    }
    if (!all_states_physical(result.solution, gas)) {
        throw std::runtime_error("le transfert conservatif n'a pas garanti la positivité");
    }
    result.statistics.positivity_rescaling_factor = positivity_factor;
    result.statistics.target_mean_after_correction =
        area_weighted_mean(target_mesh, result.solution, result.statistics.target_area);
    for (std::size_t component = 0U; component < compressible_component_count; ++component) {
        const double scale = std::max(1.0, std::abs(result.statistics.source_mean[component]));
        result.statistics.maximum_relative_mean_error =
            std::max(result.statistics.maximum_relative_mean_error,
                     std::abs(result.statistics.target_mean_after_correction[component] -
                              result.statistics.source_mean[component]) /
                         scale);
    }
    if (result.statistics.maximum_relative_mean_error > 5.0e-12) {
        throw std::runtime_error("le transfert ne conserve pas les moyennes conservatives");
    }
    return result;
}

}  // namespace pde
