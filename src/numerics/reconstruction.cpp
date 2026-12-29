#include "pde/numerics/reconstruction.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace pde {
namespace {

constexpr std::size_t quadratic_term_count = 5U;
constexpr double minimum_scaled_qr_diagonal_ratio = 1.0e-10;

struct LocalWeights {
    std::vector<double> center;
    std::vector<double> gradient_x;
    std::vector<double> gradient_y;
    double qr_diagonal_ratio{0.0};
};

struct StencilCandidate {
    Index cell{invalid_index};
    std::size_t ring{0U};
    double squared_distance{0.0};
};

struct LocalCoordinateTransform {
    // z = T (x - xc). Le Cholesky impose t01 = 0, mais le stockage complet
    // garde explicite la transformation gradient = transpose(T) * grad_z.
    double t00{0.0};
    double t01{0.0};
    double t10{0.0};
    double t11{0.0};
};

std::array<double, compressible_component_count> to_array(const PrimitiveState& primitive) {
    return {primitive.density, primitive.velocity_x, primitive.velocity_y, primitive.pressure};
}

PrimitiveState from_array(const std::array<double, compressible_component_count>& values) {
    return {values[0], values[1], values[2], values[3]};
}

Index other_cell(const Mesh2d& mesh, Index face, Index cell) noexcept {
    return mesh.face_owner[face] == cell ? mesh.face_neighbour[face] : mesh.face_owner[face];
}

double squared_center_distance(const Mesh2d& mesh, Index first, Index second) noexcept {
    const double dx = mesh.cell_x[first] - mesh.cell_x[second];
    const double dy = mesh.cell_y[first] - mesh.cell_y[second];
    return dx * dx + dy * dy;
}

bool lies_on_fluid_side_of_target_boundary(const Mesh2d& mesh, Index target,
                                           Index candidate) noexcept {
    const Vec2 candidate_center = mesh.cell_center(candidate);
    for (const Index face : mesh.faces_of_cell(target)) {
        if (mesh.face_neighbour[face] != invalid_index) {
            continue;
        }
        const Vec2 displacement = candidate_center - mesh.face_center(face);
        const double geometric_scale = std::hypot(displacement.x, displacement.y) +
                                       mesh.face_length[face] + std::sqrt(mesh.cell_area[target]);
        const double tolerance = 512.0 * std::numeric_limits<double>::epsilon() * geometric_scale;
        // La normale d'une face de bord sort de sa cellule propriétaire. Une
        // candidate positive se trouve donc au-delà de la tangente locale :
        // typiquement de l'autre côté d'un bord de fuite ou d'un angle vif.
        if (dot(displacement, mesh.face_normal(face)) > tolerance) {
            return false;
        }
    }
    return true;
}

bool build_local_coordinate_transform(const Mesh2d& mesh, Index cell,
                                      std::span<const Index> stencil,
                                      LocalCoordinateTransform& transform) {
    double covariance_xx = 0.0;
    double covariance_xy = 0.0;
    double covariance_yy = 0.0;
    for (const Index other : stencil) {
        const double dx = mesh.cell_x[other] - mesh.cell_x[cell];
        const double dy = mesh.cell_y[other] - mesh.cell_y[cell];
        covariance_xx += dx * dx;
        covariance_xy += dx * dy;
        covariance_yy += dy * dy;
    }
    const double inverse_count = 1.0 / static_cast<double>(stencil.size());
    covariance_xx *= inverse_count;
    covariance_xy *= inverse_count;
    covariance_yy *= inverse_count;
    const double covariance_scale = covariance_xx + covariance_yy;
    if (!(covariance_xx > 0.0) || !(covariance_scale > 0.0) || !std::isfinite(covariance_scale)) {
        return false;
    }

    // S = L L^T puis T = L^-1. Cette normalisation affine blanchit le nuage
    // de centroïdes et évite de confondre anisotropie physique et perte de rang.
    const double l00 = std::sqrt(covariance_xx);
    const double l10 = covariance_xy / l00;
    const double remaining_variance = covariance_yy - l10 * l10;
    if (!(remaining_variance > 1.0e-14 * covariance_scale) || !std::isfinite(remaining_variance)) {
        return false;
    }
    const double l11 = std::sqrt(remaining_variance);
    transform.t00 = 1.0 / l00;
    transform.t01 = 0.0;
    transform.t10 = -l10 / (l00 * l11);
    transform.t11 = 1.0 / l11;
    return std::isfinite(transform.t00) && std::isfinite(transform.t10) &&
           std::isfinite(transform.t11);
}

std::array<double, 3U> transform_symmetric_tensor(const LocalCoordinateTransform& transform,
                                                  double xx, double xy, double yy) noexcept {
    const double transformed_xx = transform.t00 * transform.t00 * xx +
                                  2.0 * transform.t00 * transform.t01 * xy +
                                  transform.t01 * transform.t01 * yy;
    const double transformed_xy =
        transform.t00 * transform.t10 * xx +
        (transform.t00 * transform.t11 + transform.t01 * transform.t10) * xy +
        transform.t01 * transform.t11 * yy;
    const double transformed_yy = transform.t10 * transform.t10 * xx +
                                  2.0 * transform.t10 * transform.t11 * xy +
                                  transform.t11 * transform.t11 * yy;
    return {transformed_xx, transformed_xy, transformed_yy};
}

bool build_local_weights(const Mesh2d& mesh, Index cell, std::span<const Index> stencil,
                         LocalWeights& result) {
    const std::size_t row_count = stencil.size();
    if (row_count < quadratic_term_count) {
        return false;
    }

    LocalCoordinateTransform transform;
    if (!build_local_coordinate_transform(mesh, cell, stencil, transform)) {
        return false;
    }
    const auto target_moments = transform_symmetric_tensor(
        transform, mesh.cell_moment_xx[cell], mesh.cell_moment_xy[cell], mesh.cell_moment_yy[cell]);

    std::vector<double> matrix(row_count * quadratic_term_count, 0.0);
    std::vector<double> square_root_weights(row_count, 0.0);
    for (std::size_t row = 0; row < row_count; ++row) {
        const Index other = stencil[row];
        const double dx = mesh.cell_x[other] - mesh.cell_x[cell];
        const double dy = mesh.cell_y[other] - mesh.cell_y[cell];
        const double normalized_x = transform.t00 * dx + transform.t01 * dy;
        const double normalized_y = transform.t10 * dx + transform.t11 * dy;
        const double normalized_distance = std::hypot(normalized_x, normalized_y);
        if (!(normalized_distance > 100.0 * std::numeric_limits<double>::epsilon())) {
            return false;
        }
        const double square_root_weight = 1.0 / normalized_distance;
        square_root_weights[row] = square_root_weight;

        const auto moment_difference = transform_symmetric_tensor(
            transform, dx * dx + mesh.cell_moment_xx[other] - mesh.cell_moment_xx[cell],
            dx * dy + mesh.cell_moment_xy[other] - mesh.cell_moment_xy[cell],
            dy * dy + mesh.cell_moment_yy[other] - mesh.cell_moment_yy[cell]);
        const std::array<double, quadratic_term_count> basis{
            normalized_x, normalized_y, 0.5 * moment_difference[0], moment_difference[1],
            0.5 * moment_difference[2]};
        for (std::size_t column = 0; column < quadratic_term_count; ++column) {
            matrix[row * quadratic_term_count + column] = square_root_weight * basis[column];
        }
    }

    // Équilibrage des colonnes avant le QR : les coordonnées sont déjà
    // adimensionnées, mais les monômes linéaires et quadratiques n'ont pas la
    // même norme sur un stencil unilatéral.
    std::array<double, quadratic_term_count> column_scales{};
    for (std::size_t column = 0; column < quadratic_term_count; ++column) {
        double squared_norm = 0.0;
        for (std::size_t row = 0; row < row_count; ++row) {
            const double value = matrix[row * quadratic_term_count + column];
            squared_norm += value * value;
        }
        column_scales[column] = std::sqrt(squared_norm);
        if (!(column_scales[column] > 0.0) || !std::isfinite(column_scales[column])) {
            return false;
        }
        for (std::size_t row = 0; row < row_count; ++row) {
            matrix[row * quadratic_term_count + column] /= column_scales[column];
        }
    }

    // QR de Householder avec pivotage de colonnes. La matrice finale contient
    // R dans son triangle supérieur ; les réflecteurs sont gardés séparément.
    std::array<std::size_t, quadratic_term_count> permutation{};
    std::iota(permutation.begin(), permutation.end(), 0U);
    std::vector<double> householder(quadratic_term_count * row_count, 0.0);
    std::array<double, quadratic_term_count> diagonal{};
    for (std::size_t step = 0; step < quadratic_term_count; ++step) {
        std::size_t pivot = step;
        double pivot_squared_norm = -1.0;
        for (std::size_t column = step; column < quadratic_term_count; ++column) {
            double squared_norm = 0.0;
            for (std::size_t row = step; row < row_count; ++row) {
                const double value = matrix[row * quadratic_term_count + column];
                squared_norm += value * value;
            }
            if (squared_norm > pivot_squared_norm) {
                pivot_squared_norm = squared_norm;
                pivot = column;
            }
        }
        if (pivot != step) {
            for (std::size_t row = 0; row < row_count; ++row) {
                std::swap(matrix[row * quadratic_term_count + step],
                          matrix[row * quadratic_term_count + pivot]);
            }
            std::swap(permutation[step], permutation[pivot]);
        }

        double column_squared_norm = 0.0;
        for (std::size_t row = step; row < row_count; ++row) {
            const double value = matrix[row * quadratic_term_count + step];
            column_squared_norm += value * value;
        }
        const double column_norm = std::sqrt(column_squared_norm);
        if (!(column_norm > 0.0) || !std::isfinite(column_norm)) {
            return false;
        }
        const double first_value = matrix[step * quadratic_term_count + step];
        const double alpha = first_value >= 0.0 ? -column_norm : column_norm;
        double reflector_squared_norm = 0.0;
        for (std::size_t row = step; row < row_count; ++row) {
            double value = matrix[row * quadratic_term_count + step];
            if (row == step) {
                value -= alpha;
            }
            householder[step * row_count + row] = value;
            reflector_squared_norm += value * value;
        }
        const double reflector_norm = std::sqrt(reflector_squared_norm);
        if (!(reflector_norm > 0.0) || !std::isfinite(reflector_norm)) {
            return false;
        }
        for (std::size_t row = step; row < row_count; ++row) {
            householder[step * row_count + row] /= reflector_norm;
        }
        for (std::size_t column = step; column < quadratic_term_count; ++column) {
            double projection = 0.0;
            for (std::size_t row = step; row < row_count; ++row) {
                projection += householder[step * row_count + row] *
                              matrix[row * quadratic_term_count + column];
            }
            for (std::size_t row = step; row < row_count; ++row) {
                matrix[row * quadratic_term_count + column] -=
                    2.0 * householder[step * row_count + row] * projection;
            }
        }
        matrix[step * quadratic_term_count + step] = alpha;
        for (std::size_t row = step + 1U; row < row_count; ++row) {
            matrix[row * quadratic_term_count + step] = 0.0;
        }
        diagonal[step] = std::abs(alpha);
    }

    const auto [minimum_diagonal, maximum_diagonal] =
        std::minmax_element(diagonal.begin(), diagonal.end());
    if (!(*minimum_diagonal > minimum_scaled_qr_diagonal_ratio * *maximum_diagonal)) {
        return false;
    }
    result.qr_diagonal_ratio = *maximum_diagonal / *minimum_diagonal;
    result.center.assign(row_count, 0.0);
    result.gradient_x.assign(row_count, 0.0);
    result.gradient_y.assign(row_count, 0.0);

    std::vector<double> transformed_rhs(row_count, 0.0);
    for (std::size_t active_row = 0; active_row < row_count; ++active_row) {
        std::fill(transformed_rhs.begin(), transformed_rhs.end(), 0.0);
        transformed_rhs[active_row] = square_root_weights[active_row];
        for (std::size_t step = 0; step < quadratic_term_count; ++step) {
            double projection = 0.0;
            for (std::size_t row = step; row < row_count; ++row) {
                projection += householder[step * row_count + row] * transformed_rhs[row];
            }
            for (std::size_t row = step; row < row_count; ++row) {
                transformed_rhs[row] -= 2.0 * householder[step * row_count + row] * projection;
            }
        }

        std::array<double, quadratic_term_count> pivoted_solution{};
        for (std::size_t reverse = quadratic_term_count; reverse > 0U; --reverse) {
            const std::size_t row = reverse - 1U;
            double value = transformed_rhs[row];
            for (std::size_t column = row + 1U; column < quadratic_term_count; ++column) {
                value -= matrix[row * quadratic_term_count + column] * pivoted_solution[column];
            }
            pivoted_solution[row] = value / matrix[row * quadratic_term_count + row];
        }

        std::array<double, quadratic_term_count> coefficients{};
        for (std::size_t column = 0; column < quadratic_term_count; ++column) {
            const std::size_t original_column = permutation[column];
            coefficients[original_column] =
                pivoted_solution[column] / column_scales[original_column];
        }
        result.gradient_x[active_row] =
            transform.t00 * coefficients[0] + transform.t10 * coefficients[1];
        result.gradient_y[active_row] =
            transform.t01 * coefficients[0] + transform.t11 * coefficients[1];
        result.center[active_row] =
            -(0.5 * target_moments[0] * coefficients[2] + target_moments[1] * coefficients[3] +
              0.5 * target_moments[2] * coefficients[4]);
    }
    return true;
}

double venkatakrishnan_limiter(double increment, double allowed_increment, double epsilon_squared) {
    if (std::abs(increment) <= std::numeric_limits<double>::epsilon()) {
        return 1.0;
    }
    const double numerator = allowed_increment * allowed_increment +
                             2.0 * allowed_increment * increment + epsilon_squared;
    const double denominator = allowed_increment * allowed_increment +
                               allowed_increment * increment + 2.0 * increment * increment +
                               epsilon_squared;
    if (std::abs(denominator) <= std::numeric_limits<double>::epsilon()) {
        return 0.0;
    }
    return std::clamp(numerator / denominator, 0.0, 1.0);
}

}  // namespace

QuadraticCellAverageGradient::QuadraticCellAverageGradient(const Mesh2d& mesh,
                                                           std::size_t target_stencil_size,
                                                           std::size_t maximum_stencil_size)
    : cell_count_(mesh.cell_count()) {
    if (target_stencil_size < quadratic_term_count || maximum_stencil_size < target_stencil_size) {
        throw std::invalid_argument("tailles de stencil P2 invalides");
    }
    if (cell_count_ <= quadratic_term_count) {
        throw std::invalid_argument(
            "reconstruction P2 impossible : moins de six cellules disponibles");
    }
    mesh.validate();

    stencil_offsets_.reserve(cell_count_ + 1U);
    stencil_offsets_.push_back(0U);
    std::vector<Index> marks(cell_count_, invalid_index);
    std::vector<Index> frontier;
    std::vector<Index> next_frontier;
    std::vector<StencilCandidate> candidates;
    std::vector<Index> candidate_cells;
    statistics_.minimum_stencil_size = std::numeric_limits<std::size_t>::max();

    for (Index cell = 0; cell < cell_count_; ++cell) {
        frontier.clear();
        next_frontier.clear();
        candidates.clear();
        candidate_cells.clear();
        frontier.push_back(cell);
        marks[cell] = cell;
        std::size_t next_ring = 1U;
        while (!frontier.empty() && candidates.size() < maximum_stencil_size) {
            next_frontier.clear();
            for (const Index current : frontier) {
                for (const Index face : mesh.faces_of_cell(current)) {
                    const Index other = other_cell(mesh, face, current);
                    if (other == invalid_index || marks[other] == cell) {
                        continue;
                    }
                    marks[other] = cell;
                    next_frontier.push_back(other);
                    if (lies_on_fluid_side_of_target_boundary(mesh, cell, other)) {
                        candidates.push_back(
                            {other, next_ring, squared_center_distance(mesh, cell, other)});
                    } else {
                        ++statistics_.boundary_filtered_candidate_count;
                    }
                }
            }
            frontier.swap(next_frontier);
            ++next_ring;
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const StencilCandidate& first, const StencilCandidate& second) {
                      if (first.ring != second.ring) {
                          return first.ring < second.ring;
                      }
                      if (first.squared_distance != second.squared_distance) {
                          return first.squared_distance < second.squared_distance;
                      }
                      return first.cell < second.cell;
                  });
        if (candidates.size() > maximum_stencil_size) {
            candidates.resize(maximum_stencil_size);
        }
        candidate_cells.reserve(candidates.size());
        for (const auto& candidate : candidates) {
            candidate_cells.push_back(candidate.cell);
        }

        const std::size_t first_stencil_size =
            std::min(std::max(target_stencil_size, quadratic_term_count), candidate_cells.size());
        LocalWeights local_weights;
        std::size_t accepted_stencil_size = 0U;
        for (std::size_t stencil_size = first_stencil_size; stencil_size <= candidate_cells.size();
             ++stencil_size) {
            const std::span<const Index> stencil(candidate_cells.data(), stencil_size);
            if (build_local_weights(mesh, cell, stencil, local_weights)) {
                accepted_stencil_size = stencil_size;
                break;
            }
        }
        if (accepted_stencil_size == 0U) {
            throw std::runtime_error("stencil P2 de rang insuffisant pour la cellule " +
                                     std::to_string(cell));
        }
        if (stencil_cells_.size() + accepted_stencil_size >
            static_cast<std::size_t>(std::numeric_limits<Index>::max())) {
            throw std::overflow_error("stockage CSR des stencils P2 trop grand");
        }
        stencil_cells_.insert(
            stencil_cells_.end(), candidate_cells.begin(),
            candidate_cells.begin() + static_cast<std::ptrdiff_t>(accepted_stencil_size));
        center_weights_.insert(center_weights_.end(), local_weights.center.begin(),
                               local_weights.center.end());
        gradient_x_weights_.insert(gradient_x_weights_.end(), local_weights.gradient_x.begin(),
                                   local_weights.gradient_x.end());
        gradient_y_weights_.insert(gradient_y_weights_.end(), local_weights.gradient_y.begin(),
                                   local_weights.gradient_y.end());
        stencil_offsets_.push_back(static_cast<Index>(stencil_cells_.size()));
        statistics_.minimum_stencil_size =
            std::min(statistics_.minimum_stencil_size, accepted_stencil_size);
        statistics_.maximum_stencil_size =
            std::max(statistics_.maximum_stencil_size, accepted_stencil_size);
        statistics_.maximum_qr_diagonal_ratio =
            std::max(statistics_.maximum_qr_diagonal_ratio, local_weights.qr_diagonal_ratio);
    }
}

std::span<const Index> QuadraticCellAverageGradient::stencil(Index cell) const {
    if (cell >= cell_count_) {
        throw std::out_of_range("indice de cellule invalide pour le stencil P2");
    }
    const std::size_t begin = stencil_offsets_[cell];
    const std::size_t end = stencil_offsets_[static_cast<std::size_t>(cell) + 1U];
    return std::span<const Index>(stencil_cells_.data() + begin, end - begin);
}

void QuadraticCellAverageGradient::compute(std::span<const double> cell_averages,
                                           std::span<double> center_values,
                                           std::span<double> gradient_x,
                                           std::span<double> gradient_y) const {
    if (cell_averages.size() != cell_count_ || center_values.size() != cell_count_ ||
        gradient_x.size() != cell_count_ || gradient_y.size() != cell_count_) {
        throw std::invalid_argument("taille de champ incompatible avec le gradient P2");
    }
    if (cell_averages.data() == center_values.data() || cell_averages.data() == gradient_x.data() ||
        cell_averages.data() == gradient_y.data() || center_values.data() == gradient_x.data() ||
        center_values.data() == gradient_y.data() || gradient_x.data() == gradient_y.data()) {
        throw std::invalid_argument("les champs du gradient P2 ne doivent pas s'aliaser");
    }
#if PDE_HAS_OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (Index cell = 0; cell < static_cast<Index>(cell_count_); ++cell) {
        double center = cell_averages[cell];
        double derivative_x = 0.0;
        double derivative_y = 0.0;
        const std::size_t begin = stencil_offsets_[cell];
        const std::size_t end = stencil_offsets_[static_cast<std::size_t>(cell) + 1U];
        for (std::size_t position = begin; position < end; ++position) {
            const double difference = cell_averages[stencil_cells_[position]] - cell_averages[cell];
            center += center_weights_[position] * difference;
            derivative_x += gradient_x_weights_[position] * difference;
            derivative_y += gradient_y_weights_[position] * difference;
        }
        center_values[cell] = center;
        gradient_x[cell] = derivative_x;
        gradient_y[cell] = derivative_y;
    }
}

void QuadraticCellAverageGradient::compute_compressible(
    const Field<compressible_component_count>& cell_averages,
    Field<compressible_component_count>& center_values,
    Field<compressible_component_count>& gradient_x,
    Field<compressible_component_count>& gradient_y) const {
    if (cell_averages.size() != cell_count_ || center_values.size() != cell_count_ ||
        gradient_x.size() != cell_count_ || gradient_y.size() != cell_count_) {
        throw std::invalid_argument(
            "taille de champ incompatible avec le gradient P2 compressible");
    }
    const double* averages_data = cell_averages.component(0U).data();
    if (averages_data == center_values.component(0U).data() ||
        averages_data == gradient_x.component(0U).data() ||
        averages_data == gradient_y.component(0U).data() ||
        center_values.component(0U).data() == gradient_x.component(0U).data() ||
        center_values.component(0U).data() == gradient_y.component(0U).data() ||
        gradient_x.component(0U).data() == gradient_y.component(0U).data()) {
        throw std::invalid_argument(
            "les champs du gradient P2 compressible ne doivent pas s'aliaser");
    }

#if PDE_HAS_OPENMP && defined(_MSC_VER) && !defined(__clang__)
    // MSVC ne traite pas collapse(2). Chaque cellule garde ses quatre
    // composantes et le même ordre de sommation des voisins.
#pragma omp parallel for schedule(dynamic, 256)
    for (std::size_t cell = 0U; cell < cell_count_; ++cell) {
        for (std::size_t component = 0U; component < compressible_component_count; ++component) {
#else
#if PDE_HAS_OPENMP
#pragma omp parallel for collapse(2) schedule(dynamic, 256)
#endif
    for (std::size_t component = 0U; component < compressible_component_count; ++component) {
        for (std::size_t cell = 0U; cell < cell_count_; ++cell) {
#endif
            double center = cell_averages(component, cell);
            double derivative_x = 0.0;
            double derivative_y = 0.0;
            const std::size_t begin = stencil_offsets_[cell];
            const std::size_t end = stencil_offsets_[cell + 1U];
            for (std::size_t position = begin; position < end; ++position) {
                const Index neighbour = stencil_cells_[position];
                const double difference =
                    cell_averages(component, neighbour) - cell_averages(component, cell);
                center += center_weights_[position] * difference;
                derivative_x += gradient_x_weights_[position] * difference;
                derivative_y += gradient_y_weights_[position] * difference;
            }
            center_values(component, cell) = center;
            gradient_x(component, cell) = derivative_x;
            gradient_y(component, cell) = derivative_y;
        }
    }
}

MusclReconstruction::MusclReconstruction(const Mesh2d& mesh)
    : mesh_(mesh),
      conservative_gradient_operator_(mesh),
      conservative_center_(mesh.cell_count()),
      primitive_(mesh.cell_count()),
      conservative_gradient_x_(mesh.cell_count()),
      conservative_gradient_y_(mesh.cell_count()),
      gradient_x_(mesh.cell_count()),
      gradient_y_(mesh.cell_count()),
      limiter_(mesh.cell_count(), 1.0) {}

void MusclReconstruction::compute(const Field<compressible_component_count>& conservative,
                                  const IdealGas& gas) {
    if (conservative.size() != mesh_.cell_count()) {
        throw std::invalid_argument("taille de champ incompatible avec le maillage");
    }
    conservative_gradient_operator_.compute_compressible(
        conservative, conservative_center_, conservative_gradient_x_, conservative_gradient_y_);

    std::size_t center_fallback_count = 0U;
    std::exception_ptr cell_error;
    Index failed_cell = invalid_index;
    const Index cell_count = static_cast<Index>(mesh_.cell_count());
#if PDE_HAS_OPENMP
#pragma omp parallel for schedule(dynamic, 256) reduction(+ : center_fallback_count)
#endif
    for (Index cell = 0; cell < cell_count; ++cell) {
        PrimitiveState primitive{};
        try {
            primitive = conservative_to_primitive(conservative_center_.value(cell), gas);
        } catch (const std::runtime_error&) {
            // La moyenne FV reste l'état de repli autoritatif. Ce repli est
            // compté et remonte jusqu'aux statistiques de simulation. Le
            // gradient est annulé dans cette seule cellule afin de ne pas
            // réinjecter le polynôme qui a produit l'état non physique.
            conservative_center_.set_value(cell, conservative.value(cell));
            for (std::size_t component = 0; component < compressible_component_count; ++component) {
                conservative_gradient_x_(component, cell) = 0.0;
                conservative_gradient_y_(component, cell) = 0.0;
            }
            try {
                primitive = conservative_to_primitive(conservative.value(cell), gas);
            } catch (...) {
#if PDE_HAS_OPENMP
#pragma omp critical(pde_reconstruction_cell_error)
#endif
                {
                    if (failed_cell == invalid_index || cell < failed_cell) {
                        failed_cell = cell;
                        cell_error = std::current_exception();
                    }
                }
                continue;
            }
            ++center_fallback_count;
        }
        primitive_.set_value(cell, to_array(primitive));
        const double density = primitive.density;
        const double velocity_squared = primitive.velocity_x * primitive.velocity_x +
                                        primitive.velocity_y * primitive.velocity_y;
        for (const auto direction : {0U, 1U}) {
            const auto& conservative_gradient =
                direction == 0U ? conservative_gradient_x_ : conservative_gradient_y_;
            auto& primitive_gradient = direction == 0U ? gradient_x_ : gradient_y_;
            const double density_gradient = conservative_gradient(0U, cell);
            const double momentum_x_gradient = conservative_gradient(1U, cell);
            const double momentum_y_gradient = conservative_gradient(2U, cell);
            const double energy_gradient = conservative_gradient(3U, cell);
            primitive_gradient(0U, cell) = density_gradient;
            primitive_gradient(1U, cell) =
                (momentum_x_gradient - primitive.velocity_x * density_gradient) / density;
            primitive_gradient(2U, cell) =
                (momentum_y_gradient - primitive.velocity_y * density_gradient) / density;
            primitive_gradient(3U, cell) =
                (gas.heat_capacity_ratio - 1.0) *
                (energy_gradient - primitive.velocity_x * momentum_x_gradient -
                 primitive.velocity_y * momentum_y_gradient +
                 0.5 * velocity_squared * density_gradient);
        }
    }
    if (cell_error) {
        std::rethrow_exception(cell_error);
    }
    center_fallback_count_ = center_fallback_count;

#if PDE_HAS_OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (Index cell = 0; cell < cell_count; ++cell) {
        std::array<double, compressible_component_count> minimum{};
        std::array<double, compressible_component_count> maximum{};
        for (std::size_t component = 0; component < compressible_component_count; ++component) {
            limiter_(component, cell) = 1.0;
            minimum[component] = primitive_(component, cell);
            maximum[component] = primitive_(component, cell);
        }
        for (const Index face : mesh_.faces_of_cell(cell)) {
            const Index other = other_cell(mesh_, face, cell);
            if (other == invalid_index) {
                continue;
            }
            for (std::size_t component = 0; component < compressible_component_count; ++component) {
                minimum[component] = std::min(minimum[component], primitive_(component, other));
                maximum[component] = std::max(maximum[component], primitive_(component, other));
            }
        }
        const double characteristic_length = std::sqrt(mesh_.cell_area[cell]);
        const double epsilon = 0.3 * characteristic_length;
        const double epsilon_squared = epsilon * epsilon * epsilon;
        for (const Index face : mesh_.faces_of_cell(cell)) {
            const double dx = mesh_.face_x[face] - mesh_.cell_x[cell];
            const double dy = mesh_.face_y[face] - mesh_.cell_y[cell];
            for (std::size_t component = 0; component < compressible_component_count; ++component) {
                const double increment =
                    gradient_x_(component, cell) * dx + gradient_y_(component, cell) * dy;
                const double allowed_increment =
                    increment >= 0.0 ? maximum[component] - primitive_(component, cell)
                                     : minimum[component] - primitive_(component, cell);
                limiter_(component, cell) = std::min(
                    limiter_(component, cell),
                    venkatakrishnan_limiter(increment, allowed_increment, epsilon_squared));
            }
        }
    }
}

PrimitiveState MusclReconstruction::cell_value(Index cell) const {
    return from_array(primitive_.value(cell));
}

PrimitiveState MusclReconstruction::reconstruct(Index cell, Vec2 offset_from_cell_center) const {
    const double dx = offset_from_cell_center.x;
    const double dy = offset_from_cell_center.y;
    std::array<double, compressible_component_count> values{};
    for (std::size_t component = 0; component < compressible_component_count; ++component) {
        values[component] = primitive_(component, cell) +
                            limiter_(component, cell) * (gradient_x_(component, cell) * dx +
                                                         gradient_y_(component, cell) * dy);
    }
    return from_array(values);
}

double MusclReconstruction::gradient_x(std::size_t component, Index cell) const {
    return gradient_x_(component, cell);
}

double MusclReconstruction::gradient_y(std::size_t component, Index cell) const {
    return gradient_y_(component, cell);
}

std::vector<Index> MusclReconstruction::state_stencil(Index cell) const {
    std::vector<Index> dependencies;
    const auto append_center_stencil = [&](Index center) {
        const auto stencil = conservative_gradient_operator_.stencil(center);
        dependencies.push_back(center);
        dependencies.insert(dependencies.end(), stencil.begin(), stencil.end());
    };
    append_center_stencil(cell);
    // Les extrema du limiteur utilisent les primitives déconvoluées des
    // voisins de face. Chacune dépend de son propre stencil conservatif P2.
    for (const Index face : mesh_.faces_of_cell(cell)) {
        const Index other = other_cell(mesh_, face, cell);
        if (other != invalid_index) {
            append_center_stencil(other);
        }
    }
    std::sort(dependencies.begin(), dependencies.end());
    dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
    return dependencies;
}

}  // namespace pde
