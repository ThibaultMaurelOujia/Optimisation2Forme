#include "pde/numerics/stationary_convergence.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace pde {
namespace {

bool finite_non_negative(double value) noexcept { return value >= 0.0 && std::isfinite(value); }

void validate_sample(const StationaryHistorySample& sample) {
    if (!(sample.time >= 0.0) || !std::isfinite(sample.time) ||
        sample.loads.wall_face_count == 0U || !std::isfinite(sample.loads.total.lift_coefficient) ||
        !std::isfinite(sample.loads.total.drag_coefficient) ||
        !std::all_of(sample.residuals.component_l2.begin(), sample.residuals.component_l2.end(),
                     finite_non_negative)) {
        throw std::invalid_argument("échantillon de convergence stationnaire invalide");
    }
}

}  // namespace

double DimensionlessResidualNorms::maximum() const noexcept {
    return *std::max_element(component_l2.begin(), component_l2.end());
}

DimensionlessResidualNorms compute_dimensionless_residual_norms(
    const Mesh2d& mesh, const Field<compressible_component_count>& integrated_residual,
    const IdealGas& gas, const AerodynamicReference& reference) {
    mesh.validate();
    reference.validate(gas);
    if (integrated_residual.size() != mesh.cell_count()) {
        throw std::invalid_argument("taille de résidu incompatible avec le maillage");
    }

    const double acoustic_speed = sound_speed(reference.freestream, gas);
    const double convective_time = reference.reference_length / acoustic_speed;
    const double density = reference.freestream.density;
    const std::array<double, compressible_component_count> conservative_scales{
        density, density * acoustic_speed, density * acoustic_speed,
        density * acoustic_speed * acoustic_speed};
    std::array<double, compressible_component_count> area_weighted_squares{};
    double total_area = 0.0;
    for (Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        const double area = mesh.cell_area[cell];
        total_area += area;
        for (std::size_t component = 0U; component < compressible_component_count; ++component) {
            const double integrated_value = integrated_residual(component, cell);
            if (!std::isfinite(integrated_value)) {
                throw std::invalid_argument("résidu intégré non fini");
            }
            const double residual_density = integrated_value / area;
            area_weighted_squares[component] += area * residual_density * residual_density;
        }
    }
    if (!(total_area > 0.0) || !std::isfinite(total_area)) {
        throw std::invalid_argument("aire totale invalide pour la norme résiduelle");
    }

    DimensionlessResidualNorms result;
    for (std::size_t component = 0U; component < compressible_component_count; ++component) {
        const double dimensional_l2 = std::sqrt(area_weighted_squares[component] / total_area);
        result.component_l2[component] =
            convective_time * dimensional_l2 / conservative_scales[component];
        if (!finite_non_negative(result.component_l2[component])) {
            throw std::runtime_error("norme résiduelle adimensionnée non finie");
        }
    }
    return result;
}

void StationaryConvergenceOptions::validate() const {
    if (!(cfl > 0.0) || !std::isfinite(cfl) || maximum_steps == 0U ||
        sampling_interval_steps == 0U || stability_window_size < 2U ||
        !finite_non_negative(residual_tolerance) ||
        !finite_non_negative(lift_stability_tolerance) ||
        !finite_non_negative(drag_stability_tolerance)) {
        throw std::invalid_argument("options de convergence stationnaire invalides");
    }
}

std::string_view stationary_run_status_name(StationaryRunStatus status) noexcept {
    switch (status) {
        case StationaryRunStatus::Converged:
            return "converged";
        case StationaryRunStatus::MaximumStepsReached:
            return "maximum_steps_reached";
    }
    return "unknown";
}

StationaryConvergenceMonitor::StationaryConvergenceMonitor(StationaryConvergenceOptions options)
    : options_(options) {
    options_.validate();
    history_.reserve(options_.stability_window_size);
}

bool StationaryConvergenceMonitor::add_sample(StationaryHistorySample sample) {
    validate_sample(sample);
    if (!history_.empty()) {
        const StationaryHistorySample& previous = history_.back();
        if (sample.accepted_step_count <= previous.accepted_step_count ||
            !(sample.time > previous.time)) {
            throw std::invalid_argument("horodatage stationnaire non strictement croissant");
        }
    }
    history_.push_back(std::move(sample));
    converged_ = evaluate_latest_window();
    return converged_;
}

bool StationaryConvergenceMonitor::evaluate_latest_window() const {
    if (history_.size() < options_.stability_window_size) {
        return false;
    }
    const std::size_t first = history_.size() - options_.stability_window_size;
    double minimum_lift = std::numeric_limits<double>::infinity();
    double maximum_lift = -std::numeric_limits<double>::infinity();
    double minimum_drag = std::numeric_limits<double>::infinity();
    double maximum_drag = -std::numeric_limits<double>::infinity();
    for (std::size_t sample_id = first; sample_id < history_.size(); ++sample_id) {
        const StationaryHistorySample& sample = history_[sample_id];
        if (sample.residuals.maximum() > options_.residual_tolerance) {
            return false;
        }
        minimum_lift = std::min(minimum_lift, sample.loads.total.lift_coefficient);
        maximum_lift = std::max(maximum_lift, sample.loads.total.lift_coefficient);
        minimum_drag = std::min(minimum_drag, sample.loads.total.drag_coefficient);
        maximum_drag = std::max(maximum_drag, sample.loads.total.drag_coefficient);
    }
    return maximum_lift - minimum_lift <= options_.lift_stability_tolerance &&
           maximum_drag - minimum_drag <= options_.drag_stability_tolerance;
}

}  // namespace pde
