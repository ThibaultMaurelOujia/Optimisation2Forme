#include "pde/numerics/compressible_solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>

namespace pde {
namespace {

constexpr std::array<std::array<double, 3U>, 7U> triangle_quadrature_points{{
    {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0},
    {0.059715871789770, 0.470142064105115, 0.470142064105115},
    {0.470142064105115, 0.059715871789770, 0.470142064105115},
    {0.470142064105115, 0.470142064105115, 0.059715871789770},
    {0.797426985353087, 0.101286507323456, 0.101286507323456},
    {0.101286507323456, 0.797426985353087, 0.101286507323456},
    {0.101286507323456, 0.101286507323456, 0.797426985353087},
}};

constexpr std::array<double, 7U> triangle_quadrature_weights{
    0.225000000000000, 0.132394152788506, 0.132394152788506, 0.132394152788506,
    0.125939180544827, 0.125939180544827, 0.125939180544827};

ConservativeState project_cell_average(const Mesh2d& mesh, Index cell,
                                       const std::function<PrimitiveState(Vec2)>& initial_condition,
                                       const IdealGas& gas) {
    ConservativeState integral{};
    const Vec2 center = mesh.cell_center(cell);
    const auto nodes = mesh.nodes_of_cell(cell);
    for (std::size_t edge = 0; edge < nodes.size(); ++edge) {
        const Vec2 first{mesh.node_x[nodes[edge]], mesh.node_y[nodes[edge]]};
        const Index second_node = nodes[(edge + 1U) % nodes.size()];
        const Vec2 second{mesh.node_x[second_node], mesh.node_y[second_node]};
        const Vec2 first_offset = first - center;
        const Vec2 second_offset = second - center;
        const double signed_triangle_area =
            0.5 * (first_offset.x * second_offset.y - first_offset.y * second_offset.x);
        for (std::size_t point_id = 0; point_id < triangle_quadrature_points.size(); ++point_id) {
            const auto& barycentric = triangle_quadrature_points[point_id];
            const Vec2 point{
                barycentric[0] * center.x + barycentric[1] * first.x + barycentric[2] * second.x,
                barycentric[0] * center.y + barycentric[1] * first.y + barycentric[2] * second.y};
            const ConservativeState value =
                primitive_to_conservative(initial_condition(point), gas);
            const double weight = signed_triangle_area * triangle_quadrature_weights[point_id];
            for (std::size_t component = 0; component < integral.size(); ++component) {
                integral[component] += weight * value[component];
            }
        }
    }
    for (double& component : integral) {
        component /= mesh.cell_area[cell];
    }
    return integral;
}

void accumulate_subgrid_diagnostics(SubgridScaleDiagnostics& maximum,
                                    const SubgridScaleDiagnostics& current) {
    maximum.active_cell_count = std::max(maximum.active_cell_count, current.active_cell_count);
    maximum.maximum_kinematic_viscosity =
        std::max(maximum.maximum_kinematic_viscosity, current.maximum_kinematic_viscosity);
    maximum.area_weighted_mean_kinematic_viscosity =
        std::max(maximum.area_weighted_mean_kinematic_viscosity,
                 current.area_weighted_mean_kinematic_viscosity);
    maximum.maximum_dynamic_viscosity =
        std::max(maximum.maximum_dynamic_viscosity, current.maximum_dynamic_viscosity);
    maximum.maximum_dynamic_to_molecular_viscosity_ratio =
        std::max(maximum.maximum_dynamic_to_molecular_viscosity_ratio,
                 current.maximum_dynamic_to_molecular_viscosity_ratio);
    maximum.integrated_dissipation =
        std::max(maximum.integrated_dissipation, current.integrated_dissipation);
}

void record_cell_error(Index cell, std::exception_ptr current_error, Index& failed_cell,
                       std::exception_ptr& cell_error) noexcept {
#if PDE_HAS_OPENMP
#pragma omp critical(pde_solver_cell_error)
#endif
    {
        if (failed_cell == invalid_index || cell < failed_cell) {
            failed_cell = cell;
            cell_error = std::move(current_error);
        }
    }
}

[[noreturn]] void throw_cell_error(Index failed_cell, const std::exception_ptr& cell_error) {
    try {
        std::rethrow_exception(cell_error);
    } catch (const std::runtime_error& error) {
        throw std::runtime_error("état non physique dans la cellule " +
                                 std::to_string(failed_cell) + " : " + error.what());
    }
}

}  // namespace

void TimeIntegrationOptions::validate() const {
    if (!(cfl > 0.0) || !std::isfinite(cfl) || !(final_time >= 0.0) || !std::isfinite(final_time) ||
        maximum_steps == 0U) {
        throw std::invalid_argument("options d'intégration temporelle invalides");
    }
}

void SolverClock::validate() const {
    if (!(time >= 0.0) || !std::isfinite(time)) {
        throw std::invalid_argument("horloge de solveur invalide");
    }
}

CompressibleSolver::CompressibleSolver(const Mesh2d& mesh,
                                       CompressibleFiniteVolumeOperator spatial_operator,
                                       IdealGas gas)
    : mesh_(mesh),
      spatial_operator_(std::move(spatial_operator)),
      gas_(gas),
      solution_(mesh.cell_count()),
      initial_stage_(mesh.cell_count()),
      stage_(mesh.cell_count()),
      residual_(mesh.cell_count()) {}

void CompressibleSolver::initialize(const std::function<PrimitiveState(Vec2)>& initial_condition) {
    if (!initial_condition) {
        throw std::invalid_argument("condition initiale vide");
    }
    for (Index cell = 0; cell < mesh_.cell_count(); ++cell) {
        try {
            solution_.set_value(cell, project_cell_average(mesh_, cell, initial_condition, gas_));
        } catch (const std::runtime_error& error) {
            throw std::runtime_error(
                "projection de la condition initiale impossible dans la cellule " +
                std::to_string(cell) + " : " + error.what());
        }
    }
    validate_solution(solution_);
    clock_ = {};
}

void CompressibleSolver::restore(const Field<compressible_component_count>& solution,
                                 SolverClock clock) {
    clock.validate();
    if (solution.size() != mesh_.cell_count()) {
        throw std::invalid_argument("taille de solution restaurée incompatible avec le maillage");
    }
    validate_solution(solution);
    solution_ = solution;
    initial_stage_.fill(0.0);
    stage_.fill(0.0);
    residual_.fill(0.0);
    last_advance_center_fallback_count_ = 0U;
    last_advance_maximum_center_fallbacks_ = 0U;
    last_advance_subgrid_diagnostics_ = {};
    clock_ = clock;
}

void CompressibleSolver::validate_solution(const Field<compressible_component_count>& field) const {
    std::exception_ptr cell_error;
    Index failed_cell = invalid_index;
#if PDE_HAS_OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (Index cell = 0; cell < static_cast<Index>(mesh_.cell_count()); ++cell) {
        try {
            static_cast<void>(conservative_to_primitive(field.value(cell), gas_));
        } catch (...) {
            record_cell_error(cell, std::current_exception(), failed_cell, cell_error);
        }
    }
    if (cell_error) {
        throw_cell_error(failed_cell, cell_error);
    }
}

AerodynamicLoads CompressibleSolver::compute_aerodynamic_loads(
    const AerodynamicReference& reference, std::span<const std::int32_t> boundary_tags) {
    return spatial_operator_.compute_aerodynamic_loads(solution_, reference, boundary_tags);
}

std::vector<WallFaceLoad> CompressibleSolver::compute_wall_face_loads(
    std::span<const std::int32_t> boundary_tags) {
    return spatial_operator_.compute_wall_face_loads(solution_, boundary_tags);
}

DimensionlessResidualNorms CompressibleSolver::compute_dimensionless_residual_norms(
    const AerodynamicReference& reference) {
    spatial_operator_.compute(solution_, residual_);
    return pde::compute_dimensionless_residual_norms(mesh_, residual_, gas_, reference);
}

void CompressibleSolver::advance(double time_step) {
    if (clock_.accepted_step_count == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("compteur de pas du solveur saturé");
    }
    advance_with_reference_schedule(time_step, clock_.time, {}, false);
    clock_.time += time_step;
    ++clock_.accepted_step_count;
}

void CompressibleSolver::advance_with_reference_schedule(
    double time_step, double initial_time, const ReferenceStateSchedule& reference_state_schedule,
    bool reuse_stable_time_step_preparation) {
    if (!(time_step > 0.0) || !std::isfinite(time_step)) {
        throw std::invalid_argument("pas de temps invalide");
    }
    last_advance_center_fallback_count_ = 0U;
    last_advance_maximum_center_fallbacks_ = 0U;
    last_advance_subgrid_diagnostics_ = {};

    // SSP-RK2 : ordre deux en temps, deux évaluations de l'opérateur spatial.
    if (reference_state_schedule) {
        spatial_operator_.set_reference_state(reference_state_schedule(initial_time));
    }
    if (reuse_stable_time_step_preparation) {
        spatial_operator_.compute_after_stable_time_step(solution_, residual_);
    } else {
        spatial_operator_.compute(solution_, residual_);
    }
    last_advance_center_fallback_count_ += spatial_operator_.last_center_fallback_count();
    last_advance_maximum_center_fallbacks_ = std::max(
        last_advance_maximum_center_fallbacks_, spatial_operator_.last_center_fallback_count());
    accumulate_subgrid_diagnostics(last_advance_subgrid_diagnostics_,
                                   spatial_operator_.last_subgrid_scale_diagnostics());
    std::exception_ptr stage_error;
    Index failed_stage_cell = invalid_index;
#if PDE_HAS_OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (Index cell = 0; cell < static_cast<Index>(mesh_.cell_count()); ++cell) {
        const double scale = time_step / mesh_.cell_area[cell];
        for (std::size_t component = 0; component < compressible_component_count; ++component) {
            const double initial_value = solution_(component, cell);
            initial_stage_(component, cell) = initial_value;
            stage_(component, cell) = initial_value + scale * residual_(component, cell);
        }
        try {
            static_cast<void>(conservative_to_primitive(stage_.value(cell), gas_));
        } catch (...) {
            record_cell_error(cell, std::current_exception(), failed_stage_cell, stage_error);
        }
    }
    if (stage_error) {
        throw_cell_error(failed_stage_cell, stage_error);
    }

    if (reference_state_schedule) {
        spatial_operator_.set_reference_state(reference_state_schedule(initial_time + time_step));
    }
    spatial_operator_.compute(stage_, residual_);
    last_advance_center_fallback_count_ += spatial_operator_.last_center_fallback_count();
    last_advance_maximum_center_fallbacks_ = std::max(
        last_advance_maximum_center_fallbacks_, spatial_operator_.last_center_fallback_count());
    accumulate_subgrid_diagnostics(last_advance_subgrid_diagnostics_,
                                   spatial_operator_.last_subgrid_scale_diagnostics());
    std::exception_ptr solution_error;
    Index failed_solution_cell = invalid_index;
#if PDE_HAS_OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (Index cell = 0; cell < static_cast<Index>(mesh_.cell_count()); ++cell) {
        const double scale = time_step / mesh_.cell_area[cell];
        for (std::size_t component = 0; component < compressible_component_count; ++component) {
            solution_(component, cell) =
                0.5 * initial_stage_(component, cell) +
                0.5 * (stage_(component, cell) + scale * residual_(component, cell));
        }
        try {
            static_cast<void>(conservative_to_primitive(solution_.value(cell), gas_));
        } catch (...) {
            record_cell_error(cell, std::current_exception(), failed_solution_cell, solution_error);
        }
    }
    if (solution_error) {
        throw_cell_error(failed_solution_cell, solution_error);
    }
}

RunStatistics CompressibleSolver::run(const TimeIntegrationOptions& options,
                                      const StepObserver& observer,
                                      const ReferenceStateSchedule& reference_state_schedule) {
    options.validate();
    clock_.validate();
    if (options.final_time < clock_.time) {
        throw std::invalid_argument("le temps final précède l'état courant du solveur");
    }
    RunStatistics statistics;
    statistics.initial_step_count = clock_.accepted_step_count;
    statistics.final_step_count = clock_.accepted_step_count;
    statistics.initial_time = clock_.time;
    statistics.final_time = clock_.time;
    statistics.minimum_time_step = std::numeric_limits<double>::infinity();
    if (observer) {
        observer(clock_.accepted_step_count, clock_.time, solution_);
    }
    while (clock_.time < options.final_time && statistics.step_count < options.maximum_steps) {
        if (clock_.accepted_step_count == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("compteur de pas du solveur saturé");
        }
        double time_step = spatial_operator_.stable_time_step(solution_, options.cfl);
        time_step = std::min(time_step, options.final_time - clock_.time);
        advance_with_reference_schedule(time_step, clock_.time, reference_state_schedule, true);
        statistics.center_fallback_count += last_advance_center_fallback_count_;
        statistics.maximum_center_fallbacks_per_residual =
            std::max(statistics.maximum_center_fallbacks_per_residual,
                     last_advance_maximum_center_fallbacks_);
        accumulate_subgrid_diagnostics(statistics.maximum_subgrid_diagnostics,
                                       last_advance_subgrid_diagnostics_);
        clock_.time += time_step;
        ++clock_.accepted_step_count;
        ++statistics.step_count;
        statistics.final_step_count = clock_.accepted_step_count;
        statistics.final_time = clock_.time;
        statistics.minimum_time_step = std::min(statistics.minimum_time_step, time_step);
        statistics.maximum_time_step = std::max(statistics.maximum_time_step, time_step);
        if (observer) {
            observer(clock_.accepted_step_count, clock_.time, solution_);
        }
    }
    if (clock_.time + 1.0e-14 < options.final_time) {
        throw std::runtime_error("nombre maximal de pas atteint avant le temps final");
    }
    if (statistics.step_count == 0U) {
        statistics.minimum_time_step = 0.0;
    }
    return statistics;
}

StationaryRunResult CompressibleSolver::run_until_stationary(
    const StationaryConvergenceOptions& options, const AerodynamicReference& reference,
    std::span<const std::int32_t> boundary_tags, const StepObserver& observer,
    const StationarySampleObserver& on_sample) {
    options.validate();
    clock_.validate();
    reference.validate(gas_);
    spatial_operator_.set_reference_state(reference.freestream);

    RunStatistics statistics;
    statistics.initial_step_count = clock_.accepted_step_count;
    statistics.final_step_count = clock_.accepted_step_count;
    statistics.initial_time = clock_.time;
    statistics.final_time = clock_.time;
    statistics.minimum_time_step = std::numeric_limits<double>::infinity();
    StationaryConvergenceMonitor monitor(options);
    if (observer) {
        observer(clock_.accepted_step_count, clock_.time, solution_);
    }

    const auto sample_current_state = [&]() {
        spatial_operator_.compute(solution_, residual_);
        const DimensionlessResidualNorms residuals =
            pde::compute_dimensionless_residual_norms(mesh_, residual_, gas_, reference);
        const AerodynamicLoads loads =
            spatial_operator_.compute_aerodynamic_loads(solution_, reference, boundary_tags);
        const StationaryHistorySample sample{clock_.accepted_step_count, clock_.time, residuals,
                                             loads};
        const bool converged = monitor.add_sample(sample);
        if (on_sample) {
            on_sample(sample);
        }
        return converged;
    };
    static_cast<void>(sample_current_state());
    std::uint64_t last_sample_step = clock_.accepted_step_count;

    while (statistics.step_count < options.maximum_steps) {
        const double time_step = spatial_operator_.stable_time_step(solution_, options.cfl);
        if (clock_.accepted_step_count == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("compteur de pas du solveur saturé");
        }
        advance_with_reference_schedule(time_step, clock_.time, {}, true);
        clock_.time += time_step;
        ++clock_.accepted_step_count;
        statistics.center_fallback_count += last_advance_center_fallback_count_;
        statistics.maximum_center_fallbacks_per_residual =
            std::max(statistics.maximum_center_fallbacks_per_residual,
                     last_advance_maximum_center_fallbacks_);
        accumulate_subgrid_diagnostics(statistics.maximum_subgrid_diagnostics,
                                       last_advance_subgrid_diagnostics_);
        ++statistics.step_count;
        statistics.final_step_count = clock_.accepted_step_count;
        statistics.final_time = clock_.time;
        statistics.minimum_time_step = std::min(statistics.minimum_time_step, time_step);
        statistics.maximum_time_step = std::max(statistics.maximum_time_step, time_step);
        if (observer) {
            observer(clock_.accepted_step_count, clock_.time, solution_);
        }
        if (statistics.step_count % options.sampling_interval_steps == 0U) {
            last_sample_step = clock_.accepted_step_count;
            if (sample_current_state()) {
                return {StationaryRunStatus::Converged, statistics, monitor.history()};
            }
        }
    }

    if (last_sample_step != clock_.accepted_step_count && sample_current_state()) {
        return {StationaryRunStatus::Converged, statistics, monitor.history()};
    }
    return {StationaryRunStatus::MaximumStepsReached, statistics, monitor.history()};
}

}  // namespace pde
