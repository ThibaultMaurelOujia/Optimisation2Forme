#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "pde/core/field.hpp"
#include "pde/numerics/compressible_fv.hpp"
#include "pde/numerics/stationary_convergence.hpp"

namespace pde {

struct TimeIntegrationOptions {
    double cfl{0.45};
    double final_time{0.01};
    std::size_t maximum_steps{100000U};

    void validate() const;
};

struct SolverClock {
    std::uint64_t accepted_step_count{0U};
    double time{0.0};

    void validate() const;
};

struct RunStatistics {
    std::uint64_t initial_step_count{0U};
    std::uint64_t final_step_count{0U};
    std::size_t step_count{0};
    std::size_t center_fallback_count{0};
    std::size_t maximum_center_fallbacks_per_residual{0};
    double initial_time{0.0};
    double final_time{0.0};
    double minimum_time_step{0.0};
    double maximum_time_step{0.0};
    SubgridScaleDiagnostics maximum_subgrid_diagnostics{};
};

struct StationaryRunResult {
    StationaryRunStatus status{StationaryRunStatus::MaximumStepsReached};
    RunStatistics statistics;
    std::vector<StationaryHistorySample> history;
};

using StationarySampleObserver = std::function<void(const StationaryHistorySample&)>;
using StepObserver = std::function<void(std::uint64_t step, double time,
                                        const Field<compressible_component_count>& solution)>;
using ReferenceStateSchedule = std::function<PrimitiveState(double time)>;

class CompressibleSolver {
   public:
    CompressibleSolver(const Mesh2d& mesh, CompressibleFiniteVolumeOperator spatial_operator,
                       IdealGas gas);

    void initialize(const std::function<PrimitiveState(Vec2)>& initial_condition);
    void restore(const Field<compressible_component_count>& solution, SolverClock clock);
    void advance(double time_step);
    [[nodiscard]] RunStatistics run(const TimeIntegrationOptions& options,
                                    const StepObserver& observer = {},
                                    const ReferenceStateSchedule& reference_state_schedule = {});
    [[nodiscard]] AerodynamicLoads compute_aerodynamic_loads(
        const AerodynamicReference& reference, std::span<const std::int32_t> boundary_tags = {});
    [[nodiscard]] std::vector<WallFaceLoad> compute_wall_face_loads(
        std::span<const std::int32_t> boundary_tags = {});
    [[nodiscard]] DimensionlessResidualNorms compute_dimensionless_residual_norms(
        const AerodynamicReference& reference);
    [[nodiscard]] StationaryRunResult run_until_stationary(
        const StationaryConvergenceOptions& options, const AerodynamicReference& reference,
        std::span<const std::int32_t> boundary_tags = {}, const StepObserver& observer = {},
        const StationarySampleObserver& on_sample = {});

    [[nodiscard]] const Field<compressible_component_count>& solution() const noexcept {
        return solution_;
    }
    [[nodiscard]] Field<compressible_component_count>& solution() noexcept { return solution_; }
    [[nodiscard]] SolverClock clock() const noexcept { return clock_; }

   private:
    void advance_with_reference_schedule(double time_step, double initial_time,
                                         const ReferenceStateSchedule& reference_state_schedule,
                                         bool reuse_stable_time_step_preparation = false);
    void validate_solution(const Field<compressible_component_count>& field) const;

    const Mesh2d& mesh_;
    CompressibleFiniteVolumeOperator spatial_operator_;
    IdealGas gas_;
    Field<compressible_component_count> solution_;
    Field<compressible_component_count> initial_stage_;
    Field<compressible_component_count> stage_;
    Field<compressible_component_count> residual_;
    SolverClock clock_{};
    std::size_t last_advance_center_fallback_count_{0U};
    std::size_t last_advance_maximum_center_fallbacks_{0U};
    SubgridScaleDiagnostics last_advance_subgrid_diagnostics_{};
};

}  // namespace pde
