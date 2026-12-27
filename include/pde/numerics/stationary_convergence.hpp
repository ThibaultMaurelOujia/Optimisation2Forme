#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "pde/core/field.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/aerodynamic_loads.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace pde {

struct DimensionlessResidualNorms {
    std::array<double, compressible_component_count> component_l2{};

    [[nodiscard]] double maximum() const noexcept;
};

// R est le résidu intégré d(U*A)/dt. La norme porte sur r=R/A, est
// pondérée par l'aire et utilise t_ref=L_ref/a_inf ainsi que les échelles
// [rho, rho*a, rho*a, rho*a^2].
[[nodiscard]] DimensionlessResidualNorms compute_dimensionless_residual_norms(
    const Mesh2d& mesh, const Field<compressible_component_count>& integrated_residual,
    const IdealGas& gas, const AerodynamicReference& reference);

struct StationaryConvergenceOptions {
    double cfl{0.4};
    std::size_t maximum_steps{100000U};
    std::size_t sampling_interval_steps{20U};
    std::size_t stability_window_size{8U};
    double residual_tolerance{1.0e-6};
    double lift_stability_tolerance{1.0e-4};
    double drag_stability_tolerance{1.0e-4};

    void validate() const;
};

struct StationaryHistorySample {
    std::uint64_t accepted_step_count{0U};
    double time{0.0};
    DimensionlessResidualNorms residuals;
    AerodynamicLoads loads;
};

enum class StationaryRunStatus : std::uint8_t { Converged, MaximumStepsReached };

[[nodiscard]] std::string_view stationary_run_status_name(StationaryRunStatus status) noexcept;

// Le critère exige une fenêtre complète de mesures consécutives. Chacune doit
// satisfaire le seuil résiduel et les étendues crête-à-crête de CL/CD doivent
// rester sous leurs seuils : un minimum instantané d'un signal oscillant ne
// suffit donc jamais.
class StationaryConvergenceMonitor {
   public:
    explicit StationaryConvergenceMonitor(StationaryConvergenceOptions options);

    [[nodiscard]] bool add_sample(StationaryHistorySample sample);
    [[nodiscard]] bool converged() const noexcept { return converged_; }
    [[nodiscard]] const std::vector<StationaryHistorySample>& history() const noexcept {
        return history_;
    }

   private:
    [[nodiscard]] bool evaluate_latest_window() const;

    StationaryConvergenceOptions options_;
    std::vector<StationaryHistorySample> history_;
    bool converged_{false};
};

}  // namespace pde
