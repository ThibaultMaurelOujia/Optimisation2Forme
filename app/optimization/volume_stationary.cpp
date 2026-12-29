#include "volume_stationary.hpp"

#include <stdexcept>
#include <vector>

#include "volume_section.hpp"

namespace pde::app {

StationaryRunResult solve_volume_stationary(const Mesh2d& section,
                                            const NacaFlowOptimizationOptions& options,
                                            const AerodynamicReference& reference,
                                            std::span<const std::int32_t> wall_tags,
                                            const StationarySampleObserver& observe,
                                            FlowField& final_state) {
    const auto& limits = options.stationary;
    VolumeSectionOperator spatial(section, options.gas,
                                  {options.dynamic_viscosity, options.prandtl_number},
                                  reference.freestream, options.reference_length);
    auto settings = spatial.settings();
    settings.cfl = limits.cfl;
    const auto initial = volume::conservative(settings.reference, settings.gas);
    std::vector<volume::State> freestream(section.cell_count(), initial);
    StationaryConvergenceMonitor monitor(limits);
    FlowField residual(section.cell_count());
    final_state = FlowField(section.cell_count());
    const auto measure = [&](Index step, double time, std::span<const volume::State> cells) {
        if (cells.size() != section.cell_count())
            throw std::logic_error("champ monocouche incomplet");
        for (Index i = 0; i < cells.size(); ++i) {
            const auto& q = cells[i];
            // Les deux plans sont des symétries. Aucune perturbation de forme
            // ne sort du plan et les flux de quantité de mouvement z se compensent.
            if (q.mz != 0.0)
                throw std::runtime_error("quantité de mouvement z non nulle sur la section plane");
            final_state.set_value(i, {q.rho, q.mx, q.my, q.energy});
        }
        spatial.compute(final_state, residual);
        const StationaryHistorySample sample{
            step, time,
            compute_dimensionless_residual_norms(section, residual, options.gas, reference),
            spatial.compute_aerodynamic_loads(final_state, reference, wall_tags)};
        const bool converged = monitor.add_sample(sample);
        if (observe) observe(sample);
        return converged;
    };
    (void)measure(0, 0.0, freestream);
    const auto march = [&](auto solve) {
        return solve(spatial.mesh(), spatial.boundaries(), settings, freestream,
                     static_cast<Index>(limits.maximum_steps),
                     static_cast<Index>(limits.sampling_interval_steps), measure);
    };
    if (options.backend == NacaBackend::VolumeCpu) {
        (void)march(volume::solve_cpu);
#if PDE_HAS_CUDA
    } else if (options.backend == NacaBackend::Cuda) {
        (void)march(volume::solve_cuda);
#endif
    } else {
        throw std::logic_error("moteur volumique indisponible");
    }
    const auto& last = monitor.history().back();
    RunStatistics stats;
    stats.step_count = static_cast<std::size_t>(last.accepted_step_count);
    stats.final_step_count = last.accepted_step_count;
    stats.final_time = last.time;
    return {monitor.converged() ? StationaryRunStatus::Converged
                                : StationaryRunStatus::MaximumStepsReached,
            stats, monitor.history()};
}
}  // namespace pde::app
