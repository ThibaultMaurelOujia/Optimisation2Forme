#include <chrono>
#include <stdexcept>

#include "device.hpp"
#include "prepare.hpp"

namespace pde::volume {
Solution solve_cuda(const Mesh3d& mesh, const Boundaries& bc, const Settings& settings,
                    std::span<const State> initial, Index steps, Index sample_every,
                    const SampleObserver& observe) {
    if (observe && !sample_every) throw std::invalid_argument("période d'échantillonnage 3D nulle");
    const auto start = std::chrono::steady_clock::now();
    const detail::Prepared prep(mesh, bc, settings, initial, steps);
    Solution out;
    out.cells.assign(initial.begin(), initial.end());
    detail::DeviceObserver observer{};
    if (observe) {
        observer.every = sample_every;
        observer.context = &observe;
        observer.invoke = [](const void* context, Index step, double time, const State* cells,
                             Index count) {
            const auto& callback = *static_cast<const SampleObserver*>(context);
            return callback(step, time, std::span<const State>(cells, count));
        };
    }
    const auto r = detail::march_cuda(prep.grid(mesh), prep.params, out.cells.data(), steps,
                                      static_cast<Index>(mesh.cell_faces.size()), observer);
    out.time = r.time;
    out.seconds = r.seconds;
    out.total_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return out;
}
}  // namespace pde::volume
