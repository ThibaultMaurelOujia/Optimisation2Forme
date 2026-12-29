#include <chrono>

#include "device.hpp"
#include "prepare.hpp"

namespace pde::volume {
Solution solve_cuda(const Mesh3d& mesh, const Boundaries& bc, const Settings& settings,
                    std::span<const State> initial, Index steps) {
    const auto start = std::chrono::steady_clock::now();
    const detail::Prepared prep(mesh, bc, settings, initial, steps);
    Solution out;
    out.cells.assign(initial.begin(), initial.end());
    const auto r = detail::march_cuda(prep.grid(mesh), prep.params, out.cells.data(), steps,
                                      static_cast<Index>(mesh.cell_faces.size()));
    out.time = r.time;
    out.seconds = r.seconds;
    out.total_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return out;
}
}  // namespace pde::volume
