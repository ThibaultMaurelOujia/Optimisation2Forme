#pragma once
#include "kernels.hpp"
#include "pde/volume/flow.hpp"

namespace pde::volume::detail {
struct Prepared {
    std::vector<Face> faces;
    Parameters params;
    Prepared(const Mesh3d&, const Boundaries&, const Settings&, std::span<const State>,
             Index steps);
    [[nodiscard]] Grid grid(const Mesh3d& m) const;
};
}  // namespace pde::volume::detail
