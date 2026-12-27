#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "pde/core/field.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/reconstruction.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace pde {

// Diagnostics cinématiques calculés avec les mêmes gradients primitifs P2
// non limités que le solveur. Toute la géométrie et tous les buffers sont
// construits une fois ; update n'alloue pas.
class CompressibleFlowDiagnostics {
   public:
    explicit CompressibleFlowDiagnostics(const Mesh2d& mesh);

    void update(const Field<compressible_component_count>& solution, const IdealGas& gas);

    [[nodiscard]] std::span<const double> density_gradient_magnitude() const noexcept {
        return density_gradient_magnitude_;
    }
    [[nodiscard]] std::span<const double> vorticity() const noexcept { return vorticity_; }
    [[nodiscard]] std::size_t center_fallback_count() const noexcept {
        return reconstruction_.center_fallback_count();
    }

   private:
    const Mesh2d& mesh_;
    MusclReconstruction reconstruction_;
    std::vector<double> density_gradient_magnitude_;
    std::vector<double> vorticity_;
};

}  // namespace pde
