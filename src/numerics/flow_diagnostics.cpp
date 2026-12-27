#include "pde/numerics/flow_diagnostics.hpp"

#include <cmath>
#include <stdexcept>

namespace pde {

CompressibleFlowDiagnostics::CompressibleFlowDiagnostics(const Mesh2d& mesh)
    : mesh_(mesh),
      reconstruction_(mesh),
      density_gradient_magnitude_(mesh.cell_count()),
      vorticity_(mesh.cell_count()) {}

void CompressibleFlowDiagnostics::update(const Field<compressible_component_count>& solution,
                                         const IdealGas& gas) {
    if (solution.size() != mesh_.cell_count()) {
        throw std::invalid_argument("taille de champ incompatible avec les diagnostics P2");
    }
    reconstruction_.compute(solution, gas);
#if PDE_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Index cell = 0; cell < static_cast<Index>(mesh_.cell_count()); ++cell) {
        const double density_gradient_x = reconstruction_.gradient_x(0U, cell);
        const double density_gradient_y = reconstruction_.gradient_y(0U, cell);
        density_gradient_magnitude_[cell] = std::hypot(density_gradient_x, density_gradient_y);
        // Convention physique x vers la droite, y vers le haut : une rotation
        // solide anti-horaire possède une vorticité positive.
        vorticity_[cell] =
            reconstruction_.gradient_x(2U, cell) - reconstruction_.gradient_y(1U, cell);
    }
}

}  // namespace pde
