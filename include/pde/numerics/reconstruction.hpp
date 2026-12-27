#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "pde/core/field.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace pde {

struct QuadraticGradientStatistics {
    std::size_t minimum_stencil_size{0U};
    std::size_t maximum_stencil_size{0U};
    // Rapport max(diag(R))/min(diag(R)) issu du QR pivoté. C'est un
    // indicateur de conditionnement, pas une estimation exacte de cond_2.
    double maximum_qr_diagonal_ratio{0.0};
    // Nombre de candidates écartées car elles se trouvaient au-delà du
    // demi-espace fluide d'une facette de bord de la cellule cible.
    std::size_t boundary_filtered_candidate_count{0U};
};

// Gradient P2 k-exact à partir de moyennes de cellule. La géométrie et la
// pseudo-inverse de chaque stencil sont pré-calculées à la construction.
class QuadraticCellAverageGradient {
   public:
    explicit QuadraticCellAverageGradient(const Mesh2d& mesh, std::size_t target_stencil_size = 15U,
                                          std::size_t maximum_stencil_size = 48U);

    void compute(std::span<const double> cell_averages, std::span<double> center_values,
                 std::span<double> gradient_x, std::span<double> gradient_y) const;

    // Variante fusionnée pour le système compressible : une seule équipe
    // OpenMP traite les quatre composantes sans changer l'ordre des sommes
    // dans chaque stencil.
    void compute_compressible(const Field<compressible_component_count>& cell_averages,
                              Field<compressible_component_count>& center_values,
                              Field<compressible_component_count>& gradient_x,
                              Field<compressible_component_count>& gradient_y) const;

    [[nodiscard]] const QuadraticGradientStatistics& statistics() const noexcept {
        return statistics_;
    }
    [[nodiscard]] std::span<const Index> stencil(Index cell) const;

   private:
    std::size_t cell_count_{0U};
    std::vector<Index> stencil_offsets_;
    std::vector<Index> stencil_cells_;
    std::vector<double> center_weights_;
    std::vector<double> gradient_x_weights_;
    std::vector<double> gradient_y_weights_;
    QuadraticGradientStatistics statistics_;
};

class MusclReconstruction {
   public:
    explicit MusclReconstruction(const Mesh2d& mesh);

    void compute(const Field<compressible_component_count>& conservative, const IdealGas& gas);

    [[nodiscard]] PrimitiveState cell_value(Index cell) const;
    [[nodiscard]] PrimitiveState reconstruct(Index cell, Vec2 offset_from_cell_center) const;
    [[nodiscard]] double gradient_x(std::size_t component, Index cell) const;
    [[nodiscard]] double gradient_y(std::size_t component, Index cell) const;
    // Cellules conservatives pouvant affecter la reconstruction de face
    // de cette cellule, y compris via le limiteur. Indices triés et uniques.
    [[nodiscard]] std::vector<Index> state_stencil(Index cell) const;
    [[nodiscard]] std::size_t center_fallback_count() const noexcept {
        return center_fallback_count_;
    }

   private:
    const Mesh2d& mesh_;
    QuadraticCellAverageGradient conservative_gradient_operator_;
    Field<compressible_component_count> conservative_center_;
    Field<compressible_component_count> primitive_;
    Field<compressible_component_count> conservative_gradient_x_;
    Field<compressible_component_count> conservative_gradient_y_;
    Field<compressible_component_count> gradient_x_;
    Field<compressible_component_count> gradient_y_;
    Field<compressible_component_count> limiter_;
    std::size_t center_fallback_count_{0U};
};

}  // namespace pde
