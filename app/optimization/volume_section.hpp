#pragma once

#include <memory>
#include <span>
#include <vector>

#include "pde/core/field.hpp"
#include "pde/numerics/aerodynamic_loads.hpp"
#include "pde/volume/flow.hpp"

namespace pde::app {

// Restriction exacte du chemin volumique à une couche de profondeur unité.
// Sur les deux plans de symétrie, les flux normaux se compensent. Le sous-espace
// rho*w = 0 est invariant et il ne reste que quatre inconnues par cellule.
class VolumeSectionOperator {
   public:
    using Field2d = Field<compressible_component_count>;
    VolumeSectionOperator(const Mesh2d& section, IdealGas gas, TransportProperties transport,
                          PrimitiveState reference_state, double length = 1.0);
    ~VolumeSectionOperator();
    VolumeSectionOperator(VolumeSectionOperator&&) noexcept;
    VolumeSectionOperator& operator=(VolumeSectionOperator&&) noexcept;

    [[nodiscard]] const Mesh3d& mesh() const noexcept;
    [[nodiscard]] const volume::Settings& settings() const noexcept;
    [[nodiscard]] const volume::Boundaries& boundaries() const noexcept;

    void compute(const Field2d& solution, Field2d& residual);
    [[nodiscard]] std::vector<WallFaceLoad> compute_wall_face_loads(
        const Field2d& solution, std::span<const std::int32_t> boundary_tags = {});
    [[nodiscard]] AerodynamicLoads compute_aerodynamic_loads(
        const Field2d& solution, const AerodynamicReference& reference,
        std::span<const std::int32_t> boundary_tags = {});

    [[nodiscard]] std::vector<std::vector<Index>> residual_state_stencil() const;
    [[nodiscard]] std::vector<std::vector<Index>> aerodynamic_face_state_stencils(
        std::span<const std::int32_t> boundary_tags = {}) const;

   private:
    struct Workspace;
    std::unique_ptr<Workspace> work_;
};

}  // namespace pde::app
