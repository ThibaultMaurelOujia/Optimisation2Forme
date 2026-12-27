#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "pde/core/field.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/aerodynamic_loads.hpp"
#include "pde/numerics/reconstruction.hpp"
#include "pde/numerics/subgrid_scale.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace pde {

class CompressibleFiniteVolumeOperator {
   public:
    CompressibleFiniteVolumeOperator(const Mesh2d& mesh, IdealGas gas,
                                     TransportProperties transport,
                                     BoundaryConditionMap boundary_conditions,
                                     PrimitiveState reference_state,
                                     SubgridScaleProperties subgrid_scale = {});

    void set_reference_state(PrimitiveState reference_state);

    // Résidu intégré par cellule : d(U*volume)/dt.
    void compute(const Field<compressible_component_count>& solution,
                 Field<compressible_component_count>& residual);

    // Consomme, lorsqu'elle existe, la reconstruction Vreman préparée par
    // l'appel immédiatement précédent à stable_time_step. Sans préparation
    // active, ce chemin est strictement équivalent à compute.
    void compute_after_stable_time_step(const Field<compressible_component_count>& solution,
                                        Field<compressible_component_count>& residual);

    // Force du fluide sur les parois sélectionnées, par unité d'envergure.
    // Une sélection vide intègre toutes les faces dont la condition est une
    // paroi ; les coefficients sont alignés sur la vitesse de référence.
    [[nodiscard]] AerodynamicLoads compute_aerodynamic_loads(
        const Field<compressible_component_count>& solution, const AerodynamicReference& reference,
        std::span<const std::int32_t> boundary_tags = {});

    // Retourne la charge intégrée de chaque face de paroi sélectionnée. Une
    // sélection vide désigne toutes les parois ; une sélection sans paroi est
    // refusée comme pour les coefficients aérodynamiques.
    [[nodiscard]] std::vector<WallFaceLoad> compute_wall_face_loads(
        const Field<compressible_component_count>& solution,
        std::span<const std::int32_t> boundary_tags = {});

    // Dépendances structurelles par cellule du résidu intégré. La ligne i
    // liste les cellules conservatives dont les valeurs peuvent affecter R_i.
    [[nodiscard]] std::vector<std::vector<Index>> residual_state_stencil() const;

    // Dépendances par face sélectionnée, dans le même ordre que
    // compute_wall_face_loads. Toutes les lignes de stencil sont triées et
    // sans doublon. Ces graphes se construisent hors des boucles temporelles.
    [[nodiscard]] std::vector<std::vector<Index>> aerodynamic_face_state_stencils(
        std::span<const std::int32_t> boundary_tags = {}) const;

    [[nodiscard]] double stable_time_step(const Field<compressible_component_count>& solution,
                                          double cfl);
    [[nodiscard]] std::size_t last_center_fallback_count() const noexcept {
        return last_center_fallback_count_;
    }
    [[nodiscard]] double last_maximum_subgrid_dynamic_viscosity() const noexcept {
        return last_subgrid_scale_diagnostics_.maximum_dynamic_viscosity;
    }
    [[nodiscard]] const SubgridScaleDiagnostics& last_subgrid_scale_diagnostics() const noexcept {
        return last_subgrid_scale_diagnostics_;
    }

   private:
    struct FaceFluxEvaluation;

    void compute_impl(const Field<compressible_component_count>& solution,
                      Field<compressible_component_count>& residual, bool reuse_preparation);
    void prepare_solution(const Field<compressible_component_count>& solution);
    [[nodiscard]] FaceFluxEvaluation evaluate_face_flux(Index face) const;
    [[nodiscard]] bool is_selected_wall_face(Index face,
                                             std::span<const std::int32_t> boundary_tags) const;
    void update_cell_subgrid_viscosity();

    const Mesh2d& mesh_;
    IdealGas gas_;
    TransportProperties transport_;
    SubgridScaleProperties subgrid_scale_;
    BoundaryConditionMap boundary_conditions_;
    PrimitiveState reference_state_;
    MusclReconstruction reconstruction_;
    std::vector<double> cell_subgrid_kinematic_viscosity_;
    std::vector<double> cell_subgrid_dynamic_viscosity_;
    Field<compressible_component_count> integrated_face_flux_;
    const Field<compressible_component_count>* stable_time_step_prepared_solution_{nullptr};
    std::size_t last_center_fallback_count_{0U};
    SubgridScaleDiagnostics last_subgrid_scale_diagnostics_{};
};

}  // namespace pde
