#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "pde/core/types.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace pde {

// Référence bidimensionnelle : les forces sont calculées par unité d'envergure
// et les coefficients sont normalisés par q_inf * reference_length.
struct AerodynamicReference {
    PrimitiveState freestream{};
    double reference_length{1.0};

    void validate(const IdealGas& gas) const;
};

struct AerodynamicLoadComponent {
    Vec2 force{};
    double drag_coefficient{0.0};
    double lift_coefficient{0.0};
};

struct AerodynamicLoads {
    AerodynamicLoadComponent pressure;
    AerodynamicLoadComponent viscous;
    AerodynamicLoadComponent total;
    std::size_t wall_face_count{0U};
};

// Force intégrée sur une face de paroi, par unité d'envergure. Ces composantes
// proviennent du flux numérique actif et peuvent être transférées sans
// reconstruire une seconde traction pour le couplage fluide-structure.
struct WallFaceLoad {
    Index face{invalid_index};
    std::int32_t boundary_tag{0};
    Vec2 pressure_force{};
    Vec2 viscous_force{};

    [[nodiscard]] constexpr Vec2 total_force() const noexcept {
        return pressure_force + viscous_force;
    }
};

// Retranche p_ref * n * longueur de la composante de pression de chaque face.
// Ce passage d'une pression absolue à une charge incrémentale modélise une
// structure déjà équilibrée sous une pression uniforme de référence.
void subtract_uniform_reference_pressure(const Mesh2d& mesh, double reference_pressure,
                                         std::span<WallFaceLoad> loads);

// Projette les forces dans le repère du courant. La portance positive est
// dirigée de 90 degrés dans le sens trigonométrique depuis la vitesse amont.
[[nodiscard]] AerodynamicLoads make_aerodynamic_loads(Vec2 pressure_force, Vec2 viscous_force,
                                                      const AerodynamicReference& reference,
                                                      const IdealGas& gas,
                                                      std::size_t wall_face_count);

}  // namespace pde
