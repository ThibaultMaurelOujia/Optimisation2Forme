#include "pde/numerics/aerodynamic_loads.hpp"

#include <cmath>
#include <stdexcept>

namespace pde {
namespace {

AerodynamicLoadComponent project_force(Vec2 force, Vec2 drag_direction, Vec2 lift_direction,
                                       double inverse_reference_force) noexcept {
    return {force, dot(force, drag_direction) * inverse_reference_force,
            dot(force, lift_direction) * inverse_reference_force};
}

}  // namespace

void subtract_uniform_reference_pressure(const Mesh2d& mesh, double reference_pressure,
                                         std::span<WallFaceLoad> loads) {
    mesh.validate();
    if (!(reference_pressure >= 0.0) || !std::isfinite(reference_pressure)) {
        throw std::invalid_argument("pression de référence uniforme invalide");
    }
    for (WallFaceLoad& load : loads) {
        if (load.face >= mesh.face_count() || mesh.face_neighbour[load.face] != invalid_index ||
            mesh.face_boundary_tag[load.face] != load.boundary_tag) {
            throw std::invalid_argument("charge incompatible avec le maillage de référence");
        }
        const Vec2 normal = mesh.face_normal(load.face);
        const double integrated_reference_pressure =
            reference_pressure * mesh.face_length[load.face];
        load.pressure_force.x -= integrated_reference_pressure * normal.x;
        load.pressure_force.y -= integrated_reference_pressure * normal.y;
        if (!std::isfinite(load.pressure_force.x) || !std::isfinite(load.pressure_force.y)) {
            throw std::runtime_error("charge incrémentale de pression non finie");
        }
    }
}

void AerodynamicReference::validate(const IdealGas& gas) const {
    static_cast<void>(primitive_to_conservative(freestream, gas));
    const double speed_squared = freestream.velocity_x * freestream.velocity_x +
                                 freestream.velocity_y * freestream.velocity_y;
    if (!(reference_length > 0.0) || !std::isfinite(reference_length) || !(speed_squared > 0.0) ||
        !std::isfinite(speed_squared)) {
        throw std::invalid_argument("référence aérodynamique bidimensionnelle invalide");
    }
}

AerodynamicLoads make_aerodynamic_loads(Vec2 pressure_force, Vec2 viscous_force,
                                        const AerodynamicReference& reference, const IdealGas& gas,
                                        std::size_t wall_face_count) {
    reference.validate(gas);
    if (wall_face_count == 0U || !std::isfinite(pressure_force.x) ||
        !std::isfinite(pressure_force.y) || !std::isfinite(viscous_force.x) ||
        !std::isfinite(viscous_force.y)) {
        throw std::invalid_argument("forces aérodynamiques bidimensionnelles invalides");
    }

    const double speed =
        std::hypot(reference.freestream.velocity_x, reference.freestream.velocity_y);
    const Vec2 drag_direction{reference.freestream.velocity_x / speed,
                              reference.freestream.velocity_y / speed};
    const Vec2 lift_direction{-drag_direction.y, drag_direction.x};
    const double dynamic_pressure = 0.5 * reference.freestream.density * speed * speed;
    const double inverse_reference_force = 1.0 / (dynamic_pressure * reference.reference_length);
    const Vec2 total_force{pressure_force.x + viscous_force.x, pressure_force.y + viscous_force.y};

    return {project_force(pressure_force, drag_direction, lift_direction, inverse_reference_force),
            project_force(viscous_force, drag_direction, lift_direction, inverse_reference_force),
            project_force(total_force, drag_direction, lift_direction, inverse_reference_force),
            wall_face_count};
}

}  // namespace pde
