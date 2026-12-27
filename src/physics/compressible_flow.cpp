#include "pde/physics/compressible_flow.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pde {
namespace {

void validate_primitive(const PrimitiveState& primitive) {
    if (!(primitive.density > 0.0) || !(primitive.pressure > 0.0) ||
        !std::isfinite(primitive.density) || !std::isfinite(primitive.velocity_x) ||
        !std::isfinite(primitive.velocity_y) || !std::isfinite(primitive.pressure)) {
        throw std::runtime_error(
            "état compressible non physique (rho et p doivent être positives)");
    }
}

FluxState rusanov_flux(const PrimitiveState& left, const PrimitiveState& right, Vec2 normal,
                       const IdealGas& gas) {
    const auto left_conservative = primitive_to_conservative(left, gas);
    const auto right_conservative = primitive_to_conservative(right, gas);
    const auto left_flux = inviscid_flux(left, normal, gas);
    const auto right_flux = inviscid_flux(right, normal, gas);
    const double left_normal_velocity = left.velocity_x * normal.x + left.velocity_y * normal.y;
    const double right_normal_velocity = right.velocity_x * normal.x + right.velocity_y * normal.y;
    const double spectral_radius =
        std::max(std::abs(left_normal_velocity) + sound_speed(left, gas),
                 std::abs(right_normal_velocity) + sound_speed(right, gas));
    FluxState flux{};
    for (std::size_t component = 0; component < flux.size(); ++component) {
        flux[component] =
            0.5 * (left_flux[component] + right_flux[component]) -
            0.5 * spectral_radius * (right_conservative[component] - left_conservative[component]);
    }
    return flux;
}

PrimitiveState characteristic_farfield_state(const PrimitiveState& inside,
                                             const PrimitiveState& reference, Vec2 outward_normal,
                                             const IdealGas& gas) {
    validate_primitive(inside);
    validate_primitive(reference);
    gas.validate();
    const double inside_normal_velocity =
        inside.velocity_x * outward_normal.x + inside.velocity_y * outward_normal.y;
    const double inside_sound_speed = sound_speed(inside, gas);
    if (inside_normal_velocity >= inside_sound_speed) {
        return inside;
    }
    if (inside_normal_velocity <= -inside_sound_speed) {
        return reference;
    }

    const double reference_normal_velocity =
        reference.velocity_x * outward_normal.x + reference.velocity_y * outward_normal.y;
    const double reference_sound_speed = sound_speed(reference, gas);
    const double outgoing_invariant =
        inside_normal_velocity + 2.0 * inside_sound_speed / (gas.heat_capacity_ratio - 1.0);
    const double incoming_invariant =
        reference_normal_velocity - 2.0 * reference_sound_speed / (gas.heat_capacity_ratio - 1.0);
    const double boundary_normal_velocity = 0.5 * (outgoing_invariant + incoming_invariant);
    const double boundary_sound_speed =
        0.25 * (gas.heat_capacity_ratio - 1.0) * (outgoing_invariant - incoming_invariant);
    if (!(boundary_sound_speed > 0.0) || !std::isfinite(boundary_sound_speed)) {
        throw std::runtime_error("état caractéristique lointain non physique");
    }

    // Les invariants acoustiques peuvent inverser le sens du courant à la
    // frontière par rapport à l'état intérieur. L'entropie et la vitesse
    // tangentielle doivent suivre ce sens frontière, pas le seul signe de
    // l'état reconstruit dans la cellule.
    const bool subsonic_inflow = boundary_normal_velocity < 0.0;
    const PrimitiveState& entropy_source = subsonic_inflow ? reference : inside;
    const double entropy_constant =
        entropy_source.pressure / std::pow(entropy_source.density, gas.heat_capacity_ratio);
    const double density = std::pow(
        boundary_sound_speed * boundary_sound_speed / (gas.heat_capacity_ratio * entropy_constant),
        1.0 / (gas.heat_capacity_ratio - 1.0));
    const double pressure = entropy_constant * std::pow(density, gas.heat_capacity_ratio);

    const PrimitiveState& tangential_source = subsonic_inflow ? reference : inside;
    const double source_normal_velocity = tangential_source.velocity_x * outward_normal.x +
                                          tangential_source.velocity_y * outward_normal.y;
    const double tangential_velocity_x =
        tangential_source.velocity_x - source_normal_velocity * outward_normal.x;
    const double tangential_velocity_y =
        tangential_source.velocity_y - source_normal_velocity * outward_normal.y;
    const PrimitiveState boundary{
        density, tangential_velocity_x + boundary_normal_velocity * outward_normal.x,
        tangential_velocity_y + boundary_normal_velocity * outward_normal.y, pressure};
    validate_primitive(boundary);
    return boundary;
}

}  // namespace

void IdealGas::validate() const {
    if (!(heat_capacity_ratio > 1.0) || !(gas_constant > 0.0)) {
        throw std::invalid_argument("paramètres de gaz parfait invalides");
    }
}

void TransportProperties::validate() const {
    if (dynamic_viscosity < 0.0 || !(prandtl_number > 0.0)) {
        throw std::invalid_argument("propriétés de transport invalides");
    }
}

void BoundaryConditionMap::set(std::int32_t tag, BoundaryCondition condition) {
    if (tag == 0) {
        throw std::invalid_argument("l'étiquette zéro est réservée aux faces intérieures");
    }
    conditions_[tag] = condition;
}

BoundaryCondition BoundaryConditionMap::at(std::int32_t tag) const {
    const auto iterator = conditions_.find(tag);
    if (iterator == conditions_.end()) {
        throw std::runtime_error("aucune condition limite définie pour l'étiquette " +
                                 std::to_string(tag));
    }
    return iterator->second;
}

ConservativeState primitive_to_conservative(const PrimitiveState& primitive, const IdealGas& gas) {
    gas.validate();
    validate_primitive(primitive);
    const double kinetic_energy =
        0.5 * primitive.density *
        (primitive.velocity_x * primitive.velocity_x + primitive.velocity_y * primitive.velocity_y);
    const double total_energy =
        primitive.pressure / (gas.heat_capacity_ratio - 1.0) + kinetic_energy;
    return {primitive.density, primitive.density * primitive.velocity_x,
            primitive.density * primitive.velocity_y, total_energy};
}

PrimitiveState conservative_to_primitive(const ConservativeState& conservative,
                                         const IdealGas& gas) {
    gas.validate();
    const double density = conservative[0];
    if (!(density > 0.0) || !std::isfinite(density)) {
        throw std::runtime_error("densité conservative non physique");
    }
    const double velocity_x = conservative[1] / density;
    const double velocity_y = conservative[2] / density;
    const double kinetic_energy =
        0.5 * density * (velocity_x * velocity_x + velocity_y * velocity_y);
    const double pressure = (gas.heat_capacity_ratio - 1.0) * (conservative[3] - kinetic_energy);
    PrimitiveState primitive{density, velocity_x, velocity_y, pressure};
    validate_primitive(primitive);
    return primitive;
}

double sound_speed(const PrimitiveState& primitive, const IdealGas& gas) {
    validate_primitive(primitive);
    return std::sqrt(gas.heat_capacity_ratio * primitive.pressure / primitive.density);
}

FluxState inviscid_flux(const PrimitiveState& primitive, Vec2 normal, const IdealGas& gas) {
    const auto conservative = primitive_to_conservative(primitive, gas);
    const double normal_velocity =
        primitive.velocity_x * normal.x + primitive.velocity_y * normal.y;
    return {
        primitive.density * normal_velocity,
        primitive.density * primitive.velocity_x * normal_velocity + primitive.pressure * normal.x,
        primitive.density * primitive.velocity_y * normal_velocity + primitive.pressure * normal.y,
        (conservative[3] + primitive.pressure) * normal_velocity};
}

FluxState inviscid_wall_flux(const PrimitiveState& inside, Vec2 outward_normal) {
    validate_primitive(inside);
    return {0.0, inside.pressure * outward_normal.x, inside.pressure * outward_normal.y, 0.0};
}

FluxState hllc_flux(const PrimitiveState& left, const PrimitiveState& right, Vec2 normal,
                    const IdealGas& gas) {
    validate_primitive(left);
    validate_primitive(right);
    const auto left_conservative = primitive_to_conservative(left, gas);
    const auto right_conservative = primitive_to_conservative(right, gas);
    const auto left_flux = inviscid_flux(left, normal, gas);
    const auto right_flux = inviscid_flux(right, normal, gas);
    const double left_normal_velocity = left.velocity_x * normal.x + left.velocity_y * normal.y;
    const double right_normal_velocity = right.velocity_x * normal.x + right.velocity_y * normal.y;
    const double left_sound_speed = sound_speed(left, gas);
    const double right_sound_speed = sound_speed(right, gas);
    const double wave_left = std::min(left_normal_velocity - left_sound_speed,
                                      right_normal_velocity - right_sound_speed);
    const double wave_right = std::max(left_normal_velocity + left_sound_speed,
                                       right_normal_velocity + right_sound_speed);

    if (wave_left >= 0.0) {
        return left_flux;
    }
    if (wave_right <= 0.0) {
        return right_flux;
    }

    const double contact_denominator = left.density * (wave_left - left_normal_velocity) -
                                       right.density * (wave_right - right_normal_velocity);
    const double scale = left.density * (std::abs(wave_left) + std::abs(left_normal_velocity)) +
                         right.density * (std::abs(wave_right) + std::abs(right_normal_velocity));
    if (std::abs(contact_denominator) <= 1.0e-14 * std::max(1.0, scale)) {
        return rusanov_flux(left, right, normal, gas);
    }
    const double contact_wave =
        (right.pressure - left.pressure +
         left.density * left_normal_velocity * (wave_left - left_normal_velocity) -
         right.density * right_normal_velocity * (wave_right - right_normal_velocity)) /
        contact_denominator;

    const auto star_state = [&](const PrimitiveState& primitive,
                                const ConservativeState& conservative, double wave,
                                double normal_velocity) {
        const double denominator = wave - contact_wave;
        if (std::abs(denominator) <= 1.0e-14) {
            throw std::runtime_error("état étoile HLLC singulier");
        }
        const double star_density = primitive.density * (wave - normal_velocity) / denominator;
        const double velocity_x =
            primitive.velocity_x + (contact_wave - normal_velocity) * normal.x;
        const double velocity_y =
            primitive.velocity_y + (contact_wave - normal_velocity) * normal.y;
        const double specific_total_energy = conservative[3] / primitive.density;
        const double star_total_energy =
            star_density * (specific_total_energy +
                            (contact_wave - normal_velocity) *
                                (contact_wave + primitive.pressure / (primitive.density *
                                                                      (wave - normal_velocity))));
        return ConservativeState{star_density, star_density * velocity_x, star_density * velocity_y,
                                 star_total_energy};
    };

    try {
        FluxState flux{};
        if (contact_wave >= 0.0) {
            const auto star = star_state(left, left_conservative, wave_left, left_normal_velocity);
            for (std::size_t component = 0; component < flux.size(); ++component) {
                flux[component] = left_flux[component] +
                                  wave_left * (star[component] - left_conservative[component]);
            }
        } else {
            const auto star =
                star_state(right, right_conservative, wave_right, right_normal_velocity);
            for (std::size_t component = 0; component < flux.size(); ++component) {
                flux[component] = right_flux[component] +
                                  wave_right * (star[component] - right_conservative[component]);
            }
        }
        for (const double value : flux) {
            if (!std::isfinite(value)) {
                return rusanov_flux(left, right, normal, gas);
            }
        }
        return flux;
    } catch (const std::runtime_error&) {
        return rusanov_flux(left, right, normal, gas);
    }
}

PrimitiveState boundary_ghost_state(BoundaryCondition condition, const PrimitiveState& inside,
                                    const PrimitiveState& reference, Vec2 outward_normal,
                                    const IdealGas& gas) {
    switch (condition) {
        case BoundaryCondition::Farfield:
            return characteristic_farfield_state(inside, reference, outward_normal, gas);
        case BoundaryCondition::SupersonicInlet:
            return reference;
        case BoundaryCondition::Extrapolation:
            return inside;
        case BoundaryCondition::SlipWall: {
            const double normal_velocity =
                inside.velocity_x * outward_normal.x + inside.velocity_y * outward_normal.y;
            return {inside.density, inside.velocity_x - 2.0 * normal_velocity * outward_normal.x,
                    inside.velocity_y - 2.0 * normal_velocity * outward_normal.y, inside.pressure};
        }
        case BoundaryCondition::AdiabaticNoSlipWall:
            return {inside.density, -inside.velocity_x, -inside.velocity_y, inside.pressure};
    }
    throw std::runtime_error("condition limite compressible inconnue");
}

}  // namespace pde
