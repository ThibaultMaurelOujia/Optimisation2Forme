#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>

#include "pde/core/types.hpp"

namespace pde {

inline constexpr std::size_t compressible_component_count = 4U;
using ConservativeState = std::array<double, compressible_component_count>;
using FluxState = ConservativeState;

struct PrimitiveState {
    double density{1.0};
    double velocity_x{0.0};
    double velocity_y{0.0};
    double pressure{1.0};
};

struct IdealGas {
    double heat_capacity_ratio{1.4};
    double gas_constant{287.05};

    void validate() const;
};

struct TransportProperties {
    double dynamic_viscosity{0.0};
    double prandtl_number{0.72};

    void validate() const;
};

enum class BoundaryCondition : std::uint8_t {
    Farfield,
    SlipWall,
    AdiabaticNoSlipWall,
    SupersonicInlet,
    Extrapolation,
};

class BoundaryConditionMap {
   public:
    void set(std::int32_t tag, BoundaryCondition condition);
    [[nodiscard]] BoundaryCondition at(std::int32_t tag) const;

   private:
    std::unordered_map<std::int32_t, BoundaryCondition> conditions_;
};

[[nodiscard]] ConservativeState primitive_to_conservative(const PrimitiveState& primitive,
                                                          const IdealGas& gas);
[[nodiscard]] PrimitiveState conservative_to_primitive(const ConservativeState& conservative,
                                                       const IdealGas& gas);
[[nodiscard]] double sound_speed(const PrimitiveState& primitive, const IdealGas& gas);
[[nodiscard]] FluxState inviscid_flux(const PrimitiveState& primitive, Vec2 unit_normal,
                                      const IdealGas& gas);
[[nodiscard]] FluxState inviscid_wall_flux(const PrimitiveState& inside, Vec2 outward_unit_normal);
[[nodiscard]] FluxState hllc_flux(const PrimitiveState& left, const PrimitiveState& right,
                                  Vec2 unit_normal, const IdealGas& gas);
[[nodiscard]] PrimitiveState boundary_ghost_state(BoundaryCondition condition,
                                                  const PrimitiveState& inside,
                                                  const PrimitiveState& reference,
                                                  Vec2 outward_unit_normal, const IdealGas& gas);

}  // namespace pde
