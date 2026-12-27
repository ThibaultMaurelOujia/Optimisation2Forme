#pragma once

#include <cstddef>
#include <cstdint>

namespace acoustics3d {

using Index = std::uint32_t;
using MaterialId = std::uint16_t;

inline constexpr MaterialId air_material_id = 0U;

struct Vec2 {
    double first{0.0};
    double second{0.0};
};

struct Vec3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};
};

struct Grid3d {
    Index nx{0U};
    Index ny{0U};
    Index nz{0U};
    double dx{0.0};
    double dy{0.0};
    double dz{0.0};

    [[nodiscard]] static Grid3d from_extent(Vec3 extent, double target_spacing);
    void validate() const;

    [[nodiscard]] Vec3 extent() const noexcept;
    [[nodiscard]] std::size_t cell_count() const;
    [[nodiscard]] std::size_t cell_index(Index i, Index j, Index k) const noexcept;
    [[nodiscard]] Vec3 cell_center(Index i, Index j, Index k) const noexcept;
    [[nodiscard]] std::size_t locate_cell(Vec3 position) const;
};

struct AirProperties {
    double density{1.2041};
    double sound_speed{343.2};

    void validate() const;
    [[nodiscard]] double bulk_modulus() const noexcept {
        return density * sound_speed * sound_speed;
    }
    [[nodiscard]] double characteristic_impedance() const noexcept { return density * sound_speed; }
};

}  // namespace acoustics3d
