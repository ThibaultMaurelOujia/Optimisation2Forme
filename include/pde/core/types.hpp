#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

namespace pde {

using Index = std::uint32_t;
inline constexpr Index invalid_index = std::numeric_limits<Index>::max();

struct Vec2 {
    double x{0.0};
    double y{0.0};
};

[[nodiscard]] constexpr Vec2 operator+(Vec2 lhs, Vec2 rhs) noexcept {
    return {lhs.x + rhs.x, lhs.y + rhs.y};
}

[[nodiscard]] constexpr Vec2 operator-(Vec2 lhs, Vec2 rhs) noexcept {
    return {lhs.x - rhs.x, lhs.y - rhs.y};
}

[[nodiscard]] constexpr Vec2 operator*(double scalar, Vec2 value) noexcept {
    return {scalar * value.x, scalar * value.y};
}

[[nodiscard]] constexpr double dot(Vec2 lhs, Vec2 rhs) noexcept {
    return lhs.x * rhs.x + lhs.y * rhs.y;
}

[[nodiscard]] inline double norm(Vec2 value) noexcept { return std::hypot(value.x, value.y); }

}  // namespace pde
