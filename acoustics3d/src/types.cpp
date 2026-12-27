#include "acoustics3d/types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace acoustics3d {
namespace {

std::size_t checked_product(std::size_t first, std::size_t second, const char* quantity_name) {
    if (first != 0U && second > std::numeric_limits<std::size_t>::max() / first) {
        throw std::overflow_error(std::string("dépassement de taille pour ") + quantity_name);
    }
    return first * second;
}

Index cell_count_for_extent(double length, double target_spacing) {
    const double count = std::ceil(length / target_spacing);
    if (!(count >= 1.0) || count > static_cast<double>(std::numeric_limits<Index>::max())) {
        throw std::overflow_error("nombre de cellules acoustiques hors limites");
    }
    return static_cast<Index>(count);
}

}  // namespace

Grid3d Grid3d::from_extent(Vec3 requested_extent, double target_spacing) {
    if (!(requested_extent.x > 0.0) || !(requested_extent.y > 0.0) || !(requested_extent.z > 0.0) ||
        !std::isfinite(requested_extent.x) || !std::isfinite(requested_extent.y) ||
        !std::isfinite(requested_extent.z) || !(target_spacing > 0.0) ||
        !std::isfinite(target_spacing)) {
        throw std::invalid_argument("dimensions ou pas de grille acoustique invalides");
    }
    Grid3d grid;
    grid.nx = cell_count_for_extent(requested_extent.x, target_spacing);
    grid.ny = cell_count_for_extent(requested_extent.y, target_spacing);
    grid.nz = cell_count_for_extent(requested_extent.z, target_spacing);
    grid.dx = requested_extent.x / static_cast<double>(grid.nx);
    grid.dy = requested_extent.y / static_cast<double>(grid.ny);
    grid.dz = requested_extent.z / static_cast<double>(grid.nz);
    grid.validate();
    return grid;
}

void Grid3d::validate() const {
    if (nx == 0U || ny == 0U || nz == 0U || !(dx > 0.0) || !(dy > 0.0) || !(dz > 0.0) ||
        !std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz)) {
        throw std::invalid_argument("grille acoustique 3D invalide");
    }
    const std::size_t cells = cell_count();
    if (cells - 1U > static_cast<std::size_t>(std::numeric_limits<Index>::max())) {
        throw std::overflow_error("la grille acoustique dépasse les indices compacts 32 bits");
    }
}

Vec3 Grid3d::extent() const noexcept {
    return {static_cast<double>(nx) * dx, static_cast<double>(ny) * dy,
            static_cast<double>(nz) * dz};
}

std::size_t Grid3d::cell_count() const {
    return checked_product(checked_product(nx, ny, "les cellules acoustiques"), nz,
                           "les cellules acoustiques");
}

std::size_t Grid3d::cell_index(Index i, Index j, Index k) const noexcept {
    return (static_cast<std::size_t>(k) * ny + j) * nx + i;
}

Vec3 Grid3d::cell_center(Index i, Index j, Index k) const noexcept {
    return {(static_cast<double>(i) + 0.5) * dx, (static_cast<double>(j) + 0.5) * dy,
            (static_cast<double>(k) + 0.5) * dz};
}

std::size_t Grid3d::locate_cell(Vec3 position) const {
    const Vec3 room_extent = extent();
    if (!(position.x >= 0.0 && position.x < room_extent.x) ||
        !(position.y >= 0.0 && position.y < room_extent.y) ||
        !(position.z >= 0.0 && position.z < room_extent.z) || !std::isfinite(position.x) ||
        !std::isfinite(position.y) || !std::isfinite(position.z)) {
        throw std::out_of_range("position hors de la grille acoustique");
    }
    const Index i = static_cast<Index>(position.x / dx);
    const Index j = static_cast<Index>(position.y / dy);
    const Index k = static_cast<Index>(position.z / dz);
    return cell_index(std::min(i, nx - 1U), std::min(j, ny - 1U), std::min(k, nz - 1U));
}

void AirProperties::validate() const {
    if (!(density > 0.0) || !(sound_speed > 0.0) || !std::isfinite(density) ||
        !std::isfinite(sound_speed)) {
        throw std::invalid_argument("propriétés de l'air invalides");
    }
}

}  // namespace acoustics3d
