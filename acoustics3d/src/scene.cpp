#include "acoustics3d/scene.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace acoustics3d {
namespace {

std::size_t wall_slot(Wall wall) noexcept { return static_cast<std::size_t>(wall); }

void validate_wall(Wall wall) {
    if (wall_slot(wall) >= 6U) {
        throw std::invalid_argument("identifiant de mur acoustique invalide");
    }
}

void validate_material_id(MaterialId material) {
    if (material == air_material_id) {
        throw std::invalid_argument(
            "une surface ne peut pas utiliser l'identifiant réservé à l'air");
    }
}

void validate_box(Vec3 lower, Vec3 upper, Vec3 extent) {
    if (!(lower.x >= 0.0 && lower.y >= 0.0 && lower.z >= 0.0) ||
        !(upper.x > lower.x && upper.y > lower.y && upper.z > lower.z) ||
        !(upper.x <= extent.x && upper.y <= extent.y && upper.z <= extent.z) ||
        !std::isfinite(lower.x) || !std::isfinite(lower.y) || !std::isfinite(lower.z) ||
        !std::isfinite(upper.x) || !std::isfinite(upper.y) || !std::isfinite(upper.z)) {
        throw std::invalid_argument("boîte solide hors de la pièce ou invalide");
    }
}

double boundary_admittance(double face_area, double cell_volume, MaterialId material,
                           const MaterialLibrary& materials) {
    return face_area * materials.at(material).admittance() / cell_volume;
}

}  // namespace

StructuredScene::StructuredScene(Grid3d grid, MaterialId default_wall_material)
    : grid_(grid), cell_materials_(grid.cell_count(), air_material_id) {
    grid_.validate();
    validate_material_id(default_wall_material);
    for (std::size_t slot = 0U; slot < wall_materials_.size(); ++slot) {
        const Wall wall = static_cast<Wall>(slot);
        wall_materials_[slot].assign(wall_entry_count(wall), default_wall_material);
    }
}

std::size_t StructuredScene::wall_entry_count(Wall wall) const noexcept {
    switch (wall) {
        case Wall::XMin:
        case Wall::XMax:
            return static_cast<std::size_t>(grid_.ny) * grid_.nz;
        case Wall::YMin:
        case Wall::YMax:
            return static_cast<std::size_t>(grid_.nx) * grid_.nz;
        case Wall::ZMin:
        case Wall::ZMax:
            return static_cast<std::size_t>(grid_.nx) * grid_.ny;
    }
    return 0U;
}

std::size_t StructuredScene::wall_index(Wall wall, Index first, Index second) const noexcept {
    switch (wall) {
        case Wall::XMin:
        case Wall::XMax:
            return static_cast<std::size_t>(second) * grid_.ny + first;
        case Wall::YMin:
        case Wall::YMax:
        case Wall::ZMin:
        case Wall::ZMax:
            return static_cast<std::size_t>(second) * grid_.nx + first;
    }
    return 0U;
}

MaterialId StructuredScene::wall_material(Wall wall, Index first, Index second) const noexcept {
    return wall_materials_[wall_slot(wall)][wall_index(wall, first, second)];
}

std::size_t StructuredScene::add_solid_box(Vec3 lower, Vec3 upper, MaterialId material) {
    validate_material_id(material);
    validate_box(lower, upper, grid_.extent());
    const auto index_bounds = [](double lower_coordinate, double upper_coordinate, double spacing,
                                 Index count) {
        const Index first = static_cast<Index>(std::floor(lower_coordinate / spacing));
        const double upper_index =
            std::min(std::ceil(upper_coordinate / spacing), static_cast<double>(count));
        return std::pair{first, static_cast<Index>(upper_index)};
    };
    const auto [i_begin, i_end] = index_bounds(lower.x, upper.x, grid_.dx, grid_.nx);
    const auto [j_begin, j_end] = index_bounds(lower.y, upper.y, grid_.dy, grid_.ny);
    const auto [k_begin, k_end] = index_bounds(lower.z, upper.z, grid_.dz, grid_.nz);
    const auto inside = [&](Index i, Index j, Index k) {
        const Vec3 center = grid_.cell_center(i, j, k);
        return center.x >= lower.x && center.x < upper.x && center.y >= lower.y &&
               center.y < upper.y && center.z >= lower.z && center.z < upper.z;
    };
    std::size_t selected = 0U;
    for (Index k = k_begin; k < k_end; ++k) {
        for (Index j = j_begin; j < j_end; ++j) {
            for (Index i = i_begin; i < i_end; ++i) {
                if (inside(i, j, k)) {
                    const std::size_t cell = grid_.cell_index(i, j, k);
                    ++selected;
                    if (cell_materials_[cell] != air_material_id) {
                        throw std::invalid_argument("deux solides acoustiques se chevauchent");
                    }
                }
            }
        }
    }
    if (selected == 0U) {
        throw std::invalid_argument("la boîte solide ne contient aucun centre de voxel");
    }
    for (Index k = k_begin; k < k_end; ++k) {
        for (Index j = j_begin; j < j_end; ++j) {
            for (Index i = i_begin; i < i_end; ++i) {
                if (inside(i, j, k)) {
                    cell_materials_[grid_.cell_index(i, j, k)] = material;
                }
            }
        }
    }
    return selected;
}

void StructuredScene::fill_wall(Wall wall, MaterialId material) {
    validate_wall(wall);
    validate_material_id(material);
    std::fill(wall_materials_[wall_slot(wall)].begin(), wall_materials_[wall_slot(wall)].end(),
              material);
}

std::size_t StructuredScene::paint_wall_patch(Wall wall, Vec2 lower, Vec2 upper,
                                              MaterialId material) {
    validate_wall(wall);
    validate_material_id(material);
    if (!(lower.first >= 0.0 && lower.second >= 0.0) ||
        !(upper.first > lower.first && upper.second > lower.second) ||
        !std::isfinite(lower.first) || !std::isfinite(lower.second) ||
        !std::isfinite(upper.first) || !std::isfinite(upper.second)) {
        throw std::invalid_argument("rectangle de matériau mural invalide");
    }
    Index first_count = 0U;
    Index second_count = 0U;
    double first_spacing = 0.0;
    double second_spacing = 0.0;
    switch (wall) {
        case Wall::XMin:
        case Wall::XMax:
            first_count = grid_.ny;
            second_count = grid_.nz;
            first_spacing = grid_.dy;
            second_spacing = grid_.dz;
            break;
        case Wall::YMin:
        case Wall::YMax:
            first_count = grid_.nx;
            second_count = grid_.nz;
            first_spacing = grid_.dx;
            second_spacing = grid_.dz;
            break;
        case Wall::ZMin:
        case Wall::ZMax:
            first_count = grid_.nx;
            second_count = grid_.ny;
            first_spacing = grid_.dx;
            second_spacing = grid_.dy;
            break;
    }
    if (upper.first > static_cast<double>(first_count) * first_spacing ||
        upper.second > static_cast<double>(second_count) * second_spacing) {
        throw std::invalid_argument("rectangle de matériau mural hors de la pièce");
    }

    std::size_t changed = 0U;
    auto& values = wall_materials_[wall_slot(wall)];
    for (Index second = 0U; second < second_count; ++second) {
        const double second_center = (static_cast<double>(second) + 0.5) * second_spacing;
        for (Index first = 0U; first < first_count; ++first) {
            const double first_center = (static_cast<double>(first) + 0.5) * first_spacing;
            if (first_center >= lower.first && first_center < upper.first &&
                second_center >= lower.second && second_center < upper.second) {
                const std::size_t entry = wall_index(wall, first, second);
                changed += values[entry] != material ? 1U : 0U;
                values[entry] = material;
            }
        }
    }
    if (changed == 0U) {
        throw std::invalid_argument("le patch mural ne contient aucun centre de face");
    }
    return changed;
}

AcousticTopology StructuredScene::build_topology(const MaterialLibrary& materials) const {
    AcousticTopology topology;
    topology.grid = grid_;
    topology.active_cells.resize(grid_.cell_count(), 0U);
    for (std::size_t cell = 0U; cell < grid_.cell_count(); ++cell) {
        topology.active_cells[cell] = cell_materials_[cell] == air_material_id ? 1U : 0U;
        topology.active_cell_count += topology.active_cells[cell] != 0U ? 1U : 0U;
        if (cell_materials_[cell] != air_material_id) {
            static_cast<void>(materials.at(cell_materials_[cell]));
        }
    }
    if (topology.active_cell_count == 0U) {
        throw std::invalid_argument("la scène acoustique ne contient aucun voxel d'air");
    }

    const double volume = grid_.dx * grid_.dy * grid_.dz;
    const double area_x = grid_.dy * grid_.dz;
    const double area_y = grid_.dx * grid_.dz;
    const double area_z = grid_.dx * grid_.dy;

    for (Index k = 0U; k < grid_.nz; ++k) {
        for (Index j = 0U; j < grid_.ny; ++j) {
            for (Index i = 0U; i < grid_.nx; ++i) {
                const std::size_t cell = grid_.cell_index(i, j, k);
                if (!topology.is_active(cell)) {
                    continue;
                }
                bool touches_boundary = false;
                double cell_boundary_admittance = 0.0;
                const auto visit_boundary = [&](bool has_neighbour, std::size_t neighbour,
                                                Wall outer_wall, Index first, Index second,
                                                double area) {
                    if (has_neighbour && topology.is_active(neighbour)) {
                        return;
                    }
                    touches_boundary = true;
                    const MaterialId material = has_neighbour
                                                    ? cell_materials_[neighbour]
                                                    : wall_material(outer_wall, first, second);
                    cell_boundary_admittance +=
                        boundary_admittance(area, volume, material, materials);
                };
                visit_boundary(i > 0U, i > 0U ? grid_.cell_index(i - 1U, j, k) : cell, Wall::XMin,
                               j, k, area_x);
                visit_boundary(i + 1U < grid_.nx,
                               i + 1U < grid_.nx ? grid_.cell_index(i + 1U, j, k) : cell,
                               Wall::XMax, j, k, area_x);
                visit_boundary(j > 0U, j > 0U ? grid_.cell_index(i, j - 1U, k) : cell, Wall::YMin,
                               i, k, area_y);
                visit_boundary(j + 1U < grid_.ny,
                               j + 1U < grid_.ny ? grid_.cell_index(i, j + 1U, k) : cell,
                               Wall::YMax, i, k, area_y);
                visit_boundary(k > 0U, k > 0U ? grid_.cell_index(i, j, k - 1U) : cell, Wall::ZMin,
                               i, j, area_z);
                visit_boundary(k + 1U < grid_.nz,
                               k + 1U < grid_.nz ? grid_.cell_index(i, j, k + 1U) : cell,
                               Wall::ZMax, i, j, area_z);
                if (cell > std::numeric_limits<Index>::max()) {
                    throw std::overflow_error("indice de cellule acoustique sur 32 bits saturé");
                }
                if (touches_boundary) {
                    topology.boundary_cells.push_back(static_cast<Index>(cell));
                    topology.boundary_admittance_per_volume.push_back(cell_boundary_admittance);
                } else {
                    topology.interior_cells.push_back(static_cast<Index>(cell));
                }
            }
        }
    }
    topology.validate();
    return topology;
}

void AcousticTopology::validate() const {
    grid.validate();
    if (active_cells.size() != grid.cell_count() ||
        boundary_admittance_per_volume.size() != boundary_cells.size()) {
        throw std::invalid_argument("tableaux topologiques acoustiques incohérents");
    }
    std::size_t counted_active = 0U;
    for (std::size_t cell = 0U; cell < grid.cell_count(); ++cell) {
        if (active_cells[cell] > 1U) {
            throw std::invalid_argument("masque acoustique invalide");
        }
        counted_active += active_cells[cell] != 0U ? 1U : 0U;
    }
    for (const double admittance : boundary_admittance_per_volume) {
        if (!(admittance >= 0.0) || !std::isfinite(admittance)) {
            throw std::invalid_argument("topologie acoustique non passive ou invalide");
        }
    }
    if (interior_cells.size() + boundary_cells.size() != counted_active ||
        counted_active != active_cell_count || active_cell_count == 0U) {
        throw std::invalid_argument("masques ou compte de topologie acoustique invalides");
    }
    std::vector<std::uint8_t> listed(grid.cell_count(), 0U);
    for (const auto& cells :
         {std::span<const Index>(interior_cells), std::span<const Index>(boundary_cells)}) {
        for (const Index cell : cells) {
            if (cell >= grid.cell_count() || !is_active(cell) || listed[cell] != 0U) {
                throw std::invalid_argument("liste de cellules acoustiques invalide");
            }
            listed[cell] = 1U;
        }
    }

    const std::size_t plane = static_cast<std::size_t>(grid.nx) * grid.ny;
    const auto has_six_active_neighbours = [&](std::size_t cell) {
        const Index k = static_cast<Index>(cell / plane);
        const std::size_t within_plane = cell - static_cast<std::size_t>(k) * plane;
        const Index j = static_cast<Index>(within_plane / grid.nx);
        const Index i = static_cast<Index>(within_plane - static_cast<std::size_t>(j) * grid.nx);
        return i > 0U && i + 1U < grid.nx && j > 0U && j + 1U < grid.ny && k > 0U &&
               k + 1U < grid.nz && is_active(cell - 1U) && is_active(cell + 1U) &&
               is_active(cell - grid.nx) && is_active(cell + grid.nx) && is_active(cell - plane) &&
               is_active(cell + plane);
    };
    for (const Index cell : interior_cells) {
        if (!has_six_active_neighbours(cell)) {
            throw std::invalid_argument("cellule acoustique intérieure mal classée");
        }
    }
    for (const Index cell : boundary_cells) {
        if (has_six_active_neighbours(cell)) {
            throw std::invalid_argument("cellule acoustique de bord mal classée");
        }
    }
}

}  // namespace acoustics3d
