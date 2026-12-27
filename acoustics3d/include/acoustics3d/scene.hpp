#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "acoustics3d/materials.hpp"
#include "acoustics3d/types.hpp"

namespace acoustics3d {

enum class Wall : std::uint8_t {
    XMin = 0U,
    XMax = 1U,
    YMin = 2U,
    YMax = 3U,
    ZMin = 4U,
    ZMax = 5U,
};

struct AcousticTopology {
    Grid3d grid;
    std::vector<std::uint8_t> active_cells;
    // Deux listes disjointes préparent le fast-path CPU. Le backend GPU ne
    // copie que la liste de bord et parcourt le volume intérieur densément.
    std::vector<Index> interior_cells;
    std::vector<Index> boundary_cells;
    // Une valeur par entrée de boundary_cells : somme A/(Z*V) des surfaces
    // passives entourant cette cellule. La grandeur reste donc O(surface).
    std::vector<double> boundary_admittance_per_volume;
    std::size_t active_cell_count{0U};

    void validate() const;
    [[nodiscard]] bool is_active(std::size_t cell) const noexcept {
        return active_cells[cell] != 0U;
    }
};

class StructuredScene {
   public:
    StructuredScene(Grid3d grid, MaterialId default_wall_material);

    [[nodiscard]] const Grid3d& grid() const noexcept { return grid_; }
    [[nodiscard]] std::span<const MaterialId> cell_materials() const noexcept {
        return cell_materials_;
    }

    // Le solide est voxelisé par appartenance du centre de cellule à la
    // boîte. Les dimensions doivent être exprimées dans le repère de la pièce.
    // Deux solides ne peuvent pas partager un voxel : le chevauchement est
    // refusé explicitement plutôt que résolu par un ordre d'insertion caché.
    std::size_t add_solid_box(Vec3 lower, Vec3 upper, MaterialId material);
    void fill_wall(Wall wall, MaterialId material);
    // Coordonnées de patch : (y,z) sur X, (x,z) sur Y, (x,y) sur Z.
    std::size_t paint_wall_patch(Wall wall, Vec2 lower, Vec2 upper, MaterialId material);

    [[nodiscard]] AcousticTopology build_topology(const MaterialLibrary& materials) const;

   private:
    [[nodiscard]] std::size_t wall_entry_count(Wall wall) const noexcept;
    [[nodiscard]] std::size_t wall_index(Wall wall, Index first, Index second) const noexcept;
    [[nodiscard]] MaterialId wall_material(Wall wall, Index first, Index second) const noexcept;

    Grid3d grid_;
    std::vector<MaterialId> cell_materials_;
    std::array<std::vector<MaterialId>, 6U> wall_materials_;
};

}  // namespace acoustics3d
