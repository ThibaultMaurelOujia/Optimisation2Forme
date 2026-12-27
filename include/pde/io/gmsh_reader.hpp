#pragma once

#include <filesystem>

#include "pde/mesh/mesh.hpp"

namespace pde {

class GmshReader {
   public:
    // Formats pris en charge : Gmsh MSH 2.2 et 4.1, ASCII, éléments linéaires
    // line/triangle/quadrangle. Les variantes non prises en charge sont refusées.
    [[nodiscard]] static Mesh2d read(const std::filesystem::path& path);
};

}  // namespace pde
