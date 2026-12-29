#pragma once

#include <filesystem>
#include <span>
#include <string_view>

#include "pde/mesh/extrusion.hpp"

namespace pde {

// Un scalaire et un vecteur facultatifs, chacun en SoA. Les noms et les vues
// correspondantes restent vides lorsqu'un champ est absent.
struct VolumeFields {
    std::string_view scalar_name{};
    std::span<const double> scalar{};
    std::string_view vector_name{};
    std::span<const double> x{}, y{}, z{};
};

void write_volume_vtk(const std::filesystem::path& path, const Mesh3d& mesh,
                      VolumeFields nodes = {}, VolumeFields cells = {});

}  // namespace pde
