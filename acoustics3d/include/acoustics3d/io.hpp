#pragma once

#include <filesystem>
#include <span>

#include "acoustics3d/scene.hpp"
#include "acoustics3d/solver.hpp"

namespace acoustics3d {

void write_trace_csv(const std::filesystem::path& path, const SimulationTrace& trace);
void write_pressure_vtk(const std::filesystem::path& path, const AcousticTopology& topology,
                        std::span<const double> pressure);

}  // namespace acoustics3d
