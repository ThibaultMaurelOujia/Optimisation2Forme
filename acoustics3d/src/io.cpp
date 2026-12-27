#include "acoustics3d/io.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace acoustics3d {
namespace {

std::ofstream open_output(const std::filesystem::path& path) {
    if (path.empty() || path.filename().empty()) {
        throw std::invalid_argument("chemin de sortie acoustique vide");
    }
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("impossible d'ouvrir la sortie acoustique : " + path.string());
    }
    output << std::setprecision(17);
    return output;
}

}  // namespace

void write_trace_csv(const std::filesystem::path& path, const SimulationTrace& trace) {
    if (!(trace.time_step > 0.0) || trace.receiver_count() == 0U || trace.sample_count() == 0U) {
        throw std::invalid_argument("trace acoustique vide ou invalide");
    }
    std::ofstream output = open_output(path);
    output << "time_s";
    for (std::size_t receiver = 0U; receiver < trace.receiver_count(); ++receiver) {
        output << ",pressure_receiver_" << receiver << "_pa";
    }
    output << '\n';
    for (std::size_t sample = 0U; sample < trace.sample_count(); ++sample) {
        output << static_cast<double>(sample) * trace.time_step;
        for (std::size_t receiver = 0U; receiver < trace.receiver_count(); ++receiver) {
            output << ',' << trace.sample(sample, receiver);
        }
        output << '\n';
    }
    if (!output) {
        throw std::runtime_error("échec pendant l'écriture de la trace acoustique");
    }
}

void write_pressure_vtk(const std::filesystem::path& path, const AcousticTopology& topology,
                        std::span<const double> pressure) {
    topology.validate();
    if (pressure.size() != topology.grid.cell_count()) {
        throw std::invalid_argument("taille de pression incompatible avec la sortie VTK");
    }
    for (const double value : pressure) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("pression VTK non finie");
        }
    }
    std::ofstream output = open_output(path);
    const Grid3d& grid = topology.grid;
    output << "# vtk DataFile Version 3.0\nAcoustique FDTD 3D\nASCII\n"
              "DATASET STRUCTURED_POINTS\n";
    output << "DIMENSIONS " << grid.nx << ' ' << grid.ny << ' ' << grid.nz << '\n';
    output << "ORIGIN " << 0.5 * grid.dx << ' ' << 0.5 * grid.dy << ' ' << 0.5 * grid.dz << '\n';
    output << "SPACING " << grid.dx << ' ' << grid.dy << ' ' << grid.dz << '\n';
    output << "POINT_DATA " << grid.cell_count() << '\n';
    output << "SCALARS pressure_pa double 1\nLOOKUP_TABLE default\n";
    for (const double value : pressure) {
        output << value << '\n';
    }
    output << "SCALARS acoustic_cell unsigned_char 1\nLOOKUP_TABLE default\n";
    for (const std::uint8_t active : topology.active_cells) {
        output << static_cast<unsigned int>(active) << '\n';
    }
    if (!output) {
        throw std::runtime_error("échec pendant l'écriture VTK acoustique");
    }
}

}  // namespace acoustics3d
