#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "acoustics3d/solver.hpp"

namespace acoustics3d {
namespace {

struct CellCoordinates {
    Index i;
    Index j;
    Index k;
};

CellCoordinates decode_cell(const Grid3d& grid, std::size_t cell) noexcept {
    const std::size_t plane = static_cast<std::size_t>(grid.nx) * grid.ny;
    const Index k = static_cast<Index>(cell / plane);
    const std::size_t within_plane = cell - static_cast<std::size_t>(k) * plane;
    const Index j = static_cast<Index>(within_plane / grid.nx);
    const Index i = static_cast<Index>(within_plane - static_cast<std::size_t>(j) * grid.nx);
    return {i, j, k};
}

}  // namespace

void SolverOptions::validate() const {
    if (!(cfl_fraction > 0.0 && cfl_fraction <= 1.0) || !std::isfinite(cfl_fraction)) {
        throw std::invalid_argument("fraction CFL acoustique hors de ]0,1]");
    }
}

double SimulationTrace::sample(std::size_t sample_id, std::size_t receiver_id) const {
    if (receiver_id >= receiver_count() || sample_id >= sample_count()) {
        throw std::out_of_range("indice d'échantillon de microphone invalide");
    }
    return pressure[sample_id * receiver_count() + receiver_id];
}

double maximum_stable_time_step(const Grid3d& grid, const AirProperties& air) {
    grid.validate();
    air.validate();
    const double inverse_spacing_squared =
        1.0 / (grid.dx * grid.dx) + 1.0 / (grid.dy * grid.dy) + 1.0 / (grid.dz * grid.dz);
    return 1.0 / (air.sound_speed * std::sqrt(inverse_spacing_squared));
}

CpuSolver::CpuSolver(AcousticTopology topology, AirProperties air, SolverOptions options)
    : topology_(std::move(topology)), air_(air) {
    topology_.validate();
    air_.validate();
    options.validate();
    time_step_ = options.cfl_fraction * maximum_stable_time_step(topology_.grid, air_);
    previous_.resize(topology_.grid.cell_count(), 0.0);
    current_.resize(topology_.grid.cell_count(), 0.0);
}

void CpuSolver::clear() noexcept {
    std::fill(previous_.begin(), previous_.end(), 0.0);
    std::fill(current_.begin(), current_.end(), 0.0);
    time_ = 0.0;
    step_count_ = 0U;
}

double CpuSolver::spatial_laplacian(std::size_t cell,
                                    std::span<const double> field) const noexcept {
    const Grid3d& grid = topology_.grid;
    const CellCoordinates coordinates = decode_cell(grid, cell);
    const double center = field[cell];
    double laplacian = 0.0;
    const auto accumulate = [&](bool exists, std::size_t neighbour, double inverse_spacing_sq) {
        if (exists && topology_.is_active(neighbour)) {
            laplacian += (field[neighbour] - center) * inverse_spacing_sq;
        }
    };
    accumulate(coordinates.i > 0U,
               coordinates.i > 0U
                   ? grid.cell_index(coordinates.i - 1U, coordinates.j, coordinates.k)
                   : cell,
               1.0 / (grid.dx * grid.dx));
    accumulate(coordinates.i + 1U < grid.nx,
               coordinates.i + 1U < grid.nx
                   ? grid.cell_index(coordinates.i + 1U, coordinates.j, coordinates.k)
                   : cell,
               1.0 / (grid.dx * grid.dx));
    accumulate(coordinates.j > 0U,
               coordinates.j > 0U
                   ? grid.cell_index(coordinates.i, coordinates.j - 1U, coordinates.k)
                   : cell,
               1.0 / (grid.dy * grid.dy));
    accumulate(coordinates.j + 1U < grid.ny,
               coordinates.j + 1U < grid.ny
                   ? grid.cell_index(coordinates.i, coordinates.j + 1U, coordinates.k)
                   : cell,
               1.0 / (grid.dy * grid.dy));
    accumulate(coordinates.k > 0U,
               coordinates.k > 0U
                   ? grid.cell_index(coordinates.i, coordinates.j, coordinates.k - 1U)
                   : cell,
               1.0 / (grid.dz * grid.dz));
    accumulate(coordinates.k + 1U < grid.nz,
               coordinates.k + 1U < grid.nz
                   ? grid.cell_index(coordinates.i, coordinates.j, coordinates.k + 1U)
                   : cell,
               1.0 / (grid.dz * grid.dz));
    return laplacian;
}

void CpuSolver::validate_state(std::span<const double> field) const {
    if (field.size() != topology_.grid.cell_count()) {
        throw std::invalid_argument("taille d'état acoustique incorrecte");
    }
    for (std::size_t cell = 0U; cell < field.size(); ++cell) {
        if (!std::isfinite(field[cell])) {
            throw std::runtime_error("pression acoustique non finie");
        }
        if (!topology_.is_active(cell) && field[cell] != 0.0) {
            throw std::invalid_argument("une pression non nulle a été imposée dans un solide");
        }
    }
}

void CpuSolver::set_initial_pressure(std::span<const double> pressure) {
    validate_state(pressure);
    std::copy(pressure.begin(), pressure.end(), current_.begin());
    const double half_wave_factor =
        0.5 * air_.sound_speed * air_.sound_speed * time_step_ * time_step_;
    for (std::size_t cell = 0U; cell < topology_.grid.cell_count(); ++cell) {
        previous_[cell] =
            topology_.is_active(cell)
                ? current_[cell] + half_wave_factor * spatial_laplacian(cell, current_)
                : 0.0;
    }
    time_ = 0.0;
    step_count_ = 0U;
}

void CpuSolver::advance() { advance_impl(nullptr); }

void CpuSolver::advance(PressureSourceSample source) { advance_impl(&source); }

void CpuSolver::advance_impl(const PressureSourceSample* source) {
    if (step_count_ == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("compteur de pas acoustique saturé");
    }
    if (source != nullptr) {
        if (source->cell >= topology_.grid.cell_count() || !topology_.is_active(source->cell) ||
            !std::isfinite(source->pressure_increment)) {
            throw std::invalid_argument("source acoustique invalide");
        }
    }
    const double wave_factor = air_.sound_speed * air_.sound_speed * time_step_ * time_step_;
    const double boundary_factor = 0.5 * time_step_ * air_.bulk_modulus();
    const Grid3d& grid = topology_.grid;
    const std::size_t stride_y = grid.nx;
    const std::size_t stride_z = static_cast<std::size_t>(grid.nx) * grid.ny;
    const double inverse_dx_squared = 1.0 / (grid.dx * grid.dx);
    const double inverse_dy_squared = 1.0 / (grid.dy * grid.dy);
    const double inverse_dz_squared = 1.0 / (grid.dz * grid.dz);
    const auto forcing = [&](std::size_t cell) {
        return source != nullptr && source->cell == cell ? source->pressure_increment : 0.0;
    };
    const auto update_interior = [&](std::size_t cell) {
        const double center = current_[cell];
        const double laplacian =
            (current_[cell - 1U] + current_[cell + 1U] - 2.0 * center) * inverse_dx_squared +
            (current_[cell - stride_y] + current_[cell + stride_y] - 2.0 * center) *
                inverse_dy_squared +
            (current_[cell - stride_z] + current_[cell + stride_z] - 2.0 * center) *
                inverse_dz_squared;
        const double updated =
            2.0 * center - previous_[cell] + wave_factor * laplacian + forcing(cell);
        previous_[cell] = updated;
        return !std::isfinite(updated);
    };
    const auto update_boundary = [&](std::size_t cell, double admittance_per_volume) {
        const double loss = boundary_factor * admittance_per_volume;
        const double updated = (2.0 * current_[cell] - (1.0 - loss) * previous_[cell] +
                                wave_factor * spatial_laplacian(cell, current_) + forcing(cell)) /
                               (1.0 + loss);
        previous_[cell] = updated;
        return !std::isfinite(updated);
    };

    std::size_t non_finite_count = 0U;
#if ACOUSTICS_HAS_OPENMP
#pragma omp parallel for schedule(static) reduction(+ : non_finite_count)
#endif
    for (std::size_t position = 0U; position < topology_.interior_cells.size(); ++position) {
        non_finite_count += update_interior(topology_.interior_cells[position]) ? 1U : 0U;
    }
#if ACOUSTICS_HAS_OPENMP
#pragma omp parallel for schedule(static) reduction(+ : non_finite_count)
#endif
    for (std::size_t position = 0U; position < topology_.boundary_cells.size(); ++position) {
        non_finite_count += update_boundary(topology_.boundary_cells[position],
                                            topology_.boundary_admittance_per_volume[position])
                                ? 1U
                                : 0U;
    }
    if (non_finite_count != 0U) {
        throw std::runtime_error("mise à jour acoustique non finie");
    }
    std::swap(previous_, current_);
    time_ += time_step_;
    ++step_count_;
}

SimulationTrace CpuSolver::run(std::span<const double> source_pressure_increments,
                               std::size_t source_cell,
                               std::span<const std::size_t> receiver_cells) {
    if (source_cell >= topology_.grid.cell_count() || !topology_.is_active(source_cell)) {
        throw std::invalid_argument("cellule source acoustique invalide");
    }
    if (receiver_cells.empty()) {
        throw std::invalid_argument("la simulation exige au moins un microphone");
    }
    SimulationTrace trace;
    trace.time_step = time_step_;
    trace.receiver_cells.assign(receiver_cells.begin(), receiver_cells.end());
    for (const std::size_t receiver : trace.receiver_cells) {
        if (receiver >= topology_.grid.cell_count() || !topology_.is_active(receiver)) {
            throw std::invalid_argument("cellule de microphone acoustique invalide");
        }
    }
    if (source_pressure_increments.size() == std::numeric_limits<std::size_t>::max() ||
        source_pressure_increments.size() + 1U >
            std::numeric_limits<std::size_t>::max() / trace.receiver_count()) {
        throw std::overflow_error("trace acoustique trop grande");
    }
    trace.pressure.reserve((source_pressure_increments.size() + 1U) * trace.receiver_count());
    const auto sample_receivers = [&]() {
        for (const std::size_t receiver : trace.receiver_cells) {
            trace.pressure.push_back(current_[receiver]);
        }
    };
    sample_receivers();
    for (const double increment : source_pressure_increments) {
        advance({source_cell, increment});
        sample_receivers();
    }
    return trace;
}

double CpuSolver::discrete_energy() const {
    const Grid3d& grid = topology_.grid;
    const double volume = grid.dx * grid.dy * grid.dz;
    double energy = 0.0;
    for (std::size_t cell = 0U; cell < grid.cell_count(); ++cell) {
        if (!topology_.is_active(cell)) {
            continue;
        }
        const double derivative = (current_[cell] - previous_[cell]) / time_step_;
        energy += volume * derivative * derivative /
                  (2.0 * air_.density * air_.sound_speed * air_.sound_speed);
    }
    for (Index k = 0U; k < grid.nz; ++k) {
        for (Index j = 0U; j < grid.ny; ++j) {
            for (Index i = 0U; i < grid.nx; ++i) {
                const std::size_t cell = grid.cell_index(i, j, k);
                if (!topology_.is_active(cell)) {
                    continue;
                }
                const auto add_face = [&](bool exists, std::size_t neighbour, double area,
                                          double distance) {
                    if (exists && topology_.is_active(neighbour)) {
                        const double current_difference = current_[neighbour] - current_[cell];
                        const double previous_difference = previous_[neighbour] - previous_[cell];
                        energy += area * current_difference * previous_difference /
                                  (2.0 * air_.density * distance);
                    }
                };
                add_face(i + 1U < grid.nx, i + 1U < grid.nx ? grid.cell_index(i + 1U, j, k) : cell,
                         grid.dy * grid.dz, grid.dx);
                add_face(j + 1U < grid.ny, j + 1U < grid.ny ? grid.cell_index(i, j + 1U, k) : cell,
                         grid.dx * grid.dz, grid.dy);
                add_face(k + 1U < grid.nz, k + 1U < grid.nz ? grid.cell_index(i, j, k + 1U) : cell,
                         grid.dx * grid.dy, grid.dz);
            }
        }
    }
    if (!std::isfinite(energy) || energy < 0.0) {
        throw std::runtime_error("énergie acoustique discrète invalide");
    }
    return energy;
}

}  // namespace acoustics3d
