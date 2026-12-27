#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "acoustics3d/scene.hpp"
#include "acoustics3d/types.hpp"

namespace acoustics3d {

struct SolverOptions {
    // Fraction de la limite CFL multidimensionnelle. Le schéma refuse une
    // valeur supérieure à un au lieu de masquer une instabilité.
    double cfl_fraction{0.95};

    void validate() const;
};

struct PressureSourceSample {
    std::size_t cell{0U};
    // Incrément de pression [Pa] ajouté durant ce pas.
    double pressure_increment{0.0};
};

struct SimulationTrace {
    double time_step{0.0};
    std::vector<std::size_t> receiver_cells;
    // Ordre : [sample][receiver]. Le premier échantillon correspond à t=0.
    std::vector<double> pressure;

    [[nodiscard]] std::size_t receiver_count() const noexcept { return receiver_cells.size(); }
    [[nodiscard]] std::size_t sample_count() const noexcept {
        return receiver_cells.empty() ? 0U : pressure.size() / receiver_cells.size();
    }
    [[nodiscard]] double sample(std::size_t sample_id, std::size_t receiver_id) const;
};

[[nodiscard]] double maximum_stable_time_step(const Grid3d& grid, const AirProperties& air);

// Oracle CPU en double. Le backend CUDA conserve le même contrat public,
// mais ne partage aucun type CUDA avec cet en-tête.
class CpuSolver {
   public:
    CpuSolver(AcousticTopology topology, AirProperties air, SolverOptions options = {});

    void clear() noexcept;
    // Initialise p(t=0) et reconstruit p(t=-dt) pour une dérivée temporelle
    // initiale nulle. Les solides doivent recevoir exactement zéro.
    void set_initial_pressure(std::span<const double> pressure);
    void advance();
    void advance(PressureSourceSample source);
    [[nodiscard]] SimulationTrace run(std::span<const double> source_pressure_increments,
                                      std::size_t source_cell,
                                      std::span<const std::size_t> receiver_cells);

    [[nodiscard]] const Grid3d& grid() const noexcept { return topology_.grid; }
    [[nodiscard]] const AcousticTopology& topology() const noexcept { return topology_; }
    [[nodiscard]] const std::vector<double>& pressure() const noexcept { return current_; }
    [[nodiscard]] double time_step() const noexcept { return time_step_; }
    [[nodiscard]] double time() const noexcept { return time_; }
    [[nodiscard]] std::uint64_t step_count() const noexcept { return step_count_; }
    [[nodiscard]] double discrete_energy() const;

   private:
    [[nodiscard]] double spatial_laplacian(std::size_t cell,
                                           std::span<const double> field) const noexcept;
    void validate_state(std::span<const double> field) const;
    void advance_impl(const PressureSourceSample* source);

    AcousticTopology topology_;
    AirProperties air_;
    double time_step_{0.0};
    double time_{0.0};
    std::uint64_t step_count_{0U};
    std::vector<double> previous_;
    std::vector<double> current_;
};

}  // namespace acoustics3d
