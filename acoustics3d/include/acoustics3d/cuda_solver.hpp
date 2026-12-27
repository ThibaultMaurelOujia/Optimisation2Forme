#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "acoustics3d/solver.hpp"

namespace acoustics3d {

struct CudaDeviceInfo {
    int device_id{0};
    std::string name;
    std::size_t global_memory_bytes{0U};
    int compute_capability_major{0};
    int compute_capability_minor{0};
};

// Indique si le sous-projet a été compilé avec le toolkit CUDA. Cette
// fonction ne garantit pas qu'un pilote et un GPU utilisables sont présents.
[[nodiscard]] bool cuda_backend_compiled() noexcept;

// Retourne les périphériques utilisables par le runtime. Un résultat vide
// permet à un appelant en mode automatique de revenir explicitement au CPU.
[[nodiscard]] std::vector<CudaDeviceInfo> available_cuda_devices();

// Backend CUDA en double précision. Aucun type CUDA n'est exposé dans l'API :
// le même binaire client peut donc être compilé en C++ standard avec ou sans
// toolkit. Les deux champs temporels résident sur le GPU et sont échangés à
// chaque pas ; download_pressure() est la seule copie implicite du champ.
class CudaSolver {
   public:
    CudaSolver(AcousticTopology topology, AirProperties air, SolverOptions options = {},
               int device_id = 0);
    ~CudaSolver();

    CudaSolver(const CudaSolver&) = delete;
    CudaSolver& operator=(const CudaSolver&) = delete;
    CudaSolver(CudaSolver&&) noexcept;
    CudaSolver& operator=(CudaSolver&&) noexcept;

    void clear();
    void set_initial_pressure(std::span<const double> pressure);
    void advance();
    void advance(PressureSourceSample source);
    [[nodiscard]] SimulationTrace run(std::span<const double> source_pressure_increments,
                                      std::size_t source_cell,
                                      std::span<const std::size_t> receiver_cells);

    // Rend visibles les erreurs asynchrones sans rapatrier le champ.
    void synchronize() const;
    [[nodiscard]] std::vector<double> download_pressure() const;

    [[nodiscard]] const Grid3d& grid() const noexcept;
    [[nodiscard]] const AcousticTopology& topology() const noexcept;
    [[nodiscard]] double time_step() const noexcept;
    [[nodiscard]] double time() const noexcept;
    [[nodiscard]] std::uint64_t step_count() const noexcept;
    [[nodiscard]] int device_id() const noexcept;

   private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace acoustics3d
