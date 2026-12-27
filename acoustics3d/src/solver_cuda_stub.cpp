#include <exception>
#include <stdexcept>

#include "acoustics3d/cuda_solver.hpp"

namespace acoustics3d {
namespace {

[[noreturn]] void throw_cuda_unavailable() {
    throw std::runtime_error(
        "backend CUDA non compilé ; reconfigurer avec ACOUSTICS_CUDA=ON et nvcc");
}

}  // namespace

class CudaSolver::Impl {};

bool cuda_backend_compiled() noexcept { return false; }

std::vector<CudaDeviceInfo> available_cuda_devices() { return {}; }

CudaSolver::CudaSolver(AcousticTopology, AirProperties, SolverOptions, int) {
    throw_cuda_unavailable();
}

CudaSolver::~CudaSolver() = default;
CudaSolver::CudaSolver(CudaSolver&&) noexcept = default;
CudaSolver& CudaSolver::operator=(CudaSolver&&) noexcept = default;

void CudaSolver::clear() { throw_cuda_unavailable(); }

void CudaSolver::set_initial_pressure(std::span<const double>) { throw_cuda_unavailable(); }

void CudaSolver::advance() { throw_cuda_unavailable(); }

void CudaSolver::advance(PressureSourceSample) { throw_cuda_unavailable(); }

SimulationTrace CudaSolver::run(std::span<const double>, std::size_t,
                                std::span<const std::size_t>) {
    throw_cuda_unavailable();
}

void CudaSolver::synchronize() const { throw_cuda_unavailable(); }

std::vector<double> CudaSolver::download_pressure() const { throw_cuda_unavailable(); }

const Grid3d& CudaSolver::grid() const noexcept { std::terminate(); }

const AcousticTopology& CudaSolver::topology() const noexcept { std::terminate(); }

double CudaSolver::time_step() const noexcept { return 0.0; }

double CudaSolver::time() const noexcept { return 0.0; }

std::uint64_t CudaSolver::step_count() const noexcept { return 0U; }

int CudaSolver::device_id() const noexcept { return -1; }

}  // namespace acoustics3d
