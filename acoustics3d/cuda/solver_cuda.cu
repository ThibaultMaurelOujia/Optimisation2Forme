#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "acoustics3d/cuda_solver.hpp"

namespace acoustics3d {
namespace {

constexpr unsigned int threads_per_block = 256U;

[[noreturn]] void throw_cuda_error(cudaError_t error, const char* operation) {
    throw std::runtime_error(std::string(operation) + " : " + cudaGetErrorString(error));
}

void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw_cuda_error(error, operation);
    }
}

void check_kernel_launch(const char* operation) { check_cuda(cudaGetLastError(), operation); }

std::size_t checked_bytes(std::size_t count, std::size_t element_size) {
    if (element_size != 0U && count > std::numeric_limits<std::size_t>::max() / element_size) {
        throw std::overflow_error("allocation CUDA trop grande");
    }
    return count * element_size;
}

dim3 launch_grid(std::size_t count) {
    const std::size_t blocks = (count + static_cast<std::size_t>(threads_per_block) - 1U) /
                               static_cast<std::size_t>(threads_per_block);
    if (blocks > std::numeric_limits<unsigned int>::max()) {
        throw std::overflow_error("grille de lancement CUDA trop grande");
    }
    return dim3(static_cast<unsigned int>(blocks), 1U, 1U);
}

template <typename Value>
class DeviceBuffer {
   public:
    DeviceBuffer() = default;
    ~DeviceBuffer() {
        if (data_ != nullptr) {
            static_cast<void>(cudaFree(data_));
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void allocate(std::size_t count) {
        if (data_ != nullptr) {
            throw std::logic_error("buffer CUDA déjà alloué");
        }
        if (count == 0U) {
            return;
        }
        check_cuda(
            cudaMalloc(reinterpret_cast<void**>(&data_), checked_bytes(count, sizeof(Value))),
            "allocation CUDA");
        count_ = count;
    }

    void fill_zero() {
        if (count_ != 0U) {
            check_cuda(cudaMemset(data_, 0, checked_bytes(count_, sizeof(Value))),
                       "remise à zéro CUDA");
        }
    }

    void upload(std::span<const Value> values) {
        if (values.size() != count_) {
            throw std::invalid_argument("taille de transfert hôte-vers-CUDA incorrecte");
        }
        if (count_ != 0U) {
            check_cuda(cudaMemcpy(data_, values.data(), checked_bytes(count_, sizeof(Value)),
                                  cudaMemcpyHostToDevice),
                       "copie hôte-vers-CUDA");
        }
    }

    void download(std::span<Value> values) const {
        if (values.size() != count_) {
            throw std::invalid_argument("taille de transfert CUDA-vers-hôte incorrecte");
        }
        if (count_ != 0U) {
            check_cuda(cudaMemcpy(values.data(), data_, checked_bytes(count_, sizeof(Value)),
                                  cudaMemcpyDeviceToHost),
                       "copie CUDA-vers-hôte");
        }
    }

    [[nodiscard]] Value* data() noexcept { return data_; }
    [[nodiscard]] const Value* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }

   private:
    Value* data_{nullptr};
    std::size_t count_{0U};
};

__device__ double boundary_laplacian(Index cell, const double* pressure,
                                     const std::uint8_t* cell_kind, Index nx, Index ny, Index nz,
                                     double inverse_dx_squared, double inverse_dy_squared,
                                     double inverse_dz_squared) {
    const std::size_t plane = static_cast<std::size_t>(nx) * ny;
    const std::size_t cell_value = cell;
    const Index k = static_cast<Index>(cell_value / plane);
    const std::size_t within_plane = cell_value - static_cast<std::size_t>(k) * plane;
    const Index j = static_cast<Index>(within_plane / nx);
    const Index i = static_cast<Index>(within_plane - static_cast<std::size_t>(j) * nx);
    const double center = pressure[cell_value];
    double result = 0.0;

    if (i > 0U && cell_kind[cell_value - 1U] != 0U) {
        result += (pressure[cell_value - 1U] - center) * inverse_dx_squared;
    }
    if (i + 1U < nx && cell_kind[cell_value + 1U] != 0U) {
        result += (pressure[cell_value + 1U] - center) * inverse_dx_squared;
    }
    if (j > 0U && cell_kind[cell_value - nx] != 0U) {
        result += (pressure[cell_value - nx] - center) * inverse_dy_squared;
    }
    if (j + 1U < ny && cell_kind[cell_value + nx] != 0U) {
        result += (pressure[cell_value + nx] - center) * inverse_dy_squared;
    }
    if (k > 0U && cell_kind[cell_value - plane] != 0U) {
        result += (pressure[cell_value - plane] - center) * inverse_dz_squared;
    }
    if (k + 1U < nz && cell_kind[cell_value + plane] != 0U) {
        result += (pressure[cell_value + plane] - center) * inverse_dz_squared;
    }
    return result;
}

__global__ void update_interior_kernel(std::size_t cell_count, const std::uint8_t* cell_kind,
                                       const double* previous, const double* current,
                                       double* output, std::size_t stride_y, std::size_t stride_z,
                                       double inverse_dx_squared, double inverse_dy_squared,
                                       double inverse_dz_squared, double wave_factor,
                                       bool has_source, Index source_cell,
                                       double source_increment) {
    const std::size_t position = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (position >= cell_count || cell_kind[position] != 1U) {
        return;
    }
    const std::size_t cell = position;
    const double center = current[cell];
    const double laplacian =
        (current[cell - 1U] + current[cell + 1U] - 2.0 * center) * inverse_dx_squared +
        (current[cell - stride_y] + current[cell + stride_y] - 2.0 * center) * inverse_dy_squared +
        (current[cell - stride_z] + current[cell + stride_z] - 2.0 * center) * inverse_dz_squared;
    const double forcing = has_source && cell == source_cell ? source_increment : 0.0;
    output[cell] = 2.0 * center - previous[cell] + wave_factor * laplacian + forcing;
}

__global__ void update_boundary_kernel(
    const Index* cells, std::size_t count, const std::uint8_t* cell_kind,
    const double* compact_boundary_admittance, const double* previous, const double* current,
    double* output, Index nx, Index ny, Index nz, double inverse_dx_squared,
    double inverse_dy_squared, double inverse_dz_squared, double wave_factor,
    double boundary_factor, bool has_source, Index source_cell, double source_increment) {
    const std::size_t position = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (position >= count) {
        return;
    }
    const Index compact_cell = cells[position];
    const std::size_t cell = compact_cell;
    const double loss = boundary_factor * compact_boundary_admittance[position];
    const double laplacian =
        boundary_laplacian(compact_cell, current, cell_kind, nx, ny, nz, inverse_dx_squared,
                           inverse_dy_squared, inverse_dz_squared);
    const double forcing = has_source && compact_cell == source_cell ? source_increment : 0.0;
    output[cell] =
        (2.0 * current[cell] - (1.0 - loss) * previous[cell] + wave_factor * laplacian + forcing) /
        (1.0 + loss);
}

__global__ void sample_receivers_kernel(const double* pressure, const Index* receivers,
                                        std::size_t receiver_count, double* trace,
                                        std::size_t sample) {
    const std::size_t receiver = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (receiver < receiver_count) {
        trace[sample * receiver_count + receiver] = pressure[receivers[receiver]];
    }
}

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

double host_laplacian(const AcousticTopology& topology, std::size_t cell,
                      std::span<const double> pressure) noexcept {
    const Grid3d& grid = topology.grid;
    const CellCoordinates coordinates = decode_cell(grid, cell);
    const double center = pressure[cell];
    double result = 0.0;
    const auto accumulate = [&](bool exists, std::size_t neighbour,
                                double inverse_spacing_squared) {
        if (exists && topology.is_active(neighbour)) {
            result += (pressure[neighbour] - center) * inverse_spacing_squared;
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
    return result;
}

}  // namespace

class CudaSolver::Impl {
   public:
    Impl(AcousticTopology topology, AirProperties air, SolverOptions options, int device_id)
        : topology_(std::move(topology)), air_(air), device_id_(device_id) {
        topology_.validate();
        air_.validate();
        options.validate();

        int device_count = 0;
        check_cuda(cudaGetDeviceCount(&device_count), "détection des périphériques CUDA");
        if (device_id_ < 0 || device_id_ >= device_count) {
            throw std::invalid_argument("identifiant de périphérique CUDA invalide");
        }
        activate_device();
        time_step_ = options.cfl_fraction * maximum_stable_time_step(topology_.grid, air_);

        const std::size_t cell_count = topology_.grid.cell_count();
        previous_storage_.allocate(cell_count);
        current_storage_.allocate(cell_count);
        previous_ = previous_storage_.data();
        current_ = current_storage_.data();
        cell_kind_.allocate(cell_count);
        boundary_.allocate(topology_.boundary_cells.size());
        boundary_admittance_.allocate(topology_.boundary_cells.size());

        // Le masque actif vaut déjà 0 pour un solide et 1 pour l'air ; la
        // boucle suivante remplace les cellules de bord par 2. On ne
        // matérialise donc jamais la liste volumique intérieure sur le GPU.
        std::vector<std::uint8_t> cell_kind = topology_.active_cells;
        for (const Index cell : topology_.boundary_cells) {
            cell_kind[cell] = 2U;
        }
        cell_kind_.upload(cell_kind);
        boundary_.upload(topology_.boundary_cells);
        boundary_admittance_.upload(topology_.boundary_admittance_per_volume);
        clear();
    }

    ~Impl() { static_cast<void>(cudaSetDevice(device_id_)); }

    void clear() {
        activate_device();
        previous_storage_.fill_zero();
        current_storage_.fill_zero();
        check_cuda(cudaDeviceSynchronize(), "synchronisation après remise à zéro CUDA");
        previous_ = previous_storage_.data();
        current_ = current_storage_.data();
        time_ = 0.0;
        step_count_ = 0U;
    }

    void set_initial_pressure(std::span<const double> pressure) {
        validate_state(pressure);
        activate_device();
        std::vector<double> previous(pressure.size(), 0.0);
        const double half_wave_factor =
            0.5 * air_.sound_speed * air_.sound_speed * time_step_ * time_step_;
        for (std::size_t cell = 0U; cell < pressure.size(); ++cell) {
            previous[cell] =
                topology_.is_active(cell)
                    ? pressure[cell] + half_wave_factor * host_laplacian(topology_, cell, pressure)
                    : 0.0;
        }
        check_cuda(
            cudaMemcpy(current_, pressure.data(), checked_bytes(pressure.size(), sizeof(double)),
                       cudaMemcpyHostToDevice),
            "copie de la pression initiale vers CUDA");
        check_cuda(
            cudaMemcpy(previous_, previous.data(), checked_bytes(previous.size(), sizeof(double)),
                       cudaMemcpyHostToDevice),
            "copie de l'état temporel initial vers CUDA");
        time_ = 0.0;
        step_count_ = 0U;
    }

    void advance(const PressureSourceSample* source) {
        activate_device();
        launch_step(source);
    }

    SimulationTrace run(std::span<const double> source_pressure_increments, std::size_t source_cell,
                        std::span<const std::size_t> receiver_cells) {
        validate_source_cell(source_cell);
        if (receiver_cells.empty()) {
            throw std::invalid_argument("la simulation CUDA exige au moins un microphone");
        }
        if (source_pressure_increments.size() == std::numeric_limits<std::size_t>::max() ||
            source_pressure_increments.size() + 1U >
                std::numeric_limits<std::size_t>::max() / receiver_cells.size()) {
            throw std::overflow_error("trace acoustique CUDA trop grande");
        }
        for (const double increment : source_pressure_increments) {
            if (!std::isfinite(increment)) {
                throw std::invalid_argument("signal source CUDA non fini");
            }
        }

        SimulationTrace trace;
        trace.time_step = time_step_;
        trace.receiver_cells.assign(receiver_cells.begin(), receiver_cells.end());
        std::vector<Index> compact_receivers;
        compact_receivers.reserve(receiver_cells.size());
        for (const std::size_t receiver : receiver_cells) {
            validate_receiver_cell(receiver);
            compact_receivers.push_back(static_cast<Index>(receiver));
        }

        const std::size_t sample_count = source_pressure_increments.size() + 1U;
        const std::size_t trace_size = sample_count * receiver_cells.size();
        trace.pressure.resize(trace_size);
        activate_device();
        DeviceBuffer<Index> device_receivers;
        DeviceBuffer<double> device_trace;
        device_receivers.allocate(compact_receivers.size());
        device_receivers.upload(compact_receivers);
        device_trace.allocate(trace_size);
        launch_receiver_sample(device_receivers, device_trace, 0U);

        for (std::size_t step = 0U; step < source_pressure_increments.size(); ++step) {
            const PressureSourceSample source{source_cell, source_pressure_increments[step]};
            launch_step(&source);
            launch_receiver_sample(device_receivers, device_trace, step + 1U);
        }
        device_trace.download(trace.pressure);
        validate_downloaded_state(trace.pressure);
        return trace;
    }

    void synchronize() const {
        activate_device();
        check_cuda(cudaDeviceSynchronize(), "synchronisation du solveur CUDA");
    }

    [[nodiscard]] std::vector<double> download_pressure() const {
        activate_device();
        std::vector<double> pressure(topology_.grid.cell_count(), 0.0);
        check_cuda(
            cudaMemcpy(pressure.data(), current_, checked_bytes(pressure.size(), sizeof(double)),
                       cudaMemcpyDeviceToHost),
            "copie de la pression CUDA vers l'hôte");
        validate_state(pressure);
        return pressure;
    }

    [[nodiscard]] const AcousticTopology& topology() const noexcept { return topology_; }
    [[nodiscard]] double time_step() const noexcept { return time_step_; }
    [[nodiscard]] double time() const noexcept { return time_; }
    [[nodiscard]] std::uint64_t step_count() const noexcept { return step_count_; }
    [[nodiscard]] int device_id() const noexcept { return device_id_; }

   private:
    void activate_device() const {
        check_cuda(cudaSetDevice(device_id_), "sélection du périphérique CUDA");
    }

    void validate_state(std::span<const double> pressure) const {
        if (pressure.size() != topology_.grid.cell_count()) {
            throw std::invalid_argument("taille d'état acoustique CUDA incorrecte");
        }
        for (std::size_t cell = 0U; cell < pressure.size(); ++cell) {
            if (!std::isfinite(pressure[cell])) {
                throw std::runtime_error("pression acoustique CUDA non finie");
            }
            if (!topology_.is_active(cell) && pressure[cell] != 0.0) {
                throw std::invalid_argument(
                    "une pression non nulle a été imposée dans un solide CUDA");
            }
        }
    }

    static void validate_downloaded_state(std::span<const double> values) {
        if (!std::all_of(values.begin(), values.end(),
                         [](double value) { return std::isfinite(value); })) {
            throw std::runtime_error("trace acoustique CUDA non finie");
        }
    }

    void validate_source_cell(std::size_t cell) const {
        if (cell >= topology_.grid.cell_count() || !topology_.is_active(cell) ||
            cell > std::numeric_limits<Index>::max()) {
            throw std::invalid_argument("cellule source acoustique CUDA invalide");
        }
    }

    void validate_receiver_cell(std::size_t cell) const {
        if (cell >= topology_.grid.cell_count() || !topology_.is_active(cell) ||
            cell > std::numeric_limits<Index>::max()) {
            throw std::invalid_argument("cellule de microphone acoustique CUDA invalide");
        }
    }

    void launch_step(const PressureSourceSample* source) {
        if (step_count_ == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("compteur de pas acoustique CUDA saturé");
        }
        if (source != nullptr) {
            validate_source_cell(source->cell);
            if (!std::isfinite(source->pressure_increment)) {
                throw std::invalid_argument("source acoustique CUDA non finie");
            }
        }

        const Grid3d& grid = topology_.grid;
        const double inverse_dx_squared = 1.0 / (grid.dx * grid.dx);
        const double inverse_dy_squared = 1.0 / (grid.dy * grid.dy);
        const double inverse_dz_squared = 1.0 / (grid.dz * grid.dz);
        const double wave_factor = air_.sound_speed * air_.sound_speed * time_step_ * time_step_;
        const double boundary_factor = 0.5 * time_step_ * air_.bulk_modulus();
        const bool has_source = source != nullptr;
        const Index source_cell =
            has_source ? static_cast<Index>(source->cell) : static_cast<Index>(0U);
        const double source_increment = has_source ? source->pressure_increment : 0.0;

        const std::size_t cell_count = grid.cell_count();
        if (cell_count != 0U) {
            update_interior_kernel<<<launch_grid(cell_count), threads_per_block>>>(
                cell_count, cell_kind_.data(), previous_, current_, previous_, grid.nx,
                static_cast<std::size_t>(grid.nx) * grid.ny, inverse_dx_squared, inverse_dy_squared,
                inverse_dz_squared, wave_factor, has_source, source_cell, source_increment);
            check_kernel_launch("lancement du noyau CUDA intérieur");
        }
        if (boundary_.size() != 0U) {
            update_boundary_kernel<<<launch_grid(boundary_.size()), threads_per_block>>>(
                boundary_.data(), boundary_.size(), cell_kind_.data(), boundary_admittance_.data(),
                previous_, current_, previous_, grid.nx, grid.ny, grid.nz, inverse_dx_squared,
                inverse_dy_squared, inverse_dz_squared, wave_factor, boundary_factor, has_source,
                source_cell, source_increment);
            check_kernel_launch("lancement du noyau CUDA de bord");
        }
        std::swap(previous_, current_);
        time_ += time_step_;
        ++step_count_;
    }

    void launch_receiver_sample(const DeviceBuffer<Index>& receivers, DeviceBuffer<double>& trace,
                                std::size_t sample) const {
        sample_receivers_kernel<<<launch_grid(receivers.size()), threads_per_block>>>(
            current_, receivers.data(), receivers.size(), trace.data(), sample);
        check_kernel_launch("lancement du noyau CUDA des microphones");
    }

    AcousticTopology topology_;
    AirProperties air_;
    int device_id_{0};
    double time_step_{0.0};
    double time_{0.0};
    std::uint64_t step_count_{0U};
    DeviceBuffer<double> previous_storage_;
    DeviceBuffer<double> current_storage_;
    double* previous_{nullptr};
    double* current_{nullptr};
    DeviceBuffer<std::uint8_t> cell_kind_;
    DeviceBuffer<Index> boundary_;
    DeviceBuffer<double> boundary_admittance_;
};

bool cuda_backend_compiled() noexcept { return true; }

std::vector<CudaDeviceInfo> available_cuda_devices() {
    int device_count = 0;
    const cudaError_t status = cudaGetDeviceCount(&device_count);
    // Cette fonction sert de sonde au mode automatique : une absence de
    // pilote, un runtime incompatible ou une initialisation impossible
    // signifient « aucun périphérique utilisable », pas une erreur fatale.
    if (status != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        return {};
    }
    std::vector<CudaDeviceInfo> devices;
    devices.reserve(static_cast<std::size_t>(device_count));
    for (int device = 0; device < device_count; ++device) {
        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
            return {};
        }
        devices.push_back({device, properties.name, properties.totalGlobalMem, properties.major,
                           properties.minor});
    }
    return devices;
}

CudaSolver::CudaSolver(AcousticTopology topology, AirProperties air, SolverOptions options,
                       int device_id)
    : impl_(std::make_unique<Impl>(std::move(topology), air, options, device_id)) {}

CudaSolver::~CudaSolver() = default;
CudaSolver::CudaSolver(CudaSolver&&) noexcept = default;
CudaSolver& CudaSolver::operator=(CudaSolver&&) noexcept = default;

void CudaSolver::clear() { impl_->clear(); }

void CudaSolver::set_initial_pressure(std::span<const double> pressure) {
    impl_->set_initial_pressure(pressure);
}

void CudaSolver::advance() { impl_->advance(nullptr); }

void CudaSolver::advance(PressureSourceSample source) { impl_->advance(&source); }

SimulationTrace CudaSolver::run(std::span<const double> source_pressure_increments,
                                std::size_t source_cell,
                                std::span<const std::size_t> receiver_cells) {
    return impl_->run(source_pressure_increments, source_cell, receiver_cells);
}

void CudaSolver::synchronize() const { impl_->synchronize(); }

std::vector<double> CudaSolver::download_pressure() const { return impl_->download_pressure(); }

const Grid3d& CudaSolver::grid() const noexcept { return impl_->topology().grid; }

const AcousticTopology& CudaSolver::topology() const noexcept { return impl_->topology(); }

double CudaSolver::time_step() const noexcept { return impl_->time_step(); }

double CudaSolver::time() const noexcept { return impl_->time(); }

std::uint64_t CudaSolver::step_count() const noexcept { return impl_->step_count(); }

int CudaSolver::device_id() const noexcept { return impl_->device_id(); }

}  // namespace acoustics3d
