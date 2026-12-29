#include <cuda_runtime.h>

#include <chrono>
#include <stdexcept>
#include <string>

#include "device.hpp"

namespace pde::volume::detail {
namespace {
constexpr unsigned block = 128;
unsigned blocks(Id n) { return 1 + (n - 1) / block; }
void check(cudaError_t result, const char* stage) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("CFD CUDA, ") + stage + " : " +
                                 cudaGetErrorString(result));
}

template <class T>
class Buffer {
    T* p_{};

   public:
    explicit Buffer(std::size_t n, const T* data = nullptr) {
        check(cudaMalloc(reinterpret_cast<void**>(&p_), n * sizeof(T)), "allocation");
        if (data) {
            const auto code = cudaMemcpy(p_, data, n * sizeof(T), cudaMemcpyHostToDevice);
            if (code != cudaSuccess) {
                cudaFree(p_);
                check(code, "transfert entrant");
            }
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p_); }
    T* get() const { return p_; }
};

struct Progress {
    double dt, time;
    unsigned failure;
};

__device__ Id index_1d() { return blockIdx.x * blockDim.x + threadIdx.x; }
__global__ void convert(Grid m, const State* input, Primitive* q, Gas gas) {
    const Id i = index_1d();
    if (i < m.nc) q[i] = primitive(input[i], gas);
}
__global__ void reconstruct(Grid m, const Primitive* q, Slope* s, Parameters p) {
    const Id i = index_1d();
    if (i < m.nc) s[i] = slope(m, i, q, p);
}
__global__ void evaluate_faces(Grid m, const Primitive* q, const Slope* s, Flux* flux,
                               Parameters p) {
    const Id f = index_1d();
    if (f < m.nf) flux[f] = evaluate(m.face[f], q, s, p);
}

// Réduction en deux passes, la valeur du pas reste en mémoire GPU.
__device__ double block_min(double value) {
    __shared__ double tmp[block];
    const unsigned i = threadIdx.x;
    tmp[i] = value;
    __syncthreads();
    for (unsigned d = block / 2; d; d /= 2) {
        if (i < d) tmp[i] = fmin(tmp[i], tmp[i + d]);
        __syncthreads();
    }
    return tmp[0];
}
__global__ void stable(Grid m, const Flux* flux, double cfl, double* partial) {
    const Id i = index_1d();
    double h = DBL_MAX;
    if (i < m.nc) {
        h = local_step(m, i, flux, cfl);
        if (!(h > 0 && isfinite(h))) h = 0.0;
    }
    const double result = block_min(h);
    if (!threadIdx.x) partial[blockIdx.x] = result;
}
__global__ void finish_step(const double* partial, Id n, Progress* progress, Id step) {
    double h = DBL_MAX;
    for (Id i = threadIdx.x; i < n; i += block) h = fmin(h, partial[i]);
    h = block_min(h);
    if (!threadIdx.x) {
        if (!(h > 0.0) && !progress->failure) progress->failure = step;
        progress->dt = h;
        progress->time += h;
    }
}
__global__ void update(Grid m, const Flux* flux, State* base, State* stage, Progress* progress,
                       Gas gas, Id step, bool last) {
    const Id i = index_1d();
    if (i >= m.nc) return;
    const auto s = advance(m, i, flux, progress->dt, base[i], last ? stage[i] : base[i], last);
    if (!valid(primitive(s, gas))) atomicCAS(&progress->failure, 0u, step);
    if (last)
        base[i] = s;
    else
        stage[i] = s;
}
}  // namespace

DeviceResult march_cuda(Grid host, Parameters params, State* cells, Id steps, Id connections,
                        DeviceObserver observer) {
    Buffer<Id> offsets(static_cast<std::size_t>(host.nc) + 1, host.offsets),
        faces(connections, host.faces);
    Buffer<double> volume(host.nc, host.volume);
    Buffer<Face> face(host.nf, host.face);
    Grid m{host.nc, host.nf, offsets.get(), faces.get(), volume.get(), face.get()};
    Buffer<State> state(m.nc, cells), stage(m.nc);
    Buffer<Primitive> q(m.nc);
    Buffer<Slope> s(m.nc);
    Buffer<Flux> flux(m.nf);
    const auto nc = blocks(m.nc), nf = blocks(m.nf);
    Buffer<double> partial(nc);
    Progress progress{};
    Buffer<Progress> cursor(1, &progress);
    check(cudaDeviceSynchronize(), "préparation");
    const auto start = std::chrono::steady_clock::now();
    for (Id k = 0; k < steps; ++k) {
        for (int pass = 0; pass < 2; ++pass) {
            convert<<<nc, block>>>(m, pass ? stage.get() : state.get(), q.get(), params.gas);
            check(cudaGetLastError(), "primitives");
            reconstruct<<<nc, block>>>(m, q.get(), s.get(), params);
            check(cudaGetLastError(), "reconstruction");
            evaluate_faces<<<nf, block>>>(m, q.get(), s.get(), flux.get(), params);
            check(cudaGetLastError(), "flux");
            if (pass == 0) {
                stable<<<nc, block>>>(m, flux.get(), params.cfl, partial.get());
                check(cudaGetLastError(), "CFL");
                finish_step<<<1, block>>>(partial.get(), nc, cursor.get(), k + 1);
                check(cudaGetLastError(), "pas global");
            }
            update<<<nc, block>>>(m, flux.get(), state.get(), stage.get(), cursor.get(), params.gas,
                                  k + 1, pass == 1);
            check(cudaGetLastError(), "SSP-RK2");
        }
        // Détecter un éventuel échec avant de présenter un état à l'observateur.
        const Id accepted = k + 1;
        const bool sample =
            observer.invoke && (accepted == steps || accepted % observer.every == 0);
        if (sample || accepted % 256 == 0 || accepted == steps) {
            check(cudaMemcpy(&progress, cursor.get(), sizeof(progress), cudaMemcpyDeviceToHost),
                  "état du calcul");
            if (progress.failure)
                throw std::runtime_error("CFL ou état CUDA invalide, pas " +
                                         std::to_string(progress.failure));
        }
        if (sample) {
            check(cudaMemcpy(cells, state.get(), m.nc * sizeof(State), cudaMemcpyDeviceToHost),
                  "échantillonnage de la solution");
            if (observer.invoke(observer.context, accepted, progress.time, cells, m.nc)) break;
        }
    }
    const auto elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    // Avec observateur, l'état terminal vient d'être copié, même en cas d'arrêt anticipé.
    if (!observer.invoke)
        check(cudaMemcpy(cells, state.get(), m.nc * sizeof(State), cudaMemcpyDeviceToHost),
              "transfert sortant");
    return {progress.time, elapsed};
}
}  // namespace pde::volume::detail
