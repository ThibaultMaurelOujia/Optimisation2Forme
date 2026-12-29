#pragma once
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

inline void launch_step(Grid m, Parameters params, State* state, State* stage, Primitive* q,
                        Slope* s, Flux* flux, double* partial, Progress* cursor, Id k) {
    const auto nc = blocks(m.nc), nf = blocks(m.nf);
    for (int pass = 0; pass < 2; ++pass) {
        convert<<<nc, block>>>(m, pass ? stage : state, q, params.gas);
        check(cudaGetLastError(), "primitives");
        reconstruct<<<nc, block>>>(m, q, s, params);
        check(cudaGetLastError(), "reconstruction");
        evaluate_faces<<<nf, block>>>(m, q, s, flux, params);
        check(cudaGetLastError(), "flux");
        if (pass == 0) {
            stable<<<nc, block>>>(m, flux, params.cfl, partial);
            check(cudaGetLastError(), "CFL");
            finish_step<<<1, block>>>(partial, nc, cursor, k + 1);
            check(cudaGetLastError(), "pas global");
        }
        update<<<nc, block>>>(m, flux, state, stage, cursor, params.gas, k + 1, pass == 1);
        check(cudaGetLastError(), "SSP-RK2");
    }
}
}  // namespace
}  // namespace pde::volume::detail
