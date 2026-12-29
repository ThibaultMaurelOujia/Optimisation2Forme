#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "cuda_cg_device.hpp"

namespace pde::fem::detail {
namespace {

using Size = std::uint32_t;
constexpr unsigned block = 256;
constexpr unsigned lanes = 32;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CG CUDA, ") + operation + " : " +
                                 cudaGetErrorString(status));
}

template <class T>
class Buffer {
   public:
    explicit Buffer(std::size_t n) {
        check(cudaMalloc(reinterpret_cast<void**>(&pointer_), n * sizeof(T)), "allocation");
    }
    Buffer(std::size_t n, const T* input) : Buffer(n) {
        check(cudaMemcpy(pointer_, input, n * sizeof(T), cudaMemcpyHostToDevice),
              "copie CPU vers GPU");
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(pointer_); }
    T* data() const { return pointer_; }

   private:
    T* pointer_{};
};

// Un groupe de 32 threads par ligne. Aucune atomique entre les lignes.
__global__ void multiply(Size n, const Size* offsets, const Size* columns, const double* entries,
                         const double* x, double* output) {
    const std::size_t id = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto row = id / lanes;
    if (row >= n) return;
    const auto lane = threadIdx.x % lanes;
    double sum = 0;
    for (std::size_t e = static_cast<std::size_t>(offsets[row]) + lane; e < offsets[row + 1];
         e += lanes)
        sum += entries[e] * x[columns[e]];
    for (int step = 16; step > 0; step /= 2) sum += __shfl_down_sync(0xffffffffu, sum, step);
    if (lane == 0) output[row] = sum;
}

__global__ void update(Size n, double* x, double* r, const double* p, const double* ap,
                       const double* inverse, double* z, double alpha) {
    const Size i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += alpha * p[i];
        r[i] -= alpha * ap[i];
        z[i] = inverse[i] * r[i];
    }
}

__global__ void direction(Size n, const double* z, double* p, double beta) {
    const Size i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = z[i] + beta * p[i];
}

__global__ void prepare(Size n, const double* residual, const double* inverse, double* z,
                        double* p) {
    const Size i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = z[i] = inverse[i] * residual[i];
}

struct Products {
    double dot, square;
};

// Arbre de sommes fixe, sans atomiques. Calcul conjoint de r.z et r.r.
__device__ void reduce(Products value, Products* output) {
    __shared__ Products sums[block];
    const unsigned i = threadIdx.x;
    sums[i] = value;
    __syncthreads();
    for (unsigned stride = block / 2; stride > 0; stride /= 2) {
        if (i < stride) {
            sums[i].dot += sums[i + stride].dot;
            sums[i].square += sums[i + stride].square;
        }
        __syncthreads();
    }
    if (i == 0) output[blockIdx.x] = sums[0];
}

__global__ void partial_products(Size n, const double* a, const double* b, Products* partials) {
    const Size i = blockIdx.x * blockDim.x + threadIdx.x;
    Products value{};
    if (i < n) {
        value.dot = a[i] * b[i];
        value.square = a[i] * a[i];
    }
    reduce(value, partials);
}

__global__ void finish_products(Size n, const Products* partials, Products* output) {
    Products value{};
    for (Size i = threadIdx.x; i < n; i += blockDim.x) {
        value.dot += partials[i].dot;
        value.square += partials[i].square;
    }
    reduce(value, output);
}

}  // namespace

std::size_t iterate_cg_cuda(const CgSystem& system, const double* residual, double* solution,
                            double target, std::size_t budget) {
    const Size n = system.count;
    const Size nz = system.offsets[n];
    const Size blocks = 1 + (n - 1) / block;
    const Size rows = 1 + (n - 1) / (block / lanes);
    Buffer<Size> offsets(static_cast<std::size_t>(n) + 1, system.offsets),
        columns(nz, system.columns);
    Buffer<double> entries(nz, system.entries), inverse(n, system.inverse_diagonal);
    Buffer<double> x(n, solution), r(n, residual), z(n), p(n), ap(n);
    Buffer<Products> partials(blocks), total(1);
    const auto products = [&](const double* a, const double* b) {
        partial_products<<<blocks, block>>>(n, a, b, partials.data());
        check(cudaGetLastError(), "réduction locale");
        finish_products<<<1, block>>>(blocks, partials.data(), total.data());
        check(cudaGetLastError(), "réduction globale");
        Products result{};
        check(cudaMemcpy(&result, total.data(), sizeof(Products), cudaMemcpyDeviceToHost),
              "produit scalaire");
        if (!std::isfinite(result.dot) || !std::isfinite(result.square))
            throw std::runtime_error("produit scalaire non fini dans le CG CUDA");
        return result;
    };
    prepare<<<blocks, block>>>(n, r.data(), inverse.data(), z.data(), p.data());
    check(cudaGetLastError(), "préconditionnement");
    double rho = products(r.data(), z.data()).dot;
    if (!(rho > 0.0)) throw std::runtime_error("résidu préconditionné non positif dans le CG CUDA");
    std::size_t done = 0;
    while (done < budget) {
        multiply<<<rows, block>>>(n, offsets.data(), columns.data(), entries.data(), p.data(),
                                  ap.data());
        check(cudaGetLastError(), "produit CSR");
        const double curvature = products(p.data(), ap.data()).dot;
        if (!(curvature > 0.0)) throw std::runtime_error("courbure non positive dans le CG CUDA");
        const double alpha = rho / curvature;
        if (!std::isfinite(alpha)) throw std::runtime_error("pas non fini dans le CG CUDA");
        update<<<blocks, block>>>(n, x.data(), r.data(), p.data(), ap.data(), inverse.data(),
                                  z.data(), alpha);
        check(cudaGetLastError(), "mise à jour");
        ++done;
        const auto next = products(r.data(), z.data());
        if (std::sqrt(next.square) <= target || done == budget) break;
        const double beta = next.dot / rho;
        if (!(next.dot > 0.0) || !std::isfinite(beta))
            throw std::runtime_error("coefficient de direction invalide dans le CG CUDA");
        direction<<<blocks, block>>>(n, z.data(), p.data(), beta);
        check(cudaGetLastError(), "direction");
        rho = next.dot;
    }
    check(cudaMemcpy(solution, x.data(), n * sizeof(double), cudaMemcpyDeviceToHost),
          "copie GPU vers CPU");
    return done;
}

}  // namespace pde::fem::detail
