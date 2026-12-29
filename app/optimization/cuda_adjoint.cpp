#include "cuda_adjoint.hpp"

#include <cuda_runtime_api.h>
#include <cusolverSp.h>
#include <cusparse.h>

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace pde::app {
namespace {
void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("adjoint CUDA, ") + cudaGetErrorString(status));
}

void check_solver(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("échec de cuSOLVER dans l'adjoint, code " +
                                 std::to_string(status));
}

template <class T>
auto device_buffer(std::size_t count) {
    void* ptr = nullptr;
    check_cuda(cudaMalloc(&ptr, count * sizeof(T)));
    return std::unique_ptr<T, decltype(&cudaFree)>(static_cast<T*>(ptr), &cudaFree);
}

template <class T>
auto upload(std::span<const T> data) {
    auto buffer = device_buffer<T>(data.size());
    check_cuda(cudaMemcpy(buffer.get(), data.data(), data.size_bytes(), cudaMemcpyHostToDevice));
    return buffer;
}

// cuSOLVER reçoit directement le CSR de Aᵀ, dont les lignes ont été
// équilibrées sur CPU. La variante sans suffixe Host utilise la mémoire GPU.
void sparse_qr(const AdjointCsrMatrix& a, std::span<const double> b, std::span<double> x) {
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (b.size() >= limit || a.values.size() >= limit)
        throw std::length_error("système adjoint trop grand pour les indices signés de cuSOLVER");
    std::vector<int> rows, cols;
    rows.reserve(a.row_offsets.size());
    cols.reserve(a.columns.size());
    for (const auto offset : a.row_offsets) rows.push_back(static_cast<int>(offset));
    for (const auto column : a.columns) cols.push_back(static_cast<int>(column));

    cusolverSpHandle_t raw_solver{};
    check_solver(cusolverSpCreate(&raw_solver));
    const std::unique_ptr<std::remove_pointer_t<cusolverSpHandle_t>, decltype(&cusolverSpDestroy)>
        solver(raw_solver, &cusolverSpDestroy);
    cusparseMatDescr_t raw_desc{};
    if (cusparseCreateMatDescr(&raw_desc) != CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error("création du descripteur cuSPARSE impossible");
    const std::unique_ptr<std::remove_pointer_t<cusparseMatDescr_t>,
                          decltype(&cusparseDestroyMatDescr)>
        desc(raw_desc, &cusparseDestroyMatDescr);
    if (cusparseSetMatType(desc.get(), CUSPARSE_MATRIX_TYPE_GENERAL) != CUSPARSE_STATUS_SUCCESS ||
        cusparseSetMatIndexBase(desc.get(), CUSPARSE_INDEX_BASE_ZERO) != CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error("descripteur CSR adjoint invalide");

    const auto values = upload<double>(a.values);
    const auto offsets = upload<int>(rows);
    const auto columns = upload<int>(cols);
    const auto rhs = upload<double>(b);
    const auto solution = device_buffer<double>(x.size());
    constexpr int reorder = 3;  // Dissection emboîtée pour limiter le remplissage du QR.
    constexpr double pivot_tolerance = 1.e-14;
    int singularity = -1;
    check_solver(cusolverSpDcsrlsvqr(solver.get(), static_cast<int>(b.size()),
                                     static_cast<int>(a.values.size()), desc.get(), values.get(),
                                     offsets.get(), columns.get(), rhs.get(), pivot_tolerance,
                                     reorder, solution.get(), &singularity));
    if (singularity >= 0)
        throw std::runtime_error("système adjoint CUDA singulier au pivot " +
                                 std::to_string(singularity));
    check_cuda(cudaMemcpy(x.data(), solution.get(), x.size_bytes(), cudaMemcpyDeviceToHost));
}
}  // namespace

AdjointLinearSolution solve_cuda_adjoint(const AdjointCsrMatrix& matrix,
                                         std::span<const double> rhs) {
    return solve_direct_adjoint(matrix, rhs, sparse_qr);
}
}  // namespace pde::app
