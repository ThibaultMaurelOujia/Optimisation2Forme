#pragma once
#include "kernels.hpp"

namespace pde::volume::detail {
struct DeviceResult {
    double time;
    double seconds;
};
// Pont hôte C++17/NVCC vers l'observateur C++20. Les vues restent sur l'hôte.
struct DeviceObserver {
    Id every{};
    const void* context{};
    bool (*invoke)(const void*, Id, double, const State*, Id){};
};
DeviceResult march_cuda(Grid host, Parameters params, State* cells, Id steps, Id connections,
                        DeviceObserver observer);
}  // namespace pde::volume::detail
