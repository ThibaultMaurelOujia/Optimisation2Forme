#pragma once
#include "kernels.hpp"

namespace pde::volume::detail {
struct DeviceResult {
    double time;
    double seconds;
};
DeviceResult march_cuda(Grid host, Parameters params, State* cells, Id steps, Id connections);
}  // namespace pde::volume::detail
