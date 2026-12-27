#include "pde/core/parallel.hpp"

#include <cstdlib>
#include <limits>
#include <stdexcept>

#if PDE_HAS_OPENMP
#include <omp.h>
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace {

#if PDE_HAS_OPENMP && defined(__APPLE__)
int apple_performance_core_count() noexcept {
    int core_count = 0;
    std::size_t value_size = sizeof(core_count);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &core_count, &value_size, nullptr, 0U) != 0 ||
        value_size != sizeof(core_count) || core_count <= 0) {
        return 0;
    }
    return core_count;
}
#endif

}  // namespace

namespace pde {

void configure_parallel_execution(std::size_t thread_count) {
#if PDE_HAS_OPENMP
    if (thread_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("nombre de threads OpenMP hors limites");
    }
    omp_set_dynamic(0);
    if (thread_count > 0U) {
        omp_set_num_threads(static_cast<int>(thread_count));
#if defined(__APPLE__)
    } else if (std::getenv("OMP_NUM_THREADS") == nullptr) {
        const int performance_core_count = apple_performance_core_count();
        if (performance_core_count > 0) {
            omp_set_num_threads(performance_core_count);
        }
#endif
    }
#else
    if (thread_count > 1U) {
        throw std::invalid_argument(
            "plusieurs threads demandés mais cet exécutable a été compilé sans OpenMP");
    }
#endif
}

bool openmp_available() noexcept {
#if PDE_HAS_OPENMP
    return true;
#else
    return false;
#endif
}

std::size_t parallel_thread_count() noexcept {
#if PDE_HAS_OPENMP
    return static_cast<std::size_t>(omp_get_max_threads());
#else
    return 1U;
#endif
}

}  // namespace pde
