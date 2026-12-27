#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace acoustics3d {

struct ReverberationEstimate {
    double reverberation_time_60{0.0};
    double slope_db_per_second{0.0};
    double intercept_db{0.0};
    double r_squared{0.0};
    std::size_t first_fit_sample{0U};
    std::size_t last_fit_sample{0U};
    std::vector<double> schroeder_decay_db;
};

// Intégration rétrograde de Schroeder puis régression linéaire sur la
// plage demandée. Par exemple [-5,-25] donne T20 extrapolé à 60 dB.
// Ce jalon est large bande ; les filtres de tiers d'octave sont futurs.
[[nodiscard]] ReverberationEstimate estimate_reverberation_time(
    std::span<const double> impulse_response, double sample_interval, double upper_fit_db = -5.0,
    double lower_fit_db = -25.0);

}  // namespace acoustics3d
