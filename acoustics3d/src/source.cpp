#include "acoustics3d/source.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace acoustics3d {

std::vector<double> make_ricker_source(double time_step, double duration, double center_frequency,
                                       double peak_pressure_increment) {
    if (!(time_step > 0.0) || !(duration > 0.0) || !(center_frequency > 0.0) ||
        !std::isfinite(time_step) || !std::isfinite(duration) || !std::isfinite(center_frequency) ||
        !std::isfinite(peak_pressure_increment)) {
        throw std::invalid_argument("paramètres de source de Ricker invalides");
    }
    const double sample_count_value = std::ceil(duration / time_step);
    if (sample_count_value > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
        throw std::overflow_error("source acoustique trop longue");
    }
    const std::size_t sample_count = static_cast<std::size_t>(sample_count_value);
    std::vector<double> result(sample_count, 0.0);
    const double delay = 4.0 / center_frequency;
    const double angular_scale = std::numbers::pi * center_frequency;
    for (std::size_t sample = 0U; sample < sample_count; ++sample) {
        const double time = (static_cast<double>(sample) + 1.0) * time_step;
        const double argument = angular_scale * (time - delay);
        const double argument_squared = argument * argument;
        result[sample] =
            peak_pressure_increment * (1.0 - 2.0 * argument_squared) * std::exp(-argument_squared);
    }
    return result;
}

}  // namespace acoustics3d
