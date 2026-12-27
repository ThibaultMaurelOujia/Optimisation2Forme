#include "acoustics3d/analysis.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace acoustics3d {

ReverberationEstimate estimate_reverberation_time(std::span<const double> impulse_response,
                                                  double sample_interval, double upper_fit_db,
                                                  double lower_fit_db) {
    if (impulse_response.size() < 3U || !(sample_interval > 0.0) ||
        !std::isfinite(sample_interval) || !(upper_fit_db < 0.0) ||
        !(lower_fit_db < upper_fit_db) || !std::isfinite(upper_fit_db) ||
        !std::isfinite(lower_fit_db)) {
        throw std::invalid_argument("paramètres d'analyse de réverbération invalides");
    }
    ReverberationEstimate result;
    result.schroeder_decay_db.resize(impulse_response.size(), 0.0);
    double integrated_energy = 0.0;
    for (std::size_t reverse = impulse_response.size(); reverse-- > 0U;) {
        const double value = impulse_response[reverse];
        if (!std::isfinite(value)) {
            throw std::invalid_argument("réponse impulsionnelle non finie");
        }
        integrated_energy += value * value;
        result.schroeder_decay_db[reverse] = integrated_energy;
    }
    if (!(integrated_energy > 0.0) || !std::isfinite(integrated_energy)) {
        throw std::invalid_argument("réponse impulsionnelle d'énergie nulle ou invalide");
    }
    constexpr double minimum_ratio = 1.0e-300;
    for (double& energy : result.schroeder_decay_db) {
        energy = 10.0 * std::log10(std::max(energy / integrated_energy, minimum_ratio));
    }

    const auto first =
        std::find_if(result.schroeder_decay_db.begin(), result.schroeder_decay_db.end(),
                     [&](double value) { return value <= upper_fit_db; });
    const auto last =
        std::find_if(result.schroeder_decay_db.begin(), result.schroeder_decay_db.end(),
                     [&](double value) { return value <= lower_fit_db; });
    if (first == result.schroeder_decay_db.end() || last == result.schroeder_decay_db.end() ||
        last <= first + 1) {
        throw std::runtime_error("plage dynamique insuffisante pour estimer la réverbération");
    }
    result.first_fit_sample = static_cast<std::size_t>(first - result.schroeder_decay_db.begin());
    result.last_fit_sample = static_cast<std::size_t>(last - result.schroeder_decay_db.begin());
    const std::size_t count = result.last_fit_sample - result.first_fit_sample + 1U;
    double mean_time = 0.0;
    double mean_db = 0.0;
    for (std::size_t sample = result.first_fit_sample; sample <= result.last_fit_sample; ++sample) {
        mean_time += static_cast<double>(sample) * sample_interval;
        mean_db += result.schroeder_decay_db[sample];
    }
    mean_time /= static_cast<double>(count);
    mean_db /= static_cast<double>(count);
    double covariance = 0.0;
    double time_variance = 0.0;
    double db_variance = 0.0;
    for (std::size_t sample = result.first_fit_sample; sample <= result.last_fit_sample; ++sample) {
        const double centered_time = static_cast<double>(sample) * sample_interval - mean_time;
        const double centered_db = result.schroeder_decay_db[sample] - mean_db;
        covariance += centered_time * centered_db;
        time_variance += centered_time * centered_time;
        db_variance += centered_db * centered_db;
    }
    if (!(time_variance > 0.0) || !(db_variance > 0.0)) {
        throw std::runtime_error("régression de réverbération singulière");
    }
    result.slope_db_per_second = covariance / time_variance;
    result.intercept_db = mean_db - result.slope_db_per_second * mean_time;
    result.r_squared = covariance * covariance / (time_variance * db_variance);
    if (!(result.slope_db_per_second < 0.0) || !std::isfinite(result.slope_db_per_second) ||
        !std::isfinite(result.r_squared)) {
        throw std::runtime_error("la décroissance acoustique ajustée n'est pas passive");
    }
    result.reverberation_time_60 = -60.0 / result.slope_db_per_second;
    return result;
}

}  // namespace acoustics3d
