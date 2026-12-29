#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <stdexcept>

namespace pde::app {

struct LinearizationCheck {
    double step;
    double error;
    std::size_t trials;
};

// Une perturbation peut traverser une branche d'un flux ou du limiteur.
// Chaque essai reconstruit A et la dérivée de l'objectif à état direct figé.
// Garder le plus grand pas cohérent pour limiter les erreurs d'arrondi.
template <class Assemble>
LinearizationCheck check_volume_linearization(const Assemble& assemble) {
    constexpr std::array steps{1.e-7, 1.e-8, 1.e-9, 1.e-10};
    constexpr double maximum_error = 1.e-3;
    double error = 0.;
    std::size_t trials = 0;
    for (const double step : steps) {
        ++trials;
        error = assemble(step);
        if (!std::isfinite(error) || error < 0.)
            throw std::runtime_error("contrôle directionnel invalide de la jacobienne CFD");
        if (error <= maximum_error) return {step, error, trials};
    }
    std::ostringstream message;
    message << "jacobienne CFD incohérente après " << trials
            << " pas de différentiation, dernier écart relatif " << error << " supérieur au seuil "
            << maximum_error;
    throw std::runtime_error(message.str());
}

}  // namespace pde::app
