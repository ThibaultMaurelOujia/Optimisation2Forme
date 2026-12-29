#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace pde::volume::resident {

// Factorisation de la Hessienne de la pénalité, une fois par profil de référence.
// Le décalage d'arrondi protège contre une direction numériquement nulle.
// Il ne modifie ni le coût ni son gradient.
inline std::vector<double> smoothing_factor(const std::vector<double>& q, unsigned n,
                                            double weight) {
    if (!n || n > 200 || q.size() != n * n || !(weight > 0.) || !std::isfinite(weight))
        throw std::invalid_argument("paramètres de préconditionnement de forme invalides");
    double largest = 0.;
    for (unsigned i = 0; i < n; ++i) largest = std::max(largest, q[i * n + i]);
    const double shift = n * std::numeric_limits<double>::epsilon() * largest;
    std::vector<double> l(n * n, 0.);
    for (unsigned i = 0; i < n; ++i) {
        for (unsigned j = 0; j <= i; ++j) {
            double v = 2. * weight * (q[i * n + j] + (i == j ? shift : 0.));
            for (unsigned k = 0; k < j; ++k) v -= l[i * n + k] * l[j * n + k];
            if (!std::isfinite(v) || (i == j && !(v > 0.)))
                throw std::invalid_argument("métrique de déformation non définie positive");
            l[i * n + j] = i == j ? std::sqrt(v) : v / l[j * n + j];
        }
    }
    return l;
}

}  // namespace pde::volume::resident
